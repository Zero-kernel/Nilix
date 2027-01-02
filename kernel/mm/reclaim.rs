//! Background Page Reclaim (`kswapd`), O(1) Active/Inactive 2-List LRU, & Memory Compaction
//!
//! Implements Linux memory-pressure reclaim and defragmentation primitives:
//! - [`ZoneWatermarks`]: `min` / `low` / `high` free-page watermarks per zone
//! - [`ActiveInactiveLru`]: O(1) Linux-style 2-list Active/Inactive page LRU backed
//!   by intrusive doubly-linked lists + O(1) hash lookup with second-chance
//!   reference promotion, active aging demotion, O(1) page removal, and cold-tail
//!   eviction
//! - Zero-heap `.bss` [`GLOBAL_LRU`] wired to the page cache so `/proc/vmstat`
//!   reflects live active/inactive residency
//! - [`wakeup_kswapd`] / [`maybe_run_kswapd`] & [`direct_reclaim`]: Real `kswapd`
//!   kthread wakeup hook plus synchronous direct reclaim fallback
//! - [`MemoryCompactor`]: Two-pointer compaction scanner (upward movable-page
//!   migration scanner + downward free-page scanner) to coalesce high-order blocks
//!   for 2 MiB THP / `MAP_HUGETLB`
//! - [`VmStatSnapshot`]: `/proc/vmstat` telemetry counters

use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use spin::Mutex;

/// Linux default `vm.swappiness` (0..=200; 0 disables background anon swap-out,
/// 60 balances file vs anon reclaim, 200 strongly prefers anon swap-out).
pub const DEFAULT_SWAPPINESS: u32 = 60;
/// Maximum permitted `vm.swappiness` value (matching Linux >= 5.8).
pub const MAX_SWAPPINESS: u32 = 200;

static VM_SWAPPINESS: AtomicU32 = AtomicU32::new(DEFAULT_SWAPPINESS);

/// Return the current `vm.swappiness` knob (`0..=200`).
#[inline]
pub fn swappiness() -> u32 {
    VM_SWAPPINESS.load(Ordering::Relaxed)
}

/// Update `vm.swappiness` (`0..=200`). Returns `Err(())` for values above `200`.
pub fn set_swappiness(val: u32) -> Result<(), ()> {
    if val > MAX_SWAPPINESS {
        return Err(());
    }
    VM_SWAPPINESS.store(val, Ordering::Relaxed);
    Ok(())
}

/// Split a bounded reclaim scan budget `total_budget` into `(anon_budget, file_budget)`
/// according to `vm.swappiness`, swap availability, inactive anonymous count, and
/// total file-cache residency (`active_file + inactive_file`).
///
/// Passing `total_file = active_file + inactive_file` ensures active file pages
/// still receive aging budget even when `inactive_file == 0` and `inactive_anon`
/// holds unswappable/huge pages. Guarantees `anon_budget + file_budget <= total_budget`.
pub fn split_reclaim_scan_budget(
    total_budget: usize,
    swappiness: u32,
    has_swap: bool,
    inactive_anon: usize,
    total_file: usize,
) -> (usize, usize) {
    if total_budget == 0 || !has_swap || swappiness == 0 || inactive_anon == 0 {
        return (0, total_budget);
    }
    let clamped = swappiness.min(MAX_SWAPPINESS) as u64;
    if total_file == 0 {
        let anon = total_budget.min(inactive_anon);
        return (anon, total_budget.saturating_sub(anon));
    }
    let raw_anon =
        ((total_budget as u64).saturating_mul(clamped) / (MAX_SWAPPINESS as u64)) as usize;
    let anon = raw_anon.clamp(1, total_budget).min(inactive_anon);
    let file = total_budget.saturating_sub(anon);
    (anon, file)
}

/// Outcome of scanning the `InactiveAnon` tail for cold 4 KiB swap-out candidates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InactiveAnonScan {
    /// Number of cold 4 KiB anonymous physical frame addresses written to `out`.
    pub candidates: usize,
    /// Inactive nodes examined plus any bounded overflow probes by the swap caller.
    pub scanned: usize,
    /// Number of referenced inactive anonymous nodes promoted back to `ActiveAnon`.
    pub promoted: usize,
    /// `true` if no further inactive nodes or overflow probes remain in this pass.
    pub exhausted: bool,
    /// `true` if any LRU shard, pagevec drain, or overflow probe hit lock/inhibit contention.
    pub contended: bool,
}

/// Zone free-page watermarks (`min < low < high`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZoneWatermarks {
    pub min_pages: usize,
    pub low_pages: usize,
    pub high_pages: usize,
}

impl ZoneWatermarks {
    /// Single source for allocation floors, reclaim triggers and the kswapd
    /// stop point. Preserve the allocator's 1/32 trigger and the old zone
    /// minimum-to-low gap where the 4096-page allocator cap would erase it.
    #[inline]
    pub const fn from_total_pages(total_pages: usize) -> Self {
        let min_pages = match total_pages {
            0..64 => total_pages / 4,
            64..256 => 16,
            256..2048 => 32,
            2048..262144 => total_pages / 64,
            _ => 4096,
        };
        let low_pages = match total_pages {
            0..=2 => total_pages.saturating_sub(1),
            3..128 => total_pages / 2,
            128..2048 => 64,
            2048..131072 => total_pages / 32,
            _ => {
                let zone_low = min_pages * 5 / 4;
                if zone_low > 4096 {
                    zone_low
                } else {
                    4096
                }
            }
        };
        // Three distinct levels below capacity require at least three pages.
        let high_pages = match total_pages {
            0..=3 => total_pages.saturating_sub(1),
            _ => low_pages * 3 / 2,
        };
        Self {
            min_pages,
            low_pages,
            high_pages,
        }
    }

    #[inline]
    pub const fn needs_kswapd(&self, free_pages: usize) -> bool {
        free_pages < self.low_pages
    }

    #[inline]
    pub const fn needs_direct_reclaim(&self, free_pages: usize) -> bool {
        free_pages < self.min_pages
    }

    #[inline]
    pub const fn kswapd_target(&self, free_pages: usize) -> usize {
        self.high_pages.saturating_sub(free_pages)
    }
}

/// Page residency class inside [`ActiveInactiveLru`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LruPageKind {
    Anon = 0,
    File = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LruPage {
    pub phys_addr: u64,
    pub kind: LruPageKind,
    pub referenced: bool,
}

const LRU_NONE: u32 = u32::MAX;
const LIST_FREE: u8 = 0;
const LIST_INACTIVE: u8 = 1;
const LIST_ACTIVE: u8 = 2;
const LIST_FREE_MISS: u8 = u8::MAX - 1;

const HUGE_2M_BASE_PAGES: usize = 512;

#[derive(Clone, Copy)]
struct LruNode {
    phys_addr: u64,
    prev: u32,
    next: u32,
    hash_next: u32,
    kind: LruPageKind,
    list: u8,
    referenced: bool,
    /// `true` when this node accounts for a resident 2 MiB huge page (512 × 4 KiB
    /// base pages) rather than a single 4 KiB base page. Fits in struct padding
    /// (zero extra `.bss` footprint).
    is_huge_2m: bool,
}

impl LruNode {
    /// All-zero representation so static `GLOBAL_LRU` lives entirely in `.bss`
    /// (0 bytes in ELF `.data`). `LruCore::ensure_init` installs sentinel
    /// links before first use.
    const fn zeroed() -> Self {
        Self {
            phys_addr: 0,
            prev: 0,
            next: 0,
            hash_next: 0,
            kind: LruPageKind::Anon,
            list: LIST_FREE,
            referenced: false,
            is_huge_2m: false,
        }
    }

    const fn empty() -> Self {
        Self {
            phys_addr: 0,
            prev: LRU_NONE,
            next: LRU_NONE,
            hash_next: LRU_NONE,
            kind: LruPageKind::File,
            list: LIST_FREE,
            referenced: false,
            is_huge_2m: false,
        }
    }

    #[inline]
    const fn page_weight(&self) -> usize {
        if self.is_huge_2m {
            HUGE_2M_BASE_PAGES
        } else {
            1
        }
    }
}

/// Shared O(1) intrusive 2-list Active/Inactive LRU metadata.
///
/// Operates over caller-provided `nodes` and power-of-two `buckets` slices so
/// both dynamically sized [`ActiveInactiveLru`] instances and the zero-heap
/// `.bss` [`GLOBAL_LRU`] share one verified implementation.
struct LruCore {
    initialized: bool,
    free_head: u32,
    inactive_head: u32,
    inactive_tail: u32,
    active_head: u32,
    active_tail: u32,
    active_nodes: usize,
    inactive_nodes: usize,
    active_anon: usize,
    inactive_anon: usize,
    /// Exact total resident anonymous base pages tracked by `KERNEL_RMAP`,
    /// independent of bounded tracking-node replacement in `GLOBAL_LRU`.
    /// When tracking nodes spill out of the fixed `.bss` table while their
    /// physical frames remain mapped, the spilled residency stays accounted in
    /// `nr_inactive_anon` until the final unmap debits it.
    total_resident_anon: usize,
    active_file: usize,
    inactive_file: usize,
}

impl LruCore {
    const fn new() -> Self {
        Self {
            initialized: false,
            free_head: 0,
            inactive_head: 0,
            inactive_tail: 0,
            active_head: 0,
            active_tail: 0,
            active_nodes: 0,
            inactive_nodes: 0,
            active_anon: 0,
            inactive_anon: 0,
            total_resident_anon: 0,
            active_file: 0,
            inactive_file: 0,
        }
    }

    #[inline]
    fn ensure_init(&mut self, nodes: &mut [LruNode], buckets: &mut [u32]) {
        if self.initialized {
            return;
        }
        self.inactive_head = LRU_NONE;
        self.inactive_tail = LRU_NONE;
        self.active_head = LRU_NONE;
        self.active_tail = LRU_NONE;
        for b in buckets.iter_mut() {
            *b = LRU_NONE;
        }
        let len = nodes.len();
        for (i, node) in nodes.iter_mut().enumerate() {
            *node = LruNode::empty();
            node.next = if i + 1 < len {
                (i + 1) as u32
            } else {
                LRU_NONE
            };
        }
        self.free_head = if len > 0 { 0 } else { LRU_NONE };
        self.initialized = true;
    }

    #[inline]
    fn inactive_len(&self) -> usize {
        self.inactive_anon + self.inactive_file
    }

    #[inline]
    fn active_len(&self) -> usize {
        self.active_anon + self.active_file
    }

    #[inline]
    fn counts_by_kind(&self) -> (usize, usize, usize, usize) {
        let tracked_anon = self.active_anon.saturating_add(self.inactive_anon);
        let spilled_anon = self.total_resident_anon.saturating_sub(tracked_anon);
        (
            self.active_anon,
            self.inactive_anon.saturating_add(spilled_anon),
            self.active_file,
            self.inactive_file,
        )
    }

    #[inline]
    fn bucket_idx(phys_addr: u64, bucket_len: usize) -> usize {
        let pfn = phys_addr >> 12;
        let h = pfn.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h ^ (h >> 27)) as usize) & (bucket_len - 1)
    }

    #[inline]
    fn inc_counter(&mut self, list: u8, kind: LruPageKind, weight: usize) {
        match list {
            LIST_ACTIVE => self.active_nodes += 1,
            LIST_INACTIVE => self.inactive_nodes += 1,
            _ => return,
        }
        match (list, kind) {
            (LIST_ACTIVE, LruPageKind::Anon) => self.active_anon += weight,
            (LIST_ACTIVE, LruPageKind::File) => self.active_file += weight,
            (LIST_INACTIVE, LruPageKind::Anon) => self.inactive_anon += weight,
            (LIST_INACTIVE, LruPageKind::File) => self.inactive_file += weight,
            _ => {}
        }
    }

    #[inline]
    fn dec_counter(&mut self, list: u8, kind: LruPageKind, weight: usize) {
        match list {
            LIST_ACTIVE => self.active_nodes -= 1,
            LIST_INACTIVE => self.inactive_nodes -= 1,
            _ => return,
        }
        match (list, kind) {
            (LIST_ACTIVE, LruPageKind::Anon) => self.active_anon -= weight,
            (LIST_ACTIVE, LruPageKind::File) => self.active_file -= weight,
            (LIST_INACTIVE, LruPageKind::Anon) => self.inactive_anon -= weight,
            (LIST_INACTIVE, LruPageKind::File) => self.inactive_file -= weight,
            _ => {}
        }
    }

    fn hash_find(&self, nodes: &[LruNode], buckets: &[u32], phys_addr: u64) -> Option<u32> {
        if !self.initialized || buckets.is_empty() {
            return None;
        }
        let b = Self::bucket_idx(phys_addr, buckets.len());
        let mut cur = buckets[b];
        while cur != LRU_NONE {
            let node = &nodes[cur as usize];
            if node.phys_addr == phys_addr {
                return Some(cur);
            }
            cur = node.hash_next;
        }
        None
    }

    fn hash_insert(&self, nodes: &mut [LruNode], buckets: &mut [u32], idx: u32, phys_addr: u64) {
        let b = Self::bucket_idx(phys_addr, buckets.len());
        nodes[idx as usize].hash_next = buckets[b];
        buckets[b] = idx;
    }

    fn hash_remove(&self, nodes: &mut [LruNode], buckets: &mut [u32], idx: u32, phys_addr: u64) {
        let b = Self::bucket_idx(phys_addr, buckets.len());
        let mut prev = LRU_NONE;
        let mut cur = buckets[b];
        while cur != LRU_NONE {
            let next = nodes[cur as usize].hash_next;
            if cur == idx {
                if prev == LRU_NONE {
                    buckets[b] = next;
                } else {
                    nodes[prev as usize].hash_next = next;
                }
                nodes[cur as usize].hash_next = LRU_NONE;
                return;
            }
            prev = cur;
            cur = next;
        }
    }

    fn list_unlink(&mut self, nodes: &mut [LruNode], idx: u32) {
        let node = nodes[idx as usize];
        let prev = node.prev;
        let next = node.next;
        let (head, tail) = match node.list {
            LIST_INACTIVE => (&mut self.inactive_head, &mut self.inactive_tail),
            LIST_ACTIVE => (&mut self.active_head, &mut self.active_tail),
            _ => return,
        };
        if prev != LRU_NONE {
            nodes[prev as usize].next = next;
        } else {
            *head = next;
        }
        if next != LRU_NONE {
            nodes[next as usize].prev = prev;
        } else {
            *tail = prev;
        }
        nodes[idx as usize].prev = LRU_NONE;
        nodes[idx as usize].next = LRU_NONE;
        nodes[idx as usize].list = LIST_FREE;
        self.dec_counter(node.list, node.kind, node.page_weight());
    }

    fn list_push_front(&mut self, nodes: &mut [LruNode], idx: u32, target_list: u8) {
        let kind = nodes[idx as usize].kind;
        let weight = nodes[idx as usize].page_weight();
        let (head, tail) = match target_list {
            LIST_INACTIVE => (&mut self.inactive_head, &mut self.inactive_tail),
            LIST_ACTIVE => (&mut self.active_head, &mut self.active_tail),
            _ => return,
        };
        let old_head = *head;
        nodes[idx as usize].prev = LRU_NONE;
        nodes[idx as usize].next = old_head;
        nodes[idx as usize].list = target_list;
        if old_head != LRU_NONE {
            nodes[old_head as usize].prev = idx;
        } else {
            *tail = idx;
        }
        *head = idx;
        self.inc_counter(target_list, kind, weight);
    }

    fn free_slot(&mut self, nodes: &mut [LruNode], buckets: &mut [u32], idx: u32) {
        let phys = nodes[idx as usize].phys_addr;
        self.list_unlink(nodes, idx);
        self.hash_remove(nodes, buckets, idx, phys);
        nodes[idx as usize] = LruNode::empty();
        nodes[idx as usize].next = self.free_head;
        self.free_head = idx;
    }

    fn add_new_page(
        &mut self,
        nodes: &mut [LruNode],
        buckets: &mut [u32],
        phys_addr: u64,
        kind: LruPageKind,
    ) {
        self.ensure_init(nodes, buckets);
        let phys_aligned = phys_addr & !0xfff;

        // Idempotent on duplicate physical address: update kind and move to Inactive head.
        if let Some(existing) = self.hash_find(nodes, buckets, phys_aligned) {
            self.list_unlink(nodes, existing);
            nodes[existing as usize].kind = kind;
            nodes[existing as usize].referenced = false;
            nodes[existing as usize].is_huge_2m = false;
            self.list_push_front(nodes, existing, LIST_INACTIVE);
            return;
        }

        self.insert_fresh_node(nodes, buckets, phys_aligned, kind, false, LIST_INACTIVE);
    }

    /// Evict a single tracking node when the fixed LRU table is full, scanning
    /// at most `REPLACEMENT_SCAN_BUDGET` (8) Inactive tail entries before
    /// falling back to O(1) tail eviction. Keeps fault-path insertion strictly
    /// O(1) even when interrupts are disabled and every Inactive node is
    /// referenced.
    fn evict_one_for_replacement(&mut self, nodes: &mut [LruNode], buckets: &mut [u32]) {
        const REPLACEMENT_SCAN_BUDGET: usize = 8;
        let mut scanned = 0usize;
        while scanned < REPLACEMENT_SCAN_BUDGET && self.inactive_tail != LRU_NONE {
            let idx = self.inactive_tail;
            scanned += 1;
            if nodes[idx as usize].referenced {
                self.list_unlink(nodes, idx);
                nodes[idx as usize].referenced = false;
                self.list_push_front(nodes, idx, LIST_ACTIVE);
            } else {
                self.free_slot(nodes, buckets, idx);
                return;
            }
        }
        if self.free_head == LRU_NONE {
            let victim = if self.inactive_tail != LRU_NONE {
                self.inactive_tail
            } else {
                self.active_tail
            };
            if victim != LRU_NONE {
                self.free_slot(nodes, buckets, victim);
            }
        }
    }

    fn insert_fresh_node(
        &mut self,
        nodes: &mut [LruNode],
        buckets: &mut [u32],
        phys_aligned: u64,
        kind: LruPageKind,
        is_huge_2m: bool,
        target_list: u8,
    ) {
        if self.free_head == LRU_NONE {
            self.evict_one_for_replacement(nodes, buckets);
        }
        let idx = self.free_head;
        if idx == LRU_NONE {
            return;
        }
        self.free_head = nodes[idx as usize].next;
        nodes[idx as usize] = LruNode {
            phys_addr: phys_aligned,
            prev: LRU_NONE,
            next: LRU_NONE,
            hash_next: LRU_NONE,
            kind,
            list: LIST_FREE,
            referenced: false,
            is_huge_2m,
        };
        self.hash_insert(nodes, buckets, idx, phys_aligned);
        self.list_push_front(nodes, idx, target_list);
    }

    /// Ensure `phys_addr` is tracked with the specified `kind` and `is_huge_2m`
    /// weight. If already tracked with identical `(kind, is_huge_2m)`, preserves
    /// its current Active/Inactive list and reference bit untouched. If its
    /// weight changes (e.g., 4 KiB <-> 2 MiB), updates its weight in place while
    /// preserving its Active/Inactive list placement.
    #[cfg(test)]
    fn upsert_page(
        &mut self,
        nodes: &mut [LruNode],
        buckets: &mut [u32],
        phys_addr: u64,
        kind: LruPageKind,
        is_huge_2m: bool,
        active_hint: bool,
    ) {
        self.ensure_init(nodes, buckets);
        let phys_aligned = phys_addr & !0xfff;
        if let Some(existing) = self.hash_find(nodes, buckets, phys_aligned) {
            let cur = nodes[existing as usize];
            if cur.kind == kind && cur.is_huge_2m == is_huge_2m {
                return;
            }
            let prev_list = cur.list;
            let prev_ref = cur.referenced;
            self.list_unlink(nodes, existing);
            nodes[existing as usize].kind = kind;
            nodes[existing as usize].is_huge_2m = is_huge_2m;
            nodes[existing as usize].referenced = prev_ref;
            self.list_push_front(nodes, existing, prev_list);
            return;
        }
        let target_list = if active_hint {
            LIST_ACTIVE
        } else {
            LIST_INACTIVE
        };
        self.insert_fresh_node(nodes, buckets, phys_aligned, kind, is_huge_2m, target_list);
    }

    fn mark_accessed(&mut self, nodes: &mut [LruNode], buckets: &[u32], phys_addr: u64) -> bool {
        let phys_aligned = phys_addr & !0xfff;
        let idx = match self.hash_find(nodes, buckets, phys_aligned) {
            Some(i) => i,
            None => {
                // If `phys_aligned` is an interior subpage of a tracked 2 MiB
                // huge node, credit the access to the covering huge head.
                let huge_head = phys_aligned & !0x1f_ffff;
                if huge_head == phys_aligned {
                    return false;
                }
                match self.hash_find(nodes, buckets, huge_head) {
                    Some(hi) if nodes[hi as usize].is_huge_2m => hi,
                    _ => return false,
                }
            }
        };
        let list = nodes[idx as usize].list;
        let was_ref = nodes[idx as usize].referenced;
        self.list_unlink(nodes, idx);
        match list {
            LIST_INACTIVE => {
                if was_ref {
                    nodes[idx as usize].referenced = false;
                    self.list_push_front(nodes, idx, LIST_ACTIVE);
                } else {
                    nodes[idx as usize].referenced = true;
                    self.list_push_front(nodes, idx, LIST_INACTIVE);
                }
                true
            }
            LIST_ACTIVE => {
                nodes[idx as usize].referenced = true;
                self.list_push_front(nodes, idx, LIST_ACTIVE);
                true
            }
            _ => false,
        }
    }

    fn remove_page(&mut self, nodes: &mut [LruNode], buckets: &mut [u32], phys_addr: u64) -> bool {
        let phys_aligned = phys_addr & !0xfff;
        let Some(idx) = self.hash_find(nodes, buckets, phys_aligned) else {
            return false;
        };
        self.free_slot(nodes, buckets, idx);
        true
    }

    fn shrink_active_list_counted(
        &mut self,
        nodes: &mut [LruNode],
        nr_to_scan: usize,
    ) -> (usize, usize) {
        if !self.initialized {
            return (0, 0);
        }
        let mut scanned = 0usize;
        let mut demoted = 0usize;
        let scan = nr_to_scan.min(self.active_nodes);
        for _ in 0..scan {
            let idx = self.active_tail;
            if idx == LRU_NONE {
                break;
            }
            scanned += 1;
            let was_ref = nodes[idx as usize].referenced;
            self.list_unlink(nodes, idx);
            if was_ref {
                nodes[idx as usize].referenced = false;
                self.list_push_front(nodes, idx, LIST_ACTIVE);
            } else {
                self.list_push_front(nodes, idx, LIST_INACTIVE);
                demoted += 1;
            }
        }
        (scanned, demoted)
    }

    fn shrink_active_list(&mut self, nodes: &mut [LruNode], nr_to_scan: usize) -> usize {
        self.shrink_active_list_counted(nodes, nr_to_scan).1
    }

    fn evict_cold(
        &mut self,
        nodes: &mut [LruNode],
        buckets: &mut [u32],
        nr_to_reclaim: usize,
        mut out: Option<&mut [LruPage]>,
    ) -> usize {
        if !self.initialized || nr_to_reclaim == 0 {
            return 0;
        }
        let target = match out.as_ref() {
            Some(buf) => nr_to_reclaim.min(buf.len()),
            None => nr_to_reclaim,
        };
        let mut evicted = 0usize;
        let max_scan = self
            .inactive_nodes
            .saturating_add(self.active_nodes)
            .saturating_mul(3)
            .max(target);
        let mut scanned = 0usize;
        while evicted < target && scanned < max_scan {
            let idx = self.inactive_tail;
            if idx == LRU_NONE {
                if self.active_nodes == 0 {
                    break;
                }
                let (aged_scanned, _demoted) =
                    self.shrink_active_list_counted(nodes, target.max(4));
                if aged_scanned == 0 {
                    break;
                }
                scanned = scanned.saturating_add(aged_scanned);
                continue;
            }
            scanned += 1;
            let page = LruPage {
                phys_addr: nodes[idx as usize].phys_addr,
                kind: nodes[idx as usize].kind,
                referenced: nodes[idx as usize].referenced,
            };
            if page.referenced {
                self.list_unlink(nodes, idx);
                nodes[idx as usize].referenced = false;
                self.list_push_front(nodes, idx, LIST_ACTIVE);
            } else {
                self.free_slot(nodes, buckets, idx);
                if let Some(buf) = out.as_deref_mut() {
                    buf[evicted] = page;
                }
                evicted += 1;
            }
        }
        evicted
    }

    /// Scan up to `scan_budget` nodes from `inactive_tail`, collecting up to
    /// `out.len()` cold 4 KiB anonymous physical frame addresses for `kswapd0`
    /// swap-out.
    ///
    /// Preserves `total_resident_anon` and LRU tracking intact by rotating
    /// collected (or 2 MiB huge / non-anon) nodes to `inactive_head` instead of
    /// removing them; actual removal happens atomically via `mm::rmap_remove`
    /// when swap-out commits. Referenced inactive anon nodes are promoted back
    /// to `LIST_ACTIVE` head (second-chance clock).
    #[cfg(test)]
    fn scan_inactive_anon_candidates(
        &mut self,
        nodes: &mut [LruNode],
        scan_budget: usize,
        out: &mut [u64],
    ) -> InactiveAnonScan {
        if !self.initialized || scan_budget == 0 || out.is_empty() || self.inactive_nodes == 0 {
            return InactiveAnonScan {
                candidates: 0,
                scanned: 0,
                promoted: 0,
                exhausted: self.inactive_nodes == 0,
                contended: false,
            };
        }

        let max_steps = scan_budget.min(self.inactive_nodes);
        let mut steps = 0usize;
        let mut anon_scanned = 0usize;
        let mut promoted = 0usize;
        let mut collected = 0usize;

        while steps < max_steps && collected < out.len() {
            let idx = self.inactive_tail;
            if idx == LRU_NONE {
                break;
            }
            steps += 1;
            let node = nodes[idx as usize];
            self.list_unlink(nodes, idx);
            if node.kind != LruPageKind::Anon {
                self.list_push_front(nodes, idx, LIST_INACTIVE);
                continue;
            }
            anon_scanned += 1;
            if node.referenced {
                nodes[idx as usize].referenced = false;
                self.list_push_front(nodes, idx, LIST_ACTIVE);
                promoted += 1;
            } else if node.is_huge_2m {
                // Keep 2 MiB huge pages on Inactive head; 4 KiB swap-out only
                // targets base anonymous frames.
                self.list_push_front(nodes, idx, LIST_INACTIVE);
            } else {
                // Rotate to Inactive head so unswappable/pinned pages never
                // stall subsequent scans while residency remains accounted.
                self.list_push_front(nodes, idx, LIST_INACTIVE);
                out[collected] = node.phys_addr;
                collected += 1;
            }
        }

        InactiveAnonScan {
            candidates: collected,
            scanned: anon_scanned,
            promoted,
            exhausted: steps >= self.inactive_nodes,
            contended: false,
        }
    }
}

/// O(1) Two-list Active/Inactive LRU with second-chance promotion, O(1) page
/// removal, and cold-tail eviction.
pub struct ActiveInactiveLru {
    core: LruCore,
    nodes: Vec<LruNode>,
    buckets: Vec<u32>,
}

impl ActiveInactiveLru {
    pub fn new(max_entries: usize) -> Self {
        let cap = max_entries.max(8);
        let bucket_count = cap.next_power_of_two();
        let mut lru = Self {
            core: LruCore::new(),
            nodes: vec![LruNode::empty(); cap],
            buckets: vec![LRU_NONE; bucket_count],
        };
        lru.core.ensure_init(&mut lru.nodes, &mut lru.buckets);
        lru
    }

    #[inline]
    pub fn inactive_len(&self) -> usize {
        self.core.inactive_len()
    }

    #[inline]
    pub fn active_len(&self) -> usize {
        self.core.active_len()
    }

    /// Insert a newly faulted/cached page at the head (MRU) of the Inactive list in O(1).
    pub fn add_new_page(&mut self, phys_addr: u64, kind: LruPageKind) {
        self.core
            .add_new_page(&mut self.nodes, &mut self.buckets, phys_addr, kind);
    }

    /// Record a hardware/software access on `phys_addr` in O(1) (second-chance promotion):
    /// - Inactive + unreferenced -> mark referenced & move to Inactive head
    /// - Inactive + referenced -> promote to Active head
    /// - Active -> mark referenced & move to Active head
    pub fn mark_accessed(&mut self, phys_addr: u64) -> bool {
        self.core
            .mark_accessed(&mut self.nodes, &self.buckets, phys_addr)
    }

    /// Remove `phys_addr` from whichever list it occupies in O(1).
    pub fn remove_page(&mut self, phys_addr: u64) -> bool {
        self.core
            .remove_page(&mut self.nodes, &mut self.buckets, phys_addr)
    }

    /// Age the Active list: move unreferenced cold tail pages from Active -> Inactive,
    /// giving referenced pages one more rotation on Active.
    pub fn shrink_active_list(&mut self, nr_to_scan: usize) -> usize {
        self.core.shrink_active_list(&mut self.nodes, nr_to_scan)
    }

    /// Reclaim up to `nr_to_reclaim` cold pages from the tail of the Inactive list
    /// (giving referenced inactive pages a second chance by promoting them to Active).
    pub fn evict_cold(&mut self, nr_to_reclaim: usize) -> usize {
        self.core
            .evict_cold(&mut self.nodes, &mut self.buckets, nr_to_reclaim, None)
    }

    /// Reclaim up to `out.len()` cold pages from the Inactive tail and return the
    /// evicted page descriptors in `out`.
    pub fn evict_cold_collect(&mut self, out: &mut [LruPage]) -> usize {
        self.core
            .evict_cold(&mut self.nodes, &mut self.buckets, out.len(), Some(out))
    }

    /// O(1) residency breakdown `(active_anon, inactive_anon, active_file, inactive_file)`.
    #[inline]
    pub fn counts_by_kind(&self) -> (usize, usize, usize, usize) {
        self.core.counts_by_kind()
    }
}

#[cfg(any(test, not(feature = "host_harness")))]
const WATERMARK_RESERVE_HEADROOM_PAGES: usize = 64;

#[cfg(any(test, not(feature = "host_harness")))]
#[inline]
fn has_watermark_headroom(free_pages: usize, low_wm: usize, pages_needed: usize) -> bool {
    free_pages
        >= low_wm
            .saturating_add(pages_needed)
            .saturating_add(WATERMARK_RESERVE_HEADROOM_PAGES)
}

/// Number of NUMA-partitioned global LRU shards (one per ACPI NUMA node).
const MAX_LRU_SHARDS: usize = crate::numa::MAX_ACPI_NUMA_NODES;
/// Static `.bss` initial capacity for NUMA node 0 (zero heap before slab init).
const GLOBAL_LRU_STATIC_CAPACITY: usize = 16_384;
const GLOBAL_LRU_STATIC_BUCKETS: usize = 16_384;
/// An order-0 page holds 128 nodes. Use the spare 1 KiB in the first
/// page of each group to index the next 63 pages. This keeps O(1) lookup
/// and 4,194,304 dynamic nodes per NUMA shard without a 32x static table.
const LRU_CHUNK_SHIFT: usize = 7;
const LRU_CHUNK_LEN: usize = 1 << LRU_CHUNK_SHIFT;
const LRU_CHUNK_MASK: usize = LRU_CHUNK_LEN - 1;
const CHUNKS_PER_GROUP: usize = 64;
const MAX_DYNAMIC_CHUNKS: usize = (1 << 22) / LRU_CHUNK_LEN;
const LRU_CHUNK_GROUPS: usize = MAX_DYNAMIC_CHUNKS / CHUNKS_PER_GROUP;

struct LruChunk {
    nodes: [LruNode; LRU_CHUNK_LEN],
    siblings: [Option<LruChunkBox>; CHUNKS_PER_GROUP - 1],
}

const LRU_CHUNK_PAGES: usize = core::mem::size_of::<LruChunk>().div_ceil(4096);
const _: () = assert!(LRU_CHUNK_PAGES == 1 && core::mem::align_of::<LruChunk>() <= 4096);

/// High-order bucket tables are optional. Ask the compactor for a run
/// only on exhaustion with enough total memory. A busy allocator or the
/// reserve floor alone is not fragmentation.
#[cfg(any(test, not(feature = "host_harness")))]
fn bucket_alloc_error(
    error: crate::buddy_allocator::AllocError,
    pages: usize,
    free: usize,
    low: usize,
    min_free_after: usize,
) -> LruAllocError {
    use crate::buddy_allocator::AllocError;
    if error == AllocError::Busy {
        return LruAllocError::Busy;
    }
    if error == AllocError::Exhausted
        && pages > 1
        && free > low
        && free >= min_free_after.saturating_add(pages)
    {
        request_kcompactd(pages.trailing_zeros());
    }
    LruAllocError::Unavailable
}

/// Maximum hash bucket table length per NUMA shard (`1 << 20` = 4 MiB =
/// 1,024 pages = max buddy allocation order 10).
const MAX_LRU_BUCKETS: usize = 1 << 20;
const REHASH_BUCKETS_PER_LOCK: usize = 32;
const REHASH_NODES_PER_LOCK: usize = 64;
/// Per-CPU pagevec batch size: flushes to the shard LRU lock at most once per
/// 31 single-page operations (well under the <= N/15 bound).
const LRU_PAGEVEC_CAP: usize = 31;

#[repr(align(64))]
struct CacheAligned<T>(T);

#[inline]
fn heap_ready_for_lru_growth() -> bool {
    #[cfg(feature = "host_harness")]
    {
        true
    }
    #[cfg(not(feature = "host_harness"))]
    {
        crate::slab::is_active()
    }
}

#[inline]
fn can_alloc_large_lru_buckets() -> bool {
    #[cfg(feature = "host_harness")]
    {
        true
    }
    #[cfg(not(feature = "host_harness"))]
    {
        x86_64::instructions::interrupts::are_enabled()
    }
}

#[inline]
fn current_lru_cpu_id() -> usize {
    cpu_local::current_cpu_id() % cpu_local::MAX_CPUS
}

/// Bitmask of NUMA shards currently tracking at least one LRU node (updated
/// lazily on empty <-> non-empty transitions under the shard lock).
static LRU_SHARDS_NONEMPTY_MASK: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(0);
/// Set when `install_numa_topology` replaces the active NUMA topology while at
/// least one LRU shard, per-CPU pagevec, or in-flight `AnonBatch` already
/// carries shard classifications from an older topology. Gates cross-shard
/// removal fallbacks so normal steady-state multi-node NUMA never probes
/// unrelated shards or interferes with concurrent `lru_track_page` watchers.
static NUMA_TOPOLOGY_REPLACED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);
/// Monotone generation incremented under `NUMA_TOPOLOGY.write()` on every
/// `install_numa_topology` call so an in-flight `AnonBatch` captured before a
/// topology change detects the replacement even if shards were empty at snapshot.
static NUMA_TOPOLOGY_GEN: AtomicU64 = AtomicU64::new(0);

#[inline]
fn numa_topology_replaced() -> bool {
    NUMA_TOPOLOGY_REPLACED.load(Ordering::Acquire)
}

/// Called by `numa::install_numa_topology` under `NUMA_TOPOLOGY.write()` right
/// before publishing a new NUMA topology. Bumps `NUMA_TOPOLOGY_GEN` and marks
/// `NUMA_TOPOLOGY_REPLACED` iff any shard or per-CPU pagevec currently holds
/// tracked pages or resident anonymous accounting.
pub(crate) fn on_numa_topology_installed() {
    // lint-fetch-add: allow (64-bit monotone NUMA topology generation)
    NUMA_TOPOLOGY_GEN.fetch_add(1, Ordering::AcqRel);
    let shards_nonempty =
        (LRU_SHARDS_NONEMPTY_MASK.load(Ordering::Acquire) & valid_lru_shard_mask()) != 0;
    let pagevecs_active = PUSH_INFLIGHT_ACTIVE_MASK.load(Ordering::Acquire) != 0
        || PER_CPU_PAGEVECS.iter().any(|slot| {
            slot.any_bloom.load(Ordering::Acquire) != 0
                || slot.inflight_add_bloom.load(Ordering::Acquire) != 0
                || slot.inflight_remove_bloom.load(Ordering::Acquire) != 0
        });
    if shards_nonempty || pagevecs_active {
        NUMA_TOPOLOGY_REPLACED.store(true, Ordering::Release);
    }
}
/// Approximate inactive-node count mirrored per NUMA shard under the shard
/// lock so stateless proportional reclaim scanning distributes per-call scan
/// budgets across asymmetric NUMA shards without cross-caller shared state.
static SHARD_INACTIVE_NODES: [AtomicUsize; MAX_LRU_SHARDS] =
    [const { AtomicUsize::new(0) }; MAX_LRU_SHARDS];

#[inline]
fn note_shard_residency(shard_id: usize, nonempty: bool, inactive_nodes: usize) {
    if shard_id >= MAX_LRU_SHARDS {
        return;
    }
    let prev = SHARD_INACTIVE_NODES[shard_id].swap(inactive_nodes, Ordering::AcqRel);
    if prev != 0 && inactive_nodes == 0 {
        // Bump the 64-bit monotone empty-transition generation wait-freely
        // under the shard lock so any concurrent scanner from the previous
        // population rejects stale credits/retries and the next population
        // starts cleanly at `(rem = 0, retry = false)`.
        // lint-fetch-add: allow (64-bit per-shard monotone empty-transition generation)
        SHARD_EMPTY_GEN[shard_id].fetch_add(1, Ordering::AcqRel);
    }
    let bit = 1u32 << shard_id;
    let cur = LRU_SHARDS_NONEMPTY_MASK.load(Ordering::Relaxed);
    if nonempty && (cur & bit) == 0 {
        LRU_SHARDS_NONEMPTY_MASK.fetch_or(bit, Ordering::Release);
    } else if !nonempty && (cur & bit) != 0 {
        LRU_SHARDS_NONEMPTY_MASK.fetch_and(!bit, Ordering::Release);
    }
}

/// Bitmask of online NUMA shards within `0..MAX_LRU_SHARDS` (bit 0 is always
/// set as the fallback shard for out-of-range domains).
#[inline]
fn active_lru_shard_mask() -> u32 {
    let valid_bits = if MAX_LRU_SHARDS >= 32 {
        u32::MAX
    } else {
        (1u32 << MAX_LRU_SHARDS) - 1
    };
    ((crate::numa::online_nodes_mask() as u32) & valid_bits) | 1u32
}

/// Bitmask of shards eligible for fair round-robin aging and reclaim scanning:
/// every online SRAT domain plus any fallback shard (e.g. shard 0 on nonzero-only
/// SRAT topologies like `{2, 15}`) that actually holds tracked pages.
#[inline]
fn reclaim_round_robin_shard_mask() -> u32 {
    let valid_bits = if MAX_LRU_SHARDS >= 32 {
        u32::MAX
    } else {
        (1u32 << MAX_LRU_SHARDS) - 1
    };
    let raw_online = (crate::numa::online_nodes_mask() as u32) & valid_bits;
    let nonempty = LRU_SHARDS_NONEMPTY_MASK.load(Ordering::Acquire) & valid_bits;
    let mask = raw_online | nonempty;
    if mask == 0 {
        1u32
    } else {
        mask
    }
}

#[inline]
fn shard_for_phys(phys_addr: u64) -> usize {
    let node = crate::numa::node_for_phys_addr(phys_addr) as usize;
    lru_shard_for_node(node, active_lru_shard_mask())
}

#[inline]
fn lru_shard_for_node(node: usize, online: u32) -> usize {
    if node < MAX_LRU_SHARDS && (online & (1u32 << node)) != 0 {
        node
    } else {
        0
    }
}

/// Exclusive upper bound `1..=MAX_LRU_SHARDS` covering EVERY online NUMA
/// domain ID, including sparse ACPI SRAT domains (e.g. `{0, 2}` where
/// `online_node_count() == 2` would otherwise skip shard 2).
#[inline]
fn active_lru_shard_count() -> usize {
    let mask = active_lru_shard_mask();
    let span = 32usize - (mask.leading_zeros() as usize);
    span.clamp(1, MAX_LRU_SHARDS)
}

#[inline]
fn pagevec_bloom_bit(phys_aligned: u64) -> u64 {
    let pfn = phys_aligned >> 12;
    let h = pfn.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    1u64 << ((h >> 58) as u32)
}

#[inline]
fn pagevec_bloom_mask(phys_aligned: u64) -> u64 {
    let bit = pagevec_bloom_bit(phys_aligned);
    let huge_head = phys_aligned & !0x1f_ffff;
    if huge_head != phys_aligned {
        bit | pagevec_bloom_bit(huge_head)
    } else {
        bit
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LruAllocError {
    #[cfg_attr(feature = "host_harness", allow(dead_code))]
    Busy,
    Unavailable,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LruAllocMode {
    /// Strictly non-blocking (`try_lock` only; used by `try_drain_all_pagevecs_opts`).
    NonBlocking,
    /// Spins across ordinary IRQ-masked buddy holds (`buddy_holder_cpu == u32::MAX`)
    /// so `IF == 0` drains never hit transient `Busy` on normal buddy traffic,
    /// while returning `Err(Busy)` immediately if `try_with_allocator` holds
    /// `GLOBAL_BUDDY` (zero AB-BA deadlock).
    WaitUnlessTryWithAllocator,
    /// Like `WaitUnlessTryWithAllocator`, and if `Busy` persists while
    /// interrupts are enabled and the current CPU does not hold `GLOBAL_BUDDY`,
    /// waits for `try_with_allocator` to finish.
    Blocking,
}

#[cfg(not(feature = "host_harness"))]
pub(crate) enum LruPrewarmOp {
    Alloc(usize),
    Free(x86_64::structures::paging::PhysFrame, usize),
}

#[cfg(not(feature = "host_harness"))]
mod lru_phys_backing {
    use super::{
        active_lru_shard_count, active_lru_shard_mask, can_alloc_large_lru_buckets,
        has_watermark_headroom, heap_ready_for_lru_growth, LruAllocError, LruAllocMode, LruChunk,
        LruNode, LruPrewarmOp, CHUNKS_PER_GROUP, LRU_CHUNK_LEN, LRU_CHUNK_PAGES, LRU_NONE,
        LRU_PAGEVEC_CAP, MAX_LRU_BUCKETS, MAX_LRU_SHARDS, WATERMARK_RESERVE_HEADROOM_PAGES,
    };
    use core::ops::{Deref, DerefMut};
    use core::ptr::NonNull;
    use core::sync::atomic::{AtomicPtr, AtomicU32, AtomicUsize, Ordering};
    use spin::Mutex;
    use x86_64::structures::paging::PhysFrame;
    use x86_64::PhysAddr;

    const LRU_INITIAL_BUCKETS_PAGES: usize = (LRU_CHUNK_LEN * core::mem::size_of::<u32>())
        .div_ceil(4096)
        .next_power_of_two();
    const MAX_DRAIN_PER_CALL: usize = 64;
    const LRU_RESERVE_CHUNKS_BASE: usize = 4;
    const LRU_RESERVE_CHUNKS_CAP: usize = MAX_LRU_SHARDS;
    const LRU_RESERVE_BUCKETS_CAP: usize = MAX_LRU_SHARDS;
    /// A single `try_with_allocator` drain can touch up to `MAX_LRU_SHARDS`
    /// previously uninitialized or low-headroom NUMA shards simultaneously.
    // Each low shard may need one page, plus enough pages for the
    // remaining operations even if they all target one shard.
    const LRU_HOLDER_RESERVE_CHUNKS: usize =
        MAX_LRU_SHARDS + SHARD_LOW_FREE_THRESHOLD / LRU_CHUNK_LEN;
    const LRU_HOLDER_RESERVE_BUCKETS: usize = MAX_LRU_SHARDS;
    /// Maximum inserts that all per-CPU pagevecs plus one `try_with_allocator`
    /// fault can deliver to a single shard before buddy lock release.
    /// Any shard with strictly more free nodes cannot exhaust its capacity
    /// during a single `try_with_allocator` call.
    const SHARD_LOW_FREE_THRESHOLD: usize = cpu_local::MAX_CPUS * LRU_PAGEVEC_CAP + 64;

    /// Bitmask of NUMA shards currently having `<= SHARD_LOW_FREE_THRESHOLD`
    /// free nodes (updated lazily under the shard lock when crossing the threshold).
    static LRU_SHARDS_LOW_FREE_MASK: AtomicU32 = AtomicU32::new(0);
    /// Bitmask of NUMA shards that already have a non-empty hash bucket table
    /// (shard 0 always has its static bucket table).
    static LRU_SHARDS_HAS_BUCKETS_MASK: AtomicU32 = AtomicU32::new(1);

    #[inline]
    pub(super) fn note_shard_capacity(shard_id: usize, free_nodes: usize, buckets_len: usize) {
        if shard_id >= 32 {
            return;
        }
        let bit = 1u32 << shard_id;
        let low = free_nodes <= SHARD_LOW_FREE_THRESHOLD;
        let cur_low = LRU_SHARDS_LOW_FREE_MASK.load(Ordering::Relaxed);
        if low && (cur_low & bit) == 0 {
            LRU_SHARDS_LOW_FREE_MASK.fetch_or(bit, Ordering::Release);
        } else if !low && (cur_low & bit) != 0 {
            LRU_SHARDS_LOW_FREE_MASK.fetch_and(!bit, Ordering::Release);
        }
        let has_buckets = buckets_len > 0;
        let cur_b = LRU_SHARDS_HAS_BUCKETS_MASK.load(Ordering::Relaxed);
        if has_buckets && (cur_b & bit) == 0 {
            LRU_SHARDS_HAS_BUCKETS_MASK.fetch_or(bit, Ordering::Release);
        } else if !has_buckets && shard_id != 0 && (cur_b & bit) != 0 {
            LRU_SHARDS_HAS_BUCKETS_MASK.fetch_and(!bit, Ordering::Release);
        }
    }

    #[inline]
    pub(super) fn shards_needing_growth_mask() -> u32 {
        let online_mask = active_lru_shard_mask();
        let no_bucket_mask = online_mask & !LRU_SHARDS_HAS_BUCKETS_MASK.load(Ordering::Acquire);
        (LRU_SHARDS_LOW_FREE_MASK.load(Ordering::Acquire) & online_mask) | no_bucket_mask
    }

    /// Upper bound on `(chunks_needed, initial_buckets_needed)` across online NUMA
    /// shards that either lack an initial bucket table or have `<= SHARD_LOW_FREE_THRESHOLD`
    /// free nodes, so `try_with_allocator` can reserve non-stealable backing for
    /// every shard that could possibly grow during one buddy-locked fault.
    #[inline]
    fn holder_reserve_targets() -> (usize, usize) {
        let online_mask = active_lru_shard_mask();
        let no_bucket_mask = online_mask & !LRU_SHARDS_HAS_BUCKETS_MASK.load(Ordering::Acquire);
        let low_free_mask =
            (LRU_SHARDS_LOW_FREE_MASK.load(Ordering::Acquire) & online_mask) | no_bucket_mask;
        let need_chunks = if low_free_mask == 0 {
            0
        } else {
            low_free_mask.count_ones() as usize + SHARD_LOW_FREE_THRESHOLD / LRU_CHUNK_LEN
        };
        let need_buckets = (no_bucket_mask.count_ones() as usize).min(LRU_HOLDER_RESERVE_BUCKETS);
        (need_chunks, need_buckets)
    }

    #[inline]
    fn shared_reserve_targets() -> (usize, usize) {
        let (need_chunks, need_buckets) = holder_reserve_targets();
        let chunk_target = need_chunks
            .max(LRU_RESERVE_CHUNKS_BASE)
            .min(LRU_RESERVE_CHUNKS_CAP);
        let bucket_target = need_buckets.min(LRU_RESERVE_BUCKETS_CAP);
        (chunk_target, bucket_target)
    }

    /// Intrusive node stored directly in the first 24 bytes of a dropped,
    /// direct-mapped, page-aligned LRU buffer when `GLOBAL_BUDDY` is contended.
    /// Managed as a lock-free `AtomicPtr` stack (`swap(null)` to drain, CAS to
    /// push) so neither `Drop` nor nonblocking reclaim paths ever spin on a lock.
    #[repr(C)]
    struct DeferredFreeNode {
        next: *mut DeferredFreeNode,
        phys: u64,
        pages: usize,
    }

    const _: () = assert!(core::mem::size_of::<DeferredFreeNode>() <= 4096);
    const _: () = assert!(core::mem::align_of::<DeferredFreeNode>() <= 4096);

    static DEFERRED_HEAD: AtomicPtr<DeferredFreeNode> = AtomicPtr::new(core::ptr::null_mut());

    struct LruReservePool {
        chunks: [Option<LruChunkBox>; LRU_RESERVE_CHUNKS_CAP],
        chunk_len: usize,
        buckets: [Option<LruBucketsBox>; LRU_RESERVE_BUCKETS_CAP],
        bucket_len: usize,
    }

    impl LruReservePool {
        const fn new() -> Self {
            Self {
                chunks: [const { None }; LRU_RESERVE_CHUNKS_CAP],
                chunk_len: 0,
                buckets: [const { None }; LRU_RESERVE_BUCKETS_CAP],
                bucket_len: 0,
            }
        }
    }

    /// Dedicated non-stealable reserve for the single CPU currently executing a
    /// `try_with_allocator` closure while holding `GLOBAL_BUDDY`. Because only
    /// one CPU can hold `GLOBAL_BUDDY` at a time, `try_lock()` is uncontended.
    struct HolderReservePool {
        chunks: [Option<LruChunkBox>; LRU_HOLDER_RESERVE_CHUNKS],
        chunk_len: usize,
        buckets: [Option<LruBucketsBox>; LRU_HOLDER_RESERVE_BUCKETS],
        bucket_len: usize,
    }

    impl HolderReservePool {
        const fn new() -> Self {
            Self {
                chunks: [const { None }; LRU_HOLDER_RESERVE_CHUNKS],
                chunk_len: 0,
                buckets: [const { None }; LRU_HOLDER_RESERVE_BUCKETS],
                bucket_len: 0,
            }
        }
    }

    static LRU_RESERVE_POOL: Mutex<LruReservePool> = Mutex::new(LruReservePool::new());
    static LRU_RESERVE_CHUNKS_AVAIL: AtomicUsize = AtomicUsize::new(0);
    static LRU_RESERVE_BUCKETS_AVAIL: AtomicUsize = AtomicUsize::new(0);

    static HOLDER_RESERVE_POOL: Mutex<HolderReservePool> = Mutex::new(HolderReservePool::new());
    static HOLDER_RESERVE_CHUNKS_AVAIL: AtomicUsize = AtomicUsize::new(0);
    static HOLDER_RESERVE_BUCKETS_AVAIL: AtomicUsize = AtomicUsize::new(0);

    struct DeferredDrainState {
        leftover: *mut DeferredFreeNode,
        unmapped_leftover: u64,
    }

    unsafe impl Send for DeferredDrainState {}

    /// Lock-free fallback slots for freshly allocated frames whose direct-map
    /// translation failed (no virtual pointer for an intrusive node) and whose
    /// nonblocking buddy free hit contention. Each non-zero slot encodes
    /// `(phys & !0xfff) | ((order as u64) + 1)`.
    ///
    /// `UNMAPPED_DEFERRED_RESERVED` counts `in_flight_allocs + occupied_slots +
    /// unmapped_leftover` and is strictly bounded by `UNMAPPED_DEFERRED_CAP`,
    /// guaranteeing a free slot is always available on `try_phys_to_virt`
    /// failure with zero physical-page leaks even with `IF == 0`.
    const UNMAPPED_DEFERRED_CAP: usize = cpu_local::MAX_CPUS + 16;
    static UNMAPPED_DEFERRED_FREES: [core::sync::atomic::AtomicU64; UNMAPPED_DEFERRED_CAP] =
        [const { core::sync::atomic::AtomicU64::new(0) }; UNMAPPED_DEFERRED_CAP];
    static UNMAPPED_DEFERRED_RESERVED: AtomicUsize = AtomicUsize::new(0);
    static UNMAPPED_DEFERRED_COUNT: AtomicUsize = AtomicUsize::new(0);

    /// Single-consumer leftover head protected by `try_lock()` inside
    /// `without_interrupts`: lets `drain_deferred_lru_frees` stop at
    /// `MAX_DRAIN_PER_CALL` or on buddy contention in O(1) without walking the
    /// remaining chain.
    static DEFERRED_DRAIN_LOCK: Mutex<DeferredDrainState> = Mutex::new(DeferredDrainState {
        leftover: core::ptr::null_mut(),
        unmapped_leftover: 0,
    });
    static DEFERRED_LEFTOVER_NONEMPTY: core::sync::atomic::AtomicBool =
        core::sync::atomic::AtomicBool::new(false);

    struct UnmappedFreeReservation;

    impl UnmappedFreeReservation {
        #[inline]
        fn try_acquire() -> Option<Self> {
            let mut cur = UNMAPPED_DEFERRED_RESERVED.load(Ordering::Acquire);
            while cur < UNMAPPED_DEFERRED_CAP {
                match UNMAPPED_DEFERRED_RESERVED.compare_exchange_weak(
                    cur,
                    cur + 1,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return Some(Self),
                    Err(next) => cur = next,
                }
            }
            None
        }

        fn free_unmapped(self, frame: PhysFrame, pages: usize) {
            if crate::buddy_allocator::try_free_physical_pages_nonblocking(frame, pages).is_ok() {
                drop(self);
                drain_deferred_lru_frees();
                return;
            }
            let Some(encoded) = encode_unmapped_deferred(frame, pages) else {
                drop(self);
                return;
            };
            // Because `UNMAPPED_DEFERRED_RESERVED <= UNMAPPED_DEFERRED_CAP`
            // accounts for occupied slots, `unmapped_leftover`, and active
            // reservations, at least one slot in `UNMAPPED_DEFERRED_FREES` is
            // guaranteed to be 0.
            loop {
                for slot in &UNMAPPED_DEFERRED_FREES {
                    if slot
                        .compare_exchange(0, encoded, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        // Transfer our reservation into the occupied slot so
                        // `drain_deferred_lru_frees` releases it on free.
                        core::mem::forget(self);
                        // lint-fetch-add: allow (bounded 16-slot unmapped deferred free count)
                        UNMAPPED_DEFERRED_COUNT.fetch_add(1, Ordering::Release);
                        return;
                    }
                }
                core::hint::spin_loop();
            }
        }
    }

    impl Drop for UnmappedFreeReservation {
        #[inline]
        fn drop(&mut self) {
            UNMAPPED_DEFERRED_RESERVED.fetch_sub(1, Ordering::Release);
        }
    }

    #[inline]
    fn encode_unmapped_deferred(frame: PhysFrame, pages: usize) -> Option<u64> {
        if pages == 0 || !pages.is_power_of_two() {
            return None;
        }
        let order = pages.trailing_zeros() as u64;
        if order >= 15 {
            return None;
        }
        Some((frame.start_address().as_u64() & !0xfff) | (order + 1))
    }

    #[inline]
    fn decode_unmapped_deferred(encoded: u64) -> (PhysFrame, usize) {
        let phys = encoded & !0xfff;
        let order = ((encoded & 0xfff) - 1) as usize;
        (
            PhysFrame::containing_address(PhysAddr::new(phys)),
            1usize << order,
        )
    }

    #[inline]
    fn push_deferred_node(node: *mut DeferredFreeNode) {
        let mut head = DEFERRED_HEAD.load(Ordering::Acquire);
        loop {
            // SAFETY: `node` is exclusively owned by this caller and mapped for
            // at least 4096 bytes (`>= size_of::<DeferredFreeNode>()`).
            unsafe {
                (*node).next = head;
            }
            match DEFERRED_HEAD.compare_exchange_weak(
                head,
                node,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(cur) => head = cur,
            }
        }
    }

    pub(super) fn drain_deferred_lru_frees() {
        if DEFERRED_HEAD.load(Ordering::Acquire).is_null()
            && !DEFERRED_LEFTOVER_NONEMPTY.load(Ordering::Acquire)
            && UNMAPPED_DEFERRED_COUNT.load(Ordering::Acquire) == 0
        {
            return;
        }
        x86_64::instructions::interrupts::without_interrupts(|| {
            let Some(mut state) = DEFERRED_DRAIN_LOCK.try_lock() else {
                return;
            };
            let mut processed = 0usize;
            if state.unmapped_leftover != 0 {
                let (frame, pages) = decode_unmapped_deferred(state.unmapped_leftover);
                if crate::buddy_allocator::try_free_physical_pages_nonblocking(frame, pages).is_ok()
                {
                    state.unmapped_leftover = 0;
                    UNMAPPED_DEFERRED_RESERVED.fetch_sub(1, Ordering::Release);
                    processed += 1;
                } else {
                    DEFERRED_LEFTOVER_NONEMPTY.store(true, Ordering::Release);
                    return;
                }
            }
            if UNMAPPED_DEFERRED_COUNT.load(Ordering::Acquire) > 0 {
                for slot in &UNMAPPED_DEFERRED_FREES {
                    if processed >= MAX_DRAIN_PER_CALL {
                        break;
                    }
                    let encoded = slot.swap(0, Ordering::AcqRel);
                    if encoded == 0 {
                        continue;
                    }
                    let (frame, pages) = decode_unmapped_deferred(encoded);
                    if crate::buddy_allocator::try_free_physical_pages_nonblocking(frame, pages)
                        .is_ok()
                    {
                        UNMAPPED_DEFERRED_COUNT.fetch_sub(1, Ordering::Release);
                        UNMAPPED_DEFERRED_RESERVED.fetch_sub(1, Ordering::Release);
                        processed += 1;
                    } else {
                        if slot
                            .compare_exchange(0, encoded, Ordering::AcqRel, Ordering::Acquire)
                            .is_err()
                        {
                            UNMAPPED_DEFERRED_COUNT.fetch_sub(1, Ordering::Release);
                            state.unmapped_leftover = encoded;
                        }
                        DEFERRED_LEFTOVER_NONEMPTY.store(
                            !state.leftover.is_null() || state.unmapped_leftover != 0,
                            Ordering::Release,
                        );
                        return;
                    }
                }
            }
            while processed < MAX_DRAIN_PER_CALL {
                if state.leftover.is_null() {
                    let incoming = DEFERRED_HEAD.swap(core::ptr::null_mut(), Ordering::AcqRel);
                    if incoming.is_null() {
                        break;
                    }
                    state.leftover = incoming;
                }
                let cur = state.leftover;
                // Read metadata before freeing so `cur` is never dereferenced
                // after its frames are returned to the buddy allocator.
                let (next, phys, pages) = unsafe { ((*cur).next, (*cur).phys, (*cur).pages) };
                let frame = PhysFrame::containing_address(PhysAddr::new(phys));
                if crate::buddy_allocator::try_free_physical_pages_nonblocking(frame, pages)
                    .is_err()
                {
                    break;
                }
                state.leftover = next;
                processed += 1;
            }
            DEFERRED_LEFTOVER_NONEMPTY.store(
                !state.leftover.is_null() || state.unmapped_leftover != 0,
                Ordering::Release,
            );
        });
    }

    fn free_lru_phys_backing(ptr: NonNull<u8>, frame: PhysFrame, pages: usize) {
        if crate::buddy_allocator::try_free_physical_pages_nonblocking(frame, pages).is_ok() {
            drain_deferred_lru_frees();
            return;
        }
        let phys = frame.start_address().as_u64();
        let node_ptr = ptr.as_ptr().cast::<DeferredFreeNode>();
        // SAFETY: `ptr` is exclusively owned by the dropping wrapper,
        // direct-mapped for `pages * 4096 >= 4096` bytes, and 4096-aligned.
        unsafe {
            node_ptr.write(DeferredFreeNode {
                next: core::ptr::null_mut(),
                phys,
                pages,
            });
        }
        push_deferred_node(node_ptr);
    }

    #[inline]
    fn fast_has_watermark_headroom(pages_needed: usize) -> bool {
        let Some((free_pages, _)) = crate::buddy_allocator::free_and_total_pages_fast() else {
            return false;
        };
        let low_wm = crate::buddy_allocator::low_watermark_pages();
        has_watermark_headroom(free_pages, low_wm, pages_needed)
    }

    fn pop_holder_reserve_chunk() -> Option<LruChunkBox> {
        if HOLDER_RESERVE_CHUNKS_AVAIL.load(Ordering::Acquire) == 0 {
            return None;
        }
        x86_64::instructions::interrupts::without_interrupts(|| {
            let mut pool = HOLDER_RESERVE_POOL.lock();
            if pool.chunk_len == 0 {
                HOLDER_RESERVE_CHUNKS_AVAIL.store(0, Ordering::Release);
                return None;
            }
            pool.chunk_len -= 1;
            let idx = pool.chunk_len;
            let chunk = pool.chunks[idx].take();
            HOLDER_RESERVE_CHUNKS_AVAIL.store(pool.chunk_len, Ordering::Release);
            chunk
        })
    }

    fn try_push_holder_reserve_chunk(chunk: LruChunkBox) -> Result<(), LruChunkBox> {
        x86_64::instructions::interrupts::without_interrupts(|| {
            // Strict leaf lock (IRQs disabled, 5-instruction array update, zero
            // nested locks or allocator calls): blocking acquisition guarantees
            // prewarming never silently drops a reserve under transient contention.
            let mut pool = HOLDER_RESERVE_POOL.lock();
            if pool.chunk_len < LRU_HOLDER_RESERVE_CHUNKS {
                let idx = pool.chunk_len;
                pool.chunks[idx] = Some(chunk);
                pool.chunk_len += 1;
                HOLDER_RESERVE_CHUNKS_AVAIL.store(pool.chunk_len, Ordering::Release);
                Ok(())
            } else {
                Err(chunk)
            }
        })
    }

    fn pop_holder_reserve_initial_buckets() -> Option<LruBucketsBox> {
        if HOLDER_RESERVE_BUCKETS_AVAIL.load(Ordering::Acquire) == 0 {
            return None;
        }
        x86_64::instructions::interrupts::without_interrupts(|| {
            let mut pool = HOLDER_RESERVE_POOL.lock();
            if pool.bucket_len == 0 {
                HOLDER_RESERVE_BUCKETS_AVAIL.store(0, Ordering::Release);
                return None;
            }
            pool.bucket_len -= 1;
            let idx = pool.bucket_len;
            let buckets = pool.buckets[idx].take();
            HOLDER_RESERVE_BUCKETS_AVAIL.store(pool.bucket_len, Ordering::Release);
            buckets
        })
    }

    fn try_push_holder_reserve_initial_buckets(
        buckets: LruBucketsBox,
    ) -> Result<(), LruBucketsBox> {
        x86_64::instructions::interrupts::without_interrupts(|| {
            let mut pool = HOLDER_RESERVE_POOL.lock();
            if pool.bucket_len < LRU_HOLDER_RESERVE_BUCKETS {
                let idx = pool.bucket_len;
                pool.buckets[idx] = Some(buckets);
                pool.bucket_len += 1;
                HOLDER_RESERVE_BUCKETS_AVAIL.store(pool.bucket_len, Ordering::Release);
                Ok(())
            } else {
                Err(buckets)
            }
        })
    }

    fn pop_reserve_chunk() -> Option<LruChunkBox> {
        if LRU_RESERVE_CHUNKS_AVAIL.load(Ordering::Acquire) == 0 {
            return None;
        }
        x86_64::instructions::interrupts::without_interrupts(|| {
            let mut pool = LRU_RESERVE_POOL.lock();
            if pool.chunk_len == 0 {
                LRU_RESERVE_CHUNKS_AVAIL.store(0, Ordering::Release);
                return None;
            }
            pool.chunk_len -= 1;
            let idx = pool.chunk_len;
            let chunk = pool.chunks[idx].take();
            LRU_RESERVE_CHUNKS_AVAIL.store(pool.chunk_len, Ordering::Release);
            chunk
        })
    }

    fn try_push_reserve_chunk(chunk: LruChunkBox, target_len: usize) -> Result<(), LruChunkBox> {
        let cap = target_len.min(LRU_RESERVE_CHUNKS_CAP);
        x86_64::instructions::interrupts::without_interrupts(|| {
            let mut pool = LRU_RESERVE_POOL.lock();
            if pool.chunk_len < cap {
                let idx = pool.chunk_len;
                pool.chunks[idx] = Some(chunk);
                pool.chunk_len += 1;
                LRU_RESERVE_CHUNKS_AVAIL.store(pool.chunk_len, Ordering::Release);
                Ok(())
            } else {
                Err(chunk)
            }
        })
    }

    fn pop_reserve_initial_buckets() -> Option<LruBucketsBox> {
        if LRU_RESERVE_BUCKETS_AVAIL.load(Ordering::Acquire) == 0 {
            return None;
        }
        x86_64::instructions::interrupts::without_interrupts(|| {
            let mut pool = LRU_RESERVE_POOL.lock();
            if pool.bucket_len == 0 {
                LRU_RESERVE_BUCKETS_AVAIL.store(0, Ordering::Release);
                return None;
            }
            pool.bucket_len -= 1;
            let idx = pool.bucket_len;
            let buckets = pool.buckets[idx].take();
            LRU_RESERVE_BUCKETS_AVAIL.store(pool.bucket_len, Ordering::Release);
            buckets
        })
    }

    fn try_push_reserve_initial_buckets(
        buckets: LruBucketsBox,
        target_len: usize,
    ) -> Result<(), LruBucketsBox> {
        let cap = target_len.min(LRU_RESERVE_BUCKETS_CAP);
        x86_64::instructions::interrupts::without_interrupts(|| {
            let mut pool = LRU_RESERVE_POOL.lock();
            if pool.bucket_len < cap {
                let idx = pool.bucket_len;
                pool.buckets[idx] = Some(buckets);
                pool.bucket_len += 1;
                LRU_RESERVE_BUCKETS_AVAIL.store(pool.bucket_len, Ordering::Release);
                Ok(())
            } else {
                Err(buckets)
            }
        })
    }

    #[inline]
    pub(super) fn lru_reserve_needs_prewarm() -> bool {
        if !heap_ready_for_lru_growth() {
            return false;
        }
        let (need_chunks, need_buckets) = holder_reserve_targets();
        let (shared_chunks, shared_buckets) = shared_reserve_targets();
        if HOLDER_RESERVE_CHUNKS_AVAIL.load(Ordering::Relaxed) < need_chunks
            || HOLDER_RESERVE_BUCKETS_AVAIL.load(Ordering::Relaxed) < need_buckets
            || LRU_RESERVE_CHUNKS_AVAIL.load(Ordering::Relaxed) < shared_chunks
        {
            return true;
        }
        active_lru_shard_count() > 1
            && LRU_RESERVE_BUCKETS_AVAIL.load(Ordering::Relaxed) < shared_buckets
    }

    /// Pre-warm the buddy-holder exclusive reserve and shared reserve directly
    /// from the already-locked buddy allocator right before `try_with_allocator`
    /// invokes its closure, so LRU chunk/bucket growth inside `try_with_allocator`
    /// never loses anonymous pages to self-contention while respecting low
    /// watermarks under memory pressure.
    pub(super) fn prewarm_lru_reserve_with(
        mut free_pages: usize,
        low_wm: usize,
        min_reserve: usize,
        mut buddy_op: impl FnMut(LruPrewarmOp) -> Option<PhysFrame>,
    ) {
        if !heap_ready_for_lru_growth() {
            return;
        }
        let multi_numa = active_lru_shard_count() > 1;
        let (need_chunks, need_buckets) = holder_reserve_targets();
        let emergency_floor = min_reserve.max(32);

        // 1. Holder-exclusive chunks: cover every online shard that is
        //    uninitialized or below `SHARD_LOW_FREE_THRESHOLD`. Below the
        //    buddy low watermark, still cover every shard actively needing
        //    growth while free memory remains above the kernel reserve floor.
        while HOLDER_RESERVE_CHUNKS_AVAIL.load(Ordering::Relaxed) < need_chunks {
            let cur = HOLDER_RESERVE_CHUNKS_AVAIL.load(Ordering::Relaxed);
            let allowed = free_pages >= LRU_CHUNK_PAGES.saturating_add(min_reserve)
                && (has_watermark_headroom(free_pages, low_wm, LRU_CHUNK_PAGES)
                    || (cur < need_chunks
                        && free_pages >= LRU_CHUNK_PAGES.saturating_add(emergency_floor)));
            if !allowed {
                break;
            }
            let Some(frame) = buddy_op(LruPrewarmOp::Alloc(LRU_CHUNK_PAGES)) else {
                break;
            };
            match LruChunkBox::from_preallocated(frame) {
                Some(chunk) => match try_push_holder_reserve_chunk(chunk) {
                    Ok(()) => free_pages = free_pages.saturating_sub(LRU_CHUNK_PAGES),
                    Err(unused) => {
                        let f = unused.into_raw_frame();
                        let _ = buddy_op(LruPrewarmOp::Free(f, LRU_CHUNK_PAGES));
                        break;
                    }
                },
                None => {
                    let _ = buddy_op(LruPrewarmOp::Free(frame, LRU_CHUNK_PAGES));
                    break;
                }
            }
        }

        // 2. Holder-exclusive initial bucket tables for all uninitialized
        //    online secondary NUMA shards.
        while HOLDER_RESERVE_BUCKETS_AVAIL.load(Ordering::Relaxed) < need_buckets {
            let cur = HOLDER_RESERVE_BUCKETS_AVAIL.load(Ordering::Relaxed);
            let allowed = free_pages >= LRU_INITIAL_BUCKETS_PAGES.saturating_add(min_reserve)
                && (has_watermark_headroom(free_pages, low_wm, LRU_INITIAL_BUCKETS_PAGES)
                    || (cur < need_buckets
                        && free_pages
                            >= LRU_INITIAL_BUCKETS_PAGES.saturating_add(emergency_floor)));
            if !allowed {
                break;
            }
            let Some(frame) = buddy_op(LruPrewarmOp::Alloc(LRU_INITIAL_BUCKETS_PAGES)) else {
                break;
            };
            match LruBucketsBox::from_preallocated_initial(frame) {
                Some(buckets) => match try_push_holder_reserve_initial_buckets(buckets) {
                    Ok(()) => {
                        free_pages = free_pages.saturating_sub(LRU_INITIAL_BUCKETS_PAGES);
                    }
                    Err(unused) => {
                        let (f, p) = unused.into_raw_frame();
                        let _ = buddy_op(LruPrewarmOp::Free(f, p));
                        break;
                    }
                },
                None => {
                    let _ = buddy_op(LruPrewarmOp::Free(frame, LRU_INITIAL_BUCKETS_PAGES));
                    break;
                }
            }
        }

        // 3. Shared reserve chunks & initial bucket tables: above the buddy low
        //    watermark fill up to `shared_chunks`/`shared_buckets`; below the
        //    low watermark still cover every shard actively needing growth
        //    (`need_chunks.max(1)`/`need_buckets`) while free memory remains
        //    above the kernel reserve floor so concurrent `IF == 0` drains on
        //    other CPUs never exhaust `SHARED_RESERVE` during a
        //    `try_with_allocator` hold.
        let (shared_chunks, shared_buckets) = shared_reserve_targets();
        let min_shared_chunks = need_chunks.max(1).min(shared_chunks);
        while LRU_RESERVE_CHUNKS_AVAIL.load(Ordering::Relaxed) < shared_chunks {
            let cur = LRU_RESERVE_CHUNKS_AVAIL.load(Ordering::Relaxed);
            let allowed = free_pages >= LRU_CHUNK_PAGES.saturating_add(min_reserve)
                && (has_watermark_headroom(free_pages, low_wm, LRU_CHUNK_PAGES)
                    || (cur < min_shared_chunks
                        && free_pages >= LRU_CHUNK_PAGES.saturating_add(emergency_floor)));
            if !allowed {
                break;
            }
            let Some(frame) = buddy_op(LruPrewarmOp::Alloc(LRU_CHUNK_PAGES)) else {
                break;
            };
            match LruChunkBox::from_preallocated(frame) {
                Some(chunk) => match try_push_reserve_chunk(chunk, shared_chunks) {
                    Ok(()) => free_pages = free_pages.saturating_sub(LRU_CHUNK_PAGES),
                    Err(unused) => {
                        let f = unused.into_raw_frame();
                        let _ = buddy_op(LruPrewarmOp::Free(f, LRU_CHUNK_PAGES));
                        break;
                    }
                },
                None => {
                    let _ = buddy_op(LruPrewarmOp::Free(frame, LRU_CHUNK_PAGES));
                    break;
                }
            }
        }

        if multi_numa {
            while LRU_RESERVE_BUCKETS_AVAIL.load(Ordering::Relaxed) < shared_buckets {
                let cur = LRU_RESERVE_BUCKETS_AVAIL.load(Ordering::Relaxed);
                let allowed = free_pages >= LRU_INITIAL_BUCKETS_PAGES.saturating_add(min_reserve)
                    && (has_watermark_headroom(free_pages, low_wm, LRU_INITIAL_BUCKETS_PAGES)
                        || (cur < need_buckets
                            && free_pages
                                >= LRU_INITIAL_BUCKETS_PAGES.saturating_add(emergency_floor)));
                if !allowed {
                    break;
                }
                let Some(frame) = buddy_op(LruPrewarmOp::Alloc(LRU_INITIAL_BUCKETS_PAGES)) else {
                    break;
                };
                match LruBucketsBox::from_preallocated_initial(frame) {
                    Some(buckets) => {
                        match try_push_reserve_initial_buckets(buckets, shared_buckets) {
                            Ok(()) => {
                                free_pages = free_pages.saturating_sub(LRU_INITIAL_BUCKETS_PAGES);
                            }
                            Err(unused) => {
                                let (f, p) = unused.into_raw_frame();
                                let _ = buddy_op(LruPrewarmOp::Free(f, p));
                                break;
                            }
                        }
                    }
                    None => {
                        let _ = buddy_op(LruPrewarmOp::Free(frame, LRU_INITIAL_BUCKETS_PAGES));
                        break;
                    }
                }
            }
        }
    }

    /// Return a freshly initialized, unused chunk straight back to the shared
    /// reserve when below target so concurrent growth races never waste
    /// pre-warmed reserve capacity.
    pub(super) fn recycle_unused_lru_chunk(chunk: Option<LruChunkBox>) {
        let Some(chunk) = chunk else {
            return;
        };
        let (shared_chunks, _) = shared_reserve_targets();
        if let Err(extra) = try_push_reserve_chunk(chunk, shared_chunks) {
            drop(extra);
        }
    }

    /// Strictly nonblocking (`try_lock`-only) variant of `recycle_unused_lru_chunk`
    /// for `try_drain_all_pagevecs_opts`.
    pub(super) fn try_recycle_unused_lru_chunk_nonblocking(chunk: Option<LruChunkBox>) {
        let Some(chunk) = chunk else {
            return;
        };
        let (shared_chunks, _) = shared_reserve_targets();
        let cap = shared_chunks.min(LRU_RESERVE_CHUNKS_CAP);
        let extra = x86_64::instructions::interrupts::without_interrupts(|| {
            let Some(mut pool) = LRU_RESERVE_POOL.try_lock() else {
                return Some(chunk);
            };
            if pool.chunk_len < cap {
                let idx = pool.chunk_len;
                pool.chunks[idx] = Some(chunk);
                pool.chunk_len += 1;
                LRU_RESERVE_CHUNKS_AVAIL.store(pool.chunk_len, Ordering::Release);
                None
            } else {
                Some(chunk)
            }
        });
        drop(extra);
    }

    /// Return a freshly initialized, unused initial-size bucket table straight
    /// back to the shared reserve when below target.
    pub(super) fn recycle_unused_lru_buckets(buckets: Option<LruBucketsBox>) {
        let Some(buckets) = buckets else {
            return;
        };
        if buckets.len() == LRU_CHUNK_LEN {
            let (_, shared_buckets) = shared_reserve_targets();
            if let Err(extra) = try_push_reserve_initial_buckets(buckets, shared_buckets) {
                drop(extra);
            }
        } else {
            drop(buckets);
        }
    }

    /// Strictly nonblocking (`try_lock`-only) variant of `recycle_unused_lru_buckets`
    /// for `try_drain_all_pagevecs_opts`.
    pub(super) fn try_recycle_unused_lru_buckets_nonblocking(buckets: Option<LruBucketsBox>) {
        let Some(buckets) = buckets else {
            return;
        };
        if buckets.len() != LRU_CHUNK_LEN {
            drop(buckets);
            return;
        }
        let (_, shared_buckets) = shared_reserve_targets();
        let cap = shared_buckets.min(LRU_RESERVE_BUCKETS_CAP);
        let extra = x86_64::instructions::interrupts::without_interrupts(|| {
            let Some(mut pool) = LRU_RESERVE_POOL.try_lock() else {
                return Some(buckets);
            };
            if pool.bucket_len < cap {
                let idx = pool.bucket_len;
                pool.buckets[idx] = Some(buckets);
                pool.bucket_len += 1;
                LRU_RESERVE_BUCKETS_AVAIL.store(pool.bucket_len, Ordering::Release);
                None
            } else {
                Some(buckets)
            }
        });
        drop(extra);
    }

    /// Opportunistically pre-warm the nonblocking LRU chunk/bucket reserve pool
    /// ONLY on normal pagevec-drain paths (never during reclaim aging/scanning)
    /// and strictly while free physical memory remains comfortably above the
    /// buddy low watermark (enforced atomically inside the buddy lock).
    pub(super) fn refill_lru_reserve_pool(max_per_kind: usize) {
        if max_per_kind == 0 || !heap_ready_for_lru_growth() {
            return;
        }
        let min_free_after = crate::buddy_allocator::low_watermark_pages()
            .saturating_add(WATERMARK_RESERVE_HEADROOM_PAGES);
        let (shared_chunks, shared_buckets) = shared_reserve_targets();
        let mut added_chunks = 0usize;
        while added_chunks < max_per_kind
            && LRU_RESERVE_CHUNKS_AVAIL.load(Ordering::Relaxed) < shared_chunks
            && fast_has_watermark_headroom(LRU_CHUNK_PAGES)
        {
            let Ok(chunk) = LruChunkBox::try_new_direct_with_headroom(min_free_after) else {
                break;
            };
            if let Err(extra) = try_push_reserve_chunk(chunk, shared_chunks) {
                drop(extra);
                break;
            }
            added_chunks += 1;
        }
        if active_lru_shard_count() > 1 {
            let mut added_buckets = 0usize;
            while added_buckets < max_per_kind
                && LRU_RESERVE_BUCKETS_AVAIL.load(Ordering::Relaxed) < shared_buckets
                && fast_has_watermark_headroom(LRU_INITIAL_BUCKETS_PAGES)
            {
                let Ok(buckets) =
                    LruBucketsBox::try_new_direct_with_headroom(LRU_CHUNK_LEN, min_free_after)
                else {
                    break;
                };
                if let Err(extra) = try_push_reserve_initial_buckets(buckets, shared_buckets) {
                    drop(extra);
                    break;
                }
                added_buckets += 1;
            }
        }
    }

    /// Non-blocking, no-OOM direct-mapped physical backing for one 128-node
    /// LRU chunk. Never touches slab locks, never spins on the global buddy
    /// lock (preventing recursive deadlock from `try_with_allocator` callers),
    /// and never invokes the OOM killer.
    pub(super) struct LruChunkBox {
        ptr: NonNull<LruChunk>,
        frame: PhysFrame,
    }

    unsafe impl Send for LruChunkBox {}
    unsafe impl Sync for LruChunkBox {}

    impl LruChunkBox {
        fn from_preallocated(frame: PhysFrame) -> Option<Self> {
            let bytes = (LRU_CHUNK_PAGES * 4096) as u64;
            let virt = crate::page_table::try_phys_to_virt(frame.start_address(), bytes)?;
            let ptr = NonNull::new(virt.as_mut_ptr::<LruChunk>())?;
            // SAFETY: initialize in place in the exclusively owned page. No
            // 4 KiB temporary on the fault stack, no references before init.
            unsafe {
                let nodes = core::ptr::addr_of_mut!((*ptr.as_ptr()).nodes).cast::<LruNode>();
                for i in 0..LRU_CHUNK_LEN {
                    nodes.add(i).write(LruNode::empty());
                }
                let slots =
                    core::ptr::addr_of_mut!((*ptr.as_ptr()).siblings).cast::<Option<LruChunkBox>>();
                for i in 0..CHUNKS_PER_GROUP - 1 {
                    slots.add(i).write(None);
                }
            }
            Some(Self { ptr, frame })
        }

        fn into_raw_frame(self) -> PhysFrame {
            let frame = self.frame;
            core::mem::forget(self);
            frame
        }

        fn try_new_direct() -> Result<Self, LruAllocError> {
            Self::try_new_direct_with_headroom(0)
        }

        fn try_new_direct_with_headroom(min_free_after: usize) -> Result<Self, LruAllocError> {
            drain_deferred_lru_frees();
            let reservation =
                UnmappedFreeReservation::try_acquire().ok_or(LruAllocError::Unavailable)?;
            let frame =
                match crate::buddy_allocator::try_alloc_physical_pages_nonblocking_with_headroom(
                    LRU_CHUNK_PAGES,
                    min_free_after,
                ) {
                    Ok(frame) => frame,
                    Err(crate::buddy_allocator::AllocError::Busy) => {
                        return Err(LruAllocError::Busy)
                    }
                    Err(_) => return Err(LruAllocError::Unavailable),
                };
            match Self::from_preallocated(frame) {
                Some(chunk) => Ok(chunk),
                None => {
                    reservation.free_unmapped(frame, LRU_CHUNK_PAGES);
                    Err(LruAllocError::Unavailable)
                }
            }
        }

        fn try_new_direct_wait_safe() -> Result<Self, LruAllocError> {
            drain_deferred_lru_frees();
            let reservation =
                UnmappedFreeReservation::try_acquire().ok_or(LruAllocError::Unavailable)?;
            let frame = match crate::buddy_allocator::try_alloc_physical_pages_wait_unless_try_with_allocator_no_oom(
                LRU_CHUNK_PAGES,
            ) {
                Ok(frame) => frame,
                Err(crate::buddy_allocator::AllocError::Busy) => return Err(LruAllocError::Busy),
                Err(_) => return Err(LruAllocError::Unavailable),
            };
            match Self::from_preallocated(frame) {
                Some(chunk) => Ok(chunk),
                None => {
                    reservation.free_unmapped(frame, LRU_CHUNK_PAGES);
                    Err(LruAllocError::Unavailable)
                }
            }
        }

        fn try_new_direct_blocking() -> Result<Self, LruAllocError> {
            drain_deferred_lru_frees();
            let reservation =
                UnmappedFreeReservation::try_acquire().ok_or(LruAllocError::Unavailable)?;
            let frame =
                crate::buddy_allocator::try_alloc_physical_pages_blocking_no_oom(LRU_CHUNK_PAGES)
                    .map_err(|_| LruAllocError::Unavailable)?;
            match Self::from_preallocated(frame) {
                Some(chunk) => Ok(chunk),
                None => {
                    reservation.free_unmapped(frame, LRU_CHUNK_PAGES);
                    Err(LruAllocError::Unavailable)
                }
            }
        }

        pub(super) fn try_new_result(mode: LruAllocMode) -> Result<Self, LruAllocError> {
            if mode == LruAllocMode::NonBlocking {
                // Nonblocking callers (`try_drain_all_pagevecs_opts`) never
                // discard pending inserts on growth failure (they drain
                // independent removals, defer the shard in
                // `growth_blocked_shards`, and keep reclaiming cold pages), so
                // they must never consume pre-warmed reserves dedicated to
                // synchronous `IF == 0` drains during `try_with_allocator`.
                return Self::try_new_direct();
            }
            let err = match Self::try_new_direct_wait_safe() {
                Ok(chunk) => return Ok(chunk),
                Err(err) => err,
            };
            let is_holder = crate::buddy_allocator::is_global_buddy_held_by_current_cpu();
            if is_holder {
                if let Some(chunk) = pop_holder_reserve_chunk() {
                    return Ok(chunk);
                }
            } else if err == LruAllocError::Busy
                && mode == LruAllocMode::Blocking
                && can_alloc_large_lru_buckets()
            {
                if let Ok(chunk) = Self::try_new_direct_blocking() {
                    return Ok(chunk);
                }
            }
            if let Some(chunk) = pop_reserve_chunk() {
                return Ok(chunk);
            }
            Err(err)
        }
    }

    impl Deref for LruChunkBox {
        type Target = LruChunk;
        #[inline]
        fn deref(&self) -> &LruChunk {
            unsafe { self.ptr.as_ref() }
        }
    }

    impl DerefMut for LruChunkBox {
        #[inline]
        fn deref_mut(&mut self) -> &mut LruChunk {
            unsafe { self.ptr.as_mut() }
        }
    }

    impl Drop for LruChunkBox {
        fn drop(&mut self) {
            // Only a group head can own siblings. Release those pages first.
            unsafe { core::ptr::drop_in_place(self.ptr.as_ptr()) };
            free_lru_phys_backing(self.ptr.cast::<u8>(), self.frame, LRU_CHUNK_PAGES);
        }
    }

    /// Non-blocking, no-OOM direct-mapped physical backing for a power-of-two
    /// LRU hash bucket table (up to `MAX_LRU_BUCKETS` = 4 MiB), packed into
    /// 16 bytes (`Option<LruBucketsBox>` = 16 bytes via `NonNull` niche).
    pub(super) struct LruBucketsBox {
        ptr: NonNull<u32>,
        /// `(frame_phys & !0xfff) | (len.trailing_zeros() as u64)`
        frame_and_len_log2: u64,
    }

    const _: () = assert!(core::mem::size_of::<Option<LruBucketsBox>>() <= 16);

    unsafe impl Send for LruBucketsBox {}
    unsafe impl Sync for LruBucketsBox {}

    impl LruBucketsBox {
        fn alloc_error(
            error: crate::buddy_allocator::AllocError,
            pages: usize,
            min_free_after: usize,
        ) -> LruAllocError {
            let free =
                crate::buddy_allocator::free_and_total_pages_fast().map_or(0, |(free, _)| free);
            super::bucket_alloc_error(
                error,
                pages,
                free,
                crate::buddy_allocator::low_watermark_pages(),
                min_free_after,
            )
        }

        #[inline]
        fn len(&self) -> usize {
            1usize << ((self.frame_and_len_log2 & 0x3f) as usize)
        }

        #[inline]
        fn pages(&self) -> usize {
            (self.len() * core::mem::size_of::<u32>())
                .div_ceil(4096)
                .next_power_of_two()
        }

        #[inline]
        fn frame(&self) -> PhysFrame {
            PhysFrame::containing_address(x86_64::PhysAddr::new(self.frame_and_len_log2 & !0xfff))
        }

        fn from_preallocated(frame: PhysFrame, len: usize, pages: usize) -> Option<Self> {
            if len == 0 || !len.is_power_of_two() || len > MAX_LRU_BUCKETS {
                return None;
            }
            let expected_pages = (len * core::mem::size_of::<u32>())
                .div_ceil(4096)
                .next_power_of_two();
            if pages != expected_pages {
                return None;
            }
            let virt =
                crate::page_table::try_phys_to_virt(frame.start_address(), (pages * 4096) as u64)?;
            let ptr = NonNull::new(virt.as_mut_ptr::<u32>())?;
            // Initialize every slot through raw pointer writes before any
            // `&mut [u32]` reference is ever constructed.
            unsafe {
                for i in 0..len {
                    ptr.as_ptr().add(i).write(LRU_NONE);
                }
            }
            let phys = frame.start_address().as_u64();
            debug_assert_eq!(phys & 0xfff, 0);
            Some(Self {
                ptr,
                frame_and_len_log2: phys | (len.trailing_zeros() as u64),
            })
        }

        fn from_preallocated_initial(frame: PhysFrame) -> Option<Self> {
            Self::from_preallocated(frame, LRU_CHUNK_LEN, LRU_INITIAL_BUCKETS_PAGES)
        }

        fn into_raw_frame(self) -> (PhysFrame, usize) {
            let frame = self.frame();
            let pages = self.pages();
            core::mem::forget(self);
            (frame, pages)
        }

        fn try_new_direct(len: usize) -> Result<Self, LruAllocError> {
            Self::try_new_direct_with_headroom(len, 0)
        }

        fn try_new_direct_with_headroom(
            len: usize,
            min_free_after: usize,
        ) -> Result<Self, LruAllocError> {
            if len == 0 || !len.is_power_of_two() || len > MAX_LRU_BUCKETS {
                return Err(LruAllocError::Unavailable);
            }
            drain_deferred_lru_frees();
            let reservation =
                UnmappedFreeReservation::try_acquire().ok_or(LruAllocError::Unavailable)?;
            let bytes = len
                .checked_mul(core::mem::size_of::<u32>())
                .ok_or(LruAllocError::Unavailable)?;
            let pages = bytes
                .div_ceil(4096)
                .checked_next_power_of_two()
                .ok_or(LruAllocError::Unavailable)?;
            let frame = crate::buddy_allocator::try_alloc_physical_pages_nonblocking_with_headroom(
                pages,
                min_free_after,
            )
            .map_err(|err| Self::alloc_error(err, pages, min_free_after))?;
            match Self::from_preallocated(frame, len, pages) {
                Some(buckets) => Ok(buckets),
                None => {
                    reservation.free_unmapped(frame, pages);
                    Err(LruAllocError::Unavailable)
                }
            }
        }

        fn try_new_direct_wait_safe(len: usize) -> Result<Self, LruAllocError> {
            if len == 0 || !len.is_power_of_two() || len > MAX_LRU_BUCKETS {
                return Err(LruAllocError::Unavailable);
            }
            drain_deferred_lru_frees();
            let reservation =
                UnmappedFreeReservation::try_acquire().ok_or(LruAllocError::Unavailable)?;
            let bytes = len
                .checked_mul(core::mem::size_of::<u32>())
                .ok_or(LruAllocError::Unavailable)?;
            let pages = bytes
                .div_ceil(4096)
                .checked_next_power_of_two()
                .ok_or(LruAllocError::Unavailable)?;
            let frame = crate::buddy_allocator::try_alloc_physical_pages_wait_unless_try_with_allocator_no_oom(
                pages,
            ).map_err(|err| Self::alloc_error(err, pages, 0))?;
            match Self::from_preallocated(frame, len, pages) {
                Some(buckets) => Ok(buckets),
                None => {
                    reservation.free_unmapped(frame, pages);
                    Err(LruAllocError::Unavailable)
                }
            }
        }

        fn try_new_direct_blocking(len: usize) -> Result<Self, LruAllocError> {
            if len == 0 || !len.is_power_of_two() || len > MAX_LRU_BUCKETS {
                return Err(LruAllocError::Unavailable);
            }
            drain_deferred_lru_frees();
            let reservation =
                UnmappedFreeReservation::try_acquire().ok_or(LruAllocError::Unavailable)?;
            let bytes = len
                .checked_mul(core::mem::size_of::<u32>())
                .ok_or(LruAllocError::Unavailable)?;
            let pages = bytes
                .div_ceil(4096)
                .checked_next_power_of_two()
                .ok_or(LruAllocError::Unavailable)?;
            let frame = crate::buddy_allocator::try_alloc_physical_pages_blocking_no_oom(pages)
                .map_err(|err| Self::alloc_error(err, pages, 0))?;
            match Self::from_preallocated(frame, len, pages) {
                Some(buckets) => Ok(buckets),
                None => {
                    reservation.free_unmapped(frame, pages);
                    Err(LruAllocError::Unavailable)
                }
            }
        }

        pub(super) fn try_new_result(
            len: usize,
            mode: LruAllocMode,
        ) -> Result<Self, LruAllocError> {
            if mode == LruAllocMode::NonBlocking {
                // Nonblocking callers (`try_drain_all_pagevecs_opts`) never
                // discard pending inserts on growth failure, so they must never
                // consume pre-warmed initial bucket tables dedicated to
                // synchronous `IF == 0` drains during `try_with_allocator`.
                return Self::try_new_direct(len);
            }
            let err = match Self::try_new_direct_wait_safe(len) {
                Ok(buckets) => return Ok(buckets),
                Err(err) => err,
            };
            let is_holder = crate::buddy_allocator::is_global_buddy_held_by_current_cpu();
            if is_holder {
                if len == LRU_CHUNK_LEN {
                    if let Some(buckets) = pop_holder_reserve_initial_buckets() {
                        return Ok(buckets);
                    }
                }
            } else if err == LruAllocError::Busy
                && mode == LruAllocMode::Blocking
                && can_alloc_large_lru_buckets()
            {
                if let Ok(buckets) = Self::try_new_direct_blocking(len) {
                    return Ok(buckets);
                }
            }
            if len == LRU_CHUNK_LEN {
                if let Some(buckets) = pop_reserve_initial_buckets() {
                    return Ok(buckets);
                }
            }
            Err(err)
        }

        /// Optional performance hash-table resize: strictly requires headroom
        /// above `low_watermark_pages + WATERMARK_RESERVE_HEADROOM_PAGES` so
        /// optional rehashes never dip into low or emergency reserves.
        pub(super) fn try_new_optional(len: usize) -> Result<Self, LruAllocError> {
            let min_free_after = crate::buddy_allocator::low_watermark_pages()
                .saturating_add(WATERMARK_RESERVE_HEADROOM_PAGES);
            Self::try_new_direct_with_headroom(len, min_free_after)
        }
    }

    impl Deref for LruBucketsBox {
        type Target = [u32];
        #[inline]
        fn deref(&self) -> &[u32] {
            unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len()) }
        }
    }

    impl DerefMut for LruBucketsBox {
        #[inline]
        fn deref_mut(&mut self) -> &mut [u32] {
            unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len()) }
        }
    }

    impl Drop for LruBucketsBox {
        fn drop(&mut self) {
            free_lru_phys_backing(self.ptr.cast::<u8>(), self.frame(), self.pages());
        }
    }

    /// Non-blocking, no-OOM direct-mapped buffer for sorted deduplicated batch
    /// removal physical addresses.
    pub(super) struct LruU64Buf {
        ptr: NonNull<u64>,
        len: usize,
        pages: usize,
        frame: PhysFrame,
    }

    unsafe impl Send for LruU64Buf {}
    unsafe impl Sync for LruU64Buf {}

    impl LruU64Buf {
        pub(super) fn try_from_sorted_dedup(remove_phys: &[u64]) -> Option<Self> {
            if remove_phys.is_empty() {
                return None;
            }
            drain_deferred_lru_frees();
            let reservation = UnmappedFreeReservation::try_acquire()?;
            let bytes = remove_phys.len().checked_mul(core::mem::size_of::<u64>())?;
            let pages = bytes.div_ceil(4096).checked_next_power_of_two()?;
            let frame =
                crate::buddy_allocator::try_alloc_physical_pages_wait_unless_try_with_allocator_no_oom(
                    pages,
                )
                .ok()?;
            let Some(virt) =
                crate::page_table::try_phys_to_virt(frame.start_address(), (pages * 4096) as u64)
            else {
                reservation.free_unmapped(frame, pages);
                return None;
            };
            let Some(ptr) = NonNull::new(virt.as_mut_ptr::<u64>()) else {
                reservation.free_unmapped(frame, pages);
                return None;
            };
            // Initialize every element through raw pointer writes before
            // constructing `&mut [u64]` to sort and deduplicate.
            let dedup_len = unsafe {
                for (i, &src) in remove_phys.iter().enumerate() {
                    ptr.as_ptr().add(i).write(src & !0xfff);
                }
                let slice = core::slice::from_raw_parts_mut(ptr.as_ptr(), remove_phys.len());
                slice.sort_unstable();
                let mut w = 0usize;
                for r in 0..slice.len() {
                    if w == 0 || slice[r] != slice[w - 1] {
                        slice[w] = slice[r];
                        w += 1;
                    }
                }
                w
            };
            Some(Self {
                ptr,
                len: dedup_len,
                pages,
                frame,
            })
        }
    }

    impl Deref for LruU64Buf {
        type Target = [u64];
        #[inline]
        fn deref(&self) -> &[u64] {
            unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    impl Drop for LruU64Buf {
        fn drop(&mut self) {
            free_lru_phys_backing(self.ptr.cast::<u8>(), self.frame, self.pages);
        }
    }
}

#[cfg(feature = "host_harness")]
mod lru_phys_backing {
    use super::{
        LruAllocError, LruAllocMode, LruChunk, LruNode, CHUNKS_PER_GROUP, LRU_CHUNK_LEN, LRU_NONE,
        MAX_LRU_BUCKETS,
    };
    use alloc::boxed::Box;
    use alloc::vec::Vec;
    use core::ops::{Deref, DerefMut};

    #[inline]
    pub(super) fn note_shard_capacity(_shard_id: usize, _free_nodes: usize, _buckets_len: usize) {}

    #[inline]
    pub(super) fn shards_needing_growth_mask() -> u32 {
        0
    }

    #[inline]
    pub(super) fn drain_deferred_lru_frees() {}

    #[inline]
    pub(super) fn refill_lru_reserve_pool(_max_per_kind: usize) {}

    #[inline]
    pub(super) fn recycle_unused_lru_chunk(_chunk: Option<LruChunkBox>) {}

    #[inline]
    pub(super) fn try_recycle_unused_lru_chunk_nonblocking(_chunk: Option<LruChunkBox>) {}

    #[inline]
    pub(super) fn recycle_unused_lru_buckets(_buckets: Option<LruBucketsBox>) {}

    #[inline]
    pub(super) fn try_recycle_unused_lru_buckets_nonblocking(_buckets: Option<LruBucketsBox>) {}

    pub(super) struct LruChunkBox(Box<LruChunk>);

    impl LruChunkBox {
        pub(super) fn try_new_result(_mode: LruAllocMode) -> Result<Self, LruAllocError> {
            Box::try_new(LruChunk {
                nodes: [LruNode::empty(); LRU_CHUNK_LEN],
                siblings: [const { None }; CHUNKS_PER_GROUP - 1],
            })
            .map(Self)
            .map_err(|_| LruAllocError::Unavailable)
        }
    }

    impl Deref for LruChunkBox {
        type Target = LruChunk;
        #[inline]
        fn deref(&self) -> &LruChunk {
            &self.0
        }
    }

    impl DerefMut for LruChunkBox {
        #[inline]
        fn deref_mut(&mut self) -> &mut LruChunk {
            &mut self.0
        }
    }

    pub(super) struct LruBucketsBox(Box<[u32]>);

    impl LruBucketsBox {
        pub(super) fn try_new_result(
            len: usize,
            _mode: LruAllocMode,
        ) -> Result<Self, LruAllocError> {
            if len == 0 || !len.is_power_of_two() || len > MAX_LRU_BUCKETS {
                return Err(LruAllocError::Unavailable);
            }
            let mut v = Vec::new();
            v.try_reserve_exact(len)
                .map_err(|_| LruAllocError::Unavailable)?;
            v.resize(len, LRU_NONE);
            Ok(Self(v.into_boxed_slice()))
        }

        pub(super) fn try_new_optional(len: usize) -> Result<Self, LruAllocError> {
            Self::try_new_result(len, LruAllocMode::NonBlocking)
        }
    }

    impl Deref for LruBucketsBox {
        type Target = [u32];
        #[inline]
        fn deref(&self) -> &[u32] {
            &self.0
        }
    }

    impl DerefMut for LruBucketsBox {
        #[inline]
        fn deref_mut(&mut self) -> &mut [u32] {
            &mut self.0
        }
    }

    pub(super) struct LruU64Buf(Vec<u64>);

    impl LruU64Buf {
        pub(super) fn try_from_sorted_dedup(remove_phys: &[u64]) -> Option<Self> {
            if remove_phys.is_empty() {
                return None;
            }
            let mut v = Vec::new();
            v.try_reserve_exact(remove_phys.len()).ok()?;
            for &p in remove_phys {
                v.push(p & !0xfff);
            }
            v.sort_unstable();
            v.dedup();
            Some(Self(v))
        }
    }

    impl Deref for LruU64Buf {
        type Target = [u64];
        #[inline]
        fn deref(&self) -> &[u64] {
            &self.0
        }
    }
}

use lru_phys_backing::{
    drain_deferred_lru_frees, note_shard_capacity, recycle_unused_lru_buckets,
    recycle_unused_lru_chunk, refill_lru_reserve_pool, shards_needing_growth_mask,
    try_recycle_unused_lru_buckets_nonblocking, try_recycle_unused_lru_chunk_nonblocking,
    LruBucketsBox, LruChunkBox, LruU64Buf,
};

#[cfg(not(feature = "host_harness"))]
#[inline]
pub(crate) fn lru_reserve_needs_prewarm() -> bool {
    lru_phys_backing::lru_reserve_needs_prewarm()
}

#[cfg(not(feature = "host_harness"))]
pub(crate) fn prewarm_lru_reserve_with(
    free_pages: usize,
    low_wm: usize,
    min_reserve: usize,
    buddy_op: impl FnMut(LruPrewarmOp) -> Option<x86_64::structures::paging::PhysFrame>,
) {
    lru_phys_backing::prewarm_lru_reserve_with(free_pages, low_wm, min_reserve, buddy_op);
}

fn try_alloc_lru_chunk_result(mode: LruAllocMode) -> Result<LruChunkBox, LruAllocError> {
    if !heap_ready_for_lru_growth() {
        return Err(LruAllocError::Unavailable);
    }
    LruChunkBox::try_new_result(mode)
}

fn try_alloc_lru_buckets_result(
    len: usize,
    mode: LruAllocMode,
) -> Result<LruBucketsBox, LruAllocError> {
    if !heap_ready_for_lru_growth() {
        return Err(LruAllocError::Unavailable);
    }
    LruBucketsBox::try_new_result(len, mode)
}

fn try_alloc_lru_buckets_optional(len: usize) -> Result<LruBucketsBox, LruAllocError> {
    if !heap_ready_for_lru_growth() {
        return Err(LruAllocError::Unavailable);
    }
    LruBucketsBox::try_new_optional(len)
}

fn try_alloc_lru_buckets(len: usize) -> Option<LruBucketsBox> {
    try_alloc_lru_buckets_optional(len).ok()
}

fn try_alloc_lru_chunk_blocking() -> Option<LruChunkBox> {
    try_alloc_lru_chunk_result(LruAllocMode::Blocking).ok()
}

fn try_alloc_lru_buckets_blocking(len: usize) -> Option<LruBucketsBox> {
    try_alloc_lru_buckets_result(len, LruAllocMode::Blocking).ok()
}

/// Chunked O(1) 2-list Active/Inactive LRU shard that starts from an optional
/// zero-heap `.bss` static slice and grows in order-0 pages outside its
/// spinlock. Untracked residents remain visible to the spill scanner.
struct DynamicLruShard {
    initialized: bool,
    free_head: u32,
    free_nodes: usize,
    inactive_head: u32,
    inactive_tail: u32,
    active_head: u32,
    active_tail: u32,
    active_nodes: usize,
    inactive_nodes: usize,
    active_anon: usize,
    inactive_anon: usize,
    resident_anon: usize,
    active_file: usize,
    inactive_file: usize,
    num_dyn_chunks: usize,
    groups: [Option<LruChunkBox>; LRU_CHUNK_GROUPS],
    dyn_buckets: Option<LruBucketsBox>,
    /// Previous dynamic bucket table being incrementally migrated into
    /// `dyn_buckets` in O(1) bounded steps so `IF=0` latency stays bounded.
    rehash_old_buckets: Option<LruBucketsBox>,
    /// `true` while incrementally migrating shard 0's static `.bss` bucket
    /// table into its first dynamically allocated `dyn_buckets` table.
    rehash_from_static: bool,
    /// Next old bucket index awaiting incremental migration into `dyn_buckets`.
    rehash_cursor: usize,
}

impl DynamicLruShard {
    const fn new() -> Self {
        Self {
            initialized: false,
            free_head: LRU_NONE,
            free_nodes: 0,
            inactive_head: LRU_NONE,
            inactive_tail: LRU_NONE,
            active_head: LRU_NONE,
            active_tail: LRU_NONE,
            active_nodes: 0,
            inactive_nodes: 0,
            active_anon: 0,
            inactive_anon: 0,
            resident_anon: 0,
            active_file: 0,
            inactive_file: 0,
            num_dyn_chunks: 0,
            groups: [const { None }; LRU_CHUNK_GROUPS],
            dyn_buckets: None,
            rehash_old_buckets: None,
            rehash_from_static: false,
            rehash_cursor: 0,
        }
    }

    #[inline]
    fn ensure_init(&mut self, static_nodes: &mut [LruNode], static_buckets: &mut [u32]) {
        if self.initialized {
            return;
        }
        self.inactive_head = LRU_NONE;
        self.inactive_tail = LRU_NONE;
        self.active_head = LRU_NONE;
        self.active_tail = LRU_NONE;
        for b in static_buckets.iter_mut() {
            *b = LRU_NONE;
        }
        let len = static_nodes.len();
        for (i, node) in static_nodes.iter_mut().enumerate() {
            *node = LruNode::empty();
            node.next = if i + 1 < len {
                (i + 1) as u32
            } else {
                LRU_NONE
            };
        }
        self.free_head = if len > 0 { 0 } else { LRU_NONE };
        self.free_nodes = len;
        self.initialized = true;
    }

    #[inline]
    fn buckets_len(&self, static_buckets: &[u32]) -> usize {
        match self.dyn_buckets.as_deref() {
            Some(b) => b.len(),
            None => static_buckets.len(),
        }
    }

    #[inline]
    fn active_buckets<'a>(&'a self, static_buckets: &'a [u32]) -> &'a [u32] {
        match self.dyn_buckets.as_deref() {
            Some(b) => b,
            None => static_buckets,
        }
    }

    #[inline]
    fn active_buckets_mut<'a>(&'a mut self, static_buckets: &'a mut [u32]) -> &'a mut [u32] {
        match self.dyn_buckets.as_deref_mut() {
            Some(b) => b,
            None => static_buckets,
        }
    }

    #[inline]
    fn node<'a>(&'a self, static_nodes: &'a [LruNode], idx: u32) -> &'a LruNode {
        let i = idx as usize;
        let static_len = static_nodes.len();
        if i < static_len {
            &static_nodes[i]
        } else {
            let dyn_i = i - static_len;
            let chunk = dyn_i >> LRU_CHUNK_SHIFT;
            let off = dyn_i & LRU_CHUNK_MASK;
            let head = self.groups[chunk / CHUNKS_PER_GROUP].as_deref().unwrap();
            let page = match chunk % CHUNKS_PER_GROUP {
                0 => head,
                i => head.siblings[i - 1].as_deref().unwrap(),
            };
            &page.nodes[off]
        }
    }

    #[inline]
    fn node_mut<'a>(&'a mut self, static_nodes: &'a mut [LruNode], idx: u32) -> &'a mut LruNode {
        let i = idx as usize;
        let static_len = static_nodes.len();
        if i < static_len {
            &mut static_nodes[i]
        } else {
            let dyn_i = i - static_len;
            let chunk = dyn_i >> LRU_CHUNK_SHIFT;
            let off = dyn_i & LRU_CHUNK_MASK;
            let head = self.groups[chunk / CHUNKS_PER_GROUP]
                .as_deref_mut()
                .unwrap();
            let page = match chunk % CHUNKS_PER_GROUP {
                0 => head,
                i => head.siblings[i - 1].as_deref_mut().unwrap(),
            };
            &mut page.nodes[off]
        }
    }

    #[inline]
    fn apply_anon_delta(&mut self, delta: i32) {
        if delta > 0 {
            self.resident_anon = self.resident_anon.saturating_add(delta as usize);
        } else if delta < 0 {
            self.resident_anon = self
                .resident_anon
                .saturating_sub(delta.unsigned_abs() as usize);
        }
    }

    #[inline]
    fn untracked_resident_anon(&self) -> usize {
        self.resident_anon
            .saturating_sub(self.active_anon.saturating_add(self.inactive_anon))
    }

    #[inline]
    fn tracked_nodes(&self) -> usize {
        self.active_nodes.saturating_add(self.inactive_nodes)
    }

    #[inline]
    fn has_spilled_anon(&self) -> bool {
        self.resident_anon > self.active_anon.saturating_add(self.inactive_anon)
    }

    #[inline]
    fn can_grow_chunks(&self) -> bool {
        self.num_dyn_chunks < MAX_DYNAMIC_CHUNKS
    }

    #[inline]
    fn is_rehashing(&self) -> bool {
        self.rehash_from_static || self.rehash_old_buckets.is_some()
    }

    #[inline]
    fn desired_buckets_len(&self, static_buckets: &[u32]) -> usize {
        if self.is_rehashing() {
            return 0;
        }
        let cur = self.buckets_len(static_buckets);
        if cur == 0 {
            return LRU_CHUNK_LEN;
        }
        if self.tracked_nodes() > cur && cur < MAX_LRU_BUCKETS {
            (cur * 2).min(MAX_LRU_BUCKETS)
        } else {
            0
        }
    }

    fn attach_chunk(
        &mut self,
        static_len: usize,
        mut chunk: LruChunkBox,
        min_free_target: usize,
    ) -> Option<LruChunkBox> {
        if self.num_dyn_chunks >= MAX_DYNAMIC_CHUNKS {
            return Some(chunk);
        }
        // If another CPU already grew plenty of headroom while we dropped the
        // lock, hand the redundant chunk back to be dropped outside the lock.
        if self.free_nodes >= min_free_target.max(LRU_CHUNK_LEN) {
            return Some(chunk);
        }
        let chunk_idx = self.num_dyn_chunks;
        let base = static_len + chunk_idx * LRU_CHUNK_LEN;
        for (off, node) in chunk.nodes.iter_mut().enumerate() {
            *node = LruNode::empty();
            node.next = if off + 1 < LRU_CHUNK_LEN {
                (base + off + 1) as u32
            } else {
                self.free_head
            };
        }
        let head = &mut self.groups[chunk_idx / CHUNKS_PER_GROUP];
        match chunk_idx % CHUNKS_PER_GROUP {
            0 => *head = Some(chunk),
            i => head.as_deref_mut().unwrap().siblings[i - 1] = Some(chunk),
        }
        self.num_dyn_chunks += 1;
        self.free_head = base as u32;
        self.free_nodes = self.free_nodes.saturating_add(LRU_CHUNK_LEN);
        None
    }

    /// Install a larger bucket table in O(1) without walking tracked nodes under
    /// `IF=0`; existing entries are migrated incrementally by [`rehash_step`].
    fn install_buckets(
        &mut self,
        static_buckets: &[u32],
        new_buckets: LruBucketsBox,
    ) -> Option<LruBucketsBox> {
        if self.is_rehashing() || new_buckets.len() <= self.buckets_len(static_buckets) {
            return Some(new_buckets);
        }
        let has_entries = self.tracked_nodes() > 0;
        match self.dyn_buckets.replace(new_buckets) {
            None => {
                if has_entries && !static_buckets.is_empty() {
                    self.rehash_from_static = true;
                    self.rehash_cursor = 0;
                }
                None
            }
            Some(old) => {
                if has_entries {
                    self.rehash_old_buckets = Some(old);
                    self.rehash_from_static = false;
                    self.rehash_cursor = 0;
                    None
                } else {
                    Some(old)
                }
            }
        }
    }

    /// Migrate up to `max_buckets` old hash buckets / `max_nodes` tracked nodes
    /// into `dyn_buckets` in O(1) bounded time. Returns the retired dynamic old
    /// bucket table once migration completes so the caller drops it outside the
    /// shard spinlock.
    fn rehash_step(
        &mut self,
        static_nodes: &mut [LruNode],
        static_buckets: &mut [u32],
        max_buckets: usize,
        max_nodes: usize,
    ) -> Option<LruBucketsBox> {
        if !self.is_rehashing() {
            return None;
        }
        let new_len = match self.dyn_buckets.as_deref() {
            Some(b) if !b.is_empty() => b.len(),
            _ => return None,
        };
        let old_len = if self.rehash_from_static {
            static_buckets.len()
        } else {
            self.rehash_old_buckets.as_deref().map_or(0, |b| b.len())
        };
        let mut buckets_done = 0usize;
        let mut nodes_done = 0usize;
        while self.rehash_cursor < old_len && buckets_done < max_buckets && nodes_done < max_nodes {
            let cursor = self.rehash_cursor;
            let idx = if self.rehash_from_static {
                static_buckets[cursor]
            } else {
                self.rehash_old_buckets.as_deref().unwrap()[cursor]
            };
            if idx == LRU_NONE {
                self.rehash_cursor += 1;
                buckets_done += 1;
                continue;
            }
            let (phys, next) = {
                let n = self.node(static_nodes, idx);
                (n.phys_addr, n.hash_next)
            };
            if self.rehash_from_static {
                static_buckets[cursor] = next;
            } else {
                self.rehash_old_buckets.as_deref_mut().unwrap()[cursor] = next;
            }
            let nb = LruCore::bucket_idx(phys, new_len);
            let new_head = self.dyn_buckets.as_deref().unwrap()[nb];
            self.node_mut(static_nodes, idx).hash_next = new_head;
            self.dyn_buckets.as_deref_mut().unwrap()[nb] = idx;
            nodes_done += 1;
            if next == LRU_NONE {
                self.rehash_cursor += 1;
                buckets_done += 1;
            }
        }
        if self.rehash_cursor >= old_len {
            self.rehash_from_static = false;
            self.rehash_cursor = 0;
            return self.rehash_old_buckets.take();
        }
        None
    }

    #[inline]
    fn inc_counter(&mut self, list: u8, kind: LruPageKind, weight: usize) {
        match list {
            LIST_ACTIVE => self.active_nodes += 1,
            LIST_INACTIVE => self.inactive_nodes += 1,
            _ => return,
        }
        match (list, kind) {
            (LIST_ACTIVE, LruPageKind::Anon) => self.active_anon += weight,
            (LIST_ACTIVE, LruPageKind::File) => self.active_file += weight,
            (LIST_INACTIVE, LruPageKind::Anon) => self.inactive_anon += weight,
            (LIST_INACTIVE, LruPageKind::File) => self.inactive_file += weight,
            _ => {}
        }
    }

    #[inline]
    fn dec_counter(&mut self, list: u8, kind: LruPageKind, weight: usize) {
        match list {
            LIST_ACTIVE => self.active_nodes -= 1,
            LIST_INACTIVE => self.inactive_nodes -= 1,
            _ => return,
        }
        match (list, kind) {
            (LIST_ACTIVE, LruPageKind::Anon) => self.active_anon -= weight,
            (LIST_ACTIVE, LruPageKind::File) => self.active_file -= weight,
            (LIST_INACTIVE, LruPageKind::Anon) => self.inactive_anon -= weight,
            (LIST_INACTIVE, LruPageKind::File) => self.inactive_file -= weight,
            _ => {}
        }
    }

    fn hash_find(
        &self,
        static_nodes: &[LruNode],
        static_buckets: &[u32],
        phys_addr: u64,
    ) -> Option<u32> {
        if !self.initialized {
            return None;
        }
        let buckets = self.active_buckets(static_buckets);
        if buckets.is_empty() {
            return None;
        }
        let b = LruCore::bucket_idx(phys_addr, buckets.len());
        let mut cur = buckets[b];
        while cur != LRU_NONE {
            let node = self.node(static_nodes, cur);
            if node.phys_addr == phys_addr {
                return Some(cur);
            }
            cur = node.hash_next;
        }
        if self.is_rehashing() {
            let old_buckets: &[u32] = if self.rehash_from_static {
                static_buckets
            } else {
                self.rehash_old_buckets.as_deref().unwrap_or(&[])
            };
            if !old_buckets.is_empty() {
                let ob = LruCore::bucket_idx(phys_addr, old_buckets.len());
                if ob >= self.rehash_cursor {
                    let mut ocur = old_buckets[ob];
                    while ocur != LRU_NONE {
                        let node = self.node(static_nodes, ocur);
                        if node.phys_addr == phys_addr {
                            return Some(ocur);
                        }
                        ocur = node.hash_next;
                    }
                }
            }
        }
        None
    }

    fn hash_insert(
        &mut self,
        static_nodes: &mut [LruNode],
        static_buckets: &mut [u32],
        idx: u32,
        phys_addr: u64,
    ) {
        let bucket_len = self.buckets_len(static_buckets);
        let b = LruCore::bucket_idx(phys_addr, bucket_len);
        let old_head = self.active_buckets(static_buckets)[b];
        self.node_mut(static_nodes, idx).hash_next = old_head;
        self.active_buckets_mut(static_buckets)[b] = idx;
    }

    fn hash_remove(
        &mut self,
        static_nodes: &mut [LruNode],
        static_buckets: &mut [u32],
        idx: u32,
        phys_addr: u64,
    ) {
        let bucket_len = self.buckets_len(static_buckets);
        if bucket_len == 0 {
            return;
        }
        let b = LruCore::bucket_idx(phys_addr, bucket_len);
        let mut prev = LRU_NONE;
        let mut cur = self.active_buckets(static_buckets)[b];
        while cur != LRU_NONE {
            let next = self.node(static_nodes, cur).hash_next;
            if cur == idx {
                if prev == LRU_NONE {
                    self.active_buckets_mut(static_buckets)[b] = next;
                } else {
                    self.node_mut(static_nodes, prev).hash_next = next;
                }
                self.node_mut(static_nodes, cur).hash_next = LRU_NONE;
                return;
            }
            prev = cur;
            cur = next;
        }
        if self.is_rehashing() {
            let old_len = if self.rehash_from_static {
                static_buckets.len()
            } else {
                self.rehash_old_buckets.as_deref().map_or(0, |v| v.len())
            };
            if old_len == 0 {
                return;
            }
            let ob = LruCore::bucket_idx(phys_addr, old_len);
            if ob < self.rehash_cursor {
                return;
            }
            let mut oprev = LRU_NONE;
            let mut ocur = if self.rehash_from_static {
                static_buckets[ob]
            } else {
                self.rehash_old_buckets.as_deref().unwrap()[ob]
            };
            while ocur != LRU_NONE {
                let next = self.node(static_nodes, ocur).hash_next;
                if ocur == idx {
                    if oprev == LRU_NONE {
                        if self.rehash_from_static {
                            static_buckets[ob] = next;
                        } else {
                            self.rehash_old_buckets.as_deref_mut().unwrap()[ob] = next;
                        }
                    } else {
                        self.node_mut(static_nodes, oprev).hash_next = next;
                    }
                    self.node_mut(static_nodes, ocur).hash_next = LRU_NONE;
                    return;
                }
                oprev = ocur;
                ocur = next;
            }
        }
    }

    fn list_unlink(&mut self, static_nodes: &mut [LruNode], idx: u32) {
        let node = *self.node(static_nodes, idx);
        let prev = node.prev;
        let next = node.next;
        if prev != LRU_NONE {
            self.node_mut(static_nodes, prev).next = next;
        } else {
            match node.list {
                LIST_INACTIVE => self.inactive_head = next,
                LIST_ACTIVE => self.active_head = next,
                _ => return,
            }
        }
        if next != LRU_NONE {
            self.node_mut(static_nodes, next).prev = prev;
        } else {
            match node.list {
                LIST_INACTIVE => self.inactive_tail = prev,
                LIST_ACTIVE => self.active_tail = prev,
                _ => return,
            }
        }
        let slot = self.node_mut(static_nodes, idx);
        slot.prev = LRU_NONE;
        slot.next = LRU_NONE;
        slot.list = LIST_FREE;
        self.dec_counter(node.list, node.kind, node.page_weight());
    }

    fn list_push_front(&mut self, static_nodes: &mut [LruNode], idx: u32, target_list: u8) {
        let (kind, weight) = {
            let n = self.node(static_nodes, idx);
            (n.kind, n.page_weight())
        };
        let old_head = match target_list {
            LIST_INACTIVE => self.inactive_head,
            LIST_ACTIVE => self.active_head,
            _ => return,
        };
        {
            let slot = self.node_mut(static_nodes, idx);
            slot.prev = LRU_NONE;
            slot.next = old_head;
            slot.list = target_list;
        }
        if old_head != LRU_NONE {
            self.node_mut(static_nodes, old_head).prev = idx;
        } else {
            match target_list {
                LIST_INACTIVE => self.inactive_tail = idx,
                LIST_ACTIVE => self.active_tail = idx,
                _ => return,
            }
        }
        match target_list {
            LIST_INACTIVE => self.inactive_head = idx,
            LIST_ACTIVE => self.active_head = idx,
            _ => return,
        }
        self.inc_counter(target_list, kind, weight);
    }

    /// Move `idx` (which was just pushed to the front of its `list`) behind any
    /// contiguous prefix of nodes whose `phys_addr` was pushed to `list` after
    /// `idx`'s original chronological position (`newer_phys`).
    fn place_behind_newer_prefix(
        &mut self,
        static_nodes: &mut [LruNode],
        idx: u32,
        newer_phys: &[u64],
    ) {
        if idx == LRU_NONE || newer_phys.is_empty() {
            return;
        }
        let target_list = self.node(static_nodes, idx).list;
        if target_list != LIST_ACTIVE && target_list != LIST_INACTIVE {
            return;
        }
        let mut after = LRU_NONE;
        let mut cur = self.node(static_nodes, idx).next;
        while cur != LRU_NONE {
            let cur_phys = self.node(static_nodes, cur).phys_addr;
            if newer_phys.iter().any(|&p| p == cur_phys) {
                after = cur;
                cur = self.node(static_nodes, cur).next;
            } else {
                break;
            }
        }
        if after == LRU_NONE {
            return;
        }
        let next_of_idx = self.node(static_nodes, idx).next;
        self.node_mut(static_nodes, next_of_idx).prev = LRU_NONE;
        match target_list {
            LIST_INACTIVE => self.inactive_head = next_of_idx,
            LIST_ACTIVE => self.active_head = next_of_idx,
            _ => return,
        }
        let after_next = self.node(static_nodes, after).next;
        self.node_mut(static_nodes, after).next = idx;
        {
            let slot = self.node_mut(static_nodes, idx);
            slot.prev = after;
            slot.next = after_next;
        }
        if after_next != LRU_NONE {
            self.node_mut(static_nodes, after_next).prev = idx;
        } else {
            match target_list {
                LIST_INACTIVE => self.inactive_tail = idx,
                LIST_ACTIVE => self.active_tail = idx,
                _ => {}
            }
        }
    }

    fn free_slot(&mut self, static_nodes: &mut [LruNode], static_buckets: &mut [u32], idx: u32) {
        let (phys, was_huge) = {
            let n = self.node(static_nodes, idx);
            (n.phys_addr, n.is_huge_2m)
        };
        if was_huge {
            dec_live_huge_2m(phys);
        }
        self.list_unlink(static_nodes, idx);
        self.hash_remove(static_nodes, static_buckets, idx, phys);
        let prev_free = self.free_head;
        let slot = self.node_mut(static_nodes, idx);
        *slot = LruNode::empty();
        slot.next = prev_free;
        self.free_head = idx;
        self.free_nodes = self.free_nodes.saturating_add(1);
    }

    /// Attempt to insert a fresh node. Returns `false` if storage needs growth
    /// (free list empty or bucket table unallocated); callers grow outside the
    /// shard lock and NEVER evict the cold `inactive_tail`.
    #[allow(clippy::too_many_arguments)]
    fn try_insert_fresh_node(
        &mut self,
        static_nodes: &mut [LruNode],
        static_buckets: &mut [u32],
        phys_aligned: u64,
        kind: LruPageKind,
        is_huge_2m: bool,
        target_list: u8,
        referenced: bool,
    ) -> bool {
        if self.free_head == LRU_NONE || self.buckets_len(static_buckets) == 0 {
            return false;
        }
        let idx = self.free_head;
        self.free_head = self.node(static_nodes, idx).next;
        self.free_nodes = self.free_nodes.saturating_sub(1);
        *self.node_mut(static_nodes, idx) = LruNode {
            phys_addr: phys_aligned,
            prev: LRU_NONE,
            next: LRU_NONE,
            hash_next: LRU_NONE,
            kind,
            list: LIST_FREE,
            referenced,
            is_huge_2m,
        };
        self.hash_insert(static_nodes, static_buckets, idx, phys_aligned);
        self.list_push_front(static_nodes, idx, target_list);
        if is_huge_2m {
            inc_live_huge_2m(phys_aligned);
        }
        true
    }

    #[inline]
    fn apply_access_steps(mut list: u8, mut referenced: bool, steps: u8) -> (u8, bool) {
        for _ in 0..steps {
            match list {
                LIST_INACTIVE => {
                    if referenced {
                        referenced = false;
                        list = LIST_ACTIVE;
                    } else {
                        referenced = true;
                    }
                }
                LIST_ACTIVE => {
                    referenced = true;
                }
                _ => break,
            }
        }
        (list, referenced)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_insert_or_update(
        &mut self,
        static_nodes: &mut [LruNode],
        static_buckets: &mut [u32],
        phys_aligned: u64,
        kind: LruPageKind,
        is_huge_2m: bool,
        active_hint: bool,
        pre_access: u8,
        post_access: u8,
        reset_existing: bool,
    ) -> bool {
        self.try_insert_or_update_pushed_list(
            static_nodes,
            static_buckets,
            phys_aligned,
            kind,
            is_huge_2m,
            active_hint,
            pre_access,
            post_access,
            reset_existing,
        )
        .is_some()
    }

    /// Like `try_insert_or_update`, returning `None` if storage needs growth,
    /// `Some(LIST_FREE)` if the existing node required no list-front move, or
    /// `Some(LIST_ACTIVE | LIST_INACTIVE)` if the node was pushed to the front
    /// of that list.
    #[allow(clippy::too_many_arguments)]
    fn try_insert_or_update_pushed_list(
        &mut self,
        static_nodes: &mut [LruNode],
        static_buckets: &mut [u32],
        phys_aligned: u64,
        kind: LruPageKind,
        is_huge_2m: bool,
        active_hint: bool,
        pre_access: u8,
        post_access: u8,
        reset_existing: bool,
    ) -> Option<u8> {
        self.try_insert_or_update_pushed_list_with_seq(
            static_nodes,
            static_buckets,
            phys_aligned,
            kind,
            is_huge_2m,
            active_hint,
            pre_access,
            post_access,
            reset_existing,
            u64::MAX,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_insert_or_update_pushed_list_with_seq(
        &mut self,
        static_nodes: &mut [LruNode],
        static_buckets: &mut [u32],
        phys_aligned: u64,
        kind: LruPageKind,
        is_huge_2m: bool,
        active_hint: bool,
        pre_access: u8,
        post_access: u8,
        reset_existing: bool,
        reset_seq: u64,
    ) -> Option<u8> {
        self.ensure_init(static_nodes, static_buckets);
        if let Some(existing) = self.hash_find(static_nodes, static_buckets, phys_aligned) {
            let cur = *self.node(static_nodes, existing);
            let (base_list, base_ref) = if reset_existing {
                (LIST_INACTIVE, false)
            } else {
                (cur.list, cur.referenced)
            };
            let (mut want_list, mut want_ref) =
                Self::apply_access_steps(base_list, base_ref, pre_access);
            if active_hint && want_list != LIST_ACTIVE {
                want_list = LIST_ACTIVE;
                want_ref = false;
            }
            (want_list, want_ref) = Self::apply_access_steps(want_list, want_ref, post_access);
            // A non-resetting re-track must never silently downgrade a live
            // 2 MiB huge head to a 4 KiB candidate (only `demote_huge_head`
            // or a `Remove -> Insert` recycle with `reset_existing = true` may).
            let effective_huge_2m = is_huge_2m || (!reset_existing && cur.is_huge_2m);
            let effective_kind = if !reset_existing && cur.is_huge_2m && !is_huge_2m {
                cur.kind
            } else {
                kind
            };
            if !reset_existing
                && pre_access == 0
                && post_access == 0
                && cur.kind == effective_kind
                && cur.is_huge_2m == effective_huge_2m
                && cur.list == want_list
                && cur.referenced == want_ref
            {
                return Some(LIST_FREE);
            }
            self.list_unlink(static_nodes, existing);
            if !cur.is_huge_2m && effective_huge_2m {
                inc_live_huge_2m(phys_aligned);
            } else if cur.is_huge_2m && !effective_huge_2m {
                dec_live_huge_2m(phys_aligned);
            }
            {
                let slot = self.node_mut(static_nodes, existing);
                slot.kind = effective_kind;
                slot.is_huge_2m = effective_huge_2m;
                slot.referenced = want_ref;
            }
            self.list_push_front(static_nodes, existing, want_list);
            if reset_existing {
                notify_remove_watchers(phys_aligned, reset_seq, None);
            }
            return Some(want_list);
        }
        let (mut want_list, mut want_ref) =
            Self::apply_access_steps(LIST_INACTIVE, false, pre_access);
        if active_hint && want_list != LIST_ACTIVE {
            want_list = LIST_ACTIVE;
            want_ref = false;
        }
        (want_list, want_ref) = Self::apply_access_steps(want_list, want_ref, post_access);
        if self.try_insert_fresh_node(
            static_nodes,
            static_buckets,
            phys_aligned,
            kind,
            is_huge_2m,
            want_list,
            want_ref,
        ) {
            if reset_existing {
                notify_remove_watchers(phys_aligned, reset_seq, None);
            }
            Some(want_list)
        } else {
            None
        }
    }

    fn remove_page(
        &mut self,
        static_nodes: &mut [LruNode],
        static_buckets: &mut [u32],
        phys_addr: u64,
    ) -> bool {
        self.remove_page_with_seq(static_nodes, static_buckets, phys_addr, u64::MAX, None)
    }

    fn remove_page_returning_anon_weight(
        &mut self,
        static_nodes: &mut [LruNode],
        static_buckets: &mut [u32],
        phys_addr: u64,
    ) -> Option<usize> {
        let phys_aligned = phys_addr & !0xfff;
        notify_remove_watchers(phys_aligned, u64::MAX, None);
        let removed = if let Some(idx) = self.hash_find(static_nodes, static_buckets, phys_aligned)
        {
            let node = *self.node(static_nodes, idx);
            let weight = if node.kind == LruPageKind::Anon {
                if node.is_huge_2m {
                    HUGE_2M_BASE_PAGES
                } else {
                    1
                }
            } else {
                0
            };
            self.free_slot(static_nodes, static_buckets, idx);
            Some(weight)
        } else {
            None
        };
        notify_remove_watchers(phys_aligned, u64::MAX, None);
        removed
    }

    fn remove_page_with_seq(
        &mut self,
        static_nodes: &mut [LruNode],
        static_buckets: &mut [u32],
        phys_addr: u64,
        op_seq: u64,
        ignore_watch: Option<usize>,
    ) -> bool {
        let phys_aligned = phys_addr & !0xfff;
        // Notify exact-PFN active trackers before AND strictly after `free_slot`
        // so no concurrent `lru_track_page_with_hooks` can enter mid-removal
        // and slip past without seeing the removal.
        notify_remove_watchers(phys_aligned, op_seq, ignore_watch);
        let removed = if let Some(idx) = self.hash_find(static_nodes, static_buckets, phys_aligned)
        {
            self.free_slot(static_nodes, static_buckets, idx);
            true
        } else {
            false
        };
        notify_remove_watchers(phys_aligned, op_seq, ignore_watch);
        removed
    }

    /// Mark a committed page as referenced without moving it to the MRU front.
    /// Used when a shard has an older pending op blocked on chunk growth so
    /// committed pages still receive second-chance protection during reclaim
    /// scans without inverting MRU order relative to the older pending op.
    fn mark_accessed_in_place(
        &mut self,
        static_nodes: &mut [LruNode],
        static_buckets: &[u32],
        phys_addr: u64,
    ) -> bool {
        let phys_aligned = phys_addr & !0xfff;
        let idx = match self.hash_find(static_nodes, static_buckets, phys_aligned) {
            Some(i) => i,
            None => {
                let huge_head = phys_aligned & !0x1f_ffff;
                if huge_head != phys_aligned {
                    if let Some(hi) = self
                        .hash_find(static_nodes, static_buckets, huge_head)
                        .filter(|&hi| self.node(static_nodes, hi).is_huge_2m)
                    {
                        hi
                    } else {
                        return false;
                    }
                } else {
                    return false;
                }
            }
        };
        let list = self.node(static_nodes, idx).list;
        match list {
            LIST_INACTIVE | LIST_ACTIVE => {
                self.node_mut(static_nodes, idx).referenced = true;
                true
            }
            _ => false,
        }
    }

    fn mark_accessed(
        &mut self,
        static_nodes: &mut [LruNode],
        static_buckets: &[u32],
        phys_addr: u64,
    ) -> bool {
        let phys_aligned = phys_addr & !0xfff;
        let idx = match self.hash_find(static_nodes, static_buckets, phys_aligned) {
            Some(i) => i,
            None => {
                let huge_head = phys_aligned & !0x1f_ffff;
                if huge_head != phys_aligned {
                    if let Some(hi) = self
                        .hash_find(static_nodes, static_buckets, huge_head)
                        .filter(|&hi| self.node(static_nodes, hi).is_huge_2m)
                    {
                        hi
                    } else {
                        return false;
                    }
                } else {
                    return false;
                }
            }
        };
        let (list, was_ref) = {
            let n = self.node(static_nodes, idx);
            (n.list, n.referenced)
        };
        self.list_unlink(static_nodes, idx);
        match list {
            LIST_INACTIVE => {
                if was_ref {
                    self.node_mut(static_nodes, idx).referenced = false;
                    self.list_push_front(static_nodes, idx, LIST_ACTIVE);
                } else {
                    self.node_mut(static_nodes, idx).referenced = true;
                    self.list_push_front(static_nodes, idx, LIST_INACTIVE);
                }
                true
            }
            LIST_ACTIVE => {
                self.node_mut(static_nodes, idx).referenced = true;
                self.list_push_front(static_nodes, idx, LIST_ACTIVE);
                true
            }
            _ => false,
        }
    }

    fn demote_huge_head(
        &mut self,
        static_nodes: &mut [LruNode],
        static_buckets: &mut [u32],
        base_phys: u64,
        keep_page0_4k: bool,
    ) -> (bool, bool) {
        let base_aligned = base_phys & !0x1f_ffff;
        if !keep_page0_4k {
            notify_remove_watchers(base_aligned, u64::MAX, None);
        }
        let Some(idx) = self.hash_find(static_nodes, static_buckets, base_aligned) else {
            if keep_page0_4k {
                self.ensure_init(static_nodes, static_buckets);
                let inserted = self.try_insert_fresh_node(
                    static_nodes,
                    static_buckets,
                    base_aligned,
                    LruPageKind::Anon,
                    false,
                    LIST_INACTIVE,
                    false,
                );
                return (false, !inserted);
            }
            notify_remove_watchers(base_aligned, u64::MAX, None);
            return (false, false);
        };
        let cur = *self.node(static_nodes, idx);
        let was_active = cur.list == LIST_ACTIVE;
        if keep_page0_4k {
            if cur.is_huge_2m || cur.kind != LruPageKind::Anon {
                let prev_list = cur.list;
                let prev_ref = cur.referenced;
                self.list_unlink(static_nodes, idx);
                if cur.is_huge_2m {
                    dec_live_huge_2m(base_aligned);
                }
                {
                    let slot = self.node_mut(static_nodes, idx);
                    slot.kind = LruPageKind::Anon;
                    slot.is_huge_2m = false;
                    slot.referenced = prev_ref;
                }
                self.list_push_front(static_nodes, idx, prev_list);
            }
        } else {
            self.free_slot(static_nodes, static_buckets, idx);
            notify_remove_watchers(base_aligned, u64::MAX, None);
        }
        (was_active, false)
    }

    fn shrink_active_list_counted(
        &mut self,
        static_nodes: &mut [LruNode],
        nr_to_scan: usize,
    ) -> (usize, usize) {
        if !self.initialized || nr_to_scan == 0 {
            return (0, 0);
        }
        let mut scanned = 0usize;
        let mut demoted = 0usize;
        let scan = nr_to_scan.min(self.active_nodes);
        for _ in 0..scan {
            let idx = self.active_tail;
            if idx == LRU_NONE {
                break;
            }
            scanned += 1;
            let node = *self.node(static_nodes, idx);
            self.list_unlink(static_nodes, idx);
            if frame_has_pending_or_inflight_pagevec_op(node.phys_addr) {
                self.list_push_front(static_nodes, idx, LIST_ACTIVE);
                continue;
            }
            if node.referenced {
                self.node_mut(static_nodes, idx).referenced = false;
                self.list_push_front(static_nodes, idx, LIST_ACTIVE);
            } else {
                self.list_push_front(static_nodes, idx, LIST_INACTIVE);
                demoted += 1;
            }
        }
        (scanned, demoted)
    }

    fn scan_inactive_anon_candidates(
        &mut self,
        static_nodes: &mut [LruNode],
        scan_budget: usize,
        out: &mut [u64],
    ) -> (InactiveAnonScan, usize, usize, bool) {
        if !self.initialized || scan_budget == 0 || out.is_empty() || self.inactive_nodes == 0 {
            return (
                InactiveAnonScan {
                    candidates: 0,
                    scanned: 0,
                    promoted: 0,
                    exhausted: self.inactive_nodes == 0,
                    contended: false,
                },
                0,
                self.inactive_nodes,
                false,
            );
        }

        let initial_inactive = self.inactive_nodes;
        let max_steps = scan_budget.min(initial_inactive);
        let mut steps = 0usize;
        let mut anon_scanned = 0usize;
        let mut promoted = 0usize;
        let mut collected = 0usize;
        let mut skipped_pending = false;

        while steps < max_steps && collected < out.len() {
            let idx = self.inactive_tail;
            if idx == LRU_NONE {
                break;
            }
            steps += 1;
            let node = *self.node(static_nodes, idx);
            self.list_unlink(static_nodes, idx);
            if node.kind != LruPageKind::Anon {
                self.list_push_front(static_nodes, idx, LIST_INACTIVE);
                continue;
            }
            if frame_has_pending_or_inflight_pagevec_op(node.phys_addr) {
                // Skip this single frame while a concurrent pending or
                // mid-flush pagevec update (e.g. recycled-frame reset,
                // promotion, removal, or covering 2 MiB huge insert) is still
                // in transit, without blocking unrelated cold pages on this
                // shard.
                self.list_push_front(static_nodes, idx, LIST_INACTIVE);
                skipped_pending = true;
                continue;
            }
            anon_scanned += 1;
            if node.referenced {
                self.node_mut(static_nodes, idx).referenced = false;
                self.list_push_front(static_nodes, idx, LIST_ACTIVE);
                promoted += 1;
            } else if node.is_huge_2m {
                self.list_push_front(static_nodes, idx, LIST_INACTIVE);
            } else {
                self.list_push_front(static_nodes, idx, LIST_INACTIVE);
                out[collected] = node.phys_addr;
                collected += 1;
            }
        }

        (
            InactiveAnonScan {
                candidates: collected,
                scanned: anon_scanned,
                promoted,
                exhausted: !skipped_pending && steps >= initial_inactive,
                contended: false,
            },
            steps,
            initial_inactive,
            skipped_pending,
        )
    }
}

/// BSS scratch buffers owned by each LRU shard lock so drain/flush loops
/// never place ~1.5 KiB of deferred/reposition arrays on the kernel stack.
struct ShardDrainScratch {
    deferred: [PagevecOp; MERGED_DRAIN_BATCH_CAP],
    deferred_seqs: [u64; MERGED_DRAIN_BATCH_CAP],
    pushed_phys: [u64; MERGED_DRAIN_BATCH_CAP],
    pushed_list: [u8; MERGED_DRAIN_BATCH_CAP],
    newer_phys: [u64; MERGED_DRAIN_BATCH_CAP],
}

impl ShardDrainScratch {
    const fn new() -> Self {
        Self {
            deferred: [PagevecOp::empty(); MERGED_DRAIN_BATCH_CAP],
            deferred_seqs: [0; MERGED_DRAIN_BATCH_CAP],
            pushed_phys: [0; MERGED_DRAIN_BATCH_CAP],
            pushed_list: [LIST_FREE; MERGED_DRAIN_BATCH_CAP],
            newer_phys: [0; MERGED_DRAIN_BATCH_CAP],
        }
    }
}

struct Shard0Lru {
    shard: DynamicLruShard,
    drain_scratch: ShardDrainScratch,
    static_nodes: [LruNode; GLOBAL_LRU_STATIC_CAPACITY],
    static_buckets: [u32; GLOBAL_LRU_STATIC_BUCKETS],
}

impl Shard0Lru {
    const fn new() -> Self {
        Self {
            shard: DynamicLruShard::new(),
            drain_scratch: ShardDrainScratch::new(),
            static_nodes: [LruNode::zeroed(); GLOBAL_LRU_STATIC_CAPACITY],
            static_buckets: [0; GLOBAL_LRU_STATIC_BUCKETS],
        }
    }
}

struct ExtraLruShard {
    shard: DynamicLruShard,
    drain_scratch: ShardDrainScratch,
}

impl ExtraLruShard {
    const fn new() -> Self {
        Self {
            shard: DynamicLruShard::new(),
            drain_scratch: ShardDrainScratch::new(),
        }
    }
}

static GLOBAL_LRU_SHARD0: CacheAligned<Mutex<Shard0Lru>> =
    CacheAligned(Mutex::new(Shard0Lru::new()));
static GLOBAL_LRU_EXTRA_SHARDS: [CacheAligned<PagevecSlotLock<ExtraLruShard>>; MAX_LRU_SHARDS - 1] =
    [const { CacheAligned(PagevecSlotLock::new(ExtraLruShard::new())) }; MAX_LRU_SHARDS - 1];

const _: () = assert!(MAX_LRU_SHARDS <= 32);

/// 4-byte RAII guard for a bitmask of locked `GLOBAL_LRU_EXTRA_SHARDS` slots
/// (`s in 1..MAX_LRU_SHARDS`), acquiring in strictly ascending shard order and
/// releasing in strictly descending shard order on drop.
struct ExtraShardMaskGuard(u32);

impl ExtraShardMaskGuard {
    #[inline]
    fn lock_extra_mask(mask: u32) -> Self {
        let mut g = Self(0);
        let mut m = mask & !1u32;
        while m != 0 {
            let s = m.trailing_zeros() as usize;
            m &= m - 1;
            if s > 0 && s < MAX_LRU_SHARDS {
                record_lru_list_lock_acquisition();
                GLOBAL_LRU_EXTRA_SHARDS[s - 1].0.lock_raw();
                g.0 |= 1u32 << s;
            }
        }
        g
    }

    #[inline]
    fn contains(&self, s: usize) -> bool {
        s > 0 && s < MAX_LRU_SHARDS && (self.0 & (1u32 << s)) != 0
    }

    #[inline]
    fn get(&self, s: usize) -> &DynamicLruShard {
        assert!(self.contains(s), "LRU shard not locked");
        // SAFETY: `self` exclusively owns `GLOBAL_LRU_EXTRA_SHARDS[s - 1]` and `&self` prevents `&mut`.
        unsafe { &(*GLOBAL_LRU_EXTRA_SHARDS[s - 1].0.as_mut_ptr()).shard }
    }

    #[inline]
    fn get_mut(&mut self, s: usize) -> &mut DynamicLruShard {
        assert!(self.contains(s), "LRU shard not locked");
        // SAFETY: `self` exclusively owns `GLOBAL_LRU_EXTRA_SHARDS[s - 1]` and `&mut self` is exclusive.
        unsafe { &mut (*GLOBAL_LRU_EXTRA_SHARDS[s - 1].0.as_mut_ptr()).shard }
    }
}

impl Drop for ExtraShardMaskGuard {
    fn drop(&mut self) {
        let mut m = self.0;
        self.0 = 0;
        while m != 0 {
            let s = 31 - (m.leading_zeros() as usize);
            m &= !(1u32 << s);
            // SAFETY: every bit in `self.0` was locked exclusively by this guard.
            unsafe {
                GLOBAL_LRU_EXTRA_SHARDS[s - 1].0.unlock_raw();
            }
        }
    }
}

/// Independent round-robin cursors across active NUMA shards so alternating
/// `lru_age_active_counted` and `lru_scan_inactive_anon_candidates` calls never
/// starve any NUMA node.
static AGE_SHARD_CURSOR: AtomicUsize = AtomicUsize::new(0);

const SCAN_Q_UNIT: i64 = 1i64 << 32;
/// Upper safety cap in nodes (`2^28` pages = 1 TiB per shard) so
/// `±cap * SCAN_Q_UNIT` fits comfortably within signed `i64` (`<= 2^60`) while
/// preserving full Q32 (`2^32`) fractional precision and exact zero-sum credit
/// settlement without `.max(1)` bias.
const SCAN_REM_CAP_NODES: usize = 1usize << 28;
const SCAN_REM_CAP: i64 = (SCAN_REM_CAP_NODES as i64) * SCAN_Q_UNIT;

/// 64-bit monotone empty-transition generation bumped wait-freely under the
/// shard lock in `note_shard_residency` whenever `inactive_nodes` transitions
/// from non-zero to zero (never wraps in practice).
static SHARD_EMPTY_GEN: [AtomicU64; MAX_LRU_SHARDS] = [const { AtomicU64::new(0) }; MAX_LRU_SHARDS];

/// Lock-free entry mirrors of per-shard Q32 credits, 64-bit retry stamps
/// (even = idle, odd = one-shot retry pending), and their synchronized
/// generation (`SHARD_SCAN_GEN_MIRROR[s] == gen` implies `SHARD_SCAN_REM_Q32[s]`
/// and `SHARD_RETRY_MIRROR[s]` belong to `gen`; otherwise the shard emptied
/// since last sync and its effective state is `(rem = 0, retry = false)`).
/// Entry reads ZERO locks; exit commits under the strict leaf lock
/// `SCAN_SCHED_LOCK` (no shard/pagevec lock ever held) for exact atomic
/// zero-sum settlement and ABA-free 64-bit retry transitions.
static SHARD_SCAN_REM_Q32: [core::sync::atomic::AtomicI64; MAX_LRU_SHARDS] =
    [const { core::sync::atomic::AtomicI64::new(0) }; MAX_LRU_SHARDS];
static SHARD_RETRY_MIRROR: [AtomicU64; MAX_LRU_SHARDS] =
    [const { AtomicU64::new(0) }; MAX_LRU_SHARDS];
static SHARD_UNSERVED_MIRROR: [AtomicU64; MAX_LRU_SHARDS] =
    [const { AtomicU64::new(0) }; MAX_LRU_SHARDS];
static SHARD_SCAN_GEN_MIRROR: [AtomicU64; MAX_LRU_SHARDS] =
    [const { AtomicU64::new(0) }; MAX_LRU_SHARDS];

/// BSS scratch buffers owned by `SCAN_SCHED_LOCK` for `settle_scan_sched_exit`,
/// keeping `[u128; MAX_LRU_SHARDS]` settlement intermediates off the 32 KiB
/// kernel stack during direct reclaim / `kswapd`.
struct ScanSchedScratch {
    adj: [u128; MAX_LRU_SHARDS],
    frac: [u128; MAX_LRU_SHARDS],
    post_weights: [usize; MAX_LRU_SHARDS],
    earned_arr: [i64; MAX_LRU_SHARDS],
    rem_frac: [u128; MAX_LRU_SHARDS],
    raw_delta: [i64; MAX_LRU_SHARDS],
    allow_pos: [u128; MAX_LRU_SHARDS],
    allow_neg: [u128; MAX_LRU_SHARDS],
    applied_pos: [i64; MAX_LRU_SHARDS],
    applied_neg: [i64; MAX_LRU_SHARDS],
    ext_delta: [i64; MAX_LRU_SHARDS],
    rem_allow: [u128; MAX_LRU_SHARDS],
    ext_allow: [u128; MAX_LRU_SHARDS],
    extra_in: [i64; MAX_LRU_SHARDS],
    ext_mag: [i64; MAX_LRU_SHARDS],
    allow_forgive_neg: [u128; MAX_LRU_SHARDS],
    allow_forgive_pos: [u128; MAX_LRU_SHARDS],
    add_neg: [i64; MAX_LRU_SHARDS],
    sub_pos: [i64; MAX_LRU_SHARDS],
}

impl ScanSchedScratch {
    const fn new() -> Self {
        Self {
            adj: [0; MAX_LRU_SHARDS],
            frac: [0; MAX_LRU_SHARDS],
            post_weights: [0; MAX_LRU_SHARDS],
            earned_arr: [0; MAX_LRU_SHARDS],
            rem_frac: [0; MAX_LRU_SHARDS],
            raw_delta: [0; MAX_LRU_SHARDS],
            allow_pos: [0; MAX_LRU_SHARDS],
            allow_neg: [0; MAX_LRU_SHARDS],
            applied_pos: [0; MAX_LRU_SHARDS],
            applied_neg: [0; MAX_LRU_SHARDS],
            ext_delta: [0; MAX_LRU_SHARDS],
            rem_allow: [0; MAX_LRU_SHARDS],
            ext_allow: [0; MAX_LRU_SHARDS],
            extra_in: [0; MAX_LRU_SHARDS],
            ext_mag: [0; MAX_LRU_SHARDS],
            allow_forgive_neg: [0; MAX_LRU_SHARDS],
            allow_forgive_pos: [0; MAX_LRU_SHARDS],
            add_neg: [0; MAX_LRU_SHARDS],
            sub_pos: [0; MAX_LRU_SHARDS],
        }
    }
}

struct ScanSchedState {
    gen: [u64; MAX_LRU_SHARDS],
    rem_q32: [i64; MAX_LRU_SHARDS],
    /// Full 64-bit strictly monotone per-shard contention retry stamp
    /// (even = idle, odd = one-shot retry pending; zero ABA wrap).
    retry_stamp: [u64; MAX_LRU_SHARDS],
    /// Packed `(unserved_calls_hi32, unserved_steps_lo32)` since this shard
    /// was last scanned or emptied; guarantees starvation-freedom once an
    /// available shard has waited `>= 2 * online_count` calls AND
    /// `>= (2 + advance_debt_units) * ceil(total_weight / w)` peer steps even
    /// under alternating peer contention and between-call empty/refill.
    unserved_steps: [u64; MAX_LRU_SHARDS],
    scratch: ScanSchedScratch,
}

impl ScanSchedState {
    const fn new() -> Self {
        Self {
            gen: [0; MAX_LRU_SHARDS],
            rem_q32: [0; MAX_LRU_SHARDS],
            retry_stamp: [0; MAX_LRU_SHARDS],
            unserved_steps: [0; MAX_LRU_SHARDS],
            scratch: ScanSchedScratch::new(),
        }
    }
}

/// Strict leaf mutex used ONLY at exit settlement of
/// `lru_scan_inactive_anon_candidates` (after all shard and pagevec locks are
/// dropped; ~20 instructions, zero nested locks, zero allocations). Entry
/// snapshots are 100% lock-free via `SHARD_SCAN_GEN_MIRROR`,
/// `SHARD_SCAN_REM_Q32`, `SHARD_RETRY_MIRROR`, and `SHARD_UNSERVED_MIRROR`.
static SCAN_SCHED_LOCK: CacheAligned<Mutex<ScanSchedState>> =
    CacheAligned(Mutex::new(ScanSchedState::new()));

static SCAN_RR_TIE: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
#[inline]
fn reset_scan_sched_for_test() {
    let mut sched = SCAN_SCHED_LOCK.0.lock();
    sched.gen.fill(0);
    sched.rem_q32.fill(0);
    sched.retry_stamp.fill(0);
    sched.unserved_steps.fill(0);
    for s in 0..MAX_LRU_SHARDS {
        SHARD_EMPTY_GEN[s].store(0, Ordering::Relaxed);
        SHARD_SCAN_REM_Q32[s].store(0, Ordering::Relaxed);
        SHARD_RETRY_MIRROR[s].store(0, Ordering::Relaxed);
        SHARD_UNSERVED_MIRROR[s].store(0, Ordering::Relaxed);
        SHARD_SCAN_GEN_MIRROR[s].store(0, Ordering::Relaxed);
    }
    SCAN_RR_TIE.store(0, Ordering::Relaxed);
}
/// Telemetry counter of global/shard LRU list lock acquisitions.
static LRU_LIST_LOCK_ACQUISITIONS: AtomicU64 = AtomicU64::new(0);

#[cfg(all(test, feature = "host_harness"))]
std::thread_local! {
    static TLS_LRU_LIST_LOCK_ACQUISITIONS: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
}

#[inline]
fn record_lru_list_lock_acquisition() {
    // lint-fetch-add: allow (u64 diagnostic lock-acquisition counter)
    LRU_LIST_LOCK_ACQUISITIONS.fetch_add(1, Ordering::Relaxed);
    #[cfg(all(test, feature = "host_harness"))]
    {
        TLS_LRU_LIST_LOCK_ACQUISITIONS.with(|c| c.set(c.get().wrapping_add(1)));
    }
}

#[inline]
fn with_lru_shard_with_scratch<R>(
    shard_id: usize,
    f: impl FnOnce(&mut DynamicLruShard, &mut [LruNode], &mut [u32], &mut ShardDrainScratch) -> R,
) -> R {
    let run = || {
        record_lru_list_lock_acquisition();
        if shard_id == 0 || shard_id >= MAX_LRU_SHARDS {
            let mut g = GLOBAL_LRU_SHARD0.0.lock();
            let g = &mut *g;
            let out = f(
                &mut g.shard,
                &mut g.static_nodes,
                &mut g.static_buckets,
                &mut g.drain_scratch,
            );
            if g.shard.initialized {
                let buckets_len = g.shard.buckets_len(&g.static_buckets);
                note_shard_capacity(0, g.shard.free_nodes, buckets_len);
            }
            note_shard_residency(
                0,
                g.shard.tracked_nodes() > 0 || g.shard.resident_anon > 0,
                g.shard.inactive_nodes,
            );
            out
        } else {
            let mut g = GLOBAL_LRU_EXTRA_SHARDS[shard_id - 1].0.lock();
            let g = &mut *g;
            let out = f(&mut g.shard, &mut [], &mut [], &mut g.drain_scratch);
            if g.shard.initialized {
                let buckets_len = g.shard.buckets_len(&[]);
                note_shard_capacity(shard_id, g.shard.free_nodes, buckets_len);
            }
            note_shard_residency(
                shard_id,
                g.shard.tracked_nodes() > 0 || g.shard.resident_anon > 0,
                g.shard.inactive_nodes,
            );
            out
        }
    };
    #[cfg(feature = "host_harness")]
    {
        run()
    }
    #[cfg(not(feature = "host_harness"))]
    {
        x86_64::instructions::interrupts::without_interrupts(run)
    }
}

#[inline]
fn with_lru_shard<R>(
    shard_id: usize,
    f: impl FnOnce(&mut DynamicLruShard, &mut [LruNode], &mut [u32]) -> R,
) -> R {
    with_lru_shard_with_scratch(shard_id, |shard, static_nodes, static_buckets, _| {
        f(shard, static_nodes, static_buckets)
    })
}

#[inline]
fn valid_lru_shard_mask() -> u32 {
    if MAX_LRU_SHARDS >= 32 {
        u32::MAX
    } else {
        (1u32 << MAX_LRU_SHARDS) - 1
    }
}

/// Lock two distinct NUMA LRU shards in canonical ascending shard order
/// (`0 < 1 < ... < MAX_LRU_SHARDS - 1`) under an IRQ-safe critical section.
fn with_two_lru_shards<R>(
    dst_id: usize,
    src_id: usize,
    f: impl FnOnce(
        &mut DynamicLruShard,
        &mut [LruNode],
        &mut [u32],
        &mut DynamicLruShard,
        &mut [LruNode],
        &mut [u32],
    ) -> R,
) -> R {
    assert!(dst_id < MAX_LRU_SHARDS && src_id < MAX_LRU_SHARDS && dst_id != src_id);
    let run = || {
        record_lru_list_lock_acquisition();
        if dst_id == 0 {
            let mut g0 = GLOBAL_LRU_SHARD0.0.lock();
            let mut gs = GLOBAL_LRU_EXTRA_SHARDS[src_id - 1].0.lock();
            let g0 = &mut *g0;
            let gs = &mut *gs;
            let out = f(
                &mut g0.shard,
                &mut g0.static_nodes,
                &mut g0.static_buckets,
                &mut gs.shard,
                &mut [],
                &mut [],
            );
            if g0.shard.initialized {
                let blen = g0.shard.buckets_len(&g0.static_buckets);
                note_shard_capacity(0, g0.shard.free_nodes, blen);
            }
            note_shard_residency(
                0,
                g0.shard.tracked_nodes() > 0 || g0.shard.resident_anon > 0,
                g0.shard.inactive_nodes,
            );
            if gs.shard.initialized {
                let blen = gs.shard.buckets_len(&[]);
                note_shard_capacity(src_id, gs.shard.free_nodes, blen);
            }
            note_shard_residency(
                src_id,
                gs.shard.tracked_nodes() > 0 || gs.shard.resident_anon > 0,
                gs.shard.inactive_nodes,
            );
            out
        } else if src_id == 0 {
            let mut g0 = GLOBAL_LRU_SHARD0.0.lock();
            let mut gd = GLOBAL_LRU_EXTRA_SHARDS[dst_id - 1].0.lock();
            let g0 = &mut *g0;
            let gd = &mut *gd;
            let out = f(
                &mut gd.shard,
                &mut [],
                &mut [],
                &mut g0.shard,
                &mut g0.static_nodes,
                &mut g0.static_buckets,
            );
            if g0.shard.initialized {
                let blen = g0.shard.buckets_len(&g0.static_buckets);
                note_shard_capacity(0, g0.shard.free_nodes, blen);
            }
            note_shard_residency(
                0,
                g0.shard.tracked_nodes() > 0 || g0.shard.resident_anon > 0,
                g0.shard.inactive_nodes,
            );
            if gd.shard.initialized {
                let blen = gd.shard.buckets_len(&[]);
                note_shard_capacity(dst_id, gd.shard.free_nodes, blen);
            }
            note_shard_residency(
                dst_id,
                gd.shard.tracked_nodes() > 0 || gd.shard.resident_anon > 0,
                gd.shard.inactive_nodes,
            );
            out
        } else if dst_id < src_id {
            let mut gd = GLOBAL_LRU_EXTRA_SHARDS[dst_id - 1].0.lock();
            let mut gs = GLOBAL_LRU_EXTRA_SHARDS[src_id - 1].0.lock();
            let gd = &mut *gd;
            let gs = &mut *gs;
            let out = f(
                &mut gd.shard,
                &mut [],
                &mut [],
                &mut gs.shard,
                &mut [],
                &mut [],
            );
            if gd.shard.initialized {
                let blen = gd.shard.buckets_len(&[]);
                note_shard_capacity(dst_id, gd.shard.free_nodes, blen);
            }
            note_shard_residency(
                dst_id,
                gd.shard.tracked_nodes() > 0 || gd.shard.resident_anon > 0,
                gd.shard.inactive_nodes,
            );
            if gs.shard.initialized {
                let blen = gs.shard.buckets_len(&[]);
                note_shard_capacity(src_id, gs.shard.free_nodes, blen);
            }
            note_shard_residency(
                src_id,
                gs.shard.tracked_nodes() > 0 || gs.shard.resident_anon > 0,
                gs.shard.inactive_nodes,
            );
            out
        } else {
            let mut gs = GLOBAL_LRU_EXTRA_SHARDS[src_id - 1].0.lock();
            let mut gd = GLOBAL_LRU_EXTRA_SHARDS[dst_id - 1].0.lock();
            let gs = &mut *gs;
            let gd = &mut *gd;
            let out = f(
                &mut gd.shard,
                &mut [],
                &mut [],
                &mut gs.shard,
                &mut [],
                &mut [],
            );
            if gs.shard.initialized {
                let blen = gs.shard.buckets_len(&[]);
                note_shard_capacity(src_id, gs.shard.free_nodes, blen);
            }
            note_shard_residency(
                src_id,
                gs.shard.tracked_nodes() > 0 || gs.shard.resident_anon > 0,
                gs.shard.inactive_nodes,
            );
            if gd.shard.initialized {
                let blen = gd.shard.buckets_len(&[]);
                note_shard_capacity(dst_id, gd.shard.free_nodes, blen);
            }
            note_shard_residency(
                dst_id,
                gd.shard.tracked_nodes() > 0 || gd.shard.resident_anon > 0,
                gd.shard.inactive_nodes,
            );
            out
        }
    };
    #[cfg(feature = "host_harness")]
    {
        run()
    }
    #[cfg(not(feature = "host_harness"))]
    {
        x86_64::instructions::interrupts::without_interrupts(run)
    }
}

/// Reconcile anonymous removals that missed on their current NUMA shard after a
/// runtime `install_numa_topology` replacement. Pass 1 searches other populated
/// shards for each missed page using its original `op_seq` and removes its LRU
/// node while debiting `resident_anon` on that original shard. Pass 2 debits
/// any remaining unresolved count strictly from excess untracked/spilled
/// `resident_anon` (`resident_anon - active_anon - inactive_anon`) first
/// (primary shard, then offline populated shards, then online populated shards)
/// so tracked anonymous pages on unrelated shards are never mis-debited even if
/// `lru_untrack_page` ran before the topology change; only if a shortfall still
/// remains does Pass 2c debit remaining `resident_anon` as a last resort.
fn reconcile_missed_anon_removals(missed: &[(u64, u8, usize, u64)]) {
    if missed.is_empty() {
        return;
    }
    let valid_bits = valid_lru_shard_mask();
    let mut unresolved = [0usize; MAX_LRU_SHARDS];
    for &(phys_aligned, primary_u8, debit, op_seq) in missed {
        let primary_s = (primary_u8 as usize).min(MAX_LRU_SHARDS - 1);
        let mut remaining_debit = debit;
        let mut found = false;
        let mut alt_mask =
            (LRU_SHARDS_NONEMPTY_MASK.load(Ordering::Acquire) & valid_bits) & !(1u32 << primary_s);
        while alt_mask != 0 {
            let alt = alt_mask.trailing_zeros() as usize;
            alt_mask &= alt_mask - 1;
            let hit = with_lru_shard(alt, |shard, static_nodes, static_buckets| {
                if shard.remove_page_with_seq(
                    static_nodes,
                    static_buckets,
                    phys_aligned,
                    op_seq,
                    None,
                ) {
                    let taken = remaining_debit.min(shard.resident_anon);
                    shard.resident_anon -= taken;
                    Some(remaining_debit - taken)
                } else {
                    None
                }
            });
            if let Some(leftover) = hit {
                remaining_debit = leftover;
                found = true;
                break;
            }
        }
        if !found || remaining_debit > 0 {
            unresolved[primary_s] = unresolved[primary_s].saturating_add(remaining_debit);
        }
    }

    reconcile_missed_anon_debit_only(&mut unresolved);
}

/// Pass-2-only cross-shard anonymous debit helper (does not touch any LRU hash
/// table): debits unresolved anonymous counts strictly from untracked/spilled
/// `resident_anon` (`resident_anon - active_anon - inactive_anon`) first
/// (primary shard, then offline populated shards, then online populated shards),
/// falling back to remaining `resident_anon` only as a last resort.
fn reconcile_missed_anon_debit_only(unresolved: &mut [usize; MAX_LRU_SHARDS]) {
    let valid_bits = valid_lru_shard_mask();
    // Pass 2a: debit untracked/spilled anon on each primary shard first.
    let mut total_shortfall = 0usize;
    for (s, debit) in unresolved.iter_mut().enumerate() {
        if *debit == 0 {
            continue;
        }
        let d = *debit;
        let taken = with_lru_shard(s, |shard, _, _| {
            let t = d.min(shard.untracked_resident_anon());
            shard.resident_anon -= t;
            t
        });
        *debit -= taken;
        total_shortfall = total_shortfall.saturating_add(*debit);
    }

    // Pass 2b: debit untracked/spilled anon on offline populated shards first,
    // then online populated shards, protecting tracked pages on every shard.
    if total_shortfall > 0 {
        let online_mask = (crate::numa::online_nodes_mask() as u32) & valid_bits;
        let nonempty = LRU_SHARDS_NONEMPTY_MASK.load(Ordering::Acquire) & valid_bits;
        for mut mask in [nonempty & !online_mask, nonempty & online_mask] {
            while mask != 0 && total_shortfall > 0 {
                let alt = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let taken = with_lru_shard(alt, |shard, _, _| {
                    let t = total_shortfall.min(shard.untracked_resident_anon());
                    shard.resident_anon -= t;
                    t
                });
                total_shortfall -= taken;
            }
        }
    }

    // Pass 2c: last-resort fallback if a caller debited more than total
    // untracked anon across all shards.
    if total_shortfall > 0 {
        for (s, &debit) in unresolved.iter().enumerate() {
            if total_shortfall == 0 {
                break;
            }
            if debit == 0 {
                continue;
            }
            let want = debit.min(total_shortfall);
            let taken = with_lru_shard(s, |shard, _, _| {
                let t = want.min(shard.resident_anon);
                shard.resident_anon -= t;
                t
            });
            total_shortfall -= taken;
        }
        if total_shortfall > 0 {
            let online_mask = (crate::numa::online_nodes_mask() as u32) & valid_bits;
            let nonempty = LRU_SHARDS_NONEMPTY_MASK.load(Ordering::Acquire) & valid_bits;
            for mut mask in [nonempty & !online_mask, nonempty & online_mask] {
                while mask != 0 && total_shortfall > 0 {
                    let alt = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let taken = with_lru_shard(alt, |shard, _, _| {
                        let t = total_shortfall.min(shard.resident_anon);
                        shard.resident_anon -= t;
                        t
                    });
                    total_shortfall -= taken;
                }
            }
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum NonblockingCrossShardResult {
    Done,
    Contended(u32),
}

/// Nonblocking single-op cross-shard reconciliation called by
/// `try_drain_all_pagevecs_opts_for` while `flush_guards` and `pv_guards` are
/// still held (with `target_shard` released). If an alternate shard needed to
/// resolve the removal is contended, returns `Contended(mask)` without mutating
/// or dropping the pagevec entry so the caller leaves it in `pv_guards` and
/// retries on the next drain pass.
fn try_reconcile_single_missed_remove_nonblocking(
    phys_aligned: u64,
    primary_s: usize,
    debit: usize,
    op_seq: u64,
) -> NonblockingCrossShardResult {
    let valid_bits = valid_lru_shard_mask();
    let mut remaining_debit = debit;
    let mut found = false;
    let mut contended_mask = 0u32;
    let mut alt_mask =
        (LRU_SHARDS_NONEMPTY_MASK.load(Ordering::Acquire) & valid_bits) & !(1u32 << primary_s);
    while alt_mask != 0 {
        let alt = alt_mask.trailing_zeros() as usize;
        alt_mask &= alt_mask - 1;
        match try_with_lru_shard_with_scratch(alt, |shard, static_nodes, static_buckets, _| {
            if shard.remove_page_with_seq(static_nodes, static_buckets, phys_aligned, op_seq, None)
            {
                let taken = remaining_debit.min(shard.resident_anon);
                shard.resident_anon -= taken;
                Some(remaining_debit - taken)
            } else {
                None
            }
        }) {
            None => {
                contended_mask |= 1u32 << alt;
            }
            Some(Some(leftover)) => {
                remaining_debit = leftover;
                found = true;
                break;
            }
            Some(None) => {}
        }
    }
    if !found && contended_mask != 0 {
        return NonblockingCrossShardResult::Contended(contended_mask);
    }
    if remaining_debit == 0 {
        return NonblockingCrossShardResult::Done;
    }

    // Pass 2a: try untracked/spilled anon on primary shard first.
    match try_with_lru_shard_with_scratch(primary_s, |shard, _, _, _| {
        let t = remaining_debit.min(shard.untracked_resident_anon());
        shard.resident_anon -= t;
        t
    }) {
        Some(t) => remaining_debit -= t,
        None => contended_mask |= 1u32 << primary_s,
    }
    if remaining_debit == 0 {
        return NonblockingCrossShardResult::Done;
    }

    // Pass 2b: try untracked/spilled anon on offline then online nonempty shards.
    let online_mask = (crate::numa::online_nodes_mask() as u32) & valid_bits;
    let nonempty = LRU_SHARDS_NONEMPTY_MASK.load(Ordering::Acquire) & valid_bits;
    for mut mask in [nonempty & !online_mask, nonempty & online_mask] {
        while mask != 0 && remaining_debit > 0 {
            let alt = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if alt == primary_s {
                continue;
            }
            match try_with_lru_shard_with_scratch(alt, |shard, _, _, _| {
                let t = remaining_debit.min(shard.untracked_resident_anon());
                shard.resident_anon -= t;
                t
            }) {
                Some(t) => remaining_debit -= t,
                None => contended_mask |= 1u32 << alt,
            }
        }
    }
    if remaining_debit == 0 {
        return NonblockingCrossShardResult::Done;
    }
    if !found && remaining_debit == debit && contended_mask != 0 {
        return NonblockingCrossShardResult::Contended(contended_mask);
    }

    // Pass 2c: last-resort fallback on `resident_anon` when no shard was
    // contended (or after partial progress already committed).
    match try_with_lru_shard_with_scratch(primary_s, |shard, _, _, _| {
        let t = remaining_debit.min(shard.resident_anon);
        shard.resident_anon -= t;
        t
    }) {
        Some(t) => remaining_debit -= t,
        None => contended_mask |= 1u32 << primary_s,
    }
    if remaining_debit > 0 {
        for mut mask in [nonempty & !online_mask, nonempty & online_mask] {
            while mask != 0 && remaining_debit > 0 {
                let alt = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if alt == primary_s {
                    continue;
                }
                match try_with_lru_shard_with_scratch(alt, |shard, _, _, _| {
                    let t = remaining_debit.min(shard.resident_anon);
                    shard.resident_anon -= t;
                    t
                }) {
                    Some(t) => remaining_debit -= t,
                    None => contended_mask |= 1u32 << alt,
                }
            }
        }
    }
    if !found && remaining_debit == debit && contended_mask != 0 {
        NonblockingCrossShardResult::Contended(contended_mask)
    } else {
        NonblockingCrossShardResult::Done
    }
}

#[inline]
fn try_with_lru_shard_with_scratch<R>(
    shard_id: usize,
    f: impl FnOnce(&mut DynamicLruShard, &mut [LruNode], &mut [u32], &mut ShardDrainScratch) -> R,
) -> Option<R> {
    let run = || {
        if shard_id == 0 || shard_id >= MAX_LRU_SHARDS {
            let mut g = GLOBAL_LRU_SHARD0.0.try_lock()?;
            record_lru_list_lock_acquisition();
            let g = &mut *g;
            let out = f(
                &mut g.shard,
                &mut g.static_nodes,
                &mut g.static_buckets,
                &mut g.drain_scratch,
            );
            if g.shard.initialized {
                let buckets_len = g.shard.buckets_len(&g.static_buckets);
                note_shard_capacity(0, g.shard.free_nodes, buckets_len);
            }
            note_shard_residency(
                0,
                g.shard.tracked_nodes() > 0 || g.shard.resident_anon > 0,
                g.shard.inactive_nodes,
            );
            Some(out)
        } else {
            let mut g = GLOBAL_LRU_EXTRA_SHARDS[shard_id - 1].0.try_lock()?;
            record_lru_list_lock_acquisition();
            let g = &mut *g;
            let out = f(&mut g.shard, &mut [], &mut [], &mut g.drain_scratch);
            if g.shard.initialized {
                let buckets_len = g.shard.buckets_len(&[]);
                note_shard_capacity(shard_id, g.shard.free_nodes, buckets_len);
            }
            note_shard_residency(
                shard_id,
                g.shard.tracked_nodes() > 0 || g.shard.resident_anon > 0,
                g.shard.inactive_nodes,
            );
            Some(out)
        }
    };
    #[cfg(feature = "host_harness")]
    {
        run()
    }
    #[cfg(not(feature = "host_harness"))]
    {
        x86_64::instructions::interrupts::without_interrupts(run)
    }
}

#[inline]
fn try_with_lru_shard<R>(
    shard_id: usize,
    f: impl FnOnce(&mut DynamicLruShard, &mut [LruNode], &mut [u32]) -> R,
) -> Option<R> {
    try_with_lru_shard_with_scratch(shard_id, |shard, static_nodes, static_buckets, _| {
        f(shard, static_nodes, static_buckets)
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PagevecOp {
    Insert {
        phys_aligned: u64,
        kind: LruPageKind,
        is_huge_2m: bool,
        active_hint: bool,
        /// Accesses observed while pending BEFORE `active_hint` was asserted
        /// (saturating at 3). Applied against the committed node state before
        /// any `active_hint` promotion so Inactive->Active promotions clear
        /// `referenced` identically to sequential execution while preserving
        /// accesses on already-Active nodes.
        pre_access: u8,
        /// Accesses observed while pending AFTER `active_hint` was asserted
        /// (saturating at 1).
        post_access: u8,
        /// When `true`, reset an existing shard node's list & reference bit
        /// (fresh page or frame recycled after a coalesced local `Remove`).
        /// When `false`, preserve existing `Active` placement & reference bit.
        reset_existing: bool,
        /// Net resident anonymous base-page delta committed atomically under
        /// the shard lock when this pagevec entry flushes (or spills on OOM).
        anon_delta: i32,
    },
    Remove {
        phys_aligned: u64,
        /// Net resident anonymous base-page delta committed atomically under
        /// the shard lock when this pagevec entry flushes.
        anon_delta: i32,
    },
}

impl PagevecOp {
    const fn empty() -> Self {
        Self::Remove {
            phys_aligned: 0,
            anon_delta: 0,
        }
    }

    #[inline]
    fn phys_aligned(&self) -> u64 {
        match *self {
            Self::Insert { phys_aligned, .. } | Self::Remove { phys_aligned, .. } => phys_aligned,
        }
    }

    #[inline]
    fn anon_delta(&self) -> i32 {
        match *self {
            Self::Insert { anon_delta, .. } | Self::Remove { anon_delta, .. } => anon_delta,
        }
    }

    #[inline]
    fn is_huge_2m(&self) -> bool {
        matches!(
            *self,
            Self::Insert {
                is_huge_2m: true,
                ..
            }
        )
    }

    #[inline]
    fn is_remove(&self) -> bool {
        matches!(*self, Self::Remove { .. })
    }

    #[inline]
    fn is_reset_existing(&self) -> bool {
        matches!(
            *self,
            Self::Insert {
                reset_existing: true,
                ..
            }
        )
    }
}

/// Global monotonic sequence counter stamped onto every queued or promoted
/// pagevec entry so multi-CPU drains commit operations in exact global MRU
/// order rather than fixed CPU-index order.
static PAGEVEC_SEQ: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_pagevec_seq() -> u64 {
    // lint-fetch-add: allow (monotonic u64 sequence counter, never wraps in practice)
    PAGEVEC_SEQ.fetch_add(1, Ordering::AcqRel)
}

struct LruPagevec {
    len: usize,
    entries: [PagevecOp; LRU_PAGEVEC_CAP],
    seqs: [u64; LRU_PAGEVEC_CAP],
    /// Monotonic sequence stamped when a `Remove -> Insert` (`reset_existing`)
    /// recycle was originally coalesced (`0` if not a reset). Preserved
    /// unchanged across subsequent MRU touch/promotion moves so concurrent
    /// accesses cannot make an older recycle look like a newer removal.
    reset_seqs: [u64; LRU_PAGEVEC_CAP],
    /// Monotonic sequence stamped when this entry's `LruPageKind` was set or
    /// changed. Preserved unchanged across pure MRU touch/promotion moves
    /// (`lru_mark_accessed`) so an older remote `File` insert touched while
    /// contended never looks like a newer competing `File` insert to a
    /// `File -> Anon` transition.
    kind_seqs: [u64; LRU_PAGEVEC_CAP],
}

impl LruPagevec {
    const fn new() -> Self {
        Self {
            len: 0,
            entries: [PagevecOp::empty(); LRU_PAGEVEC_CAP],
            seqs: [0; LRU_PAGEVEC_CAP],
            reset_seqs: [0; LRU_PAGEVEC_CAP],
            kind_seqs: [0; LRU_PAGEVEC_CAP],
        }
    }

    #[cfg(test)]
    #[inline]
    fn push(&mut self, op: PagevecOp) {
        self.push_on_cpu(current_lru_cpu_id(), op, None);
    }

    #[inline]
    fn push_on_cpu(&mut self, slot_cpu: usize, op: PagevecOp, ignore_watch: Option<usize>) {
        let idx = self.len;
        let seq = if op.is_remove() || op.is_reset_existing() {
            // Publish exact in-flight PFN on this slot's dedicated per-CPU
            // word (protected by `PER_CPU_PAGEVECS[slot_cpu].pv`, so zero
            // overflow or contention is possible) across `next_pagevec_seq()`,
            // then notify active exact-PFN trackers strictly AFTER `PAGEVEC_SEQ`
            // advances and BEFORE clearing the in-flight bit.
            let phys_aligned = op.phys_aligned();
            let marker = (phys_aligned >> 12) | REMOVE_INFLIGHT_ACTIVE_BIT;
            let cpu_bit = 1u64 << slot_cpu;
            PUSH_INFLIGHT_PFNS[slot_cpu].store(marker, Ordering::Release);
            PUSH_INFLIGHT_ACTIVE_MASK.fetch_or(cpu_bit, Ordering::Release);
            core::sync::atomic::fence(Ordering::SeqCst);
            let s = next_pagevec_seq();
            notify_remove_watchers(phys_aligned, s, ignore_watch);
            PUSH_INFLIGHT_ACTIVE_MASK.fetch_and(!cpu_bit, Ordering::Release);
            PUSH_INFLIGHT_PFNS[slot_cpu].store(0, Ordering::Release);
            s
        } else {
            next_pagevec_seq()
        };
        self.entries[idx] = op;
        self.seqs[idx] = seq;
        self.reset_seqs[idx] = if op.is_reset_existing() { seq } else { 0 };
        self.kind_seqs[idx] = seq;
        self.len = idx + 1;
    }

    #[inline]
    fn push_with_meta(&mut self, op: PagevecOp, reset_seq: u64, kind_seq: Option<u64>) {
        let idx = self.len;
        let seq = next_pagevec_seq();
        self.entries[idx] = op;
        self.seqs[idx] = seq;
        self.reset_seqs[idx] = if op.is_reset_existing() { reset_seq } else { 0 };
        self.kind_seqs[idx] = kind_seq.unwrap_or(seq);
        self.len = idx + 1;
    }

    #[inline]
    fn head_seq(&self) -> u64 {
        if self.len > 0 {
            self.seqs[0]
        } else {
            u64::MAX
        }
    }

    fn find_idx(&self, phys_aligned: u64) -> Option<usize> {
        for i in 0..self.len {
            if self.entries[i].phys_aligned() == phys_aligned {
                return Some(i);
            }
        }
        None
    }

    fn find_idx_or_huge_head(&self, phys_aligned: u64) -> Option<usize> {
        let exact = self.find_idx(phys_aligned);
        if let Some(i) = exact {
            if !self.entries[i].is_remove() {
                return Some(i);
            }
        }
        let huge_head = phys_aligned & !0x1f_ffff;
        if huge_head != phys_aligned {
            if let Some(hi) = self.find_idx(huge_head) {
                let entry = self.entries[hi];
                if entry.is_huge_2m() {
                    return Some(hi);
                }
                if exact.is_none()
                    && (entry.is_remove() || entry.is_reset_existing())
                    && has_huge_2m_for_head(huge_head)
                {
                    return Some(hi);
                }
            }
        }
        exact
    }

    fn remove_at(&mut self, idx: usize) {
        if idx >= self.len {
            return;
        }
        for i in idx + 1..self.len {
            self.entries[i - 1] = self.entries[i];
            self.seqs[i - 1] = self.seqs[i];
            self.reset_seqs[i - 1] = self.reset_seqs[i];
            self.kind_seqs[i - 1] = self.kind_seqs[i];
        }
        self.len -= 1;
        self.entries[self.len] = PagevecOp::empty();
        self.seqs[self.len] = 0;
        self.reset_seqs[self.len] = 0;
        self.kind_seqs[self.len] = 0;
    }

    /// Restore an entry that `coalesce_at(orig_idx, ...)` moved to the tail
    /// back to its exact pre-coalesce index, value, and monotonic
    /// `seq`/`reset_seq`/`kind_seq`, keeping every other buffered entry and
    /// sequence number intact.
    fn restore_moved_at(
        &mut self,
        orig_idx: usize,
        orig_op: PagevecOp,
        orig_seq: u64,
        orig_reset_seq: u64,
        orig_kind_seq: u64,
    ) {
        if self.len == 0 || orig_idx >= self.len {
            return;
        }
        let tail = self.len - 1;
        for i in (orig_idx..tail).rev() {
            self.entries[i + 1] = self.entries[i];
            self.seqs[i + 1] = self.seqs[i];
            self.reset_seqs[i + 1] = self.reset_seqs[i];
            self.kind_seqs[i + 1] = self.kind_seqs[i];
        }
        self.entries[orig_idx] = orig_op;
        self.seqs[orig_idx] = orig_seq;
        self.reset_seqs[orig_idx] = orig_reset_seq;
        self.kind_seqs[orig_idx] = orig_kind_seq;
    }

    /// Update a pending 4 KiB `Insert`'s `LruPageKind` in place and refresh
    /// its MRU tail position, sequence number, and `kind_seq` when shard
    /// growth is blocked.
    fn update_kind_and_touch_at(&mut self, idx: usize, new_kind: LruPageKind) -> bool {
        if idx >= self.len {
            return false;
        }
        if let PagevecOp::Insert {
            kind: ref mut old_kind,
            is_huge_2m: false,
            ..
        } = self.entries[idx]
        {
            if *old_kind == new_kind {
                return false;
            }
            *old_kind = new_kind;
            let updated = self.entries[idx];
            let old_reset_seq = self.reset_seqs[idx];
            self.remove_at(idx);
            self.push_with_meta(updated, old_reset_seq, None);
            return true;
        }
        false
    }

    fn coalesce_at_on_cpu(
        &mut self,
        slot_cpu: usize,
        idx: usize,
        new_op: PagevecOp,
        ignore_watch: Option<usize>,
    ) {
        let combined_delta = self.entries[idx]
            .anon_delta()
            .saturating_add(new_op.anon_delta());
        match (self.entries[idx], new_op) {
            (
                PagevecOp::Remove { .. },
                PagevecOp::Insert {
                    phys_aligned,
                    kind,
                    is_huge_2m,
                    active_hint,
                    pre_access,
                    post_access,
                    ..
                },
            ) => {
                // Coalescing Remove -> Insert must reset any stale Active/referenced
                // state still committed in the shard AND move the recycled frame
                // to the tail of the pagevec so it flushes AFTER older queued
                // pages (MRU order, not oldest eviction candidate).
                let merged = PagevecOp::Insert {
                    phys_aligned,
                    kind,
                    is_huge_2m,
                    active_hint,
                    pre_access,
                    post_access,
                    reset_existing: true,
                    anon_delta: combined_delta,
                };
                self.remove_at(idx);
                self.push_on_cpu(slot_cpu, merged, ignore_watch);
            }
            (
                PagevecOp::Insert {
                    kind: old_kind,
                    is_huge_2m: old_huge,
                    active_hint: old_active,
                    pre_access: old_pre,
                    post_access: old_post,
                    reset_existing: old_reset,
                    ..
                },
                PagevecOp::Insert {
                    phys_aligned,
                    kind: new_kind,
                    is_huge_2m: new_huge,
                    active_hint: new_active,
                    pre_access: new_pre,
                    post_access: new_post,
                    reset_existing: false,
                    ..
                },
            ) => {
                let is_huge_2m = old_huge || new_huge;
                let kind = if old_huge && !new_huge {
                    old_kind
                } else {
                    new_kind
                };
                let active_hint = old_active || new_active;
                let (pre_access, post_access) = if old_active {
                    (
                        old_pre,
                        old_post
                            .saturating_add(new_pre)
                            .saturating_add(new_post)
                            .min(1),
                    )
                } else if new_active {
                    (old_pre.saturating_add(new_pre).min(3), new_post.min(1))
                } else {
                    (
                        old_pre.saturating_add(new_pre).min(3),
                        old_post.saturating_add(new_post).min(1),
                    )
                };
                let merged = PagevecOp::Insert {
                    phys_aligned,
                    kind,
                    is_huge_2m,
                    active_hint,
                    pre_access,
                    post_access,
                    reset_existing: old_reset,
                    anon_delta: combined_delta,
                };
                let was_already_active = old_active || old_pre >= 2;
                let promoted_or_upgraded = (new_active && !was_already_active)
                    || (new_huge && !old_huge)
                    || new_pre > 0
                    || new_post > 0
                    || kind != old_kind;
                if promoted_or_upgraded {
                    let old_reset_seq = self.reset_seqs[idx];
                    let keep_kind_seq = if kind == old_kind {
                        Some(self.kind_seqs[idx])
                    } else {
                        None
                    };
                    self.remove_at(idx);
                    self.push_with_meta(merged, old_reset_seq, keep_kind_seq);
                } else {
                    self.entries[idx] = merged;
                }
            }
            (
                _,
                PagevecOp::Insert {
                    phys_aligned,
                    kind,
                    is_huge_2m,
                    active_hint,
                    pre_access,
                    post_access,
                    reset_existing: true,
                    ..
                },
            ) => {
                let replacement = PagevecOp::Insert {
                    phys_aligned,
                    kind,
                    is_huge_2m,
                    active_hint,
                    pre_access,
                    post_access,
                    reset_existing: true,
                    anon_delta: combined_delta,
                };
                self.remove_at(idx);
                self.push_on_cpu(slot_cpu, replacement, ignore_watch);
            }
            (_, PagevecOp::Remove { phys_aligned, .. }) => {
                // Move the coalesced Remove to the tail with a fresh monotonic
                // `seq` so it flushes AFTER older queued entries on all CPUs
                // and allows concurrent `lru_track_page` callers to distinguish
                // a newer removal (`seq >= start_seq`) from an older one.
                self.remove_at(idx);
                self.push_on_cpu(
                    slot_cpu,
                    PagevecOp::Remove {
                        phys_aligned,
                        anon_delta: combined_delta,
                    },
                    ignore_watch,
                );
            }
        }
    }
}

/// Compact spinlock with Acquire/Release ordering plus bitmask-tracked raw
/// lock/unlock primitives so multi-CPU pagevec drains hold an 8-byte `u64`
/// mask guard on the kernel stack instead of a 1,024-byte
/// `[Option<spin::MutexGuard>; MAX_CPUS]` array.
struct PagevecSlotLock<T> {
    locked: AtomicBool,
    data: core::cell::UnsafeCell<T>,
}

unsafe impl<T: Send> Send for PagevecSlotLock<T> {}
unsafe impl<T: Send> Sync for PagevecSlotLock<T> {}

struct PagevecSlotGuard<'a, T> {
    lock: &'a PagevecSlotLock<T>,
}

impl<T> core::ops::Deref for PagevecSlotGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: `PagevecSlotGuard` proves exclusive ownership of `self.lock`.
        unsafe { &*self.lock.data.get() }
    }
}

impl<T> core::ops::DerefMut for PagevecSlotGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: `PagevecSlotGuard` proves exclusive ownership of `self.lock`.
        unsafe { &mut *self.lock.data.get() }
    }
}

impl<T> Drop for PagevecSlotGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        self.lock.locked.store(false, Ordering::Release);
    }
}

impl<T> PagevecSlotLock<T> {
    const fn new(val: T) -> Self {
        Self {
            locked: AtomicBool::new(false),
            data: core::cell::UnsafeCell::new(val),
        }
    }

    #[inline]
    fn try_lock_raw(&self) -> bool {
        self.locked
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
    }

    #[inline]
    fn lock_raw(&self) {
        while !self.try_lock_raw() {
            while self.locked.load(Ordering::Relaxed) {
                core::hint::spin_loop();
            }
        }
    }

    /// SAFETY: Caller must currently own this lock and hold no active `&T` / `&mut T`.
    #[inline]
    unsafe fn unlock_raw(&self) {
        self.locked.store(false, Ordering::Release);
    }

    #[inline]
    fn as_mut_ptr(&self) -> *mut T {
        self.data.get()
    }

    #[inline]
    fn lock(&self) -> PagevecSlotGuard<'_, T> {
        self.lock_raw();
        PagevecSlotGuard { lock: self }
    }

    #[inline]
    fn try_lock(&self) -> Option<PagevecSlotGuard<'_, T>> {
        if self.try_lock_raw() {
            Some(PagevecSlotGuard { lock: self })
        } else {
            None
        }
    }
}

const _: () = assert!(cpu_local::MAX_CPUS <= 64);
const ALL_CPUS_MASK: u64 = if cpu_local::MAX_CPUS >= 64 {
    u64::MAX
} else {
    (1u64 << cpu_local::MAX_CPUS) - 1
};

/// 8-byte RAII guard for a bitmask of locked `PER_CPU_PAGEVECS[c].flush_lock`
/// slots, unlocking in strictly descending CPU order on drop.
struct FlushMaskGuard(u64);

impl FlushMaskGuard {
    #[inline]
    const fn empty() -> Self {
        Self(0)
    }

    #[inline]
    fn lock_mask(mask: u64) -> Self {
        let mut g = Self(0);
        let mut m = mask;
        while m != 0 {
            let c = m.trailing_zeros() as usize;
            m &= m - 1;
            PER_CPU_PAGEVECS[c].flush_lock.lock_raw();
            g.0 |= 1u64 << c;
        }
        g
    }

    #[inline]
    fn try_lock_cpu(&mut self, c: usize) -> bool {
        debug_assert!((self.0 & (1u64 << c)) == 0);
        if PER_CPU_PAGEVECS[c].flush_lock.try_lock_raw() {
            self.0 |= 1u64 << c;
            true
        } else {
            false
        }
    }

    #[inline]
    fn unlock_cpu(&mut self, c: usize) {
        let bit = 1u64 << c;
        if (self.0 & bit) != 0 {
            self.0 &= !bit;
            // SAFETY: bit was set in `self.0`, so this guard owns `flush_lock[c]`.
            unsafe {
                PER_CPU_PAGEVECS[c].flush_lock.unlock_raw();
            }
        }
    }
}

impl Drop for FlushMaskGuard {
    fn drop(&mut self) {
        let mut m = self.0;
        self.0 = 0;
        while m != 0 {
            let c = 63 - (m.leading_zeros() as usize);
            m &= !(1u64 << c);
            // SAFETY: every bit in `self.0` was locked exclusively by this guard.
            unsafe {
                PER_CPU_PAGEVECS[c].flush_lock.unlock_raw();
            }
        }
    }
}

/// 8-byte RAII guard for a bitmask of locked `PER_CPU_PAGEVECS[c].pv` slots,
/// unlocking in strictly descending CPU order on drop.
struct PvMaskGuard(u64);

impl PvMaskGuard {
    #[inline]
    const fn empty() -> Self {
        Self(0)
    }

    #[inline]
    fn lock_mask(mask: u64) -> Self {
        let mut g = Self(0);
        let mut m = mask;
        while m != 0 {
            let c = m.trailing_zeros() as usize;
            m &= m - 1;
            PER_CPU_PAGEVECS[c].pv.lock_raw();
            g.0 |= 1u64 << c;
        }
        g
    }

    #[inline]
    fn try_lock_cpu(&mut self, c: usize) -> bool {
        debug_assert!((self.0 & (1u64 << c)) == 0);
        if PER_CPU_PAGEVECS[c].pv.try_lock_raw() {
            self.0 |= 1u64 << c;
            true
        } else {
            false
        }
    }

    #[inline]
    fn get(&self, c: usize) -> &LruPagevec {
        assert!(
            c < cpu_local::MAX_CPUS && (self.0 & (1u64 << c)) != 0,
            "pagevec not locked"
        );
        // SAFETY: `self` owns `PER_CPU_PAGEVECS[c].pv` and `&self` prevents `&mut`.
        unsafe { &*PER_CPU_PAGEVECS[c].pv.as_mut_ptr() }
    }

    #[inline]
    fn get_mut(&mut self, c: usize) -> &mut LruPagevec {
        assert!(
            c < cpu_local::MAX_CPUS && (self.0 & (1u64 << c)) != 0,
            "pagevec not locked"
        );
        // SAFETY: `self` owns `PER_CPU_PAGEVECS[c].pv` and `&mut self` is exclusive.
        unsafe { &mut *PER_CPU_PAGEVECS[c].pv.as_mut_ptr() }
    }
}

impl Drop for PvMaskGuard {
    fn drop(&mut self) {
        let mut m = self.0;
        self.0 = 0;
        while m != 0 {
            let c = 63 - (m.leading_zeros() as usize);
            m &= !(1u64 << c);
            // SAFETY: every bit in `self.0` was locked exclusively by this guard.
            unsafe {
                PER_CPU_PAGEVECS[c].pv.unlock_raw();
            }
        }
    }
}

/// 8-byte RAII guard for a bitmask of locked `PER_CPU_PAGEVECS[c].inflight_buf`
/// slots, unlocking in strictly descending CPU order on drop.
struct InflightMaskGuard(u64);

impl InflightMaskGuard {
    #[inline]
    fn lock_mask(mask: u64) -> Self {
        let mut g = Self(0);
        let mut m = mask;
        while m != 0 {
            let c = m.trailing_zeros() as usize;
            m &= m - 1;
            PER_CPU_PAGEVECS[c].inflight_buf.lock_raw();
            g.0 |= 1u64 << c;
        }
        g
    }

    #[inline]
    fn get(&self, c: usize) -> &LruPagevec {
        assert!(
            c < cpu_local::MAX_CPUS && (self.0 & (1u64 << c)) != 0,
            "pagevec not locked"
        );
        // SAFETY: `self` owns `PER_CPU_PAGEVECS[c].inflight_buf`.
        unsafe { &*PER_CPU_PAGEVECS[c].inflight_buf.as_mut_ptr() }
    }
}

impl Drop for InflightMaskGuard {
    fn drop(&mut self) {
        let mut m = self.0;
        self.0 = 0;
        while m != 0 {
            let c = 63 - (m.leading_zeros() as usize);
            m &= !(1u64 << c);
            // SAFETY: every bit in `self.0` was locked exclusively by this guard.
            unsafe {
                PER_CPU_PAGEVECS[c].inflight_buf.unlock_raw();
            }
        }
    }
}

#[repr(align(64))]
struct PerCpuPagevecSlot {
    /// Serializes draining this CPU's pagevec so detached batches always commit
    /// to the target shard(s) before conflicting cross-CPU operations proceed.
    /// Lock order: `flush_lock` -> `inflight_buf` -> `pv` (released before shard lock) -> shard lock.
    flush_lock: PagevecSlotLock<()>,
    /// Detached staging buffer owned exclusively by the holder of `flush_lock`.
    /// Lets `drain_pagevecs_merged_up_to` detach all `<= limit_seq` entries in
    /// one atomic `pv` critical section without stack blowup or re-locking `pv`.
    inflight_buf: PagevecSlotLock<LruPagevec>,
    pv: PagevecSlotLock<LruPagevec>,
    /// Combined pending Bloom (`add_bloom | remove_bloom`) updated in a single
    /// atomic word so `Insert <-> Remove` coalescing never produces a transient
    /// zero for concurrent readers.
    any_bloom: AtomicU64,
    add_bloom: AtomicU64,
    remove_bloom: AtomicU64,
    inflight_add_bloom: AtomicU64,
    inflight_remove_bloom: AtomicU64,
    pending_shards: AtomicU32,
    inflight_shards: AtomicU32,
    /// Sequence number of `pv.entries[0]` (`u64::MAX` when empty), published
    /// under `pv` lock so multi-CPU drains process entries in global MRU order.
    head_seq: AtomicU64,
    /// Non-zero `(phys_aligned | kind_bits | 1)` published while this CPU holds
    /// `pv` inside `lru_track_page`'s Dekker check for a fresh insert, cleared
    /// strictly after dropping `pv` so concurrent same-frame `lru_track_page`
    /// callers break symmetry deterministically (lower `cpu_id` wins).
    track_dekker_key: AtomicU64,
}

impl PerCpuPagevecSlot {
    const fn new() -> Self {
        Self {
            flush_lock: PagevecSlotLock::new(()),
            inflight_buf: PagevecSlotLock::new(LruPagevec::new()),
            pv: PagevecSlotLock::new(LruPagevec::new()),
            any_bloom: AtomicU64::new(0),
            add_bloom: AtomicU64::new(0),
            remove_bloom: AtomicU64::new(0),
            inflight_add_bloom: AtomicU64::new(0),
            inflight_remove_bloom: AtomicU64::new(0),
            pending_shards: AtomicU32::new(0),
            inflight_shards: AtomicU32::new(0),
            head_seq: AtomicU64::new(u64::MAX),
            track_dekker_key: AtomicU64::new(0),
        }
    }
}

static PER_CPU_PAGEVECS: [PerCpuPagevecSlot; cpu_local::MAX_CPUS] =
    [const { PerCpuPagevecSlot::new() }; cpu_local::MAX_CPUS];
static PENDING_ANY_CPUS: AtomicU64 = AtomicU64::new(0);
static PENDING_ADD_CPUS: AtomicU64 = AtomicU64::new(0);
static PENDING_REMOVE_CPUS: AtomicU64 = AtomicU64::new(0);
static INFLIGHT_ADD_CPUS: AtomicU64 = AtomicU64::new(0);
static INFLIGHT_REMOVE_CPUS: AtomicU64 = AtomicU64::new(0);
/// Per-2 MiB-bucket exact counts of live 2 MiB huge-page nodes committed across
/// all NUMA shards, paired with per-CPU pending/in-flight huge-page bitmasks so
/// 4 KiB subpage `Remove` lookups stay on the zero-lock local path unless a
/// covering 2 MiB huge page is actively tracked for that address bucket.
const HUGE_2M_TRACK_BUCKETS: usize = 256;
static LIVE_HUGE_2M_BUCKETS: [AtomicU32; HUGE_2M_TRACK_BUCKETS] =
    [const { AtomicU32::new(0) }; HUGE_2M_TRACK_BUCKETS];
static PENDING_HUGE_2M_CPUS: AtomicU64 = AtomicU64::new(0);
static INFLIGHT_HUGE_2M_CPUS: AtomicU64 = AtomicU64::new(0);
/// Exact-PFN active-tracker watch table & lock-free in-flight removal guards.
///
/// Replaces fixed-size per-bucket removal rings (which could overflow under
/// bursts of unrelated same-bucket removals or stall on mid-write slots) with
/// direct exact-PFN watcher notification (`TRACK_WATCH_PFNS`) paired via
/// `SeqCst` Dekker fences against exact-PFN in-flight guards:
/// - `PUSH_INFLIGHT_PFNS`: 1 dedicated slot per `PerCpuPagevecSlot` (held only
///   under `slot.pv`, so overflow is impossible) covering `LruPagevec::push`.
/// - `BATCH_REMOVE_GROUPS`: one word of opportunistic slots and one word
///   reserved for IRQ-masked, CPU-local removal. Neither path waits for a slot.
const REMOVE_INFLIGHT_ACTIVE_BIT: u64 = 1u64 << 63;
const BATCH_REMOVE_CHUNK_MAX: usize = 8;
const SHARED_REMOVE_WORD: usize = 0;
const CPU_REMOVE_WORD: usize = 1;
const BATCH_REMOVE_GROUP_WORDS: usize = 2;
const BATCH_REMOVE_GROUP_COUNT: usize = BATCH_REMOVE_GROUP_WORDS * 64;

const TRACK_WATCH_WORDS: usize = 8;
const TRACK_WATCH_SLOTS: usize = TRACK_WATCH_WORDS * 64; // 512 slots (8x MAX_CPUS)
const TRACK_WATCH_ACTIVE_BIT: u64 = 1u64 << 63;

#[repr(align(64))]
struct AlignedWatchMasks {
    words: [AtomicU64; TRACK_WATCH_WORDS],
}

impl AlignedWatchMasks {
    const fn new() -> Self {
        Self {
            words: [const { AtomicU64::new(0) }; TRACK_WATCH_WORDS],
        }
    }
}

struct TrackWatchState {
    active: bool,
    pfn: u64,
    max_rem_seq: u64,
    max_file_seq: u64,
}

impl TrackWatchState {
    const fn new() -> Self {
        Self {
            active: false,
            pfn: 0,
            max_rem_seq: 0,
            max_file_seq: 0,
        }
    }
}

/// Leaf-locked watch slot paired with lock-free atomic filters:
/// - `pfn_hint`: `(pfn | TRACK_WATCH_ACTIVE_BIT)` so non-matching removals or
///   `File` commits skip without touching `lock`.
/// - `max_rem_seq`: monotonic maximum removal tag (`0` = none, `op_seq + 1`
///   for queued removals/recycles, `u64::MAX` for direct/synchronous removals).
/// - `max_file_seq`: monotonic maximum committed `File` tag (`kind_seq + 1` or
///   `u64::MAX`), so a concurrent `File` commit permanently supersedes any
///   in-flight `Anon` tracker across its entire lifetime (even across retries
///   after `track_dekker_key` is cleared and `File` drains to the shard).
struct TrackWatchSlot {
    lock: Mutex<TrackWatchState>,
    pfn_hint: AtomicU64,
    max_rem_seq: AtomicU64,
    max_file_seq: AtomicU64,
}

impl TrackWatchSlot {
    const fn new() -> Self {
        Self {
            lock: Mutex::new(TrackWatchState::new()),
            pfn_hint: AtomicU64::new(0),
            max_rem_seq: AtomicU64::new(0),
            max_file_seq: AtomicU64::new(0),
        }
    }
}

static TRACK_WATCH_ACTIVE_MASK: AlignedWatchMasks = AlignedWatchMasks::new();
static TRACK_WATCH_SLOTS_ARR: [TrackWatchSlot; TRACK_WATCH_SLOTS] =
    [const { TrackWatchSlot::new() }; TRACK_WATCH_SLOTS];

static PUSH_INFLIGHT_ACTIVE_MASK: AtomicU64 = AtomicU64::new(0);
static PUSH_INFLIGHT_PFNS: [AtomicU64; cpu_local::MAX_CPUS] =
    [const { AtomicU64::new(0) }; cpu_local::MAX_CPUS];

struct BatchRemoveGroup {
    bloom: AtomicU64,
    pfns: [AtomicU64; BATCH_REMOVE_CHUNK_MAX],
}

impl BatchRemoveGroup {
    const fn new() -> Self {
        Self {
            bloom: AtomicU64::new(0),
            pfns: [const { AtomicU64::new(0) }; BATCH_REMOVE_CHUNK_MAX],
        }
    }
}

static BATCH_REMOVE_CLAIMED_MASK: [AtomicU64; BATCH_REMOVE_GROUP_WORDS] =
    [const { AtomicU64::new(0) }; BATCH_REMOVE_GROUP_WORDS];
static BATCH_REMOVE_ACTIVE_MASK: [AtomicU64; BATCH_REMOVE_GROUP_WORDS] =
    [const { AtomicU64::new(0) }; BATCH_REMOVE_GROUP_WORDS];
static BATCH_REMOVE_GROUPS: [BatchRemoveGroup; BATCH_REMOVE_GROUP_COUNT] =
    [const { BatchRemoveGroup::new() }; BATCH_REMOVE_GROUP_COUNT];

/// RAII exact-PFN watch registration for `lru_track_page_with_hooks`.
/// Immune to unrelated removals of any volume, older-removal registration
/// races, and generation-wrap ABA.
struct TrackWatchGuard {
    slot: usize,
}

impl TrackWatchGuard {
    #[inline]
    fn new(phys_aligned: u64, cpu_id: usize) -> Option<Self> {
        let target_pfn = phys_aligned >> 12;
        let hint = target_pfn | TRACK_WATCH_ACTIVE_BIT;
        let start = (cpu_id * 8) % TRACK_WATCH_SLOTS;
        for _ in 0..16 {
            for offset in 0..TRACK_WATCH_SLOTS {
                let slot_idx = (start + offset) % TRACK_WATCH_SLOTS;
                let slot = &TRACK_WATCH_SLOTS_ARR[slot_idx];
                if slot.pfn_hint.load(Ordering::Relaxed) != 0 {
                    continue;
                }
                let claim = || -> bool {
                    let Some(mut st) = slot.lock.try_lock() else {
                        return false;
                    };
                    if st.active {
                        return false;
                    }
                    st.active = true;
                    st.pfn = target_pfn;
                    st.max_rem_seq = 0;
                    st.max_file_seq = 0;
                    slot.max_rem_seq.store(0, Ordering::Release);
                    slot.max_file_seq.store(0, Ordering::Release);
                    slot.pfn_hint.store(hint, Ordering::Release);
                    TRACK_WATCH_ACTIVE_MASK.words[slot_idx >> 6]
                        .fetch_or(1u64 << (slot_idx & 63), Ordering::Release);
                    true
                };
                #[cfg(feature = "host_harness")]
                let claimed = claim();
                #[cfg(not(feature = "host_harness"))]
                let claimed = x86_64::instructions::interrupts::without_interrupts(claim);
                if claimed {
                    core::sync::atomic::fence(Ordering::SeqCst);
                    return Some(Self { slot: slot_idx });
                }
            }
            core::hint::spin_loop();
        }
        None
    }

    #[inline]
    fn was_superseded(&self, start_seq: u64, kind: LruPageKind) -> bool {
        let slot = &TRACK_WATCH_SLOTS_ARR[self.slot];
        if slot.max_rem_seq.load(Ordering::Acquire) > start_seq {
            return true;
        }
        kind != LruPageKind::File && slot.max_file_seq.load(Ordering::Acquire) > start_seq
    }
}

impl Drop for TrackWatchGuard {
    #[inline]
    fn drop(&mut self) {
        let slot_idx = self.slot;
        let slot = &TRACK_WATCH_SLOTS_ARR[slot_idx];
        TRACK_WATCH_ACTIVE_MASK.words[slot_idx >> 6]
            .fetch_and(!(1u64 << (slot_idx & 63)), Ordering::Release);
        let release = || {
            let mut st = slot.lock.lock();
            st.active = false;
            st.pfn = 0;
            st.max_rem_seq = 0;
            st.max_file_seq = 0;
            slot.pfn_hint.store(0, Ordering::Release);
            slot.max_rem_seq.store(0, Ordering::Release);
            slot.max_file_seq.store(0, Ordering::Release);
        };
        #[cfg(feature = "host_harness")]
        release();
        #[cfg(not(feature = "host_harness"))]
        x86_64::instructions::interrupts::without_interrupts(release);
    }
}

/// Notify every active `TrackWatchGuard` watching `phys_aligned` that a removal
/// or recycle with `op_seq` (`u64::MAX` for direct/synchronous removals) has
/// occurred. Fast path checks one cache line (`TRACK_WATCH_ACTIVE_MASK`) and
/// returns immediately when no tracker is active; non-matching PFNs skip via
/// `pfn_hint` without taking the per-slot leaf lock.
#[inline]
fn notify_remove_watchers(phys_aligned: u64, op_seq: u64, ignore_slot: Option<usize>) {
    let mut any = 0u64;
    let mut masks = [0u64; TRACK_WATCH_WORDS];
    for w in 0..TRACK_WATCH_WORDS {
        let m = TRACK_WATCH_ACTIVE_MASK.words[w].load(Ordering::Acquire);
        masks[w] = m;
        any |= m;
    }
    if any == 0 {
        return;
    }
    let target_pfn = phys_aligned >> 12;
    let want_hint = target_pfn | TRACK_WATCH_ACTIVE_BIT;
    let rem_tag = if op_seq == u64::MAX {
        u64::MAX
    } else {
        op_seq.saturating_add(1)
    };
    for (w, &mask_word) in masks.iter().enumerate() {
        let mut m = mask_word;
        while m != 0 {
            let bit = m.trailing_zeros() as usize;
            m &= m - 1;
            let slot_idx = (w << 6) | bit;
            if ignore_slot == Some(slot_idx) {
                continue;
            }
            let slot = &TRACK_WATCH_SLOTS_ARR[slot_idx];
            if slot.pfn_hint.load(Ordering::Acquire) != want_hint {
                continue;
            }
            let update = || {
                let mut st = slot.lock.lock();
                if st.active && st.pfn == target_pfn && rem_tag > st.max_rem_seq {
                    st.max_rem_seq = rem_tag;
                    slot.max_rem_seq.store(rem_tag, Ordering::Release);
                }
            };
            #[cfg(feature = "host_harness")]
            update();
            #[cfg(not(feature = "host_harness"))]
            x86_64::instructions::interrupts::without_interrupts(update);
        }
    }
}

/// Notify every active `TrackWatchGuard` watching `phys_aligned` that a
/// `LruPageKind::File` insert with `file_seq` (`u64::MAX` for direct shard
/// commits) has committed, permanently superseding any concurrent `Anon`
/// tracker (`start_seq <= file_seq`) even across Dekker retries and drains.
#[inline]
fn notify_file_watchers(phys_aligned: u64, file_seq: u64, ignore_slot: Option<usize>) {
    let mut any = 0u64;
    let mut masks = [0u64; TRACK_WATCH_WORDS];
    for w in 0..TRACK_WATCH_WORDS {
        let m = TRACK_WATCH_ACTIVE_MASK.words[w].load(Ordering::Acquire);
        masks[w] = m;
        any |= m;
    }
    if any == 0 {
        return;
    }
    let target_pfn = phys_aligned >> 12;
    let want_hint = target_pfn | TRACK_WATCH_ACTIVE_BIT;
    let file_tag = if file_seq == u64::MAX {
        u64::MAX
    } else {
        file_seq.saturating_add(1)
    };
    for (w, &mask_word) in masks.iter().enumerate() {
        let mut m = mask_word;
        while m != 0 {
            let bit = m.trailing_zeros() as usize;
            m &= m - 1;
            let slot_idx = (w << 6) | bit;
            if ignore_slot == Some(slot_idx) {
                continue;
            }
            let slot = &TRACK_WATCH_SLOTS_ARR[slot_idx];
            if slot.pfn_hint.load(Ordering::Acquire) != want_hint {
                continue;
            }
            let update = || {
                let mut st = slot.lock.lock();
                if st.active && st.pfn == target_pfn && file_tag > st.max_file_seq {
                    st.max_file_seq = file_tag;
                    slot.max_file_seq.store(file_tag, Ordering::Release);
                }
            };
            #[cfg(feature = "host_harness")]
            update();
            #[cfg(not(feature = "host_harness"))]
            x86_64::instructions::interrupts::without_interrupts(update);
        }
    }
}

/// Wait-free exact-PFN check for any active `LruPagevec::push` or
/// `BatchRemoveGuard` protecting `phys_aligned`. Never overflows and never
/// suppresses unrelated PFNs.
#[inline]
fn has_inflight_remove_guard_for(phys_aligned: u64, bbit: u64) -> bool {
    let want = (phys_aligned >> 12) | REMOVE_INFLIGHT_ACTIVE_BIT;
    let mut pm = PUSH_INFLIGHT_ACTIVE_MASK.load(Ordering::Acquire);
    while pm != 0 {
        let c = pm.trailing_zeros() as usize;
        pm &= pm - 1;
        if PUSH_INFLIGHT_PFNS[c].load(Ordering::Acquire) == want {
            return true;
        }
    }
    for w in 0..BATCH_REMOVE_GROUP_WORDS {
        let mut active = BATCH_REMOVE_ACTIVE_MASK[w].load(Ordering::Acquire);
        while active != 0 {
            let bit = active.trailing_zeros() as usize;
            active &= active - 1;
            let group = &BATCH_REMOVE_GROUPS[(w << 6) | bit];
            if (group.bloom.load(Ordering::Acquire) & bbit) == 0 {
                continue;
            }
            for slot in &group.pfns {
                if slot.load(Ordering::Acquire) == want {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
#[inline]
fn frame_remove_epoch_bucket(phys_aligned: u64) -> usize {
    let pfn = phys_aligned >> 12;
    let h = pfn.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 56) as usize
}
/// Per-shard bitmask serializing mandatory chunk/initial-bucket growth in
/// `flush_ops_for_shard` (always held inside `without_interrupts`) so a
/// multi-CPU drain stampede on the same shard consumes at most 1 pre-warmed
/// chunk/bucket table from `SHARED_RESERVE`.
static SHARD_GROWING_MASK: AtomicU32 = AtomicU32::new(0);

/// Publish before the pagevec drain and keep every PFN protected through the
/// direct shard commit. A descheduled IF=1 holder can tie up a shared slot,
/// but never a slot needed by a remover holding AS_PT_LOCK or RmapShard.
#[inline]
fn with_batch_removal<R>(remove_phys: &[u64], commit: impl FnOnce() -> R) -> R {
    if remove_phys.is_empty() {
        return commit();
    }
    assert!(remove_phys.len() <= BATCH_REMOVE_CHUNK_MAX);

    #[cfg(feature = "host_harness")]
    let irq_enabled = true;
    #[cfg(not(feature = "host_harness"))]
    let irq_enabled = x86_64::instructions::interrupts::are_enabled();

    if irq_enabled {
        if let Some(_guard) = BatchRemoveGuard::try_shared(remove_phys) {
            return commit();
        }
    }

    // Sample the CPU *after* masking IRQs. No removal path recurses while
    // publishing, draining or committing. The guard drops before IF restores.
    // As for rmap callers already at IF=0, drains skip blocking buddy growth
    // and optional large rehashes. Reserve refills only try-lock the buddy.
    let local = || {
        // Under `host_harness`, `current_lru_cpu_id()` maps all host OS threads
        // to CPU 0 without real hardware IRQ masking. Serialize access to the
        // CPU-local fallback slot across host threads so concurrent saturating
        // removers mirror bare-metal single-CPU IF=0 exclusivity instead of
        // colliding on bit 0.
        #[cfg(feature = "host_harness")]
        static HOSTED_CPU_LOCAL_REMOVE_LOCK: Mutex<()> = Mutex::new(());
        #[cfg(feature = "host_harness")]
        let _hosted_local = HOSTED_CPU_LOCAL_REMOVE_LOCK.lock();

        let _guard = BatchRemoveGuard::for_cpu(current_lru_cpu_id(), remove_phys);
        commit()
    };
    #[cfg(feature = "host_harness")]
    return local();
    #[cfg(not(feature = "host_harness"))]
    x86_64::instructions::interrupts::without_interrupts(local)
}

/// Notify exact-PFN watchers on entry and again before unpublishing on drop.
struct BatchRemoveGuard {
    group_idx: usize,
    len: usize,
    pfns_aligned: [u64; BATCH_REMOVE_CHUNK_MAX],
}

impl BatchRemoveGuard {
    /// Scan the 64-slot shared bank, retrying on a lost bit race while other
    /// shared slots remain free, and fall back to the CPU-local slot only when
    /// the shared bank is actually full.
    #[inline]
    fn try_shared(remove_phys: &[u64]) -> Option<Self> {
        let claimed = &BATCH_REMOVE_CLAIMED_MASK[SHARED_REMOVE_WORD];
        // Spread simultaneous claims across the word. Migration here is
        // harmless: the CPU is only a hint for choosing a shared slot.
        let start = current_lru_cpu_id() as u32;
        loop {
            let free = !claimed.load(Ordering::Relaxed);
            let offset = free.rotate_right(start).trailing_zeros();
            if offset == u64::BITS {
                return None;
            }
            let bit = ((start + offset) % u64::BITS) as usize;
            let mask = 1u64 << bit;
            if claimed.fetch_or(mask, Ordering::AcqRel) & mask == 0 {
                return Some(Self::publish(SHARED_REMOVE_WORD * 64 + bit, remove_phys));
            }
        }
    }

    #[inline]
    fn for_cpu(cpu: usize, remove_phys: &[u64]) -> Self {
        assert!(cpu < cpu_local::MAX_CPUS);
        let bit = 1u64 << cpu;
        let old = BATCH_REMOVE_CLAIMED_MASK[CPU_REMOVE_WORD].fetch_or(bit, Ordering::AcqRel);
        assert_eq!(old & bit, 0, "recursive CPU-local LRU removal");
        Self::publish(CPU_REMOVE_WORD * 64 + cpu, remove_phys)
    }

    #[inline]
    fn publish(group_idx: usize, remove_phys: &[u64]) -> Self {
        let len = remove_phys.len();
        let group = &BATCH_REMOVE_GROUPS[group_idx];
        let mut pfns_aligned = [0u64; BATCH_REMOVE_CHUNK_MAX];
        let mut bloom = 0u64;
        for i in 0..len {
            let phys_aligned = remove_phys[i] & !0xfff;
            pfns_aligned[i] = phys_aligned;
            bloom |= pagevec_bloom_bit(phys_aligned);
            group.pfns[i].store(
                (phys_aligned >> 12) | REMOVE_INFLIGHT_ACTIVE_BIT,
                Ordering::Release,
            );
        }
        group.bloom.store(bloom, Ordering::Release);
        BATCH_REMOVE_ACTIVE_MASK[group_idx >> 6]
            .fetch_or(1u64 << (group_idx & 63), Ordering::Release);
        core::sync::atomic::fence(Ordering::SeqCst);
        for &p in &pfns_aligned[..len] {
            notify_remove_watchers(p, u64::MAX, None);
        }
        Self {
            group_idx,
            len,
            pfns_aligned,
        }
    }
}

impl Drop for BatchRemoveGuard {
    #[inline]
    fn drop(&mut self) {
        core::sync::atomic::fence(Ordering::SeqCst);
        for &p in &self.pfns_aligned[..self.len] {
            notify_remove_watchers(p, u64::MAX, None);
        }
        let g = self.group_idx;
        let group = &BATCH_REMOVE_GROUPS[g];
        BATCH_REMOVE_ACTIVE_MASK[g >> 6].fetch_and(!(1u64 << (g & 63)), Ordering::Release);
        group.bloom.store(0, Ordering::Release);
        for i in 0..self.len {
            group.pfns[i].store(0, Ordering::Release);
        }
        BATCH_REMOVE_CLAIMED_MASK[g >> 6].fetch_and(!(1u64 << (g & 63)), Ordering::Release);
    }
}

#[inline]
fn huge_2m_bucket_idx(huge_head: u64) -> usize {
    let h = (huge_head >> 21).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 56) as usize
}

#[inline]
fn inc_live_huge_2m(huge_head: u64) {
    let idx = huge_2m_bucket_idx(huge_head & !0x1f_ffff);
    // lint-fetch-add: allow (per-bucket live 2 MiB huge-page count)
    LIVE_HUGE_2M_BUCKETS[idx].fetch_add(1, Ordering::Release);
}

#[inline]
fn dec_live_huge_2m(huge_head: u64) {
    let idx = huge_2m_bucket_idx(huge_head & !0x1f_ffff);
    let _ = LIVE_HUGE_2M_BUCKETS[idx].fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
        Some(cur.saturating_sub(1))
    });
}

#[inline]
fn has_huge_2m_for_head(huge_head: u64) -> bool {
    let bbit = pagevec_bloom_bit(huge_head);
    let mut pending = PENDING_HUGE_2M_CPUS.load(Ordering::Acquire);
    while pending != 0 {
        let c = pending.trailing_zeros() as usize;
        pending &= pending - 1;
        if (PER_CPU_PAGEVECS[c].add_bloom.load(Ordering::Acquire) & bbit) != 0 {
            return true;
        }
    }
    let mut inflight = INFLIGHT_HUGE_2M_CPUS.load(Ordering::Acquire);
    while inflight != 0 {
        let c = inflight.trailing_zeros() as usize;
        inflight &= inflight - 1;
        if (PER_CPU_PAGEVECS[c]
            .inflight_add_bloom
            .load(Ordering::Acquire)
            & bbit)
            != 0
        {
            return true;
        }
    }
    LIVE_HUGE_2M_BUCKETS[huge_2m_bucket_idx(huge_head)].load(Ordering::Acquire) != 0
}

#[inline]
fn with_cpu_pagevec<R>(
    cpu_id: usize,
    f: impl FnOnce(&mut LruPagevec, &PerCpuPagevecSlot) -> R,
) -> R {
    let slot = &PER_CPU_PAGEVECS[cpu_id];
    let run = || {
        let mut guard = slot.pv.lock();
        f(&mut guard, slot)
    };
    #[cfg(feature = "host_harness")]
    {
        run()
    }
    #[cfg(not(feature = "host_harness"))]
    {
        x86_64::instructions::interrupts::without_interrupts(run)
    }
}

#[inline]
fn try_with_cpu_pagevec<R>(
    cpu_id: usize,
    f: impl FnOnce(&mut LruPagevec, &PerCpuPagevecSlot) -> R,
) -> Option<R> {
    let slot = &PER_CPU_PAGEVECS[cpu_id];
    let run = || {
        let mut guard = slot.pv.try_lock()?;
        Some(f(&mut guard, slot))
    };
    #[cfg(feature = "host_harness")]
    {
        run()
    }
    #[cfg(not(feature = "host_harness"))]
    {
        x86_64::instructions::interrupts::without_interrupts(run)
    }
}

#[inline]
fn mark_slot_pending_locked(
    cpu_id: usize,
    slot: &PerCpuPagevecSlot,
    pv: &LruPagevec,
    op: PagevecOp,
) {
    slot.head_seq.store(pv.head_seq(), Ordering::Release);
    let bbit = pagevec_bloom_bit(op.phys_aligned());
    let cpu_bit = 1u64 << cpu_id;
    let shard_bit = 1u32 << shard_for_phys(op.phys_aligned());
    slot.pending_shards.fetch_or(shard_bit, Ordering::Release);
    slot.any_bloom.fetch_or(bbit, Ordering::Release);
    if op.is_remove() {
        slot.remove_bloom.fetch_or(bbit, Ordering::Release);
        if (PENDING_ANY_CPUS.load(Ordering::Relaxed) & cpu_bit) == 0 {
            PENDING_ANY_CPUS.fetch_or(cpu_bit, Ordering::Release);
        }
        if (PENDING_REMOVE_CPUS.load(Ordering::Relaxed) & cpu_bit) == 0 {
            PENDING_REMOVE_CPUS.fetch_or(cpu_bit, Ordering::Release);
        }
    } else {
        slot.add_bloom.fetch_or(bbit, Ordering::Release);
        if (PENDING_ANY_CPUS.load(Ordering::Relaxed) & cpu_bit) == 0 {
            PENDING_ANY_CPUS.fetch_or(cpu_bit, Ordering::Release);
        }
        if op.is_huge_2m() && (PENDING_HUGE_2M_CPUS.load(Ordering::Relaxed) & cpu_bit) == 0 {
            PENDING_HUGE_2M_CPUS.fetch_or(cpu_bit, Ordering::Release);
        }
        if (PENDING_ADD_CPUS.load(Ordering::Relaxed) & cpu_bit) == 0 {
            PENDING_ADD_CPUS.fetch_or(cpu_bit, Ordering::Release);
        }
    }
}

/// Recompute exact pending blooms, shard bitmask, global pending CPU masks, and
/// `head_seq` from the current `pv` contents (must hold `slot.pv`).
#[inline]
fn sync_slot_metadata_locked(cpu_id: usize, slot: &PerCpuPagevecSlot, pv: &LruPagevec) {
    let cpu_bit = 1u64 << cpu_id;
    if pv.len == 0 {
        slot.head_seq.store(u64::MAX, Ordering::Release);
        PENDING_ADD_CPUS.fetch_and(!cpu_bit, Ordering::AcqRel);
        PENDING_REMOVE_CPUS.fetch_and(!cpu_bit, Ordering::AcqRel);
        PENDING_HUGE_2M_CPUS.fetch_and(!cpu_bit, Ordering::AcqRel);
        PENDING_ANY_CPUS.fetch_and(!cpu_bit, Ordering::AcqRel);
        slot.any_bloom.store(0, Ordering::Release);
        slot.add_bloom.store(0, Ordering::Release);
        slot.remove_bloom.store(0, Ordering::Release);
        slot.pending_shards.store(0, Ordering::Release);
        return;
    }
    let mut ab = 0u64;
    let mut rb = 0u64;
    let mut ps = 0u32;
    let mut has_huge = false;
    for i in 0..pv.len {
        let op = pv.entries[i];
        let bbit = pagevec_bloom_bit(op.phys_aligned());
        ps |= 1u32 << shard_for_phys(op.phys_aligned());
        if op.is_remove() {
            rb |= bbit;
        } else {
            ab |= bbit;
            if op.is_huge_2m() {
                has_huge = true;
            }
        }
    }
    slot.head_seq.store(pv.seqs[0], Ordering::Release);
    slot.any_bloom.store(ab | rb, Ordering::Release);
    slot.add_bloom.store(ab, Ordering::Release);
    slot.remove_bloom.store(rb, Ordering::Release);
    slot.pending_shards.store(ps, Ordering::Release);
    // Keep `PENDING_ANY_CPUS` set continuously while `pv.len > 0` so readers
    // never observe a transient zero across `Remove <-> Insert` coalescing.
    if (PENDING_ANY_CPUS.load(Ordering::Relaxed) & cpu_bit) == 0 {
        PENDING_ANY_CPUS.fetch_or(cpu_bit, Ordering::Release);
    }
    if ab != 0 {
        PENDING_ADD_CPUS.fetch_or(cpu_bit, Ordering::Release);
    } else {
        PENDING_ADD_CPUS.fetch_and(!cpu_bit, Ordering::AcqRel);
    }
    if rb != 0 {
        PENDING_REMOVE_CPUS.fetch_or(cpu_bit, Ordering::Release);
    } else {
        PENDING_REMOVE_CPUS.fetch_and(!cpu_bit, Ordering::AcqRel);
    }
    if has_huge {
        PENDING_HUGE_2M_CPUS.fetch_or(cpu_bit, Ordering::Release);
    } else {
        PENDING_HUGE_2M_CPUS.fetch_and(!cpu_bit, Ordering::AcqRel);
    }
}

/// Apply one `PagevecOp` to `shard`. Returns `false` if storage needs growth.
#[inline]
fn apply_op_locked(
    shard: &mut DynamicLruShard,
    static_nodes: &mut [LruNode],
    static_buckets: &mut [u32],
    op: PagevecOp,
    op_notify_seq: u64,
) -> Option<u8> {
    match op {
        PagevecOp::Insert {
            phys_aligned,
            kind,
            is_huge_2m,
            active_hint,
            pre_access,
            post_access,
            reset_existing,
            ..
        } => shard.try_insert_or_update_pushed_list_with_seq(
            static_nodes,
            static_buckets,
            phys_aligned,
            kind,
            is_huge_2m,
            active_hint,
            pre_access,
            post_access,
            reset_existing,
            op_notify_seq,
        ),
        PagevecOp::Remove { phys_aligned, .. } => {
            if shard.remove_page_with_seq(
                static_nodes,
                static_buckets,
                phys_aligned,
                op_notify_seq,
                None,
            ) {
                Some(LIST_FREE)
            } else {
                Some(LIST_FREE_MISS)
            }
        }
    }
}

#[inline(never)]
fn reposition_retried_deferred_node(
    shard: &mut DynamicLruShard,
    static_nodes: &mut [LruNode],
    pushed_list_ret: u8,
    dop_phys: u64,
    deferred_pos: usize,
    cur_pos: usize,
    scratch: &mut ShardDrainScratch,
) {
    if pushed_list_ret != LIST_ACTIVE && pushed_list_ret != LIST_INACTIVE {
        return;
    }
    let head_idx = if pushed_list_ret == LIST_ACTIVE {
        shard.active_head
    } else {
        shard.inactive_head
    };
    let end = cur_pos.min(MERGED_DRAIN_BATCH_CAP);
    let mut newer_len = 0usize;
    for k in (deferred_pos + 1)..end {
        if scratch.pushed_list[k] == pushed_list_ret && scratch.pushed_phys[k] != dop_phys {
            scratch.newer_phys[newer_len] = scratch.pushed_phys[k];
            newer_len += 1;
        }
    }
    if newer_len > 0 {
        shard.place_behind_newer_prefix(static_nodes, head_idx, &scratch.newer_phys[..newer_len]);
    }
}

/// Flush a slice of operations targeting a single NUMA shard, performing any
/// chunk or hash-bucket growth strictly outside the shard spinlock.
#[inline(never)]
fn flush_ops_for_shard(shard_id: usize, ops: &[PagevecOp], op_seqs: &[u64]) -> usize {
    if ops.is_empty() {
        return 0;
    }
    let mut next_idx = 0usize;
    let mut growth_failed = false;

    let mut pending_chunk: Option<LruChunkBox> = None;
    let mut pending_buckets: Option<LruBucketsBox> = None;
    let mut deferred_buckets_len = 0usize;
    let allow_resize = can_alloc_large_lru_buckets();

    loop {
        let mut need_chunk = false;
        let mut need_buckets_len = 0usize;
        let mut drop_chunk: Option<LruChunkBox> = None;
        let mut drop_buckets: Option<LruBucketsBox> = None;
        let mut drop_rehash_buckets: Option<LruBucketsBox> = None;
        let mut missed = [(0u64, 0u8, 0usize, 0u64); MERGED_DRAIN_BATCH_CAP];
        let mut missed_len = 0usize;

        with_lru_shard_with_scratch(shard_id, |shard, static_nodes, static_buckets, scratch| {
            shard.ensure_init(static_nodes, static_buckets);
            if let Some(chunk) = pending_chunk.take() {
                drop_chunk = shard.attach_chunk(static_nodes.len(), chunk, LRU_CHUNK_LEN);
            }
            if let Some(buckets) = pending_buckets.take() {
                drop_buckets = shard.install_buckets(static_buckets, buckets);
            }
            drop_rehash_buckets = shard.rehash_step(
                static_nodes,
                static_buckets,
                REHASH_BUCKETS_PER_LOCK,
                REHASH_NODES_PER_LOCK,
            );

            let mut deferred_mask: u64 = 0;
            let other_nonempty = numa_topology_replaced()
                && ((LRU_SHARDS_NONEMPTY_MASK.load(Ordering::Acquire) & valid_lru_shard_mask())
                    & !(1u32 << shard_id))
                    != 0;
            scratch.pushed_list.fill(LIST_FREE);
            while next_idx < ops.len() {
                let op = ops[next_idx];
                let op_seq = op_seqs[next_idx];
                if let Some(pushed) =
                    apply_op_locked(shard, static_nodes, static_buckets, op, op_seq)
                {
                    if pushed != LIST_FREE
                        && pushed != LIST_FREE_MISS
                        && next_idx < MERGED_DRAIN_BATCH_CAP
                    {
                        scratch.pushed_phys[next_idx] = op.phys_aligned();
                        scratch.pushed_list[next_idx] = pushed;
                    }
                    if pushed == LIST_FREE_MISS
                        && other_nonempty
                        && op.anon_delta() <= 0
                        && missed_len < missed.len()
                    {
                        missed[missed_len] = (
                            op.phys_aligned(),
                            shard_id as u8,
                            (-op.anon_delta()) as usize,
                            op_seq,
                        );
                        missed_len += 1;
                    } else {
                        shard.apply_anon_delta(op.anon_delta());
                    }
                    if op.is_remove() && deferred_mask != 0 {
                        // First discard any deferred insert superseded by this
                        // removal (accounting its anon_delta once), then
                        // immediately retry the oldest remaining deferred
                        // inserts in FIFO order, placing each retried node
                        // behind any newer batch entries already pushed to the
                        // same list so MRU/aging order is never inverted.
                        let rem_phys = op.phys_aligned();
                        let mut m = deferred_mask;
                        while m != 0 {
                            let idx = m.trailing_zeros() as usize;
                            m &= m - 1;
                            if ops[idx].phys_aligned() == rem_phys {
                                shard.apply_anon_delta(ops[idx].anon_delta());
                                deferred_mask &= !(1u64 << idx);
                            }
                        }
                        if shard.free_head != LRU_NONE && deferred_mask != 0 {
                            let mut rm = deferred_mask;
                            while rm != 0 {
                                let idx = rm.trailing_zeros() as usize;
                                rm &= rm - 1;
                                let dop = ops[idx];
                                let dop_seq = op_seqs[idx];
                                if let Some(dpushed) = apply_op_locked(
                                    shard,
                                    static_nodes,
                                    static_buckets,
                                    dop,
                                    dop_seq,
                                ) {
                                    shard.apply_anon_delta(dop.anon_delta());
                                    deferred_mask &= !(1u64 << idx);
                                    if dpushed != LIST_FREE {
                                        scratch.pushed_phys[idx] = dop.phys_aligned();
                                        scratch.pushed_list[idx] = dpushed;
                                        reposition_retried_deferred_node(
                                            shard,
                                            static_nodes,
                                            dpushed,
                                            dop.phys_aligned(),
                                            idx,
                                            next_idx,
                                            scratch,
                                        );
                                    }
                                } else {
                                    break;
                                }
                            }
                        }
                    }
                    next_idx += 1;
                } else if !growth_failed && heap_ready_for_lru_growth() {
                    if shard.free_head == LRU_NONE && shard.can_grow_chunks() {
                        need_chunk = true;
                    }
                    if shard.buckets_len(static_buckets) == 0 {
                        need_buckets_len = LRU_CHUNK_LEN;
                    } else if allow_resize {
                        need_buckets_len = shard.desired_buckets_len(static_buckets);
                    }
                    if !need_chunk && need_buckets_len == 0 {
                        // Max chunk capacity reached: preserve cold `inactive_tail`,
                        // and defer so a later Remove in this batch can immediately
                        // retry it in FIFO order before newer inserts run.
                        if next_idx < 64 {
                            deferred_mask |= 1u64 << next_idx;
                        } else {
                            shard.apply_anon_delta(op.anon_delta());
                        }
                        next_idx += 1;
                    } else {
                        break;
                    }
                } else {
                    // Allocation unavailable (early boot or true OOM): preserve
                    // existing cold `inactive_tail`, and defer so a later Remove
                    // in this batch can retry it in FIFO order.
                    if next_idx < 64 {
                        deferred_mask |= 1u64 << next_idx;
                    } else {
                        shard.apply_anon_delta(op.anon_delta());
                    }
                    next_idx += 1;
                }
            }
            if deferred_mask != 0 {
                // Any still-deferred entries remained spilled through the end
                // of the batch; account their residency delta once.
                let mut mask = deferred_mask;
                while mask != 0 {
                    let idx = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    shard.apply_anon_delta(ops[idx].anon_delta());
                }
            }

            if next_idx >= ops.len() && !growth_failed && heap_ready_for_lru_growth() {
                let want = shard.desired_buckets_len(static_buckets);
                if want > 0 {
                    if allow_resize {
                        need_buckets_len = want;
                    } else {
                        deferred_buckets_len = want;
                    }
                }
            }
        });

        recycle_unused_lru_chunk(drop_chunk);
        recycle_unused_lru_buckets(drop_buckets);
        drop(drop_rehash_buckets);
        if missed_len > 0 {
            reconcile_missed_anon_removals(&missed[..missed_len]);
        }

        if !need_chunk && need_buckets_len == 0 {
            break;
        }

        // Serialize mandatory per-shard growth (`need_chunk` or initial bucket
        // table) inside `without_interrupts` so concurrent CPUs targeting the
        // same shard never stampede `SHARED_RESERVE` while `try_with_allocator`
        // holds `GLOBAL_BUDDY`.
        let mandatory_growth = need_chunk || need_buckets_len == LRU_CHUNK_LEN;
        if mandatory_growth && shard_id < 32 {
            let bit = 1u32 << shard_id;
            let grow_and_attach = || -> bool {
                if (SHARD_GROWING_MASK.fetch_or(bit, Ordering::Acquire) & bit) != 0 {
                    return false;
                }
                struct ClearGrowBit(u32);
                impl Drop for ClearGrowBit {
                    fn drop(&mut self) {
                        SHARD_GROWING_MASK.fetch_and(!self.0, Ordering::Release);
                    }
                }
                let _guard = ClearGrowBit(bit);
                let chunk = if need_chunk {
                    try_alloc_lru_chunk_result(LruAllocMode::WaitUnlessTryWithAllocator).ok()
                } else {
                    None
                };
                let buckets = if need_buckets_len > 0 {
                    if need_buckets_len > LRU_CHUNK_LEN {
                        try_alloc_lru_buckets_optional(need_buckets_len).ok()
                    } else {
                        try_alloc_lru_buckets_result(
                            need_buckets_len,
                            LruAllocMode::WaitUnlessTryWithAllocator,
                        )
                        .ok()
                    }
                } else {
                    None
                };
                if chunk.is_none() && buckets.is_none() {
                    growth_failed = true;
                    return true;
                }
                if (need_chunk && chunk.is_none()) || (need_buckets_len > 0 && buckets.is_none()) {
                    growth_failed = true;
                }
                let mut drop_c = None;
                let mut drop_b = None;
                with_lru_shard(shard_id, |shard, static_nodes, static_buckets| {
                    shard.ensure_init(static_nodes, static_buckets);
                    if let Some(c) = chunk {
                        drop_c = shard.attach_chunk(static_nodes.len(), c, LRU_CHUNK_LEN);
                    }
                    if let Some(b) = buckets {
                        drop_b = shard.install_buckets(static_buckets, b);
                    }
                });
                drop(_guard);
                recycle_unused_lru_chunk(drop_c);
                recycle_unused_lru_buckets(drop_b);
                true
            };
            #[cfg(feature = "host_harness")]
            let won = {
                let mut grow_and_attach = grow_and_attach;
                grow_and_attach()
            };
            #[cfg(not(feature = "host_harness"))]
            let won = x86_64::instructions::interrupts::without_interrupts(grow_and_attach);
            if !won {
                while (SHARD_GROWING_MASK.load(Ordering::Acquire) & bit) != 0 {
                    #[cfg(feature = "host_harness")]
                    std::thread::yield_now();
                    #[cfg(not(feature = "host_harness"))]
                    core::hint::spin_loop();
                }
                continue;
            }
            if growth_failed && next_idx >= ops.len() {
                break;
            }
            continue;
        }

        if need_chunk {
            match try_alloc_lru_chunk_result(LruAllocMode::WaitUnlessTryWithAllocator) {
                Ok(chunk) => pending_chunk = Some(chunk),
                Err(_) => {
                    growth_failed = true;
                }
            }
        }
        if need_buckets_len > 0 {
            let alloc_res = if next_idx >= ops.len() || need_buckets_len > LRU_CHUNK_LEN {
                try_alloc_lru_buckets_optional(need_buckets_len)
            } else {
                try_alloc_lru_buckets_result(
                    need_buckets_len,
                    LruAllocMode::WaitUnlessTryWithAllocator,
                )
            };
            match alloc_res {
                Ok(buckets) => pending_buckets = Some(buckets),
                Err(_) => {
                    growth_failed = true;
                }
            }
        }
        if pending_chunk.is_none() && pending_buckets.is_none() {
            if next_idx >= ops.len() {
                break;
            }
            // Retry with `growth_failed = true` so all remaining removals and
            // updates to already-tracked pages still execute without dropping
            // cold `inactive_tail` entries.
        }
    }
    deferred_buckets_len
}

/// Per-CPU `.bss` scratch buffers for `drain_pagevecs_merged_up_to` Phase 2
/// so merged cross-CPU batches never place ~2.1 KiB of `PagevecOp` arrays on
/// the 32 KiB kernel stack.
/// Lock order: acquired strictly AFTER `flush_lock` (under `IF == 0` on bare
/// metal) and strictly BEFORE `inflight_buf` / shard locks.
struct MergedDrainScratch {
    cursors: [u8; cpu_local::MAX_CPUS],
    merged: [PagevecOp; MERGED_DRAIN_BATCH_CAP],
    merged_notify_seqs: [u64; MERGED_DRAIN_BATCH_CAP],
    grouped: [PagevecOp; MERGED_DRAIN_BATCH_CAP],
    grouped_seqs: [u64; MERGED_DRAIN_BATCH_CAP],
    op_shards: [u8; MERGED_DRAIN_BATCH_CAP],
}

impl MergedDrainScratch {
    const fn new() -> Self {
        Self {
            cursors: [0; cpu_local::MAX_CPUS],
            merged: [PagevecOp::empty(); MERGED_DRAIN_BATCH_CAP],
            merged_notify_seqs: [u64::MAX; MERGED_DRAIN_BATCH_CAP],
            grouped: [PagevecOp::empty(); MERGED_DRAIN_BATCH_CAP],
            grouped_seqs: [u64::MAX; MERGED_DRAIN_BATCH_CAP],
            op_shards: [0; MERGED_DRAIN_BATCH_CAP],
        }
    }
}

static MERGED_DRAIN_SCRATCH: [CacheAligned<Mutex<MergedDrainScratch>>; cpu_local::MAX_CPUS] =
    [const { CacheAligned(Mutex::new(MergedDrainScratch::new())) }; cpu_local::MAX_CPUS];

/// Flush a `.bss`-staged pagevec batch grouped by NUMA shard (1 list lock per
/// touched NUMA node; 1 single lock on single-node systems). Records any
/// deferred optional bucket-table resize lengths per shard in `total_deferred`
/// so callers holding `without_interrupts` can allocate and install them after
/// re-enabling IRQs.
#[inline(never)]
fn flush_pagevec_ops_multi(
    ops: &[PagevecOp],
    op_seqs: &[u64],
    op_shards: &[u8; MERGED_DRAIN_BATCH_CAP],
    grouped: &mut [PagevecOp; MERGED_DRAIN_BATCH_CAP],
    grouped_seqs: &mut [u64; MERGED_DRAIN_BATCH_CAP],
    mut mask: u32,
    total_deferred: &mut [usize; MAX_LRU_SHARDS],
) {
    while mask != 0 {
        let s = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let mut count = 0usize;
        for (i, &op) in ops.iter().enumerate() {
            if op_shards[i] as usize == s {
                grouped[count] = op;
                grouped_seqs[count] = op_seqs[i];
                count += 1;
            }
        }
        let want = flush_ops_for_shard(s, &grouped[..count], &grouped_seqs[..count]);
        if s < MAX_LRU_SHARDS && want > total_deferred[s] {
            total_deferred[s] = want;
        }
    }
}

#[inline(never)]
fn flush_pagevec_ops(
    scratch: &mut MergedDrainScratch,
    ops_len: usize,
    total_deferred: &mut [usize; MAX_LRU_SHARDS],
) {
    if ops_len == 0 {
        return;
    }
    let MergedDrainScratch {
        merged,
        merged_notify_seqs,
        grouped,
        grouped_seqs,
        op_shards,
        ..
    } = scratch;
    let ops = &merged[..ops_len];
    let op_seqs = &merged_notify_seqs[..ops_len];
    if active_lru_shard_count() == 1 {
        let want = flush_ops_for_shard(0, ops, op_seqs);
        if want > total_deferred[0] {
            total_deferred[0] = want;
        }
        return;
    }
    debug_assert!(ops.len() <= MERGED_DRAIN_BATCH_CAP);
    let mut shard_mask: u32 = 0;
    for (i, op) in ops.iter().enumerate() {
        let s = shard_for_phys(op.phys_aligned());
        op_shards[i] = s as u8;
        shard_mask |= 1u32 << s;
    }
    if shard_mask.count_ones() == 1 {
        let s = shard_mask.trailing_zeros() as usize;
        let want = flush_ops_for_shard(s, ops, op_seqs);
        if s < MAX_LRU_SHARDS && want > total_deferred[s] {
            total_deferred[s] = want;
        }
        return;
    }
    flush_pagevec_ops_multi(
        ops,
        op_seqs,
        op_shards,
        grouped,
        grouped_seqs,
        shard_mask,
        total_deferred,
    );
}

/// Drain a single CPU's pagevec into the shard LRU lists. Holds `slot.flush_lock`
/// (with interrupts disabled on bare metal so a preempted drainer on the same
/// CPU cannot deadlock a subsequent `#PF` rmap caller) and keeps in-flight bloom
/// masks published until `flush_pagevec_ops` has committed to the shard(s).
/// Any large optional bucket-table resize is deferred until after `flush_lock`
/// is released and interrupts are re-enabled.
/// Maximum merged cross-CPU batch size flushed per shard-lock round when
/// multiple CPUs hold overlapping sequence ranges (`32 > 31`, preserving
/// `<= N/31` shard lock amortization while bounding kernel stack frame depth).
const MERGED_DRAIN_BATCH_CAP: usize = 32;

fn drain_cpu_pagevec(cpu_id: usize) {
    drain_pagevecs_merged_up_to(1u64 << cpu_id, None);
}

#[inline(never)]
fn detach_pagevecs_phase1(
    cpus_mask: u64,
    required_cpus: u64,
    cutoff_seq: Option<u64>,
    check_growth_mask: u32,
    inserts_per_shard: &mut [u16; MAX_LRU_SHARDS],
) -> (u64, u64, u32) {
    let mut expand_mask = 0u64;
    let mut contrib_mask = 0u64;
    inserts_per_shard.fill(0);
    let mut growth_shard_mask = 0u32;
    let mut pv_guards = PvMaskGuard::lock_mask(cpus_mask);

    let limit_seq = match cutoff_seq {
        Some(v) => v,
        None => {
            let mut max_req = 0u64;
            let mut rm = required_cpus;
            while rm != 0 {
                let c = rm.trailing_zeros() as usize;
                rm &= rm - 1;
                let pv = pv_guards.get(c);
                if pv.len > 0 {
                    max_req = max_req.max(pv.seqs[pv.len - 1]);
                }
            }
            if max_req > 0 {
                let other_pending = PENDING_ANY_CPUS.load(Ordering::Acquire) & !cpus_mask;
                let other_inflight = (INFLIGHT_ADD_CPUS.load(Ordering::Acquire)
                    | INFLIGHT_REMOVE_CPUS.load(Ordering::Acquire))
                    & !cpus_mask;
                let mut add = other_inflight;
                let mut opm = other_pending & !add;
                while opm != 0 {
                    let c = opm.trailing_zeros() as usize;
                    opm &= opm - 1;
                    if PER_CPU_PAGEVECS[c].head_seq.load(Ordering::Acquire) < max_req {
                        add |= 1u64 << c;
                    }
                }
                if add != 0 {
                    expand_mask = add;
                }
            }
            max_req
        }
    };

    if expand_mask == 0 && check_growth_mask != 0 {
        // Count exact pending `Insert` ops per shard before detaching `pv` so
        // interrupt-enabled callers can grow any low-headroom or uninitialized
        // shard outside `without_interrupts` using buddy-waiting allocation,
        // while removal-only drains allocate nothing.
        let mut cm = cpus_mask;
        while cm != 0 {
            let c = cm.trailing_zeros() as usize;
            cm &= cm - 1;
            let pv = pv_guards.get(c);
            let mut i = 0usize;
            while i < pv.len && pv.seqs[i] <= limit_seq {
                let op = pv.entries[i];
                if !op.is_remove() {
                    let s = shard_for_phys(op.phys_aligned());
                    if s < MAX_LRU_SHARDS && (check_growth_mask & (1u32 << s)) != 0 {
                        inserts_per_shard[s] = inserts_per_shard[s].saturating_add(1);
                        growth_shard_mask |= 1u32 << s;
                    }
                }
                i += 1;
            }
        }
    }

    if expand_mask == 0 && growth_shard_mask == 0 {
        let mut cm = cpus_mask;
        while cm != 0 {
            let c = cm.trailing_zeros() as usize;
            cm &= cm - 1;
            let slot = &PER_CPU_PAGEVECS[c];
            let pv = pv_guards.get_mut(c);
            let mut k = 0usize;
            while k < pv.len && pv.seqs[k] <= limit_seq {
                k += 1;
            }
            if k > 0 {
                let mut ibuf = slot.inflight_buf.lock();
                ibuf.len = k;
                let mut ab = 0u64;
                let mut rb = 0u64;
                let mut ps = 0u32;
                let mut has_huge = false;
                for i in 0..k {
                    let op = pv.entries[i];
                    ibuf.entries[i] = op;
                    ibuf.seqs[i] = pv.seqs[i];
                    ibuf.reset_seqs[i] = pv.reset_seqs[i];
                    ibuf.kind_seqs[i] = pv.kind_seqs[i];
                    let bbit = pagevec_bloom_bit(op.phys_aligned());
                    ps |= 1u32 << shard_for_phys(op.phys_aligned());
                    if op.is_remove() {
                        rb |= bbit;
                    } else {
                        ab |= bbit;
                        if op.is_huge_2m() {
                            has_huge = true;
                        }
                    }
                }
                drop(ibuf);
                let rem = pv.len - k;
                for i in 0..rem {
                    pv.entries[i] = pv.entries[i + k];
                    pv.seqs[i] = pv.seqs[i + k];
                    pv.reset_seqs[i] = pv.reset_seqs[i + k];
                    pv.kind_seqs[i] = pv.kind_seqs[i + k];
                }
                for i in rem..pv.len {
                    pv.entries[i] = PagevecOp::empty();
                    pv.seqs[i] = 0;
                    pv.reset_seqs[i] = 0;
                    pv.kind_seqs[i] = 0;
                }
                pv.len = rem;

                // Publish INFLIGHT metadata strictly BEFORE updating
                // PENDING metadata so no detached op is ever missed.
                let cpu_bit = 1u64 << c;
                contrib_mask |= cpu_bit;
                slot.inflight_add_bloom.store(ab, Ordering::Release);
                slot.inflight_remove_bloom.store(rb, Ordering::Release);
                slot.inflight_shards.store(ps, Ordering::Release);
                if ab != 0 {
                    INFLIGHT_ADD_CPUS.fetch_or(cpu_bit, Ordering::Release);
                }
                if rb != 0 {
                    INFLIGHT_REMOVE_CPUS.fetch_or(cpu_bit, Ordering::Release);
                }
                if has_huge {
                    INFLIGHT_HUGE_2M_CPUS.fetch_or(cpu_bit, Ordering::Release);
                }
                sync_slot_metadata_locked(c, slot, pv);
            } else if pv.len == 0 {
                sync_slot_metadata_locked(c, slot, pv);
            }
        }
    }

    drop(pv_guards);
    (expand_mask, contrib_mask, growth_shard_mask)
}

#[inline(never)]
fn collect_inflight_batch_phase2(
    contrib_mask: u64,
    cursors: &mut [u8; cpu_local::MAX_CPUS],
    merged: &mut [PagevecOp; MERGED_DRAIN_BATCH_CAP],
    merged_notify_seqs: &mut [u64; MERGED_DRAIN_BATCH_CAP],
) -> usize {
    let mut merged_len = 0usize;
    let ibuf_guards = InflightMaskGuard::lock_mask(contrib_mask);
    while merged_len < MERGED_DRAIN_BATCH_CAP {
        let mut best_c: Option<usize> = None;
        let mut best_seq = u64::MAX;
        let mut cm = contrib_mask;
        while cm != 0 {
            let c = cm.trailing_zeros() as usize;
            cm &= cm - 1;
            let ibuf = ibuf_guards.get(c);
            let cur = cursors[c] as usize;
            if cur < ibuf.len && ibuf.seqs[cur] < best_seq {
                best_seq = ibuf.seqs[cur];
                best_c = Some(c);
            }
        }
        let Some(c) = best_c else {
            break;
        };
        let ibuf = ibuf_guards.get(c);
        let cur = cursors[c] as usize;
        let op = ibuf.entries[cur];
        merged[merged_len] = op;
        merged_notify_seqs[merged_len] = if op.is_remove() {
            ibuf.seqs[cur]
        } else if op.is_reset_existing() {
            ibuf.reset_seqs[cur]
        } else {
            u64::MAX
        };
        merged_len += 1;
        cursors[c] += 1;
    }
    drop(ibuf_guards);
    merged_len
}

#[inline(never)]
fn flush_detached_inflight_phase2(contrib_mask: u64, total_deferred: &mut [usize; MAX_LRU_SHARDS]) {
    let scratch_cpu = current_lru_cpu_id();
    let mut scratch_guard = MERGED_DRAIN_SCRATCH[scratch_cpu].0.lock();
    let scratch = &mut *scratch_guard;
    scratch.cursors.fill(0);
    loop {
        let merged_len = collect_inflight_batch_phase2(
            contrib_mask,
            &mut scratch.cursors,
            &mut scratch.merged,
            &mut scratch.merged_notify_seqs,
        );
        if merged_len == 0 {
            break;
        }
        flush_pagevec_ops(scratch, merged_len, total_deferred);
    }
}

/// Drain all entries with `seq <= cutoff_seq` (or, when `cutoff_seq` is `None`,
/// all entries present in `required_cpus` once their `pv` locks are held, plus
/// any older entries on other CPUs) in exact global ascending `seq` order.
/// Uses the single-CPU fast path when no other CPU overlaps, and merges up to
/// `MERGED_DRAIN_BATCH_CAP` ops per flush when multiple CPUs overlap (keeping
/// shard locks `<= N/31`).
#[inline(never)]
fn drain_pagevecs_merged_up_to(required_cpus: u64, cutoff_seq: Option<u64>) {
    // Always read PENDING masks strictly BEFORE INFLIGHT masks so a concurrent
    // drain transitioning PENDING -> INFLIGHT is never missed.
    let scan_cutoff = cutoff_seq.unwrap_or_else(|| PAGEVEC_SEQ.load(Ordering::Acquire));
    let pending =
        PENDING_ADD_CPUS.load(Ordering::Acquire) | PENDING_REMOVE_CPUS.load(Ordering::Acquire);
    let inflight =
        INFLIGHT_ADD_CPUS.load(Ordering::Acquire) | INFLIGHT_REMOVE_CPUS.load(Ordering::Acquire);

    let mut cpus_mask = required_cpus | inflight;
    let mut scan = pending & !cpus_mask;
    while scan != 0 {
        let c = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        if PER_CPU_PAGEVECS[c].head_seq.load(Ordering::Acquire) <= scan_cutoff {
            cpus_mask |= 1u64 << c;
        }
    }
    if cpus_mask == 0 {
        return;
    }

    let can_pregrow_blocking = can_alloc_large_lru_buckets() && heap_ready_for_lru_growth();
    let mut skip_growth_mask = 0u32;
    let mut growth_retries = 0usize;
    const MAX_GROWTH_RETRIES: usize = 8;
    let mut deferred = [0usize; MAX_LRU_SHARDS];
    let mut inserts_per_shard = [0u16; MAX_LRU_SHARDS];

    loop {
        let check_growth_mask = if can_pregrow_blocking && growth_retries < MAX_GROWTH_RETRIES {
            shards_needing_growth_mask() & !skip_growth_mask
        } else {
            0
        };
        let run = || -> (u64, u32) {
            let mut cpus_mask_local = cpus_mask;
            deferred.fill(0);
            loop {
                // Acquire `flush_lock[c]` in strict ascending CPU order (matching
                // `snapshot_all_lru_shard_counts_exact`; zero lock-order cycles).
                let flush_guards = FlushMaskGuard::lock_mask(cpus_mask_local);

                // Phase 1: Inspect exact Insert demand (if growth pre-check is
                // active) or detach EVERY entry `<= limit_seq` across
                // `cpus_mask_local` into `inflight_buf` atomically.
                let (expand_mask, contrib_mask, growth_shard_mask) = detach_pagevecs_phase1(
                    cpus_mask_local,
                    required_cpus,
                    cutoff_seq,
                    check_growth_mask,
                    &mut inserts_per_shard,
                );

                if expand_mask == 0 && growth_shard_mask != 0 {
                    drop(flush_guards);
                    return (cpus_mask_local, growth_shard_mask);
                }

                // Phase 2: Merge-flush the immutable detached `inflight_buf` slices
                // in exact global ascending `seq` order in `MERGED_DRAIN_BATCH_CAP`
                // chunks (strictly bounded, zero re-locking of `pv`, zero livelock).
                if expand_mask == 0 && contrib_mask != 0 {
                    flush_detached_inflight_phase2(contrib_mask, &mut deferred);

                    let mut cm = contrib_mask;
                    while cm != 0 {
                        let c = cm.trailing_zeros() as usize;
                        cm &= cm - 1;
                        let slot = &PER_CPU_PAGEVECS[c];
                        let cpu_bit = 1u64 << c;
                        slot.inflight_add_bloom.store(0, Ordering::Release);
                        slot.inflight_remove_bloom.store(0, Ordering::Release);
                        slot.inflight_shards.store(0, Ordering::Release);
                        INFLIGHT_ADD_CPUS.fetch_and(!cpu_bit, Ordering::Release);
                        INFLIGHT_REMOVE_CPUS.fetch_and(!cpu_bit, Ordering::Release);
                        INFLIGHT_HUGE_2M_CPUS.fetch_and(!cpu_bit, Ordering::Release);
                        // Clear `inflight_buf.len` strictly AFTER clearing
                        // `inflight_remove_bloom` / `INFLIGHT_REMOVE_CPUS` so
                        // `slot_has_inflight_remove_for` always observes the
                        // exact detached PFNs while the Bloom bit is live.
                        slot.inflight_buf.lock().len = 0;
                    }
                }

                drop(flush_guards);
                if expand_mask != 0 {
                    cpus_mask_local |= expand_mask;
                    continue;
                }
                return (cpus_mask_local, 0);
            }
        };

        #[cfg(feature = "host_harness")]
        let (next_cpus_mask, growth_shard_mask) = {
            let mut run = run;
            run()
        };
        #[cfg(not(feature = "host_harness"))]
        let (next_cpus_mask, growth_shard_mask) =
            x86_64::instructions::interrupts::without_interrupts(run);

        cpus_mask = next_cpus_mask;
        if growth_shard_mask == 0 {
            break;
        }

        // Interrupts are enabled and no pagevec/flush/shard locks are held:
        // allocate strictly for shards whose free nodes are below the exact
        // pending insert count (or that lack initial buckets).
        growth_retries += 1;
        let mut todo = growth_shard_mask;
        while todo != 0 {
            let s = todo.trailing_zeros() as usize;
            todo &= todo - 1;
            let needed_inserts = inserts_per_shard[s] as usize;
            let (want_chunk, want_buckets) =
                with_lru_shard(s, |shard, static_nodes, static_buckets| {
                    shard.ensure_init(static_nodes, static_buckets);
                    let wc = shard.free_nodes < needed_inserts && shard.can_grow_chunks();
                    let wb = shard.buckets_len(static_buckets) == 0;
                    (wc, wb)
                });
            if !want_chunk && !want_buckets {
                skip_growth_mask |= 1u32 << s;
                continue;
            }
            if want_chunk {
                if let Some(chunk) = try_alloc_lru_chunk_blocking() {
                    let mut drop_c = None;
                    with_lru_shard(s, |shard, static_nodes, static_buckets| {
                        shard.ensure_init(static_nodes, static_buckets);
                        drop_c = shard.attach_chunk(static_nodes.len(), chunk, needed_inserts);
                    });
                    recycle_unused_lru_chunk(drop_c);
                } else {
                    skip_growth_mask |= 1u32 << s;
                }
            }
            if want_buckets {
                if let Some(buckets) = try_alloc_lru_buckets_blocking(LRU_CHUNK_LEN) {
                    let mut drop_b = None;
                    with_lru_shard(s, |shard, static_nodes, static_buckets| {
                        shard.ensure_init(static_nodes, static_buckets);
                        drop_b = shard.install_buckets(static_buckets, buckets);
                    });
                    recycle_unused_lru_buckets(drop_b);
                } else {
                    skip_growth_mask |= 1u32 << s;
                }
            }
        }
    }

    if can_alloc_large_lru_buckets() {
        for (s, &want_len) in deferred.iter().enumerate() {
            if want_len > 0 {
                if let Some(buckets) = try_alloc_lru_buckets(want_len) {
                    let mut drop_b = None;
                    with_lru_shard(s, |shard, _, static_buckets| {
                        drop_b = shard.install_buckets(static_buckets, buckets);
                    });
                    drop(drop_b);
                }
            }
        }
    }
    drain_deferred_lru_frees();
    refill_lru_reserve_pool(1);
}

#[inline]
fn frame_has_pending_or_inflight_pagevec_op(phys_aligned: u64) -> bool {
    let bmask = pagevec_bloom_mask(phys_aligned);
    let huge_head = phys_aligned & !0x1f_ffff;
    let is_subpage = huge_head != phys_aligned;
    // Read `PENDING` strictly before `INFLIGHT` while the caller holds the
    // target shard lock: any op that commits to this shard either did so before
    // the shard lock was acquired or is still observable in `pv` or `INFLIGHT`.
    let mut pending = PENDING_ANY_CPUS.load(Ordering::Acquire);
    while pending != 0 {
        let c = pending.trailing_zeros() as usize;
        pending &= pending - 1;
        let slot = &PER_CPU_PAGEVECS[c];
        let b = slot.any_bloom.load(Ordering::Acquire);
        if (b & bmask) != 0 {
            // `shard -> pv` respects the canonical lock hierarchy and uses
            // `try_lock` only so unrelated cold pages on Bloom collisions are
            // never falsely skipped or blocked.
            let exact = slot.pv.try_lock().map_or(true, |pv| {
                pv.find_idx(phys_aligned).is_some()
                    || (is_subpage
                        && pv
                            .find_idx(huge_head)
                            .is_some_and(|hi| pv.entries[hi].is_huge_2m()))
            });
            if exact {
                return true;
            }
        }
    }
    let mut inflight =
        INFLIGHT_ADD_CPUS.load(Ordering::Acquire) | INFLIGHT_REMOVE_CPUS.load(Ordering::Acquire);
    while inflight != 0 {
        let c = inflight.trailing_zeros() as usize;
        inflight &= inflight - 1;
        let slot = &PER_CPU_PAGEVECS[c];
        let ib = slot.inflight_add_bloom.load(Ordering::Acquire)
            | slot.inflight_remove_bloom.load(Ordering::Acquire);
        if (ib & bmask) != 0 {
            return true;
        }
    }
    false
}

/// Lock-free conservative check for any pending or in-flight `Remove` matching
/// `phys_aligned` on any CPU. Safe to call while holding a `slot.pv` lock; read
/// `PENDING_REMOVE_CPUS` strictly before `INFLIGHT_REMOVE_CPUS`. When the caller
/// already holds `PER_CPU_PAGEVECS[c].pv` and has verified that `phys_aligned`
/// is an `Insert` (not a `Remove`) in that pagevec, pass `Some(c)` for
/// `skip_pending_cpu` so unrelated Bloom collisions in the held pagevec do not
/// cause false positives (in-flight removes on `c` are still checked).
#[inline]
/// Exact-PFN nonblocking check for whether any pending or in-flight `Remove`
/// (or newer in-flight `reset_existing` recycle with `reset_seq >= start_seq`)
/// targets `phys_aligned`, ignoring unrelated Bloom collisions.
fn frame_has_pending_or_inflight_remove_op(
    phys_aligned: u64,
    skip_pending_cpu: Option<usize>,
    start_seq: u64,
) -> bool {
    let bbit = pagevec_bloom_bit(phys_aligned);
    let mut pending = PENDING_REMOVE_CPUS.load(Ordering::Acquire);
    if let Some(skip) = skip_pending_cpu {
        pending &= !(1u64 << skip);
    }
    while pending != 0 {
        let c = pending.trailing_zeros() as usize;
        pending &= pending - 1;
        let rslot = &PER_CPU_PAGEVECS[c];
        if (rslot.remove_bloom.load(Ordering::Acquire) & bbit) == 0 {
            continue;
        }
        let mut exact_hit = None;
        for _ in 0..4 {
            if let Some(pv_c) = rslot.pv.try_lock() {
                exact_hit = Some(
                    pv_c.find_idx(phys_aligned)
                        .is_some_and(|i| pv_c.entries[i].is_remove()),
                );
                break;
            }
            core::hint::spin_loop();
        }
        if exact_hit.unwrap_or(true) {
            return true;
        }
    }
    let mut inflight = INFLIGHT_REMOVE_CPUS.load(Ordering::Acquire);
    while inflight != 0 {
        let c = inflight.trailing_zeros() as usize;
        inflight &= inflight - 1;
        let rslot = &PER_CPU_PAGEVECS[c];
        let mut hit = None;
        for _ in 0..4 {
            hit = slot_has_inflight_remove_for(rslot, phys_aligned, bbit, start_seq);
            if hit.is_some() {
                break;
            }
            core::hint::spin_loop();
        }
        if hit.unwrap_or(true) {
            return true;
        }
    }
    false
}

#[derive(Clone, Copy, Default)]
struct NonblockingDrainOutcome {
    /// Shards with contended pagevec/shard locks or an active in-flight flush.
    contended_shards: u32,
    /// Shards whose mandatory chunk/initial-bucket growth failed (e.g. buddy
    /// fragmentation with exhausted reserves). Aging and inactive-candidate
    /// scans still visit these shards so cold pages can be reclaimed and free
    /// both physical memory and LRU slots, while per-frame
    /// `frame_has_pending_or_inflight_pagevec_op` protects pending entries.
    growth_blocked_shards: u32,
    /// True only when mandatory chunk/bucket growth failed due to transient
    /// allocator lock contention (`LruAllocError::Busy`), not physical OOM.
    growth_busy: bool,
    /// True when this drain applied a `Remove` or newer `reset_existing`
    /// targeting the caller's watched `phys_aligned`.
    removed_watched: bool,
}

impl NonblockingDrainOutcome {
    #[inline]
    fn all_blocked(self) -> u32 {
        self.contended_shards | self.growth_blocked_shards
    }
}

/// Nonblocking best-effort drain of all pending per-CPU pagevecs in global
/// chronological `seq` order up to `cutoff_seq` (`try_lock` only; used by
/// nonblocking aging, inactive-candidate scanning, `lru_mark_accessed`, and
/// `lru_track_page`). Merges up to `MERGED_DRAIN_BATCH_CAP` (64) alternating
/// cross-CPU operations targeting the same NUMA shard under a single shard
/// lock acquisition, and never drains newer entries to a shard that already
/// has an older in-flight or contended CPU pending.
fn try_drain_all_pagevecs() -> NonblockingDrainOutcome {
    try_drain_all_pagevecs_opts_for(false, None)
}

fn try_drain_all_pagevecs_opts(allow_bucket_resize: bool) -> NonblockingDrainOutcome {
    try_drain_all_pagevecs_opts_for(allow_bucket_resize, None)
}

#[inline(never)]
fn try_drain_all_pagevecs_opts_for(
    allow_bucket_resize: bool,
    watch: Option<(u64, u64)>,
) -> NonblockingDrainOutcome {
    let cutoff_seq = PAGEVEC_SEQ.load(Ordering::Acquire);
    let mut contended_shards = 0u32;
    let mut growth_blocked_shards = 0u32;
    let mut growth_busy = false;
    let mut removed_watched = false;
    let mut pending_chunk: Option<(usize, LruChunkBox)> = None;
    let mut bucket_growth_failed_shards: u32 = 0;

    const MAX_ROUNDS: usize = cpu_local::MAX_CPUS * LRU_PAGEVEC_CAP + MAX_LRU_SHARDS + 4;
    let mut finished = false;
    for _ in 0..MAX_ROUNDS {
        let mut need_chunk_shard: Option<usize> = None;
        let mut need_buckets: Option<(usize, usize, bool)> = None;
        let mut drop_chunk: Option<LruChunkBox> = None;
        let mut drop_rehash_buckets: Option<LruBucketsBox> = None;
        let mut applied_any = false;
        let mut done = false;
        let mut newly_blocked = false;

        let step = || {
            // Read PENDING strictly before locking, then read INFLIGHT after
            // acquiring `flush_lock`/`pv` try-locks so no PENDING -> INFLIGHT
            // transition can be missed and no newer op can jump ahead of an
            // older in-flight batch on the same shard.
            let pending = PENDING_ANY_CPUS.load(Ordering::Acquire);

            let mut flush_guards = FlushMaskGuard::empty();
            let mut pv_guards = PvMaskGuard::empty();
            let mut locked_mask = 0u64;

            let mut pm = pending;
            while pm != 0 {
                let c = pm.trailing_zeros() as usize;
                pm &= pm - 1;
                let slot = &PER_CPU_PAGEVECS[c];
                if !flush_guards.try_lock_cpu(c) {
                    let s = slot.pending_shards.load(Ordering::Acquire);
                    contended_shards |= if s != 0 { s } else { u32::MAX };
                    newly_blocked = true;
                    continue;
                }
                if !pv_guards.try_lock_cpu(c) {
                    flush_guards.unlock_cpu(c);
                    let s = slot.pending_shards.load(Ordering::Acquire);
                    contended_shards |= if s != 0 { s } else { u32::MAX };
                    newly_blocked = true;
                    continue;
                }
                locked_mask |= 1u64 << c;
            }

            let mut inflight = INFLIGHT_ADD_CPUS.load(Ordering::Acquire)
                | INFLIGHT_REMOVE_CPUS.load(Ordering::Acquire);
            while inflight != 0 {
                let c = inflight.trailing_zeros() as usize;
                inflight &= inflight - 1;
                let s = PER_CPU_PAGEVECS[c].inflight_shards.load(Ordering::Acquire);
                contended_shards |= if s != 0 { s } else { u32::MAX };
            }

            // Pick the globally oldest unblocked operation (`seq <= cutoff_seq`)
            // to select `target_shard`.
            let skip_shards = contended_shards | growth_blocked_shards;
            let mut target_shard_opt: Option<usize> = None;
            let mut best_seq = u64::MAX;
            let mut lm = locked_mask;
            while lm != 0 {
                let c = lm.trailing_zeros() as usize;
                lm &= lm - 1;
                let pv = pv_guards.get(c);
                for i in 0..pv.len {
                    if pv.seqs[i] > cutoff_seq {
                        break;
                    }
                    let s = shard_for_phys(pv.entries[i].phys_aligned());
                    if (skip_shards & (1u32 << s)) != 0 {
                        continue;
                    }
                    if pv.seqs[i] < best_seq {
                        best_seq = pv.seqs[i];
                        target_shard_opt = Some(s);
                    }
                    break;
                }
            }

            let Some(target_shard) = target_shard_opt else {
                drop(pv_guards);
                drop(flush_guards);
                done = true;
                return;
            };

            let target_bit = 1u32 << target_shard;
            let bucket_growth_failed = (bucket_growth_failed_shards & target_bit) != 0;
            let mut touched_cpus = 0u64;
            let mut cross_shard_remove: Option<(usize, usize, PagevecOp, u64)> = None;
            let other_nonempty = numa_topology_replaced()
                && ((LRU_SHARDS_NONEMPTY_MASK.load(Ordering::Acquire) & valid_lru_shard_mask())
                    & !target_bit)
                    != 0;

            let shard_contended = try_with_lru_shard_with_scratch(
                target_shard,
                |shard, static_nodes, static_buckets, scratch| {
                    shard.ensure_init(static_nodes, static_buckets);
                    if let Some((cs, chunk)) = pending_chunk.take() {
                        if cs == target_shard {
                            drop_chunk =
                                shard.attach_chunk(static_nodes.len(), chunk, LRU_CHUNK_LEN);
                        } else {
                            pending_chunk = Some((cs, chunk));
                        }
                    }
                    drop_rehash_buckets = shard.rehash_step(
                        static_nodes,
                        static_buckets,
                        REHASH_BUCKETS_PER_LOCK,
                        REHASH_NODES_PER_LOCK,
                    );

                    let mut batch_len = 0usize;
                    let mut deferred_active_mask: u64 = 0;
                    scratch.pushed_list.fill(LIST_FREE);

                    while batch_len < MERGED_DRAIN_BATCH_CAP {
                        let mut next_pick: Option<(usize, usize)> = None;
                        let mut next_seq = u64::MAX;
                        let mut cm = locked_mask;
                        while cm != 0 {
                            let c = cm.trailing_zeros() as usize;
                            cm &= cm - 1;
                            let pv = pv_guards.get(c);
                            for i in 0..pv.len {
                                if pv.seqs[i] > cutoff_seq {
                                    break;
                                }
                                if shard_for_phys(pv.entries[i].phys_aligned()) != target_shard {
                                    continue;
                                }
                                if pv.seqs[i] < next_seq {
                                    next_seq = pv.seqs[i];
                                    next_pick = Some((c, i));
                                }
                                break;
                            }
                        }
                        let Some((c, idx)) = next_pick else {
                            break;
                        };
                        let (op, op_seq, op_reset_seq) = {
                            let pv = pv_guards.get(c);
                            (pv.entries[idx], pv.seqs[idx], pv.reset_seqs[idx])
                        };
                        let op_notify_seq = if op.is_remove() {
                            op_seq
                        } else if op.is_reset_existing() {
                            op_reset_seq
                        } else {
                            u64::MAX
                        };
                        if let Some(pushed) =
                            apply_op_locked(shard, static_nodes, static_buckets, op, op_notify_seq)
                        {
                            if pushed != LIST_FREE && pushed != LIST_FREE_MISS {
                                scratch.pushed_phys[batch_len] = op.phys_aligned();
                                scratch.pushed_list[batch_len] = pushed;
                            }
                            if pushed == LIST_FREE_MISS && other_nonempty && op.anon_delta() <= 0 {
                                let rem_phys = op.phys_aligned();
                                let mut cancels_deferred = false;
                                let mut dm = deferred_active_mask;
                                while dm != 0 {
                                    let d = dm.trailing_zeros() as usize;
                                    dm &= dm - 1;
                                    if scratch.deferred[d].phys_aligned() == rem_phys {
                                        cancels_deferred = true;
                                        break;
                                    }
                                }
                                if !cancels_deferred {
                                    // Leave `(c, idx)` in `pv_guards`, release
                                    // `target_shard`, and reconcile across
                                    // shards while still holding `flush_guards`
                                    // + `pv_guards` so contention never drops
                                    // the op or opens an unprotected window.
                                    cross_shard_remove = Some((c, idx, op, op_notify_seq));
                                    break;
                                }
                            }
                            shard.apply_anon_delta(op.anon_delta());
                            if op.is_remove() || op.is_reset_existing() {
                                let rem_phys = op.phys_aligned();
                                if let Some((wp, wseq)) = watch {
                                    if rem_phys == wp
                                        && ((op.is_remove() && op_seq >= wseq)
                                            || (op.is_reset_existing() && op_reset_seq >= wseq))
                                    {
                                        removed_watched = true;
                                    }
                                }
                            }
                            if op.is_remove() && deferred_active_mask != 0 {
                                let rem_phys = op.phys_aligned();
                                let mut m = deferred_active_mask;
                                while m != 0 {
                                    let d = m.trailing_zeros() as usize;
                                    m &= m - 1;
                                    if scratch.deferred[d].phys_aligned() == rem_phys {
                                        shard.apply_anon_delta(scratch.deferred[d].anon_delta());
                                        deferred_active_mask &= !(1u64 << d);
                                    }
                                }
                                if shard.free_head != LRU_NONE && deferred_active_mask != 0 {
                                    let mut rm = deferred_active_mask;
                                    while rm != 0 {
                                        let d = rm.trailing_zeros() as usize;
                                        rm &= rm - 1;
                                        let dop = scratch.deferred[d];
                                        let dseq = scratch.deferred_seqs[d];
                                        let d_notify_seq = if dop.is_reset_existing() {
                                            dseq
                                        } else {
                                            u64::MAX
                                        };
                                        if let Some(dpushed) = apply_op_locked(
                                            shard,
                                            static_nodes,
                                            static_buckets,
                                            dop,
                                            d_notify_seq,
                                        ) {
                                            shard.apply_anon_delta(dop.anon_delta());
                                            deferred_active_mask &= !(1u64 << d);
                                            if dop.is_reset_existing() {
                                                let dphys = dop.phys_aligned();
                                                if let Some((wp, wseq)) = watch {
                                                    if dphys == wp && dseq >= wseq {
                                                        removed_watched = true;
                                                    }
                                                }
                                            }
                                            if dpushed != LIST_FREE {
                                                scratch.pushed_phys[d] = dop.phys_aligned();
                                                scratch.pushed_list[d] = dpushed;
                                                reposition_retried_deferred_node(
                                                    shard,
                                                    static_nodes,
                                                    dpushed,
                                                    dop.phys_aligned(),
                                                    d,
                                                    batch_len,
                                                    scratch,
                                                );
                                            }
                                        } else {
                                            break;
                                        }
                                    }
                                }
                            }
                            batch_len += 1;
                            pv_guards.get_mut(c).remove_at(idx);
                            touched_cpus |= 1u64 << c;
                            applied_any = true;
                        } else {
                            // If this shard is full (`free_head == LRU_NONE`)
                            // but already has buckets, drain any conflict-free
                            // pending `Remove` targeting `target_shard` first
                            // so later removals immediately reclaim LRU slots
                            // even under permanent chunk fragmentation.
                            if shard.free_head == LRU_NONE && shard.buckets_len(static_buckets) > 0
                            {
                                let mut rem_pick: Option<(usize, usize, u64)> = None;
                                let mut rm = locked_mask;
                                while rm != 0 {
                                    let rc = rm.trailing_zeros() as usize;
                                    rm &= rm - 1;
                                    let rpv = pv_guards.get(rc);
                                    for ri in 0..rpv.len {
                                        let rseq = rpv.seqs[ri];
                                        if rseq > cutoff_seq {
                                            break;
                                        }
                                        let rop = rpv.entries[ri];
                                        if !rop.is_remove() {
                                            continue;
                                        }
                                        let rphys = rop.phys_aligned();
                                        if shard_for_phys(rphys) != target_shard {
                                            continue;
                                        }
                                        if rem_pick.is_some_and(|(_, _, bs)| rseq >= bs) {
                                            continue;
                                        }
                                        let mut has_earlier_conflict = false;
                                        let mut om = locked_mask;
                                        while om != 0 && !has_earlier_conflict {
                                            let oc = om.trailing_zeros() as usize;
                                            om &= om - 1;
                                            let opv = pv_guards.get(oc);
                                            for oi in 0..opv.len {
                                                if opv.seqs[oi] >= rseq {
                                                    break;
                                                }
                                                if opv.entries[oi].phys_aligned() == rphys {
                                                    has_earlier_conflict = true;
                                                    break;
                                                }
                                            }
                                        }
                                        if !has_earlier_conflict {
                                            rem_pick = Some((rc, ri, rseq));
                                            break;
                                        }
                                    }
                                }
                                if let Some((rc, ri, rseq)) = rem_pick {
                                    let rop = pv_guards.get(rc).entries[ri];
                                    let rpushed = apply_op_locked(
                                        shard,
                                        static_nodes,
                                        static_buckets,
                                        rop,
                                        rseq,
                                    );
                                    if rpushed == Some(LIST_FREE_MISS)
                                        && other_nonempty
                                        && rop.anon_delta() <= 0
                                    {
                                        cross_shard_remove = Some((rc, ri, rop, rseq));
                                        break;
                                    }
                                    if let Some((wp, wseq)) = watch {
                                        if rop.phys_aligned() == wp && rseq >= wseq {
                                            removed_watched = true;
                                        }
                                    }
                                    shard.apply_anon_delta(rop.anon_delta());
                                    batch_len += 1;
                                    pv_guards.get_mut(rc).remove_at(ri);
                                    touched_cpus |= 1u64 << rc;
                                    applied_any = true;
                                    continue;
                                }
                            }
                            if heap_ready_for_lru_growth() {
                                if shard.free_head == LRU_NONE && shard.can_grow_chunks() {
                                    need_chunk_shard = Some(target_shard);
                                }
                                if shard.buckets_len(static_buckets) == 0 {
                                    need_buckets = Some((target_shard, LRU_CHUNK_LEN, true));
                                }
                                if need_chunk_shard.is_none() && need_buckets.is_none() {
                                    scratch.deferred[batch_len] = op;
                                    scratch.deferred_seqs[batch_len] = op_reset_seq;
                                    deferred_active_mask |= 1u64 << batch_len;
                                    batch_len += 1;
                                    pv_guards.get_mut(c).remove_at(idx);
                                    touched_cpus |= 1u64 << c;
                                    applied_any = true;
                                } else {
                                    break;
                                }
                            } else {
                                scratch.deferred[batch_len] = op;
                                scratch.deferred_seqs[batch_len] = op_reset_seq;
                                deferred_active_mask |= 1u64 << batch_len;
                                batch_len += 1;
                                pv_guards.get_mut(c).remove_at(idx);
                                touched_cpus |= 1u64 << c;
                                applied_any = true;
                            }
                        }
                    }

                    if deferred_active_mask != 0 {
                        let mut m = deferred_active_mask;
                        while m != 0 {
                            let d = m.trailing_zeros() as usize;
                            m &= m - 1;
                            shard.apply_anon_delta(scratch.deferred[d].anon_delta());
                        }
                    }

                    if !bucket_growth_failed
                        && allow_bucket_resize
                        && heap_ready_for_lru_growth()
                        && need_buckets.is_none()
                    {
                        let want = shard.desired_buckets_len(static_buckets);
                        if want > 0 {
                            need_buckets = Some((target_shard, want, false));
                        }
                    }
                },
            )
            .is_none();

            if shard_contended {
                contended_shards |= target_bit;
                newly_blocked = true;
            }

            if let Some((rc, ridx, rop, rnotify_seq)) = cross_shard_remove {
                match try_reconcile_single_missed_remove_nonblocking(
                    rop.phys_aligned(),
                    target_shard,
                    (-rop.anon_delta()) as usize,
                    rnotify_seq,
                ) {
                    NonblockingCrossShardResult::Done => {
                        if let Some((wp, wseq)) = watch {
                            if rop.phys_aligned() == wp && rnotify_seq >= wseq {
                                removed_watched = true;
                            }
                        }
                        pv_guards.get_mut(rc).remove_at(ridx);
                        touched_cpus |= 1u64 << rc;
                        applied_any = true;
                    }
                    NonblockingCrossShardResult::Contended(alt_mask) => {
                        contended_shards |= target_bit | alt_mask;
                        newly_blocked = true;
                    }
                }
            }

            let mut tm = touched_cpus;
            while tm != 0 {
                let c = tm.trailing_zeros() as usize;
                tm &= tm - 1;
                sync_slot_metadata_locked(c, &PER_CPU_PAGEVECS[c], pv_guards.get(c));
            }

            drop(pv_guards);
            drop(flush_guards);
        };

        #[cfg(feature = "host_harness")]
        {
            let mut step = step;
            step();
        }
        #[cfg(not(feature = "host_harness"))]
        x86_64::instructions::interrupts::without_interrupts(step);

        try_recycle_unused_lru_chunk_nonblocking(drop_chunk);
        drop(drop_rehash_buckets);

        if done {
            finished = true;
            break;
        }
        if let Some(s) = need_chunk_shard {
            match try_alloc_lru_chunk_result(LruAllocMode::NonBlocking) {
                Ok(chunk) => pending_chunk = Some((s, chunk)),
                Err(err) => {
                    // Best-effort nonblocking drain never discards pending
                    // inserts when chunk growth fails (whether due to buddy
                    // contention or fragmentation): leave ops intact in `pv`
                    // and mark `growth_blocked_shards` so reclaim can still
                    // scan existing cold pages on this shard to free memory.
                    if matches!(err, LruAllocError::Busy) {
                        growth_busy = true;
                    }
                    growth_blocked_shards |= 1u32 << s;
                    newly_blocked = true;
                }
            }
        }
        if let Some((s, want_b, is_mandatory)) = need_buckets {
            let alloc_res = if is_mandatory {
                try_alloc_lru_buckets_result(want_b, LruAllocMode::NonBlocking)
            } else {
                try_alloc_lru_buckets_optional(want_b)
            };
            match alloc_res {
                Ok(buckets) => {
                    let mut drop_b = Some(buckets);
                    let installed = try_with_lru_shard(s, |shard, static_nodes, static_buckets| {
                        shard.ensure_init(static_nodes, static_buckets);
                        if let Some(b) = drop_b.take() {
                            drop_b = shard.install_buckets(static_buckets, b);
                        }
                    })
                    .is_some();
                    try_recycle_unused_lru_buckets_nonblocking(drop_b);
                    if !installed {
                        contended_shards |= 1u32 << s;
                        newly_blocked = true;
                    }
                }
                Err(err) if want_b == LRU_CHUNK_LEN => {
                    // Mandatory initial bucket table allocation failed on a
                    // nonblocking drain: defer this shard rather than dropping
                    // pending inserts.
                    if matches!(err, LruAllocError::Busy) {
                        growth_busy = true;
                    }
                    growth_blocked_shards |= 1u32 << s;
                    newly_blocked = true;
                }
                Err(_) => {
                    bucket_growth_failed_shards |= 1u32 << s;
                }
            }
        }
        if !applied_any && need_chunk_shard.is_none() && need_buckets.is_none() && !newly_blocked {
            finished = true;
            break;
        }
    }
    try_recycle_unused_lru_chunk_nonblocking(pending_chunk.map(|(_, c)| c));
    if !finished {
        contended_shards = u32::MAX;
    }

    let mut inflight =
        INFLIGHT_ADD_CPUS.load(Ordering::Acquire) | INFLIGHT_REMOVE_CPUS.load(Ordering::Acquire);
    while inflight != 0 {
        let cpu = inflight.trailing_zeros() as usize;
        inflight &= inflight - 1;
        let s = PER_CPU_PAGEVECS[cpu]
            .inflight_shards
            .load(Ordering::Acquire);
        contended_shards |= if s != 0 { s } else { u32::MAX };
    }
    NonblockingDrainOutcome {
        contended_shards,
        growth_blocked_shards,
        growth_busy,
        removed_watched,
    }
}

/// Drain all non-empty or in-flight per-CPU pagevecs in global chronological
/// `seq` order up to `cutoff_seq` (used by cold-path scanners/queries such as
/// `/proc/vmstat`, `lru_mark_accessed_sync`, and bulk THP operations).
/// Reads `PENDING` masks strictly BEFORE `INFLIGHT` masks so a concurrent drain
/// transitioning `PENDING -> INFLIGHT` can never slip unobserved.
fn drain_all_pagevecs() {
    for _ in 0..4 {
        let pending = PENDING_ANY_CPUS.load(Ordering::Acquire);
        let inflight = INFLIGHT_ADD_CPUS.load(Ordering::Acquire)
            | INFLIGHT_REMOVE_CPUS.load(Ordering::Acquire);
        let mask = pending | inflight;
        if mask == 0 {
            break;
        }
        drain_pagevecs_merged_up_to(mask, None);
    }
    // Final INFLIGHT barrier after reading PENDING=0 (or bounded retries) so
    // any concurrent drain detached right before exit finishes committing.
    let mut inflight =
        INFLIGHT_ADD_CPUS.load(Ordering::Acquire) | INFLIGHT_REMOVE_CPUS.load(Ordering::Acquire);
    while inflight != 0 {
        let cpu = inflight.trailing_zeros() as usize;
        inflight &= inflight - 1;
        let slot = &PER_CPU_PAGEVECS[cpu];
        let await_flush = || {
            let _g = slot.flush_lock.lock();
        };
        #[cfg(feature = "host_harness")]
        await_flush();
        #[cfg(not(feature = "host_harness"))]
        x86_64::instructions::interrupts::without_interrupts(await_flush);
    }
    drain_deferred_lru_frees();
    refill_lru_reserve_pool(4);
}

/// Drain any CPU pagevec whose pending or in-flight bloom intersects
/// `bloom_mask`. `skip_pending_cpu` skips only local pending coalescing on the
/// caller's own CPU; in-flight flushes are always awaited on all CPUs.
#[inline]
fn drain_conflicting_pagevecs(
    skip_pending_cpu: Option<usize>,
    phys_aligned: u64,
    also_match_huge_head: bool,
    check_adds: bool,
    check_removes: bool,
) {
    let huge_head = phys_aligned & !0x1f_ffff;
    let bloom_mask = if also_match_huge_head {
        pagevec_bloom_mask(phys_aligned)
    } else {
        pagevec_bloom_bit(phys_aligned)
    };
    let mut pending_mask = if check_adds && check_removes {
        PENDING_ANY_CPUS.load(Ordering::Acquire)
    } else {
        let mut m = 0u64;
        if check_adds {
            m |= PENDING_ADD_CPUS.load(Ordering::Acquire);
        }
        if check_removes {
            m |= PENDING_REMOVE_CPUS.load(Ordering::Acquire);
        }
        m
    };
    if let Some(cpu) = skip_pending_cpu {
        pending_mask &= !(1u64 << cpu);
    }

    // Read INFLIGHT masks strictly AFTER PENDING masks (producer publishes
    // INFLIGHT before clearing PENDING) so no detached batch is ever missed.
    let mut inflight_mask = 0u64;
    if check_adds {
        inflight_mask |= INFLIGHT_ADD_CPUS.load(Ordering::Acquire);
    }
    if check_removes {
        inflight_mask |= INFLIGHT_REMOVE_CPUS.load(Ordering::Acquire);
    }

    let mut mask = pending_mask | inflight_mask;
    while mask != 0 {
        let cpu = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let slot = &PER_CPU_PAGEVECS[cpu];
        let check_pending = (pending_mask & (1u64 << cpu)) != 0;
        if check_pending {
            let pending_bloom_hit = if check_adds && check_removes {
                (slot.any_bloom.load(Ordering::Acquire) & bloom_mask) != 0
            } else if check_adds {
                (slot.add_bloom.load(Ordering::Acquire) & bloom_mask) != 0
            } else {
                check_removes && (slot.remove_bloom.load(Ordering::Acquire) & bloom_mask) != 0
            };
            if pending_bloom_hit {
                // Verify an exact physical-address conflict before draining so
                // unrelated frames sharing a 64-bit Bloom bit do not force
                // redundant remote drains and shard locks.
                let exact_pending_hit = with_cpu_pagevec(cpu, |pv, _| {
                    let matches = |addr: u64| {
                        pv.find_idx(addr).is_some_and(|i| {
                            let is_rem = pv.entries[i].is_remove();
                            (check_removes && is_rem) || (check_adds && !is_rem)
                        })
                    };
                    matches(phys_aligned)
                        || (also_match_huge_head && huge_head != phys_aligned && matches(huge_head))
                });
                if exact_pending_hit {
                    drain_cpu_pagevec(cpu);
                    continue;
                }
            }
        }
        // Always read in-flight blooms STRICTLY AFTER reading pending blooms
        // and `slot.pv`: `drain_cpu_pagevec` publishes `inflight_*_bloom`
        // before clearing `add_bloom`/`remove_bloom` and unlocking `slot.pv`,
        // so checking in-flight afterward cannot miss a concurrent detach.
        let inflight_hit = (check_adds
            && (slot.inflight_add_bloom.load(Ordering::Acquire) & bloom_mask) != 0)
            || (check_removes
                && (slot.inflight_remove_bloom.load(Ordering::Acquire) & bloom_mask) != 0);
        if inflight_hit {
            drain_cpu_pagevec(cpu);
        }
    }
}

#[inline]
fn enqueue_pagevec_op(cpu_id: usize, op: PagevecOp) {
    let phys_aligned = op.phys_aligned();
    loop {
        let mut need_drain = false;
        let enqueued = with_cpu_pagevec(cpu_id, |pv, slot| {
            if let Some(existing_idx) = pv.find_idx(phys_aligned) {
                // Flush before coalescing when:
                // 1. An incoming non-resetting `active_hint = true` targets an
                //    earlier non-resetting Insert (so promotion decisions
                //    observe the committed shard's exact `list`/`referenced`), or
                // 2. An incoming non-resetting Insert changes `kind` (e.g.
                //    Anon <-> File), so an `Anon -> File -> Anon` sequence
                //    preserves its MRU list-front move instead of collapsing
                //    into a no-op against the committed shard state.
                let need_pre_drain = match (pv.entries[existing_idx], op) {
                    (
                        PagevecOp::Insert {
                            active_hint: false,
                            reset_existing: false,
                            pre_access: 0..=1,
                            ..
                        },
                        PagevecOp::Insert {
                            active_hint: true,
                            reset_existing: false,
                            ..
                        },
                    ) => true,
                    (
                        PagevecOp::Insert {
                            kind: old_kind,
                            is_huge_2m: old_huge,
                            ..
                        },
                        PagevecOp::Insert {
                            kind: new_kind,
                            is_huge_2m: new_huge,
                            reset_existing: false,
                            ..
                        },
                    ) if (!old_huge || new_huge) && old_kind != new_kind => true,
                    (
                        PagevecOp::Insert {
                            is_huge_2m: false,
                            reset_existing: false,
                            ..
                        },
                        PagevecOp::Insert {
                            is_huge_2m: true,
                            reset_existing: false,
                            ..
                        },
                    ) => true,
                    (PagevecOp::Remove { .. }, PagevecOp::Insert { .. })
                        if numa_topology_replaced() =>
                    {
                        // Drain the pending Remove first so cross-shard
                        // reconciliation clears any node on the old shard
                        // before inserting onto the new topology's shard.
                        true
                    }
                    _ => false,
                };
                if need_pre_drain {
                    need_drain = true;
                    return false;
                }
                pv.coalesce_at_on_cpu(cpu_id, existing_idx, op, None);
                sync_slot_metadata_locked(cpu_id, slot, pv);
            } else if pv.len < LRU_PAGEVEC_CAP {
                pv.push_on_cpu(cpu_id, op, None);
                mark_slot_pending_locked(cpu_id, slot, pv, op);
            } else {
                need_drain = true;
                return false;
            }
            need_drain = pv.len >= LRU_PAGEVEC_CAP;
            true
        });
        if need_drain {
            drain_cpu_pagevec(cpu_id);
        }
        if enqueued {
            break;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LocalPagevecAccess {
    Hit(bool),
    SubpageRemoved,
    HugeHeadRemoved,
    Contended,
    Miss,
}

#[inline]
fn apply_mark_accessed_entry_locked(slot: &PerCpuPagevecSlot, pv: &mut LruPagevec, idx: usize) {
    let mut op = pv.entries[idx];
    if let PagevecOp::Insert {
        active_hint,
        pre_access,
        post_access,
        ..
    } = &mut op
    {
        if *active_hint {
            *post_access = post_access.saturating_add(1).min(1);
        } else {
            *pre_access = pre_access.saturating_add(1).min(3);
        }
        let old_reset_seq = pv.reset_seqs[idx];
        let old_kind_seq = pv.kind_seqs[idx];
        pv.remove_at(idx);
        pv.push_with_meta(op, old_reset_seq, Some(old_kind_seq));
        slot.head_seq.store(pv.head_seq(), Ordering::Release);
    }
}

#[inline]
fn apply_mark_accessed_in_pagevec_locked(
    slot: &PerCpuPagevecSlot,
    pv: &mut LruPagevec,
    phys_aligned: u64,
) -> LocalPagevecAccess {
    let Some(idx) = pv.find_idx_or_huge_head(phys_aligned) else {
        return LocalPagevecAccess::Miss;
    };
    match pv.entries[idx] {
        PagevecOp::Insert {
            phys_aligned: entry_phys,
            is_huge_2m: false,
            reset_existing: true,
            ..
        } if entry_phys != phys_aligned => {
            // A coalesced `Remove -> 4 KiB Insert` at `huge_head` invalidates
            // any obsolete committed 2 MiB huge page at `huge_head` without
            // covering interior subpage `phys_aligned`.
            LocalPagevecAccess::HugeHeadRemoved
        }
        PagevecOp::Insert {
            phys_aligned: entry_phys,
            ..
        } if entry_phys != phys_aligned => {
            // A pending 2 MiB huge head must not intercept accesses to an
            // interior 4 KiB subpage (`phys_aligned != huge_head`) because an
            // exact 4 KiB entry may already exist in the shard or another CPU's
            // pagevec and takes precedence per `DynamicLruShard::mark_accessed`.
            // Fall through so the caller drains and resolves exact-match first.
            LocalPagevecAccess::Miss
        }
        PagevecOp::Insert { .. } => {
            apply_mark_accessed_entry_locked(slot, pv, idx);
            LocalPagevecAccess::Hit(true)
        }
        PagevecOp::Remove {
            phys_aligned: removed_phys,
            ..
        } => {
            let huge_head = phys_aligned & !0x1f_ffff;
            if removed_phys != phys_aligned {
                // Matched `huge_head` via `find_idx_or_huge_head` while accessing a
                // 4 KiB subpage. This `Remove` may belong to a 4 KiB page at
                // `huge_head` (not a 2 MiB huge page), so never suppress an exact
                // 4 KiB match for `phys_aligned`; only invalidate the covering
                // huge-head fallback.
                LocalPagevecAccess::HugeHeadRemoved
            } else if (removed_phys & 0x1f_ffff) != 0 && has_huge_2m_for_head(huge_head) {
                if pv.find_idx(huge_head).is_some_and(|hi| {
                    let e = pv.entries[hi];
                    e.is_remove() || (e.is_reset_existing() && !e.is_huge_2m())
                }) {
                    LocalPagevecAccess::Hit(false)
                } else {
                    // A 4 KiB subpage Remove may be superseded by a newer 2 MiB
                    // huge-page Insert on another CPU or in the shard.
                    LocalPagevecAccess::SubpageRemoved
                }
            } else {
                LocalPagevecAccess::Hit(false)
            }
        }
    }
}

#[inline]
fn apply_mark_accessed_in_local_pagevec(cpu_id: usize, phys_aligned: u64) -> LocalPagevecAccess {
    with_cpu_pagevec(cpu_id, |pv, slot| {
        apply_mark_accessed_in_pagevec_locked(slot, pv, phys_aligned)
    })
}

#[inline]
fn try_apply_mark_accessed_in_pagevec(cpu_id: usize, phys_aligned: u64) -> LocalPagevecAccess {
    try_with_cpu_pagevec(cpu_id, |pv, slot| {
        apply_mark_accessed_in_pagevec_locked(slot, pv, phys_aligned)
    })
    .unwrap_or(LocalPagevecAccess::Contended)
}

/// Track a newly cached/faulted physical frame in the global 2-list LRU
/// (strictly nonblocking: `try_lock` only, skips cleanly on transient
/// contention, resolves pending remote conflicts before adding, and drains full
/// pagevecs non-blockingly without rehashing populated shards).
pub fn lru_track_page(phys_addr: u64, kind: LruPageKind) {
    lru_track_page_with_hooks(phys_addr, kind, || {}, || {});
}

#[cfg(test)]
fn lru_track_page_with_hook(phys_addr: u64, kind: LruPageKind, post_publish_hook: impl FnMut()) {
    lru_track_page_with_hooks(phys_addr, kind, || {}, post_publish_hook);
}

/// Exact-PFN check for whether `slot` currently has an in-flight `Remove` (or
/// `reset_existing` recycle) matching `phys_aligned`:
/// - `Some(false)`: no matching in-flight removal (including unrelated Bloom
///   collisions verified against the detached `inflight_buf`).
/// - `Some(true)`: exact PFN match in `inflight_buf`, or a synthetic
///   bloom-only in-flight marker (`ibuf.len == 0`).
/// - `None`: `inflight_buf.try_lock()` transiently contended during detach/merge.
#[inline]
fn slot_has_inflight_remove_for(
    slot: &PerCpuPagevecSlot,
    phys_aligned: u64,
    bbit: u64,
    start_seq: u64,
) -> Option<bool> {
    if (slot.inflight_remove_bloom.load(Ordering::Acquire) & bbit) == 0 {
        return Some(false);
    }
    match slot.inflight_buf.try_lock() {
        Some(ibuf) => {
            if ibuf.len == 0 {
                return Some((slot.inflight_remove_bloom.load(Ordering::Acquire) & bbit) != 0);
            }
            for i in 0..ibuf.len {
                let e = ibuf.entries[i];
                if e.phys_aligned() == phys_aligned
                    && (e.is_remove() || (e.is_reset_existing() && ibuf.reset_seqs[i] >= start_seq))
                {
                    return Some(true);
                }
            }
            Some(false)
        }
        None => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TrackAttemptOutcome {
    Done { drain_after: bool },
    RetrySpin,
    RetryLocalContended,
    DrainAndRetry,
}

/// Update matching pending 4 KiB Inserts across `target_cpus` in place when
/// shard growth is blocked, verifying no concurrent removal occurred.
/// Returns `(raced_abort, updated_any, remaining_contended_cpus)`.
fn try_update_remote_pending_kind_in_place(
    phys_aligned: u64,
    bbit: u64,
    start_seq: u64,
    kind: LruPageKind,
    watch: &TrackWatchGuard,
    initial_cpus: u64,
    max_retries: usize,
) -> (bool, bool, u64) {
    let mut target_cpus = initial_cpus;
    let mut raced_abort = false;
    let mut updated_any = false;
    let mut contended_cpus = 0u64;
    for retry in 0..max_retries {
        let mut scan = if retry == 0 {
            target_cpus
        } else {
            contended_cpus
        };
        contended_cpus = 0;
        while scan != 0 {
            let rc = scan.trailing_zeros() as usize;
            scan &= scan - 1;
            let rslot = &PER_CPU_PAGEVECS[rc];
            if (rslot.add_bloom.load(Ordering::Acquire) & bbit) == 0 {
                continue;
            }
            // 0 = not-present, 1 = raced abort, 2 = contended, 3 = found/updated insert
            let update_one_cpu = || -> u8 {
                let Some(mut pv_rc) = rslot.pv.try_lock() else {
                    return 2;
                };
                if frame_has_pending_or_inflight_remove_op(phys_aligned, Some(rc), start_seq) {
                    return 1;
                }
                core::sync::atomic::fence(Ordering::SeqCst);
                if has_inflight_remove_guard_for(phys_aligned, bbit)
                    || watch.was_superseded(start_seq, kind)
                {
                    return 1;
                }
                if let Some(idx) = pv_rc.find_idx(phys_aligned) {
                    let e = pv_rc.entries[idx];
                    if (e.is_remove() && pv_rc.seqs[idx] >= start_seq)
                        || (e.is_reset_existing() && pv_rc.reset_seqs[idx] >= start_seq)
                        || (matches!(
                            e,
                            PagevecOp::Insert {
                                kind: LruPageKind::File,
                                ..
                            }
                        ) && kind != LruPageKind::File
                            && pv_rc.kind_seqs[idx] >= start_seq)
                    {
                        return 1;
                    }
                    if !e.is_remove() {
                        if pv_rc.update_kind_and_touch_at(idx, kind) {
                            sync_slot_metadata_locked(rc, rslot, &pv_rc);
                            if kind == LruPageKind::File {
                                notify_file_watchers(phys_aligned, u64::MAX, Some(watch.slot));
                            }
                        }
                        return 3;
                    }
                }
                0
            };
            #[cfg(feature = "host_harness")]
            let st = update_one_cpu();
            #[cfg(not(feature = "host_harness"))]
            let st = x86_64::instructions::interrupts::without_interrupts(update_one_cpu);
            if st == 1 {
                raced_abort = true;
                break;
            } else if st == 2 {
                contended_cpus |= 1u64 << rc;
            } else if st == 3 {
                updated_any = true;
            }
        }
        if raced_abort || contended_cpus == 0 {
            break;
        }
        core::hint::spin_loop();
        target_cpus = contended_cpus;
    }
    (raced_abort, updated_any, contended_cpus)
}

/// Check whether any CPU in `override_cpus` (excluding `local_cpu`) currently
/// holds a newer `File` insert or newer recycle for `phys_aligned`, or remains
/// contended so an `Anon` local override cannot safely proceed over it.
/// Returns `0` = clean, `1` = confirmed newer `File`/recycle/Remove (abort),
/// `2` = transiently contended (retry).
#[inline]
fn check_override_cpus_for_anon(
    override_cpus: u64,
    local_cpu: usize,
    phys_aligned: u64,
    bbit: u64,
    start_seq: u64,
) -> u8 {
    let mut scan = override_cpus & !(1u64 << local_cpu);
    while scan != 0 {
        let rc = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        let rslot = &PER_CPU_PAGEVECS[rc];
        if (rslot.any_bloom.load(Ordering::Acquire) & bbit) == 0 {
            continue;
        }
        match rslot.pv.try_lock() {
            Some(pv_c) => {
                if let Some(idx) = pv_c.find_idx(phys_aligned) {
                    match pv_c.entries[idx] {
                        PagevecOp::Remove { .. } => return 1,
                        PagevecOp::Insert {
                            kind: old_kind,
                            reset_existing,
                            ..
                        } => {
                            if (reset_existing && pv_c.reset_seqs[idx] >= start_seq)
                                || (pv_c.kind_seqs[idx] >= start_seq
                                    && old_kind == LruPageKind::File)
                            {
                                return 1;
                            }
                        }
                    }
                }
            }
            None => {
                let rk = rslot.track_dekker_key.load(Ordering::Acquire);
                if (rk & !0xfff) == phys_aligned && (rk & 1) != 0 {
                    return 1;
                }
                return 2;
            }
        }
    }
    0
}

fn lru_track_page_with_hooks(
    phys_addr: u64,
    kind: LruPageKind,
    mut pre_publish_hook: impl FnMut(),
    mut post_publish_hook: impl FnMut(),
) {
    let phys_aligned = phys_addr & !0xfff;
    let shard_id = shard_for_phys(phys_aligned);
    let cpu_id = current_lru_cpu_id();
    let bbit = pagevec_bloom_bit(phys_aligned);
    // Register exact-PFN watcher strictly BEFORE sampling `PAGEVEC_SEQ` and
    // checking in-flight removal guards (`SeqCst` fence inside `new`), so any
    // concurrent `BatchRemoveGuard`, `LruPagevec::push(Remove|reset_existing)`,
    // `remove_page`, `demote_huge_head`, or higher-priority `File` commit for
    // `phys_aligned` is observed with zero ring overflow and zero false
    // suppression from unrelated frames.
    let Some(watch) = TrackWatchGuard::new(phys_aligned, cpu_id) else {
        return;
    };
    let start_seq = PAGEVEC_SEQ.load(Ordering::Acquire);
    if has_inflight_remove_guard_for(phys_aligned, bbit) || watch.was_superseded(start_seq, kind) {
        return;
    }
    let mut growth_blocked_override_cpus = 0u64;

    // Nonblocking linearizability against pending or in-flight Adds/Removes on
    // other CPUs: inspect PENDING first, then INFLIGHT (producer publishes
    // INFLIGHT before clearing PENDING).
    let mut remote_pending = PENDING_ANY_CPUS.load(Ordering::Acquire) & !(1u64 << cpu_id);
    while remote_pending != 0 {
        let c = remote_pending.trailing_zeros() as usize;
        remote_pending &= remote_pending - 1;
        let slot = &PER_CPU_PAGEVECS[c];
        let b = slot.any_bloom.load(Ordering::Acquire);
        if (b & bbit) == 0 {
            continue;
        }
        // 0 = no match, 1 = contended, 2 = remote pending insert / drain needed,
        // 3 = applied older remove, 4 = concurrent newer remove (abort)
        let resolve_slot = || -> u8 {
            let Some(mut pv_c) = slot.pv.try_lock() else {
                return 1;
            };
            if let Some(idx) = pv_c.find_idx(phys_aligned) {
                match pv_c.entries[idx] {
                    PagevecOp::Remove { anon_delta, .. } => {
                        let rem_seq = pv_c.seqs[idx];
                        if rem_seq >= start_seq {
                            // A concurrent removal queued AFTER our
                            // `lru_track_page` started: abort cleanly without
                            // deleting or overriding the newer removal.
                            return 4;
                        }
                        // If an older in-flight Add on `slot` shares `bbit`,
                        // drain in order rather than applying this Remove
                        // ahead of the in-flight Add.
                        if (slot.inflight_add_bloom.load(Ordering::Acquire) & bbit) != 0 {
                            return 2;
                        }
                        // Apply the older removal to the shard non-blockingly
                        // and drop it from `pv_c` so it cannot later delete our
                        // new entry. If the shard lock is contended or a
                        // runtime NUMA topology replacement requires cross-shard
                        // reconciliation, return `status = 2` so we drain
                        // cleanly instead of aborting or mis-accounting.
                        if numa_topology_replaced()
                            && ((LRU_SHARDS_NONEMPTY_MASK.load(Ordering::Acquire)
                                & valid_lru_shard_mask())
                                & !(1u32 << shard_id))
                                != 0
                        {
                            return 2;
                        }
                        if try_with_lru_shard(shard_id, |shard, static_nodes, static_buckets| {
                            let _ = shard.remove_page_with_seq(
                                static_nodes,
                                static_buckets,
                                phys_aligned,
                                rem_seq,
                                Some(watch.slot),
                            );
                            shard.apply_anon_delta(anon_delta);
                        })
                        .is_none()
                        {
                            return 2;
                        }
                        pv_c.remove_at(idx);
                        sync_slot_metadata_locked(c, slot, &pv_c);
                        return 3;
                    }
                    PagevecOp::Insert {
                        kind: old_kind,
                        reset_existing,
                        ..
                    } => {
                        if (reset_existing && pv_c.reset_seqs[idx] >= start_seq)
                            || (pv_c.kind_seqs[idx] >= start_seq
                                && old_kind == LruPageKind::File
                                && kind != LruPageKind::File)
                        {
                            // A concurrent newer recycle or concurrent
                            // higher-priority `File` insert takes precedence
                            // over our `Anon` track: abort cleanly instead of
                            // draining and overwriting it.
                            return 4;
                        }
                        // A remote CPU holds an older (or lower-priority)
                        // pending Insert for this frame: drain pending
                        // pagevecs in exact global `seq` order outside
                        // `without_interrupts` before queueing our local insert.
                        return 2;
                    }
                }
            }
            0
        };
        let mut status = 0u8;
        for _ in 0..16 {
            #[cfg(feature = "host_harness")]
            {
                status = resolve_slot();
            }
            #[cfg(not(feature = "host_harness"))]
            {
                status = x86_64::instructions::interrupts::without_interrupts(resolve_slot);
            }
            if status != 1 {
                break;
            }
            core::hint::spin_loop();
        }
        if status == 1 {
            // `slot.pv` remained contended through 16 spins without establishing
            // an exact-PFN conflict: defer exact-PFN verification to the Dekker
            // publish-then-recheck retry loop below (which still triggers a
            // drain/kind transition if an older remote Insert or Remove is
            // observed once unlocked, and rejects any real removal) so
            // unrelated Bloom collisions never silently discard tracking.
            status = 0;
        }
        if status == 3 {
            if watch.was_superseded(start_seq, kind) {
                return;
            }
        } else if status == 2 {
            let drain = try_drain_all_pagevecs_opts_for(
                can_alloc_large_lru_buckets(),
                Some((phys_aligned, start_seq)),
            );
            if drain.removed_watched || watch.was_superseded(start_seq, kind) {
                return;
            }
            if (drain.contended_shards & (1u32 << shard_id)) != 0 {
                return;
            }
            if (drain.growth_blocked_shards & (1u32 << shard_id)) != 0
                && frame_has_pending_or_inflight_pagevec_op(phys_aligned)
            {
                let (raced_abort, updated_any, contended_cpus) =
                    try_update_remote_pending_kind_in_place(
                        phys_aligned,
                        bbit,
                        start_seq,
                        kind,
                        &watch,
                        PENDING_ADD_CPUS.load(Ordering::Acquire),
                        8,
                    );
                if raced_abort {
                    return;
                }
                if contended_cpus == 0 && updated_any {
                    return;
                }
                growth_blocked_override_cpus = contended_cpus;
                break;
            }
        } else if status != 0 {
            return;
        }
    }

    // Abort on any exact-PFN matching in-flight Remove (so we never resurrect
    // a frame being unmapped), without silently discarding unrelated Bloom
    // collisions. An older in-flight Add (`INFLIGHT_ADD_CPUS`) does NOT abort
    // here: both `try_drain_all_pagevecs_opts_for` (`inflight_shards`) and
    // `drain_pagevecs_merged_up_to` (`flush_lock`) strictly serialize our newer
    // local Insert AFTER the in-flight Add commits.
    let mut inflight_rem = INFLIGHT_REMOVE_CPUS.load(Ordering::Acquire);
    while inflight_rem != 0 {
        let c = inflight_rem.trailing_zeros() as usize;
        inflight_rem &= inflight_rem - 1;
        let slot = &PER_CPU_PAGEVECS[c];
        for _ in 0..8 {
            match slot_has_inflight_remove_for(slot, phys_aligned, bbit, start_seq) {
                Some(true) => return,
                Some(false) => break,
                None => core::hint::spin_loop(),
            }
        }
    }

    let op = PagevecOp::Insert {
        phys_aligned,
        kind,
        is_huge_2m: false,
        active_hint: false,
        pre_access: 0,
        post_access: 0,
        reset_existing: false,
        anon_delta: 0,
    };

    // Encode `(phys_aligned | is_file_bit | valid_bit=2)` so concurrent fresh
    // inserts for the same frame on two CPUs have a strict total order even
    // across different kinds (`File` wins over `Anon`; equal kinds break ties
    // by lower `cpu_id`), guaranteeing neither dual-insert nor dual-rollback.
    let my_is_file = kind == LruPageKind::File;
    let dekker_key = phys_aligned | if my_is_file { 3 } else { 2 };
    pre_publish_hook();
    let mut last_drain = NonblockingDrainOutcome::default();
    let mut drain_attempts = 0usize;
    let mut attempt_idx = 0usize;
    let mut local_lock_retries = 0usize;
    loop {
        let attempt = || -> TrackAttemptOutcome {
            let slot = &PER_CPU_PAGEVECS[cpu_id];
            let Some(mut pv) = slot.pv.try_lock() else {
                return TrackAttemptOutcome::RetryLocalContended;
            };
            let mut published_dekker_key = 0u64;
            let (prior_remove, was_existing_insert) = if let Some(existing_idx) =
                pv.find_idx(phys_aligned)
            {
                // If a pending 4 KiB Insert changes `kind` (e.g. Anon <-> File),
                // drain first so an `Anon -> File -> Anon` sequence preserves
                // its MRU list-front move against the committed shard. If
                // draining could not proceed because shard growth is blocked,
                // update the pending entry's kind in place on the retry so
                // it never commits under the stale kind.
                if let PagevecOp::Insert {
                    kind: old_kind,
                    is_huge_2m: false,
                    reset_existing,
                    ..
                } = pv.entries[existing_idx]
                {
                    if (reset_existing && pv.reset_seqs[existing_idx] >= start_seq)
                        || (pv.kind_seqs[existing_idx] >= start_seq
                            && old_kind == LruPageKind::File
                            && kind != LruPageKind::File)
                    {
                        // A newer recycle or concurrent higher-priority
                        // `File` insert already queued on this CPU after
                        // our `start_seq`: abort cleanly instead of
                        // draining or downgrading it.
                        return TrackAttemptOutcome::Done { drain_after: false };
                    }
                    if old_kind != kind {
                        if (drain_attempts > 0
                            && (last_drain.growth_blocked_shards & (1u32 << shard_id)) != 0)
                            || growth_blocked_override_cpus != 0
                        {
                            if !my_is_file && growth_blocked_override_cpus != 0 {
                                match check_override_cpus_for_anon(
                                    growth_blocked_override_cpus,
                                    cpu_id,
                                    phys_aligned,
                                    bbit,
                                    start_seq,
                                ) {
                                    1 => {
                                        return TrackAttemptOutcome::Done { drain_after: false };
                                    }
                                    2 => return TrackAttemptOutcome::RetrySpin,
                                    _ => {}
                                }
                            }
                            if !frame_has_pending_or_inflight_remove_op(
                                phys_aligned,
                                Some(cpu_id),
                                start_seq,
                            ) && !(pv.entries[existing_idx].is_reset_existing()
                                && pv.reset_seqs[existing_idx] >= start_seq)
                            {
                                core::sync::atomic::fence(Ordering::SeqCst);
                                if !has_inflight_remove_guard_for(phys_aligned, bbit)
                                    && !watch.was_superseded(start_seq, kind)
                                    && pv.update_kind_and_touch_at(existing_idx, kind)
                                {
                                    sync_slot_metadata_locked(cpu_id, slot, &pv);
                                    if my_is_file {
                                        notify_file_watchers(
                                            phys_aligned,
                                            u64::MAX,
                                            Some(watch.slot),
                                        );
                                    }
                                }
                            }
                            return TrackAttemptOutcome::Done { drain_after: false };
                        }
                        return TrackAttemptOutcome::DrainAndRetry;
                    } else if growth_blocked_override_cpus != 0 {
                        if !my_is_file {
                            match check_override_cpus_for_anon(
                                growth_blocked_override_cpus,
                                cpu_id,
                                phys_aligned,
                                bbit,
                                start_seq,
                            ) {
                                1 => {
                                    return TrackAttemptOutcome::Done { drain_after: false };
                                }
                                2 => return TrackAttemptOutcome::RetrySpin,
                                _ => {}
                            }
                        }
                        // Refresh our local Insert's `seq` strictly after any
                        // contended remote CPU's older Insert so global merge
                        // applies our requested `kind` last.
                        if !frame_has_pending_or_inflight_remove_op(
                            phys_aligned,
                            Some(cpu_id),
                            start_seq,
                        ) && !(pv.entries[existing_idx].is_reset_existing()
                            && pv.reset_seqs[existing_idx] >= start_seq)
                        {
                            core::sync::atomic::fence(Ordering::SeqCst);
                            if !has_inflight_remove_guard_for(phys_aligned, bbit)
                                && !watch.was_superseded(start_seq, kind)
                            {
                                let updated = pv.entries[existing_idx];
                                let old_reset_seq = pv.reset_seqs[existing_idx];
                                pv.remove_at(existing_idx);
                                pv.push_with_meta(updated, old_reset_seq, None);
                                sync_slot_metadata_locked(cpu_id, slot, &pv);
                                if my_is_file {
                                    notify_file_watchers(phys_aligned, u64::MAX, Some(watch.slot));
                                }
                            }
                        }
                        return TrackAttemptOutcome::Done { drain_after: false };
                    }
                }
                let prior = match pv.entries[existing_idx] {
                    r @ PagevecOp::Remove { .. } => {
                        if pv.seqs[existing_idx] >= start_seq {
                            // A local removal (e.g. `lru_anon_account_remove_sync`)
                            // was queued AFTER our `lru_track_page` started:
                            // leave that newer removal intact and abort so
                            // we never resurrect the freed frame.
                            return TrackAttemptOutcome::Done { drain_after: false };
                        }
                        if numa_topology_replaced() {
                            // Drain the pending Remove before inserting so
                            // cross-shard reconciliation removes any node left
                            // on an older topology shard.
                            return TrackAttemptOutcome::DrainAndRetry;
                        }
                        Some((
                            existing_idx,
                            r,
                            pv.seqs[existing_idx],
                            pv.reset_seqs[existing_idx],
                            pv.kind_seqs[existing_idx],
                        ))
                    }
                    _ => None,
                };
                let was_ins = prior.is_none();
                pv.coalesce_at_on_cpu(cpu_id, existing_idx, op, Some(watch.slot));
                sync_slot_metadata_locked(cpu_id, slot, &pv);
                (prior, was_ins)
            } else if pv.len < LRU_PAGEVEC_CAP {
                // Publish `track_dekker_key` strictly BEFORE `add_bloom` /
                // `PENDING_ADD_CPUS`. Set `DEKKER_FRESH_BLOOM_BIT` (bit 3)
                // ONLY when `slot.any_bloom` had NO prior entry matching
                // `bbit`, proving to a concurrent CPU inserting a distinct PFN
                // with the same Bloom bit that `pv[cpu_id]` contains no prior
                // entry for that remote PFN.
                const DEKKER_FRESH_BLOOM_BIT: u64 = 8;
                let fresh_bloom = (slot.any_bloom.load(Ordering::Relaxed) & bbit) == 0;
                let key = dekker_key
                    | if fresh_bloom {
                        DEKKER_FRESH_BLOOM_BIT
                    } else {
                        0
                    };
                slot.track_dekker_key.store(key, Ordering::Release);
                published_dekker_key = key;
                pv.push_on_cpu(cpu_id, op, Some(watch.slot));
                mark_slot_pending_locked(cpu_id, slot, &pv, op);
                (None, false)
            } else {
                return TrackAttemptOutcome::DrainAndRetry;
            };

            post_publish_hook();

            // Dekker publish-then-recheck while still holding `pv[cpu_id]` so
            // rollback is atomic and cannot fail on local lock contention or
            // race with a newer insertion. Check remote PENDING/INFLIGHT masks
            // strictly BEFORE checking `has_inflight_remove_guard_for` and
            // `watch.was_removed()` so a concurrent removal that commits and
            // clears `INFLIGHT_REMOVE_CPUS` mid-check cannot slip past both.
            core::sync::atomic::fence(Ordering::SeqCst);
            let mut contended_bloom_rollback = false;
            let mut remote_needs_drain = false;
            let mut raced_conflict =
                match slot_has_inflight_remove_for(slot, phys_aligned, bbit, start_seq) {
                    Some(hit) => hit,
                    None => {
                        contended_bloom_rollback = true;
                        true
                    }
                };
            let mut remote_conflict = if raced_conflict {
                0
            } else {
                (PENDING_ANY_CPUS.load(Ordering::Acquire)
                    | INFLIGHT_REMOVE_CPUS.load(Ordering::Acquire))
                    & !(1u64 << cpu_id)
            };
            // Defer stamping `DEKKER_LOST_BIT` on lower-priority same-PFN
            // remote keys until ALL remote and removal checks pass so we never
            // mark a remote tracker lost and then roll back ourselves due to an
            // unrelated Bloom collision on another CPU.
            let mut won_mask = 0u64;
            let mut won_keys = [0u64; cpu_local::MAX_CPUS];
            while remote_conflict != 0 {
                let c = remote_conflict.trailing_zeros() as usize;
                remote_conflict &= remote_conflict - 1;
                let rslot = &PER_CPU_PAGEVECS[c];
                if (growth_blocked_override_cpus & (1u64 << c)) != 0 {
                    if (rslot.any_bloom.load(Ordering::Acquire) & bbit) != 0 {
                        match rslot.pv.try_lock() {
                            Some(pv_c) => {
                                if let Some(idx) = pv_c.find_idx(phys_aligned) {
                                    match pv_c.entries[idx] {
                                        PagevecOp::Remove { .. } => {
                                            if pv_c.seqs[idx] < start_seq {
                                                remote_needs_drain = true;
                                            }
                                            raced_conflict = true;
                                            break;
                                        }
                                        PagevecOp::Insert {
                                            kind: old_kind,
                                            reset_existing,
                                            ..
                                        } => {
                                            if (reset_existing && pv_c.reset_seqs[idx] >= start_seq)
                                                || (pv_c.kind_seqs[idx] >= start_seq
                                                    && old_kind == LruPageKind::File
                                                    && kind != LruPageKind::File)
                                            {
                                                raced_conflict = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                            None => {
                                let rk = rslot.track_dekker_key.load(Ordering::Acquire);
                                let higher_file_key =
                                    (rk & !0xfff) == phys_aligned && (rk & 1) != 0 && !my_is_file;
                                if higher_file_key {
                                    raced_conflict = true;
                                    break;
                                }
                                if !my_is_file
                                    || (rslot.remove_bloom.load(Ordering::Acquire) & bbit) != 0
                                {
                                    contended_bloom_rollback = true;
                                    raced_conflict = true;
                                    break;
                                }
                            }
                        }
                    }
                    match slot_has_inflight_remove_for(rslot, phys_aligned, bbit, start_seq) {
                        Some(true) => {
                            raced_conflict = true;
                            break;
                        }
                        Some(false) => {}
                        None => {
                            contended_bloom_rollback = true;
                            raced_conflict = true;
                            break;
                        }
                    }
                    continue;
                }
                if (rslot.any_bloom.load(Ordering::Acquire) & bbit) != 0 {
                    let remote_key_before = rslot.track_dekker_key.load(Ordering::Acquire);
                    let exact_or_contended = match rslot.pv.try_lock() {
                        Some(pv_c) => {
                            if let Some(idx) = pv_c.find_idx(phys_aligned) {
                                match pv_c.entries[idx] {
                                    PagevecOp::Remove { .. } => {
                                        if pv_c.seqs[idx] < start_seq {
                                            // Older remote Remove missed due to
                                            // `resolve_slot` contention: drain
                                            // it before queueing our Insert.
                                            remote_needs_drain = true;
                                        }
                                        true
                                    }
                                    PagevecOp::Insert {
                                        kind: old_kind,
                                        is_huge_2m,
                                        reset_existing,
                                        ..
                                    } => {
                                        if !(reset_existing && pv_c.reset_seqs[idx] >= start_seq)
                                            && !is_huge_2m
                                            && old_kind != kind
                                            && (pv_c.kind_seqs[idx] < start_seq
                                                || (my_is_file && old_kind != LruPageKind::File))
                                        {
                                            // Older (or lower-priority) remote
                                            // 4 KiB Insert with a different
                                            // kind whose slot was contended in
                                            // `resolve_slot` (using `kind_seqs`
                                            // so `lru_mark_accessed` touches
                                            // never disguise an older `File`
                                            // insert as a newer competitor):
                                            // drain and apply the requested
                                            // kind transition.
                                            remote_needs_drain = true;
                                        }
                                        true
                                    }
                                }
                            } else {
                                false
                            }
                        }
                        None => {
                            const DEKKER_FRESH_BLOOM_BIT: u64 = 8;
                            const DEKKER_COMMITTING_BIT: u64 = 16;
                            const DEKKER_WINNER_STAMP_BIT: u64 = 32;
                            let mut lost_same_pfn_tie = false;
                            let mut check_rk = |rk: u64| -> bool {
                                if rk == 0 {
                                    return false;
                                }
                                if (rk & !0xfff) == phys_aligned {
                                    let remote_is_file = (rk & 1) != 0;
                                    if (rk & DEKKER_COMMITTING_BIT) != 0 {
                                        if my_is_file && !remote_is_file {
                                            // Remote is finishing its 3-instruction
                                            // `Anon` commit while holding `pv[c]`:
                                            // spin/retry (`contended_bloom_rollback`)
                                            // until `pv[c]` unlocks, then drain and
                                            // apply `File` cleanly without wasting
                                            // nonblocking drain attempts on a held lock.
                                            return false;
                                        }
                                        lost_same_pfn_tie = true;
                                        return false;
                                    }
                                    let higher_prio = (my_is_file && !remote_is_file)
                                        || (my_is_file == remote_is_file && cpu_id < c);
                                    if !higher_prio {
                                        // Lower-priority same-PFN loser must
                                        // yield without retrying (otherwise a
                                        // losing `Anon` tracker could retry
                                        // after the winning `File` drained and
                                        // overwrite it).
                                        lost_same_pfn_tie = true;
                                        return false;
                                    }
                                    if (rk & DEKKER_WINNER_STAMP_BIT) != 0 {
                                        return true;
                                    }
                                    won_mask |= 1u64 << c;
                                    won_keys[c] = rk;
                                    true
                                } else {
                                    let remote_phys = rk & !0xfff;
                                    (rk & DEKKER_FRESH_BLOOM_BIT) != 0
                                        && pagevec_bloom_bit(remote_phys) == bbit
                                        && (rslot.remove_bloom.load(Ordering::Acquire) & bbit) == 0
                                }
                            };
                            let won = published_dekker_key != 0
                                && (check_rk(remote_key_before)
                                    || check_rk(rslot.track_dekker_key.load(Ordering::Acquire)));
                            if !won && !lost_same_pfn_tie && !remote_needs_drain {
                                contended_bloom_rollback = true;
                            }
                            !won
                        }
                    };
                    if exact_or_contended {
                        raced_conflict = true;
                        break;
                    }
                }
                match slot_has_inflight_remove_for(rslot, phys_aligned, bbit, start_seq) {
                    Some(true) => {
                        raced_conflict = true;
                        break;
                    }
                    Some(false) => {}
                    None => {
                        contended_bloom_rollback = true;
                        raced_conflict = true;
                        break;
                    }
                }
            }
            if !raced_conflict {
                core::sync::atomic::fence(Ordering::SeqCst);
                if has_inflight_remove_guard_for(phys_aligned, bbit)
                    || watch.was_superseded(start_seq, kind)
                {
                    raced_conflict = true;
                }
            }
            const DEKKER_LOST_BIT: u64 = 4;
            const DEKKER_COMMITTING_BIT: u64 = 16;
            const DEKKER_WINNER_STAMP_BIT: u64 = 32;
            let mut prev_dekker_on_rollback = 0u64;
            if published_dekker_key != 0 {
                if !raced_conflict {
                    // Atomically lock in our commit state (`DEKKER_COMMITTING_BIT`)
                    // while keeping our non-zero `(phys_aligned | kind)` key
                    // published until STRICTLY AFTER `drop(pv)`: no concurrent
                    // lower-priority loser observing `pv.try_lock() == None` can
                    // ever read a zero remote key and misclassify the conflict
                    // as retryable Bloom contention.
                    if slot
                        .track_dekker_key
                        .compare_exchange(
                            published_dekker_key,
                            published_dekker_key | DEKKER_COMMITTING_BIT,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_err()
                    {
                        raced_conflict = true;
                        contended_bloom_rollback = false;
                        remote_needs_drain = false;
                    } else {
                        let mut wm = won_mask;
                        while wm != 0 {
                            let tc = wm.trailing_zeros() as usize;
                            wm &= wm - 1;
                            let trk = won_keys[tc];
                            let stamp_res = PER_CPU_PAGEVECS[tc].track_dekker_key.fetch_update(
                                Ordering::AcqRel,
                                Ordering::Acquire,
                                |cur| {
                                    if cur == 0 || (cur & DEKKER_COMMITTING_BIT) != 0 {
                                        return None;
                                    }
                                    if (cur & !(DEKKER_LOST_BIT | DEKKER_WINNER_STAMP_BIT))
                                        != (trk & !(DEKKER_LOST_BIT | DEKKER_WINNER_STAMP_BIT))
                                    {
                                        return None;
                                    }
                                    Some(cur | DEKKER_LOST_BIT | DEKKER_WINNER_STAMP_BIT)
                                },
                            );
                            if stamp_res.is_err() {
                                let mut pv_tc_opt = PER_CPU_PAGEVECS[tc].pv.try_lock();
                                if pv_tc_opt.is_none() {
                                    for _ in 0..4 {
                                        core::hint::spin_loop();
                                        pv_tc_opt = PER_CPU_PAGEVECS[tc].pv.try_lock();
                                        if pv_tc_opt.is_some() {
                                            break;
                                        }
                                    }
                                }
                                match pv_tc_opt {
                                    Some(pv_tc) => {
                                        if pv_tc.find_idx(phys_aligned).is_some() {
                                            raced_conflict = true;
                                            if my_is_file && (trk & 1) == 0 {
                                                remote_needs_drain = true;
                                            } else {
                                                contended_bloom_rollback = false;
                                            }
                                            slot.track_dekker_key.store(
                                                published_dekker_key | DEKKER_LOST_BIT,
                                                Ordering::Release,
                                            );
                                            break;
                                        }
                                    }
                                    None => {
                                        // Transiently contended `pv_tc`: retry
                                        // instead of abandoning in case `tc`
                                        // already rolled back.
                                        raced_conflict = true;
                                        contended_bloom_rollback = true;
                                        slot.track_dekker_key.store(
                                            published_dekker_key | DEKKER_LOST_BIT,
                                            Ordering::Release,
                                        );
                                        break;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    prev_dekker_on_rollback = slot
                        .track_dekker_key
                        .fetch_or(DEKKER_LOST_BIT, Ordering::AcqRel);
                }
            }
            if !raced_conflict && my_is_file {
                // Permanently notify every currently active `Anon`
                // `TrackWatchGuard` watching `phys_aligned` strictly BEFORE
                // dropping `pv` (using `u64::MAX` since every watcher active
                // right now overlapped our `File` commit, even if `File`
                // reserved its pagevec sequence before `Anon` sampled
                // `start_seq`), so no retrying `Anon` loser can ever overwrite
                // our winning `File` classification.
                notify_file_watchers(phys_aligned, u64::MAX, Some(watch.slot));
            }
            let mut res = if raced_conflict && !was_existing_insert {
                if let Some((orig_idx, orig_remove, orig_seq, orig_reset_seq, orig_kind_seq)) =
                    prior_remove
                {
                    pv.restore_moved_at(
                        orig_idx,
                        orig_remove,
                        orig_seq,
                        orig_reset_seq,
                        orig_kind_seq,
                    );
                    sync_slot_metadata_locked(cpu_id, slot, &pv);
                } else if let Some(idx) = pv.find_idx(phys_aligned) {
                    pv.remove_at(idx);
                    sync_slot_metadata_locked(cpu_id, slot, &pv);
                }
                if remote_needs_drain {
                    TrackAttemptOutcome::DrainAndRetry
                } else if contended_bloom_rollback {
                    TrackAttemptOutcome::RetrySpin
                } else {
                    TrackAttemptOutcome::Done { drain_after: false }
                }
            } else {
                TrackAttemptOutcome::Done {
                    drain_after: pv.len >= LRU_PAGEVEC_CAP,
                }
            };
            drop(pv);
            if published_dekker_key != 0 {
                let final_k = slot.track_dekker_key.swap(0, Ordering::AcqRel);
                if raced_conflict
                    && (((prev_dekker_on_rollback | final_k) & DEKKER_WINNER_STAMP_BIT) != 0
                        || watch.was_superseded(start_seq, kind))
                {
                    // A higher-priority same-PFN winner stamped our key or
                    // committed `File` to our watch slot: yield cleanly without
                    // retrying.
                    res = TrackAttemptOutcome::Done { drain_after: false };
                }
            }
            res
        };
        #[cfg(feature = "host_harness")]
        let outcome = {
            let mut attempt = attempt;
            attempt()
        };
        #[cfg(not(feature = "host_harness"))]
        let outcome = x86_64::instructions::interrupts::without_interrupts(attempt);
        match outcome {
            TrackAttemptOutcome::RetryLocalContended => {
                if watch.was_superseded(start_seq, kind) {
                    return;
                }
                if local_lock_retries < 16 {
                    local_lock_retries += 1;
                    core::hint::spin_loop();
                    continue;
                }
                return;
            }
            TrackAttemptOutcome::RetrySpin => {
                if watch.was_superseded(start_seq, kind) {
                    return;
                }
                attempt_idx += 1;
                if attempt_idx >= 16 {
                    break;
                }
                for _ in 0..=cpu_id.min(7) {
                    core::hint::spin_loop();
                }
                continue;
            }
            TrackAttemptOutcome::DrainAndRetry => {
                if watch.was_superseded(start_seq, kind) {
                    return;
                }
                if drain_attempts >= 2 {
                    break;
                }
                drain_attempts += 1;
                last_drain = try_drain_all_pagevecs_opts_for(
                    can_alloc_large_lru_buckets(),
                    Some((phys_aligned, start_seq)),
                );
                if last_drain.removed_watched || watch.was_superseded(start_seq, kind) {
                    return;
                }
                if (last_drain.growth_blocked_shards & (1u32 << shard_id)) != 0
                    && frame_has_pending_or_inflight_pagevec_op(phys_aligned)
                {
                    let (raced_abort, updated_any, contended_cpus) =
                        try_update_remote_pending_kind_in_place(
                            phys_aligned,
                            bbit,
                            start_seq,
                            kind,
                            &watch,
                            PENDING_ADD_CPUS.load(Ordering::Acquire),
                            8,
                        );
                    if raced_abort {
                        return;
                    }
                    if contended_cpus == 0 && updated_any {
                        return;
                    }
                    growth_blocked_override_cpus |= contended_cpus;
                }
                continue;
            }
            TrackAttemptOutcome::Done { drain_after } => {
                if drain_after {
                    let _ = try_drain_all_pagevecs_opts(can_alloc_large_lru_buckets());
                }
                return;
            }
        }
    }
    // If a growth-blocked remote CPU held a matching pending Insert — or if
    // `my_is_file` exhausted retries while a concurrent `Anon` was committing
    // to another CPU's pagevec — run a bounded nonblocking reconciliation loop
    // that upgrades any matching pending remote Insert in place and, when
    // clear, commits directly into a healthy unblocked shard (always paired
    // with `notify_file_watchers(u64::MAX)` + post-commit pending/in-flight
    // verification while holding the shard lock).
    let shard_contended = (last_drain.contended_shards & (1u32 << shard_id)) != 0;
    let shard_growth_blocked = (last_drain.growth_blocked_shards & (1u32 << shard_id)) != 0;
    let mut remote_upgrade_cpus = if growth_blocked_override_cpus != 0 {
        growth_blocked_override_cpus
    } else if my_is_file && frame_has_pending_or_inflight_pagevec_op(phys_aligned) {
        PENDING_ADD_CPUS.load(Ordering::Acquire)
    } else {
        0
    };
    for _round in 0..8 {
        if watch.was_superseded(start_seq, kind) {
            return;
        }
        if remote_upgrade_cpus != 0 {
            let (raced_abort, updated_remote, pending_retry) =
                try_update_remote_pending_kind_in_place(
                    phys_aligned,
                    bbit,
                    start_seq,
                    kind,
                    &watch,
                    remote_upgrade_cpus,
                    16,
                );
            if raced_abort || (pending_retry == 0 && updated_remote) {
                return;
            }
            remote_upgrade_cpus = pending_retry;
        }
        if shard_contended {
            return;
        }
        let mut retry_round = false;
        let mut finished = false;
        let locked = try_with_lru_shard(shard_id, |shard, static_nodes, static_buckets| {
            if frame_has_pending_or_inflight_remove_op(phys_aligned, None, start_seq) {
                finished = true;
                return;
            }
            core::sync::atomic::fence(Ordering::SeqCst);
            if has_inflight_remove_guard_for(phys_aligned, bbit)
                || watch.was_superseded(start_seq, kind)
            {
                finished = true;
                return;
            }
            if !my_is_file {
                if frame_has_pending_or_inflight_pagevec_op(phys_aligned) {
                    finished = true;
                    return;
                }
                if shard_growth_blocked
                    && !shard
                        .hash_find(static_nodes, static_buckets, phys_aligned)
                        .is_some_and(|i| shard.node(static_nodes, i).kind != kind)
                {
                    finished = true;
                    return;
                }
                shard.ensure_init(static_nodes, static_buckets);
                let _ = shard.try_insert_or_update(
                    static_nodes,
                    static_buckets,
                    phys_aligned,
                    kind,
                    false,
                    false,
                    0,
                    0,
                    false,
                );
                finished = true;
                return;
            }

            // `File` direct/reconciliation path while holding the shard lock:
            // first upgrade any pending remote `Anon` insert in place and check
            // for any matching in-flight `Add` (which cannot commit to this
            // shard until we release the shard lock).
            let mut upgraded_pending = false;
            let mut still_contended_cpus = 0u64;
            let mut padd = PENDING_ADD_CPUS.load(Ordering::Acquire);
            while padd != 0 {
                let rc = padd.trailing_zeros() as usize;
                padd &= padd - 1;
                let rslot = &PER_CPU_PAGEVECS[rc];
                if (rslot.add_bloom.load(Ordering::Acquire) & bbit) == 0 {
                    continue;
                }
                let mut checked = false;
                for _ in 0..8 {
                    if let Some(mut pv_rc) = rslot.pv.try_lock() {
                        if let Some(idx) = pv_rc.find_idx(phys_aligned) {
                            let e = pv_rc.entries[idx];
                            if e.is_remove()
                                || (e.is_reset_existing() && pv_rc.reset_seqs[idx] >= start_seq)
                            {
                                finished = true;
                                return;
                            }
                            if pv_rc.update_kind_and_touch_at(idx, LruPageKind::File) {
                                sync_slot_metadata_locked(rc, rslot, &pv_rc);
                            }
                            upgraded_pending = true;
                        }
                        checked = true;
                        break;
                    }
                    core::hint::spin_loop();
                }
                if !checked {
                    still_contended_cpus |= 1u64 << rc;
                }
            }
            let mut still_inflight = false;
            let mut iadd = INFLIGHT_ADD_CPUS.load(Ordering::Acquire);
            while iadd != 0 {
                let rc = iadd.trailing_zeros() as usize;
                iadd &= iadd - 1;
                let rslot = &PER_CPU_PAGEVECS[rc];
                if (rslot.inflight_add_bloom.load(Ordering::Acquire) & bbit) == 0 {
                    continue;
                }
                let exact_or_contended = rslot.inflight_buf.try_lock().map_or(true, |ibuf| {
                    ibuf.len == 0
                        || (0..ibuf.len).any(|i| {
                            let e = ibuf.entries[i];
                            e.phys_aligned() == phys_aligned && !e.is_remove()
                        })
                });
                if exact_or_contended {
                    still_inflight = true;
                    break;
                }
            }
            if still_contended_cpus != 0 || still_inflight {
                remote_upgrade_cpus = still_contended_cpus;
                retry_round = true;
                return;
            }
            if upgraded_pending {
                notify_file_watchers(phys_aligned, u64::MAX, Some(watch.slot));
                finished = true;
                return;
            }
            if shard_growth_blocked
                && !shard
                    .hash_find(static_nodes, static_buckets, phys_aligned)
                    .is_some_and(|i| shard.node(static_nodes, i).kind != LruPageKind::File)
            {
                finished = true;
                return;
            }
            shard.ensure_init(static_nodes, static_buckets);
            if shard.try_insert_or_update(
                static_nodes,
                static_buckets,
                phys_aligned,
                LruPageKind::File,
                false,
                false,
                0,
                0,
                false,
            ) {
                notify_file_watchers(phys_aligned, u64::MAX, Some(watch.slot));
                core::sync::atomic::fence(Ordering::SeqCst);
                // Re-check for any `Anon` that slipped into `PENDING_ADD_CPUS`
                // or `INFLIGHT_ADD_CPUS` between our pre-check and
                // `notify_file_watchers`: upgrade immediately if unlocked, or
                // retry after releasing the shard lock so it can never drain
                // over our committed `File` classification.
                let mut post_contended = 0u64;
                let mut post_padd = PENDING_ADD_CPUS.load(Ordering::Acquire);
                while post_padd != 0 {
                    let rc = post_padd.trailing_zeros() as usize;
                    post_padd &= post_padd - 1;
                    let rslot = &PER_CPU_PAGEVECS[rc];
                    if (rslot.add_bloom.load(Ordering::Acquire) & bbit) == 0 {
                        continue;
                    }
                    let mut checked = false;
                    for _ in 0..8 {
                        if let Some(mut pv_rc) = rslot.pv.try_lock() {
                            if let Some(idx) = pv_rc.find_idx(phys_aligned) {
                                let e = pv_rc.entries[idx];
                                if !e.is_remove()
                                    && !(e.is_reset_existing()
                                        && pv_rc.reset_seqs[idx] >= start_seq)
                                    && pv_rc.update_kind_and_touch_at(idx, LruPageKind::File)
                                {
                                    sync_slot_metadata_locked(rc, rslot, &pv_rc);
                                }
                            }
                            checked = true;
                            break;
                        }
                        core::hint::spin_loop();
                    }
                    if !checked {
                        post_contended |= 1u64 << rc;
                    }
                }
                let mut post_inflight = false;
                let mut post_iadd = INFLIGHT_ADD_CPUS.load(Ordering::Acquire);
                while post_iadd != 0 {
                    let rc = post_iadd.trailing_zeros() as usize;
                    post_iadd &= post_iadd - 1;
                    if (PER_CPU_PAGEVECS[rc]
                        .inflight_add_bloom
                        .load(Ordering::Acquire)
                        & bbit)
                        != 0
                    {
                        post_inflight = true;
                        break;
                    }
                }
                if post_contended != 0 || post_inflight {
                    remote_upgrade_cpus = post_contended;
                    retry_round = true;
                    return;
                }
            }
            finished = true;
        })
        .is_some();
        if finished || (locked && !retry_round) {
            return;
        }
        core::hint::spin_loop();
    }
}

/// Synchronously account and batch-queue an anonymous physical frame (4 KiB or
/// 2 MiB huge page) into the current CPU's LRU pagevec. Flushes to the NUMA
/// shard LRU lock only once per `LRU_PAGEVEC_CAP` (31) operations.
pub(crate) fn lru_anon_account_add_sync(
    phys_addr: u64,
    is_huge_2m: bool,
    active_hint: bool,
    credit_pages: usize,
) {
    let phys_aligned = if is_huge_2m {
        phys_addr & !0x1f_ffff
    } else {
        phys_addr & !0xfff
    };
    let cpu_id = current_lru_cpu_id();
    // Preserve linearizability if another CPU recently queued or is flushing a
    // Remove or an older Insert (e.g. `lru_track_page` with `reset_existing`)
    // for this exact frame.
    drain_conflicting_pagevecs(Some(cpu_id), phys_aligned, false, true, true);
    let anon_delta = credit_pages.min(i32::MAX as usize) as i32;
    enqueue_pagevec_op(
        cpu_id,
        PagevecOp::Insert {
            phys_aligned,
            kind: LruPageKind::Anon,
            is_huge_2m,
            active_hint,
            pre_access: 0,
            post_access: 0,
            reset_existing: false,
            anon_delta,
        },
    );
}

/// Synchronously debit `debit_pages` and batch-queue removal of `phys_addr` in
/// the current CPU's LRU pagevec.
pub(crate) fn lru_anon_account_remove_sync(phys_addr: u64, debit_pages: usize) {
    let phys_aligned = phys_addr & !0xfff;
    let cpu_id = current_lru_cpu_id();
    let bbit = pagevec_bloom_bit(phys_aligned);
    // Preserve linearizability if another CPU recently queued or is flushing an
    // Add for this frame.
    drain_conflicting_pagevecs(Some(cpu_id), phys_aligned, false, true, false);
    let anon_delta = -(debit_pages.min(i32::MAX as usize) as i32);
    let remove_op = PagevecOp::Remove {
        phys_aligned,
        anon_delta,
    };

    // Enqueue and run the Dekker publish-then-recheck while holding `pv[cpu_id]`
    // so our Remove cannot be drained prematurely before we know whether a
    // concurrent `lru_track_page` published an Add on another CPU. If a race is
    // detected, retract our Remove from `pv[cpu_id]` before releasing the lock
    // and execute a synchronized drain + shard removal directly so a recycled
    // frame can never be deleted twice.
    let mut fall_back_direct = false;
    loop {
        let (done, need_drain, raced) = with_cpu_pagevec(cpu_id, |pv, slot| {
            let prior_entry = if let Some(existing_idx) = pv.find_idx(phys_aligned) {
                let orig = pv.entries[existing_idx];
                let orig_seq = pv.seqs[existing_idx];
                let orig_reset_seq = pv.reset_seqs[existing_idx];
                let orig_kind_seq = pv.kind_seqs[existing_idx];
                pv.coalesce_at_on_cpu(cpu_id, existing_idx, remove_op, None);
                sync_slot_metadata_locked(cpu_id, slot, pv);
                Some((existing_idx, orig, orig_seq, orig_reset_seq, orig_kind_seq))
            } else if pv.len < LRU_PAGEVEC_CAP {
                pv.push_on_cpu(cpu_id, remove_op, None);
                mark_slot_pending_locked(cpu_id, slot, pv, remove_op);
                None
            } else {
                return (false, true, false);
            };

            core::sync::atomic::fence(Ordering::SeqCst);
            let mut remote_add = (PENDING_ADD_CPUS.load(Ordering::Acquire)
                | INFLIGHT_ADD_CPUS.load(Ordering::Acquire))
                & !(1u64 << cpu_id);
            let mut raced_add = false;
            while remote_add != 0 {
                let c = remote_add.trailing_zeros() as usize;
                remote_add &= remote_add - 1;
                let rslot = &PER_CPU_PAGEVECS[c];
                let exact_pending_hit = if (rslot.add_bloom.load(Ordering::Acquire) & bbit) != 0 {
                    rslot.pv.try_lock().map_or(true, |rpv| {
                        rpv.find_idx(phys_aligned)
                            .is_some_and(|i| !rpv.entries[i].is_remove())
                    })
                } else {
                    false
                };
                // Always read `inflight_add_bloom` strictly AFTER `add_bloom`
                // and `rslot.pv` so a concurrent drain cannot slip between.
                if exact_pending_hit
                    || (rslot.inflight_add_bloom.load(Ordering::Acquire) & bbit) != 0
                {
                    raced_add = true;
                    break;
                }
            }
            if raced_add {
                if let Some((orig_idx, orig_op, orig_seq, orig_reset_seq, orig_kind_seq)) =
                    prior_entry
                {
                    pv.restore_moved_at(orig_idx, orig_op, orig_seq, orig_reset_seq, orig_kind_seq);
                } else if let Some(idx) = pv.find_idx(phys_aligned) {
                    pv.remove_at(idx);
                }
                sync_slot_metadata_locked(cpu_id, slot, pv);
                return (true, false, true);
            }
            (true, pv.len >= LRU_PAGEVEC_CAP, false)
        });
        if raced {
            fall_back_direct = true;
            break;
        }
        if need_drain {
            drain_cpu_pagevec(cpu_id);
        }
        if done {
            break;
        }
    }
    if fall_back_direct {
        with_batch_removal(&[phys_aligned], || {
            drain_conflicting_pagevecs(None, phys_aligned, false, true, true);
            let shard_id = shard_for_phys(phys_aligned);
            let cross_shard = numa_topology_replaced()
                && ((LRU_SHARDS_NONEMPTY_MASK.load(Ordering::Acquire) & valid_lru_shard_mask())
                    & !(1u32 << shard_id))
                    != 0;
            let missed = with_lru_shard(shard_id, |shard, static_nodes, static_buckets| {
                let removed = shard.remove_page(static_nodes, static_buckets, phys_aligned);
                if !removed && cross_shard && anon_delta <= 0 {
                    true
                } else {
                    shard.apply_anon_delta(anon_delta);
                    false
                }
            });
            if missed {
                reconcile_missed_anon_removals(&[(
                    phys_aligned,
                    shard_id as u8,
                    (-anon_delta) as usize,
                    u64::MAX,
                )]);
            }
        });
    }
}

const OOM_SKIP_ADD_WORDS: usize = 32;
const OOM_SKIP_ADD_BITS: usize = OOM_SKIP_ADD_WORDS * 64;

fn build_oom_skip_add_mask(add_phys: &[u64], remove_phys: &[u64]) -> [u64; OOM_SKIP_ADD_WORDS] {
    let mut mask = [0u64; OOM_SKIP_ADD_WORDS];
    for (i, &ap) in add_phys.iter().enumerate().take(OOM_SKIP_ADD_BITS) {
        let a = ap & !0xfff;
        if remove_phys.iter().any(|&rp| (rp & !0xfff) == a) {
            mask[i >> 6] |= 1u64 << (i & 63);
        }
    }
    mask
}

fn try_build_sorted_removes(remove_phys: &[u64]) -> Option<LruU64Buf> {
    if !heap_ready_for_lru_growth() {
        return None;
    }
    LruU64Buf::try_from_sorted_dedup(remove_phys)
}

/// Atomically apply all additions and removals targeting `shard_id` in a single
/// shard lock acquisition, pre-growing any needed chunks/initial buckets strictly
/// outside the lock before mutating the shard.
#[inline(never)]
fn flush_anon_batch_for_shard(
    shard_id: usize,
    add_phys: &[u64],
    remove_phys: &[u64],
    active_hint: bool,
) {
    let add_count = add_phys.len();
    let rem_count = remove_phys.len();
    if add_count == 0 && rem_count == 0 {
        return;
    }

    let mut growth_failed = false;
    let mut committed = false;
    let mut pending_chunk: Option<LruChunkBox> = None;
    let mut pending_buckets: Option<LruBucketsBox> = None;
    let mut sorted_removes: Option<LruU64Buf> = None;
    let mut oom_skip_add_mask: Option<[u64; OOM_SKIP_ADD_WORDS]> = None;
    let mut sorted_removes_attempted = false;

    loop {
        let can_resize_buckets = can_alloc_large_lru_buckets();
        let mut need_chunk = false;
        let mut need_buckets_len = 0usize;
        let mut need_sorted_removes = false;
        let mut drop_chunk: Option<LruChunkBox> = None;
        let mut drop_buckets: Option<LruBucketsBox> = None;
        let mut drop_rehash_buckets: Option<LruBucketsBox> = None;
        let sorted_removes_slice = sorted_removes.as_deref();
        let oom_skip_mask_ref = oom_skip_add_mask.as_ref();
        let mut missed = [(0u64, 0u8, 0usize, 0u64); BATCH_REMOVE_CHUNK_MAX];
        let mut missed_len = 0usize;
        let other_nonempty = numa_topology_replaced()
            && ((LRU_SHARDS_NONEMPTY_MASK.load(Ordering::Acquire) & valid_lru_shard_mask())
                & !(1u32 << shard_id))
                != 0;

        with_lru_shard(shard_id, |shard, static_nodes, static_buckets| {
            shard.ensure_init(static_nodes, static_buckets);
            if let Some(chunk) = pending_chunk.take() {
                drop_chunk = shard.attach_chunk(static_nodes.len(), chunk, add_count);
            }
            if let Some(buckets) = pending_buckets.take() {
                drop_buckets = shard.install_buckets(static_buckets, buckets);
            }
            drop_rehash_buckets = shard.rehash_step(
                static_nodes,
                static_buckets,
                REHASH_BUCKETS_PER_LOCK,
                REHASH_NODES_PER_LOCK,
            );
            if committed {
                return;
            }

            if !growth_failed && heap_ready_for_lru_growth() && add_count > 0 {
                if shard.buckets_len(static_buckets) == 0 {
                    need_buckets_len = LRU_CHUNK_LEN;
                }
                if shard.free_nodes < add_count && shard.can_grow_chunks() {
                    need_chunk = true;
                }
                if need_chunk || need_buckets_len > 0 {
                    return;
                }
            }

            let mut local_rem_count = rem_count;
            if shard.free_nodes >= add_count || remove_phys.is_empty() {
                // Fast O(N + M) path: sufficient free slots exist for all
                // additions without freeing removals first.
                for &phys in add_phys {
                    let phys_aligned = phys & !0xfff;
                    let _ = shard.try_insert_or_update(
                        static_nodes,
                        static_buckets,
                        phys_aligned,
                        LruPageKind::Anon,
                        false,
                        active_hint,
                        0,
                        0,
                        false,
                    );
                }
                for &phys in remove_phys {
                    let phys_aligned = phys & !0xfff;
                    if !shard.remove_page(static_nodes, static_buckets, phys_aligned)
                        && other_nonempty
                        && missed_len < missed.len()
                    {
                        missed[missed_len] = (phys_aligned, shard_id as u8, 1, u64::MAX);
                        missed_len += 1;
                        local_rem_count = local_rem_count.saturating_sub(1);
                    }
                }
            } else {
                // Shard is at capacity / OOM with pending removals: build a
                // sorted removal index outside the lock when `remove_phys` is
                // large so filtering stays O(N log M) (never O(N * M)).
                if remove_phys.len() > 16 && !sorted_removes_attempted {
                    need_sorted_removes = true;
                    return;
                }
                for &phys in remove_phys {
                    let phys_aligned = phys & !0xfff;
                    if !shard.remove_page(static_nodes, static_buckets, phys_aligned)
                        && other_nonempty
                        && missed_len < missed.len()
                    {
                        missed[missed_len] = (phys_aligned, shard_id as u8, 1, u64::MAX);
                        missed_len += 1;
                        local_rem_count = local_rem_count.saturating_sub(1);
                    }
                }
                for (i, &phys) in add_phys.iter().enumerate() {
                    let phys_aligned = phys & !0xfff;
                    if remove_phys.len() <= 16 {
                        if remove_phys.iter().any(|&r| (r & !0xfff) == phys_aligned) {
                            continue;
                        }
                    } else if let Some(sr) = sorted_removes_slice {
                        if sr.binary_search(&phys_aligned).is_ok() {
                            continue;
                        }
                    } else if let Some(mask) = oom_skip_mask_ref {
                        if i < OOM_SKIP_ADD_BITS {
                            if (mask[i >> 6] & (1u64 << (i & 63))) != 0 {
                                continue;
                            }
                        } else if remove_phys.iter().any(|&r| (r & !0xfff) == phys_aligned) {
                            continue;
                        }
                    } else if remove_phys.iter().any(|&r| (r & !0xfff) == phys_aligned) {
                        continue;
                    }
                    let _ = shard.try_insert_or_update(
                        static_nodes,
                        static_buckets,
                        phys_aligned,
                        LruPageKind::Anon,
                        false,
                        active_hint,
                        0,
                        0,
                        false,
                    );
                }
            }
            match add_count.cmp(&local_rem_count) {
                core::cmp::Ordering::Greater => {
                    shard.resident_anon = shard
                        .resident_anon
                        .saturating_add(add_count - local_rem_count);
                }
                core::cmp::Ordering::Less => {
                    shard.resident_anon = shard
                        .resident_anon
                        .saturating_sub(local_rem_count - add_count);
                }
                core::cmp::Ordering::Equal => {}
            }
            committed = true;

            if !growth_failed && heap_ready_for_lru_growth() && can_resize_buckets {
                need_buckets_len = shard.desired_buckets_len(static_buckets);
            }
        });

        recycle_unused_lru_chunk(drop_chunk);
        recycle_unused_lru_buckets(drop_buckets);
        drop(drop_rehash_buckets);
        if missed_len > 0 {
            reconcile_missed_anon_removals(&missed[..missed_len]);
        }

        if committed && need_buckets_len == 0 {
            break;
        }
        if need_sorted_removes {
            sorted_removes = try_build_sorted_removes(remove_phys);
            if sorted_removes.is_none() {
                oom_skip_add_mask = Some(build_oom_skip_add_mask(add_phys, remove_phys));
            }
            sorted_removes_attempted = true;
            continue;
        }
        if need_chunk {
            if let Some(chunk) = try_alloc_lru_chunk_blocking() {
                pending_chunk = Some(chunk);
            } else {
                growth_failed = true;
            }
        }
        if need_buckets_len > 0 {
            let buckets = if committed {
                try_alloc_lru_buckets(need_buckets_len)
            } else {
                try_alloc_lru_buckets_blocking(need_buckets_len)
            };
            if let Some(buckets) = buckets {
                pending_buckets = Some(buckets);
            } else {
                growth_failed = true;
            }
        }
        if committed && pending_buckets.is_none() {
            break;
        }
    }
    drop(sorted_removes);
}

/// Shared with the rmap subpage reconciliation buffer. Removals are
/// chunked separately to fit a single exact-PFN group.
pub(crate) const ANON_BATCH_ADD_MAX: usize = 32;

/// Keep one byte per PFN across LRU locks and allocation retries. The mask,
/// growth counts and both commit orders must all use these exact assignments,
/// even if a new NUMA topology is installed.
struct AnonBatch<'a> {
    add_phys: &'a [u64],
    remove_phys: &'a [u64],
    add_shards: [u8; ANON_BATCH_ADD_MAX],
    remove_shards: [u8; BATCH_REMOVE_CHUNK_MAX],
    shard_mask: u32,
    topo_gen: u64,
}

impl<'a> AnonBatch<'a> {
    fn snapshot(add_phys: &'a [u64], remove_phys: &'a [u64]) -> Self {
        let mut batch = Self {
            add_phys,
            remove_phys,
            add_shards: [0; ANON_BATCH_ADD_MAX],
            remove_shards: [0; BATCH_REMOVE_CHUNK_MAX],
            shard_mask: 0,
            topo_gen: 0,
        };
        crate::numa::with_numa_topology(|topo| {
            batch.topo_gen = NUMA_TOPOLOGY_GEN.load(Ordering::Acquire);
            let mut classify = |phys: u64| {
                let node = topo.node_for_phys_addr(phys & !0xfff) as usize;
                let s = lru_shard_for_node(node, topo.online_nodes_mask as u32);
                batch.shard_mask |= 1u32 << s;
                s as u8
            };
            for (i, &phys) in add_phys.iter().enumerate() {
                batch.add_shards[i] = classify(phys);
            }
            for (i, &phys) in remove_phys.iter().enumerate() {
                batch.remove_shards[i] = classify(phys);
            }
        });
        batch
    }
}

/// Atomically commit a cross-NUMA anonymous batch across all touched shards
/// in canonical ascending shard order (`0 < 1 < ... < shards - 1`) so
/// `snapshot_all_lru_shard_counts` never observes a torn cross-shard migration.
#[inline(never)]
fn flush_anon_batch_multi_shard(batch: &AnonBatch<'_>, active_hint: bool) {
    let shard_mask = batch.shard_mask;
    let add_phys = batch.add_phys;
    let remove_phys = batch.remove_phys;
    let mut add_counts = [0usize; MAX_LRU_SHARDS];
    let mut rem_counts = [0usize; MAX_LRU_SHARDS];
    for &s in &batch.add_shards[..add_phys.len()] {
        add_counts[s as usize] += 1;
    }
    for &s in &batch.remove_shards[..remove_phys.len()] {
        rem_counts[s as usize] += 1;
    }

    let mut growth_failed = false;
    let mut pending_chunks: [Option<LruChunkBox>; MAX_LRU_SHARDS] =
        [const { None }; MAX_LRU_SHARDS];
    let mut pending_buckets: [Option<LruBucketsBox>; MAX_LRU_SHARDS] =
        [const { None }; MAX_LRU_SHARDS];
    let mut post_buckets = [0usize; MAX_LRU_SHARDS];
    let mut sorted_removes: Option<LruU64Buf> = None;
    let mut oom_skip_add_mask: Option<[u64; OOM_SKIP_ADD_WORDS]> = None;
    let mut sorted_removes_attempted = false;

    // Acquire all touched shards in strictly ascending order; if any touched
    // shard lacks free nodes or initial buckets under the multi-shard lock,
    // release all locks without mutating, allocate outside locks, and retry so
    // concurrent allocations on other CPUs cannot starve this atomic commit.
    loop {
        let mut need_chunks = [false; MAX_LRU_SHARDS];
        let mut need_init_buckets = [false; MAX_LRU_SHARDS];
        let mut need_sorted_removes = false;
        let mut drop_rehash: Option<LruBucketsBox> = None;
        let mut committed = false;
        let sorted_removes_slice = sorted_removes.as_deref();
        let oom_skip_mask_ref = oom_skip_add_mask.as_ref();
        let mut missed = [(0u64, 0u8, 0usize, 0u64); BATCH_REMOVE_CHUNK_MAX];
        let mut missed_len = 0usize;
        let nonempty_mask = if numa_topology_replaced() {
            LRU_SHARDS_NONEMPTY_MASK.load(Ordering::Acquire) & valid_lru_shard_mask()
        } else {
            0
        };

        let commit = || {
            let mut s0_guard = if (shard_mask & 1) != 0 {
                record_lru_list_lock_acquisition();
                Some(GLOBAL_LRU_SHARD0.0.lock())
            } else {
                None
            };
            let mut extra_guards = ExtraShardMaskGuard::lock_extra_mask(shard_mask);

            if let Some(ref mut g0) = s0_guard {
                let g0 = &mut **g0;
                g0.shard
                    .ensure_init(&mut g0.static_nodes, &mut g0.static_buckets);
                if let Some(chunk) = pending_chunks[0].take() {
                    pending_chunks[0] =
                        g0.shard
                            .attach_chunk(g0.static_nodes.len(), chunk, add_counts[0]);
                }
                if let Some(buckets) = pending_buckets[0].take() {
                    pending_buckets[0] = g0.shard.install_buckets(&g0.static_buckets, buckets);
                }
                if drop_rehash.is_none() {
                    drop_rehash = g0.shard.rehash_step(
                        &mut g0.static_nodes,
                        &mut g0.static_buckets,
                        REHASH_BUCKETS_PER_LOCK,
                        REHASH_NODES_PER_LOCK,
                    );
                }
            }
            for s in 1..MAX_LRU_SHARDS {
                if extra_guards.contains(s) {
                    let gs = extra_guards.get_mut(s);
                    gs.ensure_init(&mut [], &mut []);
                    if let Some(chunk) = pending_chunks[s].take() {
                        pending_chunks[s] = gs.attach_chunk(0, chunk, add_counts[s]);
                    }
                    if let Some(buckets) = pending_buckets[s].take() {
                        pending_buckets[s] = gs.install_buckets(&[], buckets);
                    }
                    if drop_rehash.is_none() {
                        drop_rehash = gs.rehash_step(
                            &mut [],
                            &mut [],
                            REHASH_BUCKETS_PER_LOCK,
                            REHASH_NODES_PER_LOCK,
                        );
                    }
                }
            }

            if !growth_failed && heap_ready_for_lru_growth() {
                let mut need_any = false;
                if let Some(ref g0) = s0_guard {
                    if add_counts[0] > 0 {
                        if g0.shard.buckets_len(&g0.static_buckets) == 0 {
                            need_init_buckets[0] = true;
                            need_any = true;
                        }
                        if g0.shard.free_nodes < add_counts[0] && g0.shard.can_grow_chunks() {
                            need_chunks[0] = true;
                            need_any = true;
                        }
                    }
                }
                for s in 1..MAX_LRU_SHARDS {
                    if extra_guards.contains(s) && add_counts[s] > 0 {
                        let gs = extra_guards.get(s);
                        if gs.buckets_len(&[]) == 0 {
                            need_init_buckets[s] = true;
                            need_any = true;
                        }
                        if gs.free_nodes < add_counts[s] && gs.can_grow_chunks() {
                            need_chunks[s] = true;
                            need_any = true;
                        }
                    }
                }
                if need_any {
                    drop(extra_guards);
                    drop(s0_guard);
                    return;
                }
            }

            let mut all_shards_have_room = true;
            if let Some(ref g0) = s0_guard {
                if g0.shard.free_nodes < add_counts[0] {
                    all_shards_have_room = false;
                }
            }
            for s in 1..MAX_LRU_SHARDS {
                if extra_guards.contains(s) && extra_guards.get(s).free_nodes < add_counts[s] {
                    all_shards_have_room = false;
                }
            }

            if all_shards_have_room || remove_phys.is_empty() {
                // Fast O(N + M) path: every touched shard already has enough
                // free slots for all additions.
                for (i, &phys) in add_phys.iter().enumerate() {
                    let phys_aligned = phys & !0xfff;
                    let s = batch.add_shards[i] as usize;
                    if s == 0 {
                        let g0 = &mut **s0_guard.as_mut().unwrap();
                        let _ = g0.shard.try_insert_or_update(
                            &mut g0.static_nodes,
                            &mut g0.static_buckets,
                            phys_aligned,
                            LruPageKind::Anon,
                            false,
                            active_hint,
                            0,
                            0,
                            false,
                        );
                    } else {
                        let gs = extra_guards.get_mut(s);
                        let _ = gs.try_insert_or_update(
                            &mut [],
                            &mut [],
                            phys_aligned,
                            LruPageKind::Anon,
                            false,
                            active_hint,
                            0,
                            0,
                            false,
                        );
                    }
                }
                let mut local_rem_counts = rem_counts;
                for (i, &phys) in remove_phys.iter().enumerate() {
                    let phys_aligned = phys & !0xfff;
                    let s = batch.remove_shards[i] as usize;
                    let removed = if s == 0 {
                        let g0 = &mut **s0_guard.as_mut().unwrap();
                        g0.shard.remove_page(
                            &mut g0.static_nodes,
                            &mut g0.static_buckets,
                            phys_aligned,
                        )
                    } else {
                        let gs = extra_guards.get_mut(s);
                        gs.remove_page(&mut [], &mut [], phys_aligned)
                    };
                    if !removed && (nonempty_mask & !(1u32 << s)) != 0 && missed_len < missed.len()
                    {
                        missed[missed_len] = (phys_aligned, s as u8, 1, u64::MAX);
                        missed_len += 1;
                        local_rem_counts[s] = local_rem_counts[s].saturating_sub(1);
                    }
                }
                if let Some(ref mut g0) = s0_guard {
                    let g0 = &mut **g0;
                    match add_counts[0].cmp(&local_rem_counts[0]) {
                        core::cmp::Ordering::Greater => {
                            g0.shard.resident_anon = g0
                                .shard
                                .resident_anon
                                .saturating_add(add_counts[0] - local_rem_counts[0]);
                        }
                        core::cmp::Ordering::Less => {
                            g0.shard.resident_anon = g0
                                .shard
                                .resident_anon
                                .saturating_sub(local_rem_counts[0] - add_counts[0]);
                        }
                        core::cmp::Ordering::Equal => {}
                    }
                    if heap_ready_for_lru_growth() {
                        post_buckets[0] = g0.shard.desired_buckets_len(&g0.static_buckets);
                    }
                }
                for s in 1..MAX_LRU_SHARDS {
                    if extra_guards.contains(s) {
                        let gs = extra_guards.get_mut(s);
                        match add_counts[s].cmp(&local_rem_counts[s]) {
                            core::cmp::Ordering::Greater => {
                                gs.resident_anon = gs
                                    .resident_anon
                                    .saturating_add(add_counts[s] - local_rem_counts[s]);
                            }
                            core::cmp::Ordering::Less => {
                                gs.resident_anon = gs
                                    .resident_anon
                                    .saturating_sub(local_rem_counts[s] - add_counts[s]);
                            }
                            core::cmp::Ordering::Equal => {}
                        }
                        if heap_ready_for_lru_growth() {
                            post_buckets[s] = gs.desired_buckets_len(&[]);
                        }
                    }
                }
            } else {
                if remove_phys.len() > 16 && !sorted_removes_attempted {
                    need_sorted_removes = true;
                    drop(extra_guards);
                    drop(s0_guard);
                    return;
                }
                let mut local_rem_counts = rem_counts;
                for (i, &phys) in remove_phys.iter().enumerate() {
                    let phys_aligned = phys & !0xfff;
                    let s = batch.remove_shards[i] as usize;
                    let removed = if s == 0 {
                        let g0 = &mut **s0_guard.as_mut().unwrap();
                        g0.shard.remove_page(
                            &mut g0.static_nodes,
                            &mut g0.static_buckets,
                            phys_aligned,
                        )
                    } else {
                        let gs = extra_guards.get_mut(s);
                        gs.remove_page(&mut [], &mut [], phys_aligned)
                    };
                    if !removed && (nonempty_mask & !(1u32 << s)) != 0 && missed_len < missed.len()
                    {
                        missed[missed_len] = (phys_aligned, s as u8, 1, u64::MAX);
                        missed_len += 1;
                        local_rem_counts[s] = local_rem_counts[s].saturating_sub(1);
                    }
                }
                for (i, &phys) in add_phys.iter().enumerate() {
                    let phys_aligned = phys & !0xfff;
                    if remove_phys.len() <= 16 {
                        if remove_phys.iter().any(|&r| (r & !0xfff) == phys_aligned) {
                            continue;
                        }
                    } else if let Some(sr) = sorted_removes_slice {
                        if sr.binary_search(&phys_aligned).is_ok() {
                            continue;
                        }
                    } else if let Some(mask) = oom_skip_mask_ref {
                        if i < OOM_SKIP_ADD_BITS {
                            if (mask[i >> 6] & (1u64 << (i & 63))) != 0 {
                                continue;
                            }
                        } else if remove_phys.iter().any(|&r| (r & !0xfff) == phys_aligned) {
                            continue;
                        }
                    } else if remove_phys.iter().any(|&r| (r & !0xfff) == phys_aligned) {
                        continue;
                    }
                    let s = batch.add_shards[i] as usize;
                    if s == 0 {
                        let g0 = &mut **s0_guard.as_mut().unwrap();
                        let _ = g0.shard.try_insert_or_update(
                            &mut g0.static_nodes,
                            &mut g0.static_buckets,
                            phys_aligned,
                            LruPageKind::Anon,
                            false,
                            active_hint,
                            0,
                            0,
                            false,
                        );
                    } else {
                        let gs = extra_guards.get_mut(s);
                        let _ = gs.try_insert_or_update(
                            &mut [],
                            &mut [],
                            phys_aligned,
                            LruPageKind::Anon,
                            false,
                            active_hint,
                            0,
                            0,
                            false,
                        );
                    }
                }
                if let Some(ref mut g0) = s0_guard {
                    let g0 = &mut **g0;
                    match add_counts[0].cmp(&local_rem_counts[0]) {
                        core::cmp::Ordering::Greater => {
                            g0.shard.resident_anon = g0
                                .shard
                                .resident_anon
                                .saturating_add(add_counts[0] - local_rem_counts[0]);
                        }
                        core::cmp::Ordering::Less => {
                            g0.shard.resident_anon = g0
                                .shard
                                .resident_anon
                                .saturating_sub(local_rem_counts[0] - add_counts[0]);
                        }
                        core::cmp::Ordering::Equal => {}
                    }
                    if heap_ready_for_lru_growth() {
                        post_buckets[0] = g0.shard.desired_buckets_len(&g0.static_buckets);
                    }
                }
                for s in 1..MAX_LRU_SHARDS {
                    if extra_guards.contains(s) {
                        let gs = extra_guards.get_mut(s);
                        match add_counts[s].cmp(&local_rem_counts[s]) {
                            core::cmp::Ordering::Greater => {
                                gs.resident_anon = gs
                                    .resident_anon
                                    .saturating_add(add_counts[s] - local_rem_counts[s]);
                            }
                            core::cmp::Ordering::Less => {
                                gs.resident_anon = gs
                                    .resident_anon
                                    .saturating_sub(local_rem_counts[s] - add_counts[s]);
                            }
                            core::cmp::Ordering::Equal => {}
                        }
                        if heap_ready_for_lru_growth() {
                            post_buckets[s] = gs.desired_buckets_len(&[]);
                        }
                    }
                }
            }

            committed = true;
            if let Some(ref s0) = s0_guard {
                if s0.shard.initialized {
                    let blen = s0.shard.buckets_len(&s0.static_buckets);
                    note_shard_capacity(0, s0.shard.free_nodes, blen);
                    note_shard_residency(
                        0,
                        s0.shard.tracked_nodes() > 0 || s0.shard.resident_anon > 0,
                        s0.shard.inactive_nodes,
                    );
                }
            }
            for s in 1..MAX_LRU_SHARDS {
                if extra_guards.contains(s) {
                    let gs = extra_guards.get(s);
                    if gs.initialized {
                        let blen = gs.buckets_len(&[]);
                        note_shard_capacity(s, gs.free_nodes, blen);
                        note_shard_residency(
                            s,
                            gs.tracked_nodes() > 0 || gs.resident_anon > 0,
                            gs.inactive_nodes,
                        );
                    }
                }
            }
            if committed
                && !add_phys.is_empty()
                && NUMA_TOPOLOGY_GEN.load(Ordering::Acquire) != batch.topo_gen
            {
                // Topology changed between `AnonBatch::snapshot` and this
                // commit on the old shards; ensure subsequent untracks/removals
                // know to reconcile across shards even if shards were empty at
                // the instant `install_numa_topology` ran.
                NUMA_TOPOLOGY_REPLACED.store(true, Ordering::Release);
            }
            drop(extra_guards);
            drop(s0_guard);
        };
        #[cfg(feature = "host_harness")]
        {
            let mut commit = commit;
            commit();
        }
        #[cfg(not(feature = "host_harness"))]
        x86_64::instructions::interrupts::without_interrupts(commit);

        for c in pending_chunks.iter_mut() {
            recycle_unused_lru_chunk(c.take());
        }
        for b in pending_buckets.iter_mut() {
            recycle_unused_lru_buckets(b.take());
        }
        drop(drop_rehash);
        if committed && missed_len > 0 {
            reconcile_missed_anon_removals(&missed[..missed_len]);
        }

        if committed {
            break;
        }
        if need_sorted_removes {
            sorted_removes = try_build_sorted_removes(remove_phys);
            if sorted_removes.is_none() {
                oom_skip_add_mask = Some(build_oom_skip_add_mask(add_phys, remove_phys));
            }
            sorted_removes_attempted = true;
            continue;
        }
        for s in 0..MAX_LRU_SHARDS {
            if need_chunks[s] {
                if let Some(chunk) = try_alloc_lru_chunk_blocking() {
                    pending_chunks[s] = Some(chunk);
                } else {
                    growth_failed = true;
                }
            }
            if need_init_buckets[s] {
                if let Some(buckets) = try_alloc_lru_buckets_blocking(LRU_CHUNK_LEN) {
                    pending_buckets[s] = Some(buckets);
                } else {
                    growth_failed = true;
                }
            }
        }
    }
    for c in pending_chunks.iter_mut() {
        recycle_unused_lru_chunk(c.take());
    }
    for b in pending_buckets.iter_mut() {
        recycle_unused_lru_buckets(b.take());
    }
    drop(sorted_removes);

    // Phase 3: install any O(1) incremental bucket growth outside the multi-shard
    // critical section (only when interrupts are enabled).
    if can_alloc_large_lru_buckets() {
        for (s, &want_len) in post_buckets.iter().enumerate() {
            if want_len > 0 {
                if let Some(buckets) = try_alloc_lru_buckets(want_len) {
                    let mut drop_b = None;
                    with_lru_shard(s, |shard, _, static_buckets| {
                        drop_b = shard.install_buckets(static_buckets, buckets);
                    });
                    drop(drop_b);
                }
            }
        }
    }
}

/// Synchronously apply 4 KiB subpage updates. Each bounded batch commits
/// atomically across its touched shards. Larger inputs use successive batches.
pub(crate) fn lru_anon_account_batch_sync(
    add_phys: &[u64],
    remove_phys: &[u64],
    active_hint: bool,
) {
    if add_phys.is_empty() && remove_phys.is_empty() {
        return;
    }
    // Each chunk fits in one exact-PFN group. Finish it before claiming
    // another, including when the caller already has interrupts masked.
    if remove_phys.len() > BATCH_REMOVE_CHUNK_MAX {
        for chunk in remove_phys.chunks(BATCH_REMOVE_CHUNK_MAX) {
            lru_anon_account_batch_sync(&[], chunk, active_hint);
        }
        if !add_phys.is_empty() {
            lru_anon_account_batch_sync(add_phys, &[], active_hint);
        }
        return;
    }
    // Rmap already bounds additions. Keep larger slices safe without heap
    // allocation or a variable-size stack frame. Apply removals last.
    if add_phys.len() > ANON_BATCH_ADD_MAX {
        for chunk in add_phys.chunks(ANON_BATCH_ADD_MAX) {
            lru_anon_account_batch_sync(chunk, &[], active_hint);
        }
        if !remove_phys.is_empty() {
            lru_anon_account_batch_sync(&[], remove_phys, active_hint);
        }
        return;
    }
    // Publish active batch-removal state strictly BEFORE draining pagevecs so
    // any concurrent lockless `lru_track_page` either drains before removal or
    // rolls back via its Dekker check (never resurrecting a removed frame).
    with_batch_removal(remove_phys, || {
        // Bulk THP split / fork batch: flush pending per-CPU pagevecs first so
        // ordering between queued single-page ops and this bulk update is exact.
        drain_all_pagevecs();

        let topo_gen = NUMA_TOPOLOGY_GEN.load(Ordering::Acquire);
        if active_lru_shard_count() == 1 {
            flush_anon_batch_for_shard(0, add_phys, remove_phys, active_hint);
            if !add_phys.is_empty() && NUMA_TOPOLOGY_GEN.load(Ordering::Acquire) != topo_gen {
                NUMA_TOPOLOGY_REPLACED.store(true, Ordering::Release);
            }
            return;
        }
        let batch = AnonBatch::snapshot(add_phys, remove_phys);
        if batch.shard_mask.count_ones() == 1 {
            flush_anon_batch_for_shard(
                batch.shard_mask.trailing_zeros() as usize,
                add_phys,
                remove_phys,
                active_hint,
            );
            if !add_phys.is_empty() && NUMA_TOPOLOGY_GEN.load(Ordering::Acquire) != batch.topo_gen {
                NUMA_TOPOLOGY_REPLACED.store(true, Ordering::Release);
            }
        } else {
            flush_anon_batch_multi_shard(&batch, active_hint);
        }
    });
}

/// Synchronously demote or remove a 2 MiB anonymous huge head node under the
/// NUMA shard's IRQ-safe lock when its last covering 2 MiB rmap entry disappears.
/// Debits `resident_anon` by 511 (if `keep_page0_4k`) or 512 (otherwise).
/// Returns `true` if the huge node was on `LIST_ACTIVE` prior to transition.
pub(crate) fn lru_demote_huge_head_sync(base_phys: u64, keep_page0_4k: bool) -> bool {
    let debit = if keep_page0_4k {
        HUGE_2M_BASE_PAGES - 1
    } else {
        HUGE_2M_BASE_PAGES
    };
    let base_aligned = base_phys & !0x1f_ffff;
    let remove_phys: &[u64] = if keep_page0_4k {
        &[]
    } else {
        core::slice::from_ref(&base_aligned)
    };
    with_batch_removal(remove_phys, || {
        if keep_page0_4k {
            // Retaining page 0 as a 4 KiB node moves it to the MRU front of its
            // shard list; drain all older pending pagevecs first so earlier
            // pending insertions on the same shard do not subsequently drain ahead
            // of it and invert eviction order.
            drain_all_pagevecs();
        } else {
            drain_conflicting_pagevecs(None, base_aligned, false, true, true);
        }
        let shard_id = shard_for_phys(base_aligned);
        let other_nonempty = numa_topology_replaced()
            && ((LRU_SHARDS_NONEMPTY_MASK.load(Ordering::Acquire) & valid_lru_shard_mask())
                & !(1u32 << shard_id))
                != 0;
        let primary = with_lru_shard(shard_id, |shard, static_nodes, static_buckets| {
            if !other_nonempty
                || shard
                    .hash_find(static_nodes, static_buckets, base_aligned)
                    .is_some()
            {
                shard.resident_anon = shard.resident_anon.saturating_sub(debit);
                Some(shard.demote_huge_head(
                    static_nodes,
                    static_buckets,
                    base_aligned,
                    keep_page0_4k,
                ))
            } else {
                None
            }
        });
        let (was_active, needs_growth, growth_shard, retain_anon_delta) =
            if let Some((wa, ng)) = primary {
                (wa, ng, shard_id, 0i32)
            } else {
                let mut found = None;
                let mut alt_mask = (LRU_SHARDS_NONEMPTY_MASK.load(Ordering::Acquire)
                    & valid_lru_shard_mask())
                    & !(1u32 << shard_id);
                while alt_mask != 0 {
                    let alt = alt_mask.trailing_zeros() as usize;
                    alt_mask &= alt_mask - 1;
                    if let Some(((wa, ng), leftover)) =
                        with_lru_shard(alt, |shard, static_nodes, static_buckets| {
                            if shard
                                .hash_find(static_nodes, static_buckets, base_aligned)
                                .is_some()
                            {
                                let taken = debit.min(shard.resident_anon);
                                shard.resident_anon -= taken;
                                Some((
                                    shard.demote_huge_head(
                                        static_nodes,
                                        static_buckets,
                                        base_aligned,
                                        keep_page0_4k,
                                    ),
                                    debit - taken,
                                ))
                            } else {
                                None
                            }
                        })
                    {
                        if leftover > 0 {
                            let mut unresolved = [0usize; MAX_LRU_SHARDS];
                            unresolved[shard_id.min(MAX_LRU_SHARDS - 1)] = leftover;
                            reconcile_missed_anon_debit_only(&mut unresolved);
                        }
                        found = Some((wa, ng, alt, 0i32));
                        break;
                    }
                }
                if let Some(res) = found {
                    res
                } else if keep_page0_4k {
                    // The huge head was already untracked before topology
                    // replacement. Debit the full 512 untracked pages from the
                    // original shard and credit +1 on `shard_id` alongside the
                    // retained 4 KiB page 0 so no 1-page credit is stranded on
                    // the old shard.
                    let mut unresolved = [0usize; MAX_LRU_SHARDS];
                    unresolved[shard_id.min(MAX_LRU_SHARDS - 1)] = HUGE_2M_BASE_PAGES;
                    reconcile_missed_anon_debit_only(&mut unresolved);
                    (false, true, shard_id, 1i32)
                } else {
                    let mut unresolved = [0usize; MAX_LRU_SHARDS];
                    unresolved[shard_id.min(MAX_LRU_SHARDS - 1)] = debit;
                    reconcile_missed_anon_debit_only(&mut unresolved);
                    (false, false, shard_id, 0i32)
                }
            };
        if needs_growth && keep_page0_4k {
            let _ = flush_ops_for_shard(
                growth_shard,
                &[PagevecOp::Insert {
                    phys_aligned: base_aligned,
                    kind: LruPageKind::Anon,
                    is_huge_2m: false,
                    active_hint: false,
                    pre_access: 0,
                    post_access: 0,
                    reset_existing: false,
                    anon_delta: retain_anon_delta,
                }],
                &[u64::MAX],
            );
        }
        was_active
    })
}

/// Record an access to `phys_addr` in the global 2-list LRU (second-chance
/// promotion; nonblocking across local pagevec, remote pending pagevecs, and
/// target NUMA shard).
pub fn lru_mark_accessed(phys_addr: u64) -> bool {
    let phys_aligned = phys_addr & !0xfff;
    let cpu_id = current_lru_cpu_id();
    let local = try_apply_mark_accessed_in_pagevec(cpu_id, phys_aligned);
    match local {
        LocalPagevecAccess::Hit(hit) => return hit,
        LocalPagevecAccess::Contended => return false,
        LocalPagevecAccess::SubpageRemoved
        | LocalPagevecAccess::HugeHeadRemoved
        | LocalPagevecAccess::Miss => {}
    }
    let mut only_huge_head = local == LocalPagevecAccess::SubpageRemoved;
    let mut skip_huge_head = local == LocalPagevecAccess::HugeHeadRemoved;
    let mut lookup_phys = if only_huge_head {
        phys_aligned & !0x1f_ffff
    } else {
        phys_aligned
    };
    let bloom_mask = pagevec_bloom_mask(phys_aligned);
    let mut remote_mask = PENDING_ANY_CPUS.load(Ordering::Acquire) & !(1u64 << cpu_id);
    while remote_mask != 0 {
        if only_huge_head && skip_huge_head {
            return false;
        }
        let c = remote_mask.trailing_zeros() as usize;
        remote_mask &= remote_mask - 1;
        let slot = &PER_CPU_PAGEVECS[c];
        let b = slot.any_bloom.load(Ordering::Acquire);
        if (b & bloom_mask) != 0 {
            if only_huge_head {
                let res = try_with_cpu_pagevec(c, |pv, slot| {
                    let Some(idx) = pv.find_idx(lookup_phys) else {
                        return LocalPagevecAccess::Miss;
                    };
                    let entry = pv.entries[idx];
                    if entry.is_reset_existing() && !entry.is_huge_2m() {
                        return LocalPagevecAccess::Hit(false);
                    }
                    if !entry.is_huge_2m() && !entry.is_remove() {
                        return LocalPagevecAccess::Miss;
                    }
                    apply_mark_accessed_in_pagevec_locked(slot, pv, lookup_phys)
                })
                .unwrap_or(LocalPagevecAccess::Contended);
                match res {
                    LocalPagevecAccess::Hit(h) => return h,
                    LocalPagevecAccess::Contended => return false,
                    LocalPagevecAccess::SubpageRemoved
                    | LocalPagevecAccess::HugeHeadRemoved
                    | LocalPagevecAccess::Miss => {}
                }
            } else if skip_huge_head {
                let res = try_with_cpu_pagevec(c, |pv, slot| {
                    let Some(idx) = pv.find_idx(phys_aligned) else {
                        return LocalPagevecAccess::Miss;
                    };
                    match pv.entries[idx] {
                        PagevecOp::Insert { .. } => {
                            apply_mark_accessed_entry_locked(slot, pv, idx);
                            LocalPagevecAccess::Hit(true)
                        }
                        PagevecOp::Remove { .. } => LocalPagevecAccess::Hit(false),
                    }
                })
                .unwrap_or(LocalPagevecAccess::Contended);
                match res {
                    LocalPagevecAccess::Hit(h) => return h,
                    LocalPagevecAccess::Contended => return false,
                    LocalPagevecAccess::SubpageRemoved
                    | LocalPagevecAccess::HugeHeadRemoved
                    | LocalPagevecAccess::Miss => {}
                }
            } else {
                match try_apply_mark_accessed_in_pagevec(c, lookup_phys) {
                    LocalPagevecAccess::Hit(hit) => return hit,
                    LocalPagevecAccess::Contended => return false,
                    LocalPagevecAccess::SubpageRemoved => {
                        only_huge_head = true;
                        lookup_phys = phys_aligned & !0x1f_ffff;
                    }
                    LocalPagevecAccess::HugeHeadRemoved => {
                        skip_huge_head = true;
                    }
                    LocalPagevecAccess::Miss => {}
                }
            }
        }
    }
    if only_huge_head && skip_huge_head {
        return false;
    }
    // If any CPU has a matching detached batch mid-flush (e.g. a recycled frame
    // reset or removal about to commit), return `false` cleanly rather than
    // marking a stale shard entry that will immediately be overwritten/removed.
    let inflight_mask = if skip_huge_head {
        pagevec_bloom_bit(phys_aligned)
    } else {
        bloom_mask
    };
    let mut inflight =
        INFLIGHT_ADD_CPUS.load(Ordering::Acquire) | INFLIGHT_REMOVE_CPUS.load(Ordering::Acquire);
    while inflight != 0 {
        let c = inflight.trailing_zeros() as usize;
        inflight &= inflight - 1;
        let slot = &PER_CPU_PAGEVECS[c];
        let ib = slot.inflight_add_bloom.load(Ordering::Acquire)
            | slot.inflight_remove_bloom.load(Ordering::Acquire);
        if (ib & inflight_mask) != 0 {
            return false;
        }
    }
    // Flush pending pagevecs targeting this shard nonblockingly before
    // promoting a committed shard entry so earlier local or remote pending
    // promotions preserve strict MRU order relative to this access. Skip only
    // `contended_shards` (not `growth_blocked_shards`): an unrelated pending
    // insert blocked by chunk fragmentation must not suppress second-chance
    // promotions for committed pages while per-frame
    // `frame_has_pending_or_inflight_pagevec_op` guards matching frames.
    let shard_id = shard_for_phys(lookup_phys);
    let drain = try_drain_all_pagevecs();
    if (drain.contended_shards & (1u32 << shard_id)) != 0 {
        return false;
    }
    let shard_growth_blocked = (drain.growth_blocked_shards & (1u32 << shard_id)) != 0;
    let huge_head = phys_aligned & !0x1f_ffff;
    let huge_shard_id = if !only_huge_head && !skip_huge_head && huge_head != phys_aligned {
        shard_for_phys(huge_head)
    } else {
        shard_id
    };
    let primary = try_with_lru_shard(shard_id, |shard, static_nodes, static_buckets| {
        let mark_fn = |s: &mut DynamicLruShard, sn: &mut [LruNode], sb: &[u32], p: u64| {
            if shard_growth_blocked {
                s.mark_accessed_in_place(sn, sb, p)
            } else {
                s.mark_accessed(sn, sb, p)
            }
        };
        if only_huge_head {
            if frame_has_pending_or_inflight_pagevec_op(lookup_phys) {
                return Some(false);
            }
            Some(
                match shard.hash_find(static_nodes, static_buckets, lookup_phys) {
                    Some(hi) if shard.node(static_nodes, hi).is_huge_2m => {
                        mark_fn(shard, static_nodes, static_buckets, lookup_phys)
                    }
                    _ => false,
                },
            )
        } else if skip_huge_head {
            if shard
                .hash_find(static_nodes, static_buckets, phys_aligned)
                .is_some()
            {
                if frame_has_pending_or_inflight_pagevec_op(phys_aligned) {
                    return Some(false);
                }
                Some(mark_fn(shard, static_nodes, static_buckets, phys_aligned))
            } else {
                Some(false)
            }
        } else if shard
            .hash_find(static_nodes, static_buckets, phys_aligned)
            .is_some()
        {
            if frame_has_pending_or_inflight_pagevec_op(phys_aligned) {
                return Some(false);
            }
            Some(mark_fn(shard, static_nodes, static_buckets, phys_aligned))
        } else if huge_head == phys_aligned {
            Some(false)
        } else if huge_shard_id == shard_id {
            if frame_has_pending_or_inflight_pagevec_op(huge_head) {
                return Some(false);
            }
            Some(mark_fn(shard, static_nodes, static_buckets, phys_aligned))
        } else {
            // Subpage absent on `shard_id`, while the enclosing 2 MiB head
            // maps to a different NUMA shard across an SRAT boundary.
            None
        }
    });
    match primary {
        None => false,
        Some(Some(hit)) => hit,
        Some(None) => {
            if (drain.contended_shards & (1u32 << huge_shard_id)) != 0 {
                return false;
            }
            let huge_growth_blocked = (drain.growth_blocked_shards & (1u32 << huge_shard_id)) != 0;
            try_with_lru_shard(huge_shard_id, |shard, static_nodes, static_buckets| {
                if frame_has_pending_or_inflight_pagevec_op(phys_aligned)
                    || frame_has_pending_or_inflight_pagevec_op(huge_head)
                {
                    return false;
                }
                match shard.hash_find(static_nodes, static_buckets, huge_head) {
                    Some(hi) if shard.node(static_nodes, hi).is_huge_2m => {
                        if huge_growth_blocked {
                            shard.mark_accessed_in_place(static_nodes, static_buckets, huge_head)
                        } else {
                            shard.mark_accessed(static_nodes, static_buckets, huge_head)
                        }
                    }
                    _ => false,
                }
            })
            .unwrap_or(false)
        }
    }
}

/// Synchronously record an access to `phys_addr` under the IRQ-safe leaf lock
/// (used from rmap transitions serialized under `RmapShard`).
pub(crate) fn lru_mark_accessed_sync(phys_addr: u64) -> bool {
    let phys_aligned = phys_addr & !0xfff;
    let cpu_id = current_lru_cpu_id();
    match apply_mark_accessed_in_local_pagevec(cpu_id, phys_aligned) {
        LocalPagevecAccess::Hit(hit) => return hit,
        LocalPagevecAccess::SubpageRemoved
        | LocalPagevecAccess::HugeHeadRemoved
        | LocalPagevecAccess::Miss
        | LocalPagevecAccess::Contended => {}
    }
    // Flush any pending local or remote pagevec ops before mutating the shard
    // directly so earlier promotions/inserts land ahead of this access in
    // strict MRU order (never reordered behind it when pagevecs drain later).
    drain_all_pagevecs();
    let shard_id = shard_for_phys(phys_aligned);
    if with_lru_shard(shard_id, |shard, static_nodes, static_buckets| {
        shard.mark_accessed(static_nodes, static_buckets, phys_aligned)
    }) {
        return true;
    }
    let huge_head = phys_aligned & !0x1f_ffff;
    if huge_head != phys_aligned {
        let huge_shard_id = shard_for_phys(huge_head);
        if huge_shard_id != shard_id {
            return with_lru_shard(
                huge_shard_id,
                |shard, static_nodes, static_buckets| match shard.hash_find(
                    static_nodes,
                    static_buckets,
                    huge_head,
                ) {
                    Some(hi) if shard.node(static_nodes, hi).is_huge_2m => {
                        shard.mark_accessed(static_nodes, static_buckets, huge_head)
                    }
                    _ => false,
                },
            );
        }
    }
    false
}

#[cfg(test)]
pub(crate) fn lru_anon_pages_in_range(start_phys: u64, pages: usize) -> (usize, usize) {
    drain_all_pagevecs();
    let base = start_phys & !0xfff;
    let mut active = 0usize;
    let mut inactive = 0usize;
    if active_lru_shard_count() == 1 {
        with_lru_shard(0, |shard, static_nodes, static_buckets| {
            for i in 0..pages {
                let p = base + (i as u64) * 4096;
                if let Some(idx) = shard.hash_find(static_nodes, static_buckets, p) {
                    let node = *shard.node(static_nodes, idx);
                    if node.kind == LruPageKind::Anon {
                        match node.list {
                            LIST_ACTIVE => active += node.page_weight(),
                            LIST_INACTIVE => inactive += node.page_weight(),
                            _ => {}
                        }
                    }
                }
            }
        });
        return (active, inactive);
    }
    for i in 0..pages {
        let p = base + (i as u64) * 4096;
        let shard_id = shard_for_phys(p);
        with_lru_shard(shard_id, |shard, static_nodes, static_buckets| {
            if let Some(idx) = shard.hash_find(static_nodes, static_buckets, p) {
                let node = *shard.node(static_nodes, idx);
                if node.kind == LruPageKind::Anon {
                    match node.list {
                        LIST_ACTIVE => active += node.page_weight(),
                        LIST_INACTIVE => inactive += node.page_weight(),
                        _ => {}
                    }
                }
            }
        });
    }
    (active, inactive)
}

#[cfg(test)]
pub(crate) fn clear_all_lru_shards_for_test() {
    drain_all_pagevecs();
    for s in 0..MAX_LRU_SHARDS {
        with_lru_shard(s, |shard, static_nodes, static_buckets| {
            while shard.active_tail != LRU_NONE {
                let idx = shard.active_tail;
                shard.free_slot(static_nodes, static_buckets, idx);
            }
            while shard.inactive_tail != LRU_NONE {
                let idx = shard.inactive_tail;
                shard.free_slot(static_nodes, static_buckets, idx);
            }
            shard.resident_anon = 0;
        });
    }
    reset_scan_sched_for_test();
    NUMA_TOPOLOGY_REPLACED.store(false, Ordering::Release);
}

/// Remove `phys_addr` from the global 2-list LRU when freed or evicted.
/// Uses the IRQ-safe leaf lock so freed frames never leave stale entries.
pub fn lru_untrack_page(phys_addr: u64) -> bool {
    lru_untrack_page_with_hook(phys_addr, || {})
}

fn lru_untrack_page_with_hook(phys_addr: u64, mut after_drain_hook: impl FnMut()) -> bool {
    let phys_aligned = phys_addr & !0xfff;
    // Hold `BatchRemoveGuard` across the conflicting-pagevec drain and direct
    // shard removal so a concurrent `lru_track_page` cannot publish a new
    // insert between the drain and `shard.remove_page` and resurrect a freed
    // frame on the next pagevec flush.
    with_batch_removal(&[phys_aligned], || {
        drain_conflicting_pagevecs(None, phys_aligned, false, true, true);
        after_drain_hook();
        let shard_id = shard_for_phys(phys_aligned);
        if with_lru_shard(shard_id, |shard, static_nodes, static_buckets| {
            shard.remove_page(static_nodes, static_buckets, phys_aligned)
        }) {
            return true;
        }
        // If NUMA topology changed after this page was tracked, the node may
        // still reside on a populated non-current shard. Probe only other
        // currently non-empty shards (zero cost on single-shard / normal hits).
        // When removing an anonymous page from a non-current shard, atomically
        // transfer its `resident_anon` credit to `shard_id` so subsequent
        // anonymous unmap debits the matching shard without undercounting.
        if !numa_topology_replaced() {
            return false;
        }
        let mut fallback = (LRU_SHARDS_NONEMPTY_MASK.load(Ordering::Acquire)
            & valid_lru_shard_mask())
            & !(1u32 << shard_id);
        while fallback != 0 {
            let alt = fallback.trailing_zeros() as usize;
            fallback &= fallback - 1;
            let removed = with_two_lru_shards(
                shard_id,
                alt,
                |dst, _dst_nodes, _dst_buckets, src, src_nodes, src_buckets| {
                    let Some(weight) =
                        src.remove_page_returning_anon_weight(src_nodes, src_buckets, phys_aligned)
                    else {
                        return false;
                    };
                    if weight > 0 {
                        let moved = weight.min(src.resident_anon);
                        src.resident_anon -= moved;
                        dst.resident_anon = dst.resident_anon.saturating_add(moved);
                    }
                    true
                },
            );
            if removed {
                return true;
            }
        }
        false
    })
}

/// Age up to `nr_to_scan` pages from the global Active list into Inactive,
/// returning `(scanned, demoted)` so callers can include anonymous aging in
/// per-round scan budgets and `pgscan_*` counters.
pub fn lru_age_active_counted(nr_to_scan: usize) -> (usize, usize) {
    if nr_to_scan == 0 {
        return (0, 0);
    }
    drain_deferred_lru_frees();
    let drain = try_drain_all_pagevecs();
    let online_mask = reclaim_round_robin_shard_mask();
    let mut online_shards = [0u8; MAX_LRU_SHARDS];
    let mut online_count = 0usize;
    let mut m = online_mask;
    while m != 0 {
        let s = m.trailing_zeros() as usize;
        m &= m - 1;
        if s < MAX_LRU_SHARDS {
            online_shards[online_count] = s as u8;
            online_count += 1;
        }
    }
    let start = if online_count > 1 {
        // lint-fetch-add: allow (round-robin shard aging cursor)
        AGE_SHARD_CURSOR.fetch_add(1, Ordering::Relaxed) % online_count
    } else {
        0
    };
    let mut remaining = nr_to_scan;
    let mut total_scanned = 0usize;
    let mut total_demoted = 0usize;
    for offset in 0..online_count {
        if remaining == 0 {
            break;
        }
        let s = online_shards[(start + offset) % online_count] as usize;
        if (drain.contended_shards & (1u32 << s)) != 0 {
            continue;
        }
        if let Some((sc, dm)) = try_with_lru_shard(s, |shard, static_nodes, _| {
            shard.shrink_active_list_counted(static_nodes, remaining)
        }) {
            total_scanned = total_scanned.saturating_add(sc);
            total_demoted = total_demoted.saturating_add(dm);
            remaining = remaining.saturating_sub(sc);
        }
    }
    (total_scanned, total_demoted)
}

/// Age up to `nr_to_scan` pages from the global Active list into Inactive
/// (invoked by `kswapd` during background reclaim cycles).
pub fn lru_age_active(nr_to_scan: usize) -> usize {
    lru_age_active_counted(nr_to_scan).1
}

/// Acquire all active NUMA LRU shard locks in canonical ascending order
/// (`0, 1, ..., shards - 1`) under a single IRQ-safe critical section so
/// cross-shard residency snapshots never double-count pages migrating between
/// shards.
fn snapshot_all_lru_shard_counts() -> (usize, usize, usize, usize, usize, u64) {
    let run = || {
        record_lru_list_lock_acquisition();
        let s0 = GLOBAL_LRU_SHARD0.0.lock();
        // Count populated shards even after their node goes offline. Keep
        // the snapshot mask separate from routing for new pages.
        let extra_mask = reclaim_round_robin_shard_mask() & !1;
        let extra_guards = ExtraShardMaskGuard::lock_extra_mask(extra_mask);
        let mut active_anon = s0.shard.active_anon;
        let mut inactive_anon = s0.shard.inactive_anon;
        let mut active_nodes = s0.shard.active_nodes;
        let mut inactive_nodes = s0.shard.inactive_nodes;
        let mut total_res = s0.shard.resident_anon;
        for s in 1..MAX_LRU_SHARDS {
            if extra_guards.contains(s) {
                let g = extra_guards.get(s);
                active_anon = active_anon.saturating_add(g.active_anon);
                inactive_anon = inactive_anon.saturating_add(g.inactive_anon);
                active_nodes = active_nodes.saturating_add(g.active_nodes);
                inactive_nodes = inactive_nodes.saturating_add(g.inactive_nodes);
                total_res = total_res.saturating_add(g.resident_anon);
            }
        }
        let pending_ops = PENDING_ANY_CPUS.load(Ordering::Acquire)
            | INFLIGHT_ADD_CPUS.load(Ordering::Acquire)
            | INFLIGHT_REMOVE_CPUS.load(Ordering::Acquire);
        drop(extra_guards);
        drop(s0);
        (
            active_anon,
            inactive_anon,
            active_nodes,
            inactive_nodes,
            total_res,
            pending_ops,
        )
    };
    #[cfg(feature = "host_harness")]
    {
        run()
    }
    #[cfg(not(feature = "host_harness"))]
    {
        x86_64::instructions::interrupts::without_interrupts(run)
    }
}

/// Simulate the exact post-flush `(kind, list, referenced, is_huge_2m)` node
/// state produced by applying `op` to `cur` (mirroring `try_insert_or_update`
/// and `remove_page` verbatim).
#[inline]
fn simulate_pagevec_op(
    cur: Option<(LruPageKind, u8, bool, bool)>,
    op: PagevecOp,
) -> Option<(LruPageKind, u8, bool, bool)> {
    match op {
        PagevecOp::Insert {
            kind,
            is_huge_2m,
            active_hint,
            pre_access,
            post_access,
            reset_existing,
            ..
        } => {
            if let Some((cur_kind, cur_list, cur_ref, cur_huge)) = cur {
                let (base_list, base_ref) = if reset_existing {
                    (LIST_INACTIVE, false)
                } else {
                    (cur_list, cur_ref)
                };
                let (mut want_list, mut want_ref) =
                    DynamicLruShard::apply_access_steps(base_list, base_ref, pre_access);
                if active_hint && want_list != LIST_ACTIVE {
                    want_list = LIST_ACTIVE;
                    want_ref = false;
                }
                (want_list, want_ref) =
                    DynamicLruShard::apply_access_steps(want_list, want_ref, post_access);
                let effective_huge_2m = is_huge_2m || (!reset_existing && cur_huge);
                let effective_kind = if !reset_existing && cur_huge && !is_huge_2m {
                    cur_kind
                } else {
                    kind
                };
                Some((effective_kind, want_list, want_ref, effective_huge_2m))
            } else {
                let (mut want_list, mut want_ref) =
                    DynamicLruShard::apply_access_steps(LIST_INACTIVE, false, pre_access);
                if active_hint && want_list != LIST_ACTIVE {
                    want_list = LIST_ACTIVE;
                    want_ref = false;
                }
                (want_list, want_ref) =
                    DynamicLruShard::apply_access_steps(want_list, want_ref, post_access);
                Some((kind, want_list, want_ref, is_huge_2m))
            }
        }
        PagevecOp::Remove { .. } => None,
    }
}

/// Slow-path atomic snapshot used only if bounded lock-free drain retries all
/// raced with continuous concurrent pagevec traffic. Acquires `flush_lock[0..N]`
/// -> `shard[0..S]` -> `pv[0..N]` in canonical ascending order strictly INSIDE
/// `without_interrupts` (every `flush_lock` holder runs with `IF=0`, so no
/// preempted task on the same CPU can hold a `flush_lock`, and a single pass
/// completes monotonically with zero livelock). Guarantees `INFLIGHT == 0` while
/// folding every pending per-CPU pagevec entry in drain order (`0..N`) with
/// exact shard-capacity spill semantics at one exact linearization point.
/// Static `.bss` scratch buffers for `snapshot_all_lru_shard_counts_exact` so
/// `/proc/vmstat` and `kswapd` never place multi-KiB simulation arrays on the
/// kernel task stack. Always acquired strictly AFTER `flush_lock[0..MAX_CPUS]`
/// (which already globally serializes `snapshot_all_lru_shard_counts_exact`).
struct SnapshotExactScratch {
    pending_inserts: [usize; MAX_LRU_SHARDS],
    shard_free_est: [usize; MAX_LRU_SHARDS],
    cursor: [u8; cpu_local::MAX_CPUS],
    cpu_applied_mask: [u32; cpu_local::MAX_CPUS],
    batch: [(u8, u8, PagevecOp); MERGED_DRAIN_BATCH_CAP],
    prev_matches: [(u64, PagevecOp); cpu_local::MAX_CPUS],
}

impl SnapshotExactScratch {
    const fn new() -> Self {
        Self {
            pending_inserts: [0; MAX_LRU_SHARDS],
            shard_free_est: [0; MAX_LRU_SHARDS],
            cursor: [0; cpu_local::MAX_CPUS],
            cpu_applied_mask: [0; cpu_local::MAX_CPUS],
            batch: [(0, 0, PagevecOp::empty()); MERGED_DRAIN_BATCH_CAP],
            prev_matches: [(u64::MAX, PagevecOp::empty()); cpu_local::MAX_CPUS],
        }
    }
}

static SNAPSHOT_EXACT_SCRATCH: Mutex<SnapshotExactScratch> =
    Mutex::new(SnapshotExactScratch::new());

#[inline(never)]
fn replay_snapshot_cur_state(
    pv_guards: &PvMaskGuard,
    applied_masks: &[u32; cpu_local::MAX_CPUS],
    prev_matches: &mut [(u64, PagevecOp); cpu_local::MAX_CPUS],
    phys_aligned: u64,
    initial_state: Option<(LruPageKind, u8, bool, bool)>,
) -> Option<(LruPageKind, u8, bool, bool)> {
    let mut cur_state = initial_state;
    let mut prev_count = 0usize;
    for prev_c in 0..cpu_local::MAX_CPUS {
        let applied = applied_masks[prev_c];
        if applied == 0 {
            continue;
        }
        let prev_pv = pv_guards.get(prev_c);
        if let Some(pi) = prev_pv.find_idx(phys_aligned) {
            if (applied & (1u32 << pi)) != 0 && prev_count < prev_matches.len() {
                prev_matches[prev_count] = (prev_pv.seqs[pi], prev_pv.entries[pi]);
                prev_count += 1;
            }
        }
    }
    for a in 1..prev_count {
        let mut j = a;
        while j > 0 && prev_matches[j - 1].0 > prev_matches[j].0 {
            prev_matches.swap(j - 1, j);
            j -= 1;
        }
    }
    for &(_, prev_op) in &prev_matches[..prev_count] {
        cur_state = simulate_pagevec_op(cur_state, prev_op);
    }
    cur_state
}

#[inline(never)]
fn snapshot_all_lru_shard_counts_exact() -> (usize, usize, usize, usize, usize) {
    let mut growth_failed = false;
    let mut pending_chunks: [Option<LruChunkBox>; MAX_LRU_SHARDS] =
        [const { None }; MAX_LRU_SHARDS];
    let mut pending_buckets: [Option<LruBucketsBox>; MAX_LRU_SHARDS] =
        [const { None }; MAX_LRU_SHARDS];

    // Allocate at most one page per short shard per iteration outside
    // the locks. A full set of pagevecs can require several iterations.
    // Stop growing on allocation failure and simulate any actual spill.
    // Bound retries even if concurrent drains consume the new capacity.
    let mut growth_rounds = (cpu_local::MAX_CPUS * LRU_PAGEVEC_CAP).div_ceil(LRU_CHUNK_LEN);
    loop {
        let mut need_chunks = [false; MAX_LRU_SHARDS];
        let mut need_init_buckets = [false; MAX_LRU_SHARDS];

        let run = || -> Option<(usize, usize, usize, usize, usize)> {
            let flush_guards = FlushMaskGuard::lock_mask(ALL_CPUS_MASK);
            let mut scratch_guard = SNAPSHOT_EXACT_SCRATCH.lock();
            let scratch = &mut *scratch_guard;

            record_lru_list_lock_acquisition();
            let mut s0 = GLOBAL_LRU_SHARD0.0.lock();
            let extra_mask = reclaim_round_robin_shard_mask() & !1;
            let mut extra_guards = ExtraShardMaskGuard::lock_extra_mask(extra_mask);
            let pv_guards = PvMaskGuard::lock_mask(ALL_CPUS_MASK);

            // Count pending inserts per shard while holding `flush_lock + shard
            // + pv` so capacity checks and chunk attachment are atomic with the
            // simulation (zero window for concurrent drains to consume slots).
            scratch.pending_inserts.fill(0);
            for c in 0..cpu_local::MAX_CPUS {
                let pv = pv_guards.get(c);
                for i in 0..pv.len {
                    if !pv.entries[i].is_remove() {
                        let sid = shard_for_phys(pv.entries[i].phys_aligned());
                        if sid < MAX_LRU_SHARDS {
                            scratch.pending_inserts[sid] += 1;
                        }
                    }
                }
            }

            {
                let g0 = &mut *s0;
                g0.shard
                    .ensure_init(&mut g0.static_nodes, &mut g0.static_buckets);
                if let Some(chunk) = pending_chunks[0].take() {
                    pending_chunks[0] = g0.shard.attach_chunk(
                        g0.static_nodes.len(),
                        chunk,
                        scratch.pending_inserts[0],
                    );
                }
                if let Some(buckets) = pending_buckets[0].take() {
                    pending_buckets[0] = g0.shard.install_buckets(&g0.static_buckets, buckets);
                }
            }
            for s in 1..MAX_LRU_SHARDS {
                if extra_guards.contains(s) {
                    let gs = extra_guards.get_mut(s);
                    gs.ensure_init(&mut [], &mut []);
                    if let Some(chunk) = pending_chunks[s].take() {
                        pending_chunks[s] = gs.attach_chunk(0, chunk, scratch.pending_inserts[s]);
                    }
                    if let Some(buckets) = pending_buckets[s].take() {
                        pending_buckets[s] = gs.install_buckets(&[], buckets);
                    }
                }
            }

            if !growth_failed && heap_ready_for_lru_growth() {
                let mut need_any = false;
                if scratch.pending_inserts[0] > 0 {
                    if s0.shard.buckets_len(&s0.static_buckets) == 0 {
                        need_init_buckets[0] = true;
                        need_any = true;
                    }
                    if s0.shard.free_nodes < scratch.pending_inserts[0]
                        && s0.shard.can_grow_chunks()
                    {
                        need_chunks[0] = true;
                        need_any = true;
                    }
                }
                for s in 1..MAX_LRU_SHARDS {
                    if scratch.pending_inserts[s] > 0 && extra_guards.contains(s) {
                        let gs = extra_guards.get(s);
                        if gs.buckets_len(&[]) == 0 {
                            need_init_buckets[s] = true;
                            need_any = true;
                        }
                        if gs.free_nodes < scratch.pending_inserts[s] && gs.can_grow_chunks() {
                            need_chunks[s] = true;
                            need_any = true;
                        }
                    }
                }
                if need_any {
                    drop(pv_guards);
                    drop(extra_guards);
                    drop(s0);
                    drop(scratch_guard);
                    drop(flush_guards);
                    return None;
                }
            }

            let mut active_anon = s0.shard.active_anon as i128;
            let mut inactive_anon = s0.shard.inactive_anon as i128;
            let mut active_nodes = s0.shard.active_nodes as i128;
            let mut inactive_nodes = s0.shard.inactive_nodes as i128;
            let mut total_res = s0.shard.resident_anon as i128;

            // Use ONLY genuinely allocated free slots so heap OOM or max
            // capacity reflects exact spill behavior matching a real drain.
            scratch.shard_free_est.fill(0);
            scratch.shard_free_est[0] = if s0.shard.initialized {
                s0.shard.free_nodes
            } else {
                GLOBAL_LRU_STATIC_CAPACITY
            };
            for s in 1..MAX_LRU_SHARDS {
                if extra_guards.contains(s) {
                    let g = extra_guards.get(s);
                    active_anon += g.active_anon as i128;
                    inactive_anon += g.inactive_anon as i128;
                    active_nodes += g.active_nodes as i128;
                    inactive_nodes += g.inactive_nodes as i128;
                    total_res += g.resident_anon as i128;
                    scratch.shard_free_est[s] = if g.initialized && g.buckets_len(&[]) > 0 {
                        g.free_nodes
                    } else {
                        0
                    };
                }
            }

            let topology_replaced = numa_topology_replaced();
            let lookup_existing =
                |phys_aligned: u64, shard_id: usize| -> Option<(usize, LruNode)> {
                    let find_in = |sid: usize| -> Option<LruNode> {
                        if sid == 0 {
                            if s0.shard.initialized {
                                s0.shard
                                    .hash_find(&s0.static_nodes, &s0.static_buckets, phys_aligned)
                                    .map(|idx| *s0.shard.node(&s0.static_nodes, idx))
                            } else {
                                None
                            }
                        } else if extra_guards.contains(sid) {
                            let gs = extra_guards.get(sid);
                            if gs.initialized {
                                gs.hash_find(&[], &[], phys_aligned)
                                    .map(|idx| *gs.node(&[], idx))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    };
                    if let Some(node) = find_in(shard_id) {
                        return Some((shard_id, node));
                    }
                    if topology_replaced {
                        for sid in 0..MAX_LRU_SHARDS {
                            if sid == shard_id {
                                continue;
                            }
                            if let Some(node) = find_in(sid) {
                                return Some((sid, node));
                            }
                        }
                    }
                    None
                };

            // Simulate draining all CPUs in exact global ascending `seq` order in
            // `MERGED_DRAIN_BATCH_CAP`-op chunks, matching
            // `drain_pagevecs_merged_up_to` and `flush_ops_for_shard` verbatim
            // (including same-batch deferred retry after removals at shard capacity).
            scratch.cursor.fill(0);
            scratch.cpu_applied_mask.fill(0);

            loop {
                let mut batch_len = 0usize;
                while batch_len < MERGED_DRAIN_BATCH_CAP {
                    let mut best_c: Option<usize> = None;
                    let mut best_seq = u64::MAX;
                    for c in 0..cpu_local::MAX_CPUS {
                        let pv = pv_guards.get(c);
                        let idx = scratch.cursor[c] as usize;
                        if idx < pv.len && pv.seqs[idx] < best_seq {
                            best_seq = pv.seqs[idx];
                            best_c = Some(c);
                        }
                    }
                    let Some(c) = best_c else {
                        break;
                    };
                    let idx = scratch.cursor[c] as usize;
                    let pv = pv_guards.get(c);
                    scratch.batch[batch_len] = (c as u8, idx as u8, pv.entries[idx]);
                    batch_len += 1;
                    scratch.cursor[c] += 1;
                }
                if batch_len == 0 {
                    break;
                }

                let mut deferred_mask: u64 = 0;

                // Apply every entry in this global-seq batch, immediately
                // retrying oldest deferred inserts on the same shard in FIFO order
                // whenever a removal frees a slot (matching `flush_ops_for_shard`
                // and `try_drain_all_pagevecs` verbatim).
                for pos in 0..batch_len {
                    let (c_u8, i_u8, op) = scratch.batch[pos];
                    let c = c_u8 as usize;
                    let i = i_u8 as usize;
                    total_res += op.anon_delta() as i128;

                    let phys_aligned = op.phys_aligned();
                    let shard_id = shard_for_phys(phys_aligned);
                    let existing = lookup_existing(phys_aligned, shard_id);
                    let initial_shard = existing.map(|(sid, _)| sid).unwrap_or(shard_id);
                    let initial_state =
                        existing.map(|(_, n)| (n.kind, n.list, n.referenced, n.is_huge_2m));
                    let cur_state = replay_snapshot_cur_state(
                        &pv_guards,
                        &scratch.cpu_applied_mask,
                        &mut scratch.prev_matches,
                        phys_aligned,
                        initial_state,
                    );

                    if op.is_remove() {
                        scratch.cpu_applied_mask[c] |= 1u32 << i;
                        if let Some((old_kind, old_list, _, old_huge)) = cur_state {
                            let old_w = if old_huge {
                                HUGE_2M_BASE_PAGES as i128
                            } else {
                                1
                            };
                            if old_list == LIST_ACTIVE {
                                active_nodes -= 1;
                                if old_kind == LruPageKind::Anon {
                                    active_anon -= old_w;
                                }
                            } else if old_list == LIST_INACTIVE {
                                inactive_nodes -= 1;
                                if old_kind == LruPageKind::Anon {
                                    inactive_anon -= old_w;
                                }
                            }
                            if initial_shard < MAX_LRU_SHARDS {
                                scratch.shard_free_est[initial_shard] =
                                    scratch.shard_free_est[initial_shard].saturating_add(1);
                            }
                        }
                        if deferred_mask != 0 {
                            let mut m = deferred_mask;
                            while m != 0 {
                                let d = m.trailing_zeros() as usize;
                                m &= m - 1;
                                if scratch.batch[d].2.phys_aligned() == phys_aligned {
                                    deferred_mask &= !(1u64 << d);
                                }
                            }
                            if shard_id < MAX_LRU_SHARDS && scratch.shard_free_est[shard_id] > 0 {
                                let mut rm = deferred_mask;
                                while rm != 0 {
                                    let d = rm.trailing_zeros() as usize;
                                    rm &= rm - 1;
                                    let (dc_u8, di_u8, dop) = scratch.batch[d];
                                    let dc = dc_u8 as usize;
                                    let di = di_u8 as usize;
                                    let dphys = dop.phys_aligned();
                                    let dshard = shard_for_phys(dphys);
                                    if dshard != shard_id {
                                        continue;
                                    }
                                    let d_initial = lookup_existing(dphys, dshard)
                                        .map(|(_, n)| (n.kind, n.list, n.referenced, n.is_huge_2m));
                                    let d_cur_state = replay_snapshot_cur_state(
                                        &pv_guards,
                                        &scratch.cpu_applied_mask,
                                        &mut scratch.prev_matches,
                                        dphys,
                                        d_initial,
                                    );
                                    if let Some((old_kind, old_list, _, old_huge)) = d_cur_state {
                                        // Duplicate deferred insert for a frame
                                        // already materialized by an earlier
                                        // deferred entry updates in place without
                                        // consuming another free slot.
                                        scratch.cpu_applied_mask[dc] |= 1u32 << di;
                                        deferred_mask &= !(1u64 << d);
                                        let old_w = if old_huge {
                                            HUGE_2M_BASE_PAGES as i128
                                        } else {
                                            1
                                        };
                                        if old_list == LIST_ACTIVE {
                                            active_nodes -= 1;
                                            if old_kind == LruPageKind::Anon {
                                                active_anon -= old_w;
                                            }
                                        } else if old_list == LIST_INACTIVE {
                                            inactive_nodes -= 1;
                                            if old_kind == LruPageKind::Anon {
                                                inactive_anon -= old_w;
                                            }
                                        }
                                        if let Some((new_kind, new_list, _, new_huge)) =
                                            simulate_pagevec_op(d_cur_state, dop)
                                        {
                                            let new_w = if new_huge {
                                                HUGE_2M_BASE_PAGES as i128
                                            } else {
                                                1
                                            };
                                            if new_list == LIST_ACTIVE {
                                                active_nodes += 1;
                                                if new_kind == LruPageKind::Anon {
                                                    active_anon += new_w;
                                                }
                                            } else if new_list == LIST_INACTIVE {
                                                inactive_nodes += 1;
                                                if new_kind == LruPageKind::Anon {
                                                    inactive_anon += new_w;
                                                }
                                            }
                                        }
                                    } else if dshard < MAX_LRU_SHARDS
                                        && scratch.shard_free_est[dshard] > 0
                                    {
                                        scratch.shard_free_est[dshard] -= 1;
                                        scratch.cpu_applied_mask[dc] |= 1u32 << di;
                                        deferred_mask &= !(1u64 << d);
                                        if let Some((new_kind, new_list, _, new_huge)) =
                                            simulate_pagevec_op(None, dop)
                                        {
                                            let new_w = if new_huge {
                                                HUGE_2M_BASE_PAGES as i128
                                            } else {
                                                1
                                            };
                                            if new_list == LIST_ACTIVE {
                                                active_nodes += 1;
                                                if new_kind == LruPageKind::Anon {
                                                    active_anon += new_w;
                                                }
                                            } else if new_list == LIST_INACTIVE {
                                                inactive_nodes += 1;
                                                if new_kind == LruPageKind::Anon {
                                                    inactive_anon += new_w;
                                                }
                                            }
                                        }
                                    } else {
                                        break;
                                    }
                                }
                            }
                        }
                    } else if let Some((old_kind, old_list, _, old_huge)) = cur_state {
                        scratch.cpu_applied_mask[c] |= 1u32 << i;
                        let old_w = if old_huge {
                            HUGE_2M_BASE_PAGES as i128
                        } else {
                            1
                        };
                        if old_list == LIST_ACTIVE {
                            active_nodes -= 1;
                            if old_kind == LruPageKind::Anon {
                                active_anon -= old_w;
                            }
                        } else if old_list == LIST_INACTIVE {
                            inactive_nodes -= 1;
                            if old_kind == LruPageKind::Anon {
                                inactive_anon -= old_w;
                            }
                        }
                        if let Some((new_kind, new_list, _, new_huge)) =
                            simulate_pagevec_op(cur_state, op)
                        {
                            let new_w = if new_huge {
                                HUGE_2M_BASE_PAGES as i128
                            } else {
                                1
                            };
                            if new_list == LIST_ACTIVE {
                                active_nodes += 1;
                                if new_kind == LruPageKind::Anon {
                                    active_anon += new_w;
                                }
                            } else if new_list == LIST_INACTIVE {
                                inactive_nodes += 1;
                                if new_kind == LruPageKind::Anon {
                                    inactive_anon += new_w;
                                }
                            }
                        }
                    } else if shard_id < MAX_LRU_SHARDS && scratch.shard_free_est[shard_id] > 0 {
                        scratch.shard_free_est[shard_id] -= 1;
                        scratch.cpu_applied_mask[c] |= 1u32 << i;
                        if let Some((new_kind, new_list, _, new_huge)) =
                            simulate_pagevec_op(None, op)
                        {
                            let new_w = if new_huge {
                                HUGE_2M_BASE_PAGES as i128
                            } else {
                                1
                            };
                            if new_list == LIST_ACTIVE {
                                active_nodes += 1;
                                if new_kind == LruPageKind::Anon {
                                    active_anon += new_w;
                                }
                            } else if new_list == LIST_INACTIVE {
                                inactive_nodes += 1;
                                if new_kind == LruPageKind::Anon {
                                    inactive_anon += new_w;
                                }
                            }
                        }
                    } else {
                        deferred_mask |= 1u64 << pos;
                    }
                }
            }

            drop(pv_guards);
            if s0.shard.initialized {
                let blen = s0.shard.buckets_len(&s0.static_buckets);
                note_shard_capacity(0, s0.shard.free_nodes, blen);
                note_shard_residency(
                    0,
                    s0.shard.tracked_nodes() > 0 || s0.shard.resident_anon > 0,
                    s0.shard.inactive_nodes,
                );
            }
            for s in 1..MAX_LRU_SHARDS {
                if extra_guards.contains(s) {
                    let gs = extra_guards.get(s);
                    if gs.initialized {
                        let blen = gs.buckets_len(&[]);
                        note_shard_capacity(s, gs.free_nodes, blen);
                        note_shard_residency(
                            s,
                            gs.tracked_nodes() > 0 || gs.resident_anon > 0,
                            gs.inactive_nodes,
                        );
                    }
                }
            }
            drop(extra_guards);
            drop(s0);
            drop(scratch_guard);
            drop(flush_guards);
            Some((
                active_anon.max(0) as usize,
                inactive_anon.max(0) as usize,
                active_nodes.max(0) as usize,
                inactive_nodes.max(0) as usize,
                total_res.max(0) as usize,
            ))
        };

        #[cfg(feature = "host_harness")]
        let res = {
            let mut run = run;
            run()
        };
        #[cfg(not(feature = "host_harness"))]
        let res = x86_64::instructions::interrupts::without_interrupts(run);

        for c in pending_chunks.iter_mut() {
            recycle_unused_lru_chunk(c.take());
        }
        for b in pending_buckets.iter_mut() {
            recycle_unused_lru_buckets(b.take());
        }

        if let Some(counts) = res {
            for c in pending_chunks.iter_mut() {
                recycle_unused_lru_chunk(c.take());
            }
            for b in pending_buckets.iter_mut() {
                recycle_unused_lru_buckets(b.take());
            }
            return counts;
        }

        if growth_rounds == 0 {
            growth_failed = true;
            continue;
        }
        growth_rounds -= 1;
        for s in 0..MAX_LRU_SHARDS {
            if need_chunks[s] {
                if let Some(chunk) = try_alloc_lru_chunk_blocking() {
                    pending_chunks[s] = Some(chunk);
                } else {
                    growth_failed = true;
                }
            }
            if need_init_buckets[s] {
                if let Some(buckets) = try_alloc_lru_buckets_blocking(LRU_CHUNK_LEN) {
                    pending_buckets[s] = Some(buckets);
                } else {
                    growth_failed = true;
                }
            }
        }
    }
}

fn snapshot_all_lru_shard_counts_consistent() -> (usize, usize, usize, usize, usize) {
    const MAX_ATTEMPTS: usize = 8;
    for _ in 0..MAX_ATTEMPTS {
        drain_all_pagevecs();
        let (aa, ia, an, in_, total_res, pending_rem) = snapshot_all_lru_shard_counts();
        if pending_rem == 0 {
            return (aa, ia, an, in_, total_res);
        }
    }
    snapshot_all_lru_shard_counts_exact()
}

/// Nonblocking check for resident base anonymous pages that spilled outside
/// tracked LRU shards, distinguishing lock contention from absence.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpilledAnonCheck {
    /// `true` if at least one observed shard has spilled anonymous pages.
    pub has_spilled: bool,
    /// `true` if at least one shard try-lock was contended during discovery.
    pub contended: bool,
}

/// Committed resident base pages without an LRU node. Check each shard
/// independently so an idle NUMA shard with only spills is visible too, and
/// propagate shard try-lock contention instead of collapsing it into `false`.
pub fn check_spilled_anon() -> SpilledAnonCheck {
    let mut mask = reclaim_round_robin_shard_mask();
    let mut has_spilled = false;
    let mut contended = false;
    while mask != 0 {
        let id = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        match try_with_lru_shard(id, |shard, _, _| shard.has_spilled_anon()) {
            Some(true) => has_spilled = true,
            Some(false) => {}
            None => contended = true,
        }
    }
    SpilledAnonCheck {
        has_spilled,
        contended,
    }
}

/// Convenience wrapper over [`check_spilled_anon`].
pub fn has_spilled_anon() -> bool {
    check_spilled_anon().has_spilled
}

/// The fallback walker must never bypass normal aging for an active page
/// or race an insertion buffered in a pagevec. Returns `None` on shard lock
/// contention so callers can distinguish lock contention from tracked pages.
pub fn try_is_spilled_anon(phys: u64) -> Option<bool> {
    try_with_lru_shard(shard_for_phys(phys), |shard, nodes, buckets| {
        shard.has_spilled_anon()
            && shard.hash_find(nodes, buckets, phys).is_none()
            && !frame_has_pending_or_inflight_pagevec_op(phys)
    })
}

/// Convenience wrapper over [`try_is_spilled_anon`] that fails closed (`false`)
/// on shard lock contention.
pub fn is_spilled_anon(phys: u64) -> bool {
    try_is_spilled_anon(phys).unwrap_or(false)
}

/// Return current `(active_anon, inactive_anon)` base-page counts across all
/// NUMA LRU shards.
pub fn active_inactive_anon_counts() -> (usize, usize) {
    let (active_anon, inactive_anon, _, _, total_res) = snapshot_all_lru_shard_counts_consistent();
    let tracked = active_anon.saturating_add(inactive_anon);
    let spilled = total_res.saturating_sub(tracked);
    (active_anon, inactive_anon.saturating_add(spilled))
}

/// Return current `(active_nodes, inactive_nodes)` tracked across all NUMA LRU
/// shards (1 node per tracked 4 KiB or 2 MiB entry, excluding untracked overflow).
pub fn active_inactive_tracked_node_counts() -> (usize, usize) {
    let (_, _, active, inactive, _) = snapshot_all_lru_shard_counts_consistent();
    (active, inactive)
}

/// Size a bounded kswapd sweep in units of tracked nodes plus untracked
/// base pages. A tracked huge page is still scanned only once.
pub fn anon_sweep_counts() -> (usize, usize) {
    let (aa, ia, active, inactive, resident) = snapshot_all_lru_shard_counts_consistent();
    let spilled = resident.saturating_sub(aa.saturating_add(ia));
    (active, inactive.saturating_add(spilled))
}

/// Scan up to `scan_budget` nodes from the global `InactiveAnon` tail(s) for
/// cold 4 KiB swap-out candidates (drains per-CPU pagevecs first so newly
/// faulted pages are visible, then scans NUMA shards round-robin).
pub fn lru_scan_inactive_anon_candidates(scan_budget: usize, out: &mut [u64]) -> InactiveAnonScan {
    if scan_budget == 0 || out.is_empty() {
        return InactiveAnonScan {
            candidates: 0,
            scanned: 0,
            promoted: 0,
            exhausted: false,
            contended: false,
        };
    }
    drain_deferred_lru_frees();
    let drain = try_drain_all_pagevecs();
    lru_scan_inactive_anon_candidates_inner(scan_budget, out, drain)
}

#[inline(never)]
fn lru_scan_inactive_anon_candidates_inner(
    scan_budget: usize,
    out: &mut [u64],
    drain: NonblockingDrainOutcome,
) -> InactiveAnonScan {
    let online_mask = reclaim_round_robin_shard_mask();
    let mut online_shards = [0u8; MAX_LRU_SHARDS];
    let mut online_count = 0usize;
    let mut weights = [0usize; MAX_LRU_SHARDS];
    let mut entry_gens = [0u64; MAX_LRU_SHARDS];
    let mut entry_retry_stamps = [0u64; MAX_LRU_SHARDS];
    let mut entry_unserved = [0u64; MAX_LRU_SHARDS];
    let mut entry_rems = [0i64; MAX_LRU_SHARDS];
    let mut entry_retry_mask = 0u32;
    let mut total_weight = 0usize;
    let mut m = online_mask;
    while m != 0 {
        let s = m.trailing_zeros() as usize;
        m &= m - 1;
        if s < MAX_LRU_SHARDS {
            // Lock-free consistent entry snapshot: verify `SHARD_EMPTY_GEN[s]`
            // BEFORE and AFTER loading `SHARD_INACTIVE_NODES[s]` (bounded
            // 2-try check) so an empty/refill transition can never pair a new
            // population's weight with the previous population's credits or
            // retry stamp.
            let mut gen = 0u64;
            let mut retry_stamp = 0u64;
            let mut unserved_s = 0u64;
            let mut raw_rem = 0i64;
            let mut w = 0usize;
            let mut consistent = false;
            for _ in 0..2 {
                let gen_before = SHARD_EMPTY_GEN[s].load(Ordering::Acquire);
                let g1 = SHARD_SCAN_GEN_MIRROR[s].load(Ordering::Acquire);
                let (r, stamp_s, un_s) = if g1 == gen_before {
                    let v = SHARD_SCAN_REM_Q32[s].load(Ordering::Acquire);
                    let st = SHARD_RETRY_MIRROR[s].load(Ordering::Acquire);
                    let un = SHARD_UNSERVED_MIRROR[s].load(Ordering::Acquire);
                    if SHARD_SCAN_GEN_MIRROR[s].load(Ordering::Acquire) == gen_before {
                        (v, st, un)
                    } else {
                        (0, 0, 0)
                    }
                } else {
                    (0, 0, 0)
                };
                let w_s = SHARD_INACTIVE_NODES[s].load(Ordering::Acquire);
                let gen_after = SHARD_EMPTY_GEN[s].load(Ordering::Acquire);
                if gen_after == gen_before {
                    gen = gen_before;
                    w = w_s;
                    raw_rem = r;
                    retry_stamp = stamp_s;
                    unserved_s = un_s;
                    consistent = true;
                    break;
                }
                gen = gen_after;
            }
            if !consistent {
                // Repeated empty/refill transitions while snapshotting: use a
                // sentinel generation (`u64::MAX`) so this thrashing shard can
                // still be scanned neutrally (`rem = 0, retry = false`) while
                // never matching `sched.gen[s]` during exit settlement or
                // retry-stamp updates with a mismatched population weight.
                w = SHARD_INACTIVE_NODES[s].load(Ordering::Acquire);
                gen = u64::MAX;
                raw_rem = 0;
                retry_stamp = 0;
                unserved_s = 0;
            }
            let retry = (retry_stamp & 1) != 0;
            online_shards[online_count] = s as u8;
            weights[online_count] = w;
            entry_gens[online_count] = gen;
            entry_retry_stamps[online_count] = retry_stamp;
            entry_unserved[online_count] = unserved_s;
            entry_rems[online_count] = raw_rem;
            if retry {
                entry_retry_mask |= 1u32 << s;
            }
            total_weight = total_weight.saturating_add(w);
            online_count += 1;
        }
    }

    // Per-shard Q32 weighted deficit scheduler governed by a single zero-sum
    // conservation law over ACTUAL work done:
    //   `rem_q32[s] += (w_s / settled_weight) * settled_steps - actual_steps[s]`
    // Entry snapshots credits lock-free via `SHARD_SCAN_GEN_MIRROR` /
    // `SHARD_SCAN_REM_Q32` so scanners never contend with exit settlement,
    // excludes upfront contended shards in `drain.contended_shards`, computes
    // credit-aware quotas in bounded `O(online_count * log(scan_budget))`
    // steps, and orders visit/carry priority by weight-normalized
    // `(eff_rem + earned_step) / w`. Exit settles credits strictly zero-sum
    // under the strict leaf lock `SCAN_SCHED_LOCK` with symmetric headroom
    // scaling (`S = min(S_neg, S_pos)`).
    let mut uncontended_count = 0usize;
    let mut uncontended_weight = 0usize;
    for i in 0..online_count {
        let s = online_shards[i] as usize;
        if (drain.contended_shards & (1u32 << s)) == 0 {
            uncontended_count += 1;
            uncontended_weight = uncontended_weight.saturating_add(weights[i]);
        }
    }
    let use_quotas =
        uncontended_count > 1 && uncontended_weight > 0 && scan_budget < uncontended_weight;
    let mut quotas = [0usize; MAX_LRU_SHARDS];
    let mut cur_rems = [0i64; MAX_LRU_SHARDS];
    let mut visit_order = [0u8; MAX_LRU_SHARDS];
    let mut dists = [0usize; MAX_LRU_SHARDS];
    let mut retry_set_mask = 0u32;
    let mut retry_clear_mask = 0u32;
    for (i, slot) in visit_order.iter_mut().enumerate().take(online_count) {
        *slot = i as u8;
    }
    if online_count > 1 && total_weight > 0 {
        // lint-fetch-add: allow (lock-free monotonic round-robin tie-breaker)
        let tie_anchor = SCAN_RR_TIE.fetch_add(1, Ordering::Relaxed) % online_count;
        let cyclic_dist =
            |idx: usize| -> usize { (idx + online_count - tie_anchor) % online_count };
        let retry_mask = entry_retry_mask;

        let mut retry_boost = [0i16; MAX_LRU_SHARDS];
        let mut assigned = 0usize;

        for i in 0..online_count {
            let s = online_shards[i] as usize;
            dists[i] = cyclic_dist(i);
            let w = weights[i];
            if w == 0 {
                continue;
            }
            let max_rem = (w.min(SCAN_REM_CAP_NODES) as i64).saturating_mul(SCAN_Q_UNIT);
            let cur_rem = entry_rems[i].clamp(-max_rem, max_rem);
            cur_rems[i] = cur_rem;
            let is_upfront_contended = (drain.contended_shards & (1u32 << s)) != 0;
            if is_upfront_contended {
                let total_earned = ((((w as u128)
                    .saturating_mul(scan_budget as u128)
                    .saturating_mul(SCAN_Q_UNIT as u128))
                    / (total_weight as u128))
                    .min(i64::MAX as u128)) as i64;
                if cur_rem >= 0 || cur_rem.saturating_add(total_earned) >= SCAN_Q_UNIT {
                    retry_set_mask |= 1u32 << s;
                }
            }
            // One-shot local retry boost (`+1`) for contention, plus a
            // monotonically growing starvation-guard boost (`>= +2`) once an
            // available shard has waited `>= 2 * online_count` calls AND
            // `>= (2 + advance_debt_units) * ceil(total_weight / w)` peer
            // steps (accounting for prior advance service so weighted fairness
            // is preserved, and guaranteeing `quota >= 1` via `cur_rem.max(0) + Q`
            // once overdue).
            let cont_boost = if !is_upfront_contended
                && (retry_mask & (1u32 << s)) != 0
                && cur_rem < SCAN_Q_UNIT
            {
                1i64
            } else {
                0i64
            };
            let overdue_boost = if !is_upfront_contended && total_weight > 0 {
                let unserved_calls = entry_unserved[i] >> 32;
                let unserved_steps = entry_unserved[i] & 0xffff_ffff;
                let min_calls = (online_count as u64).saturating_mul(2);
                let advance_debt_units = if cur_rem < 0 {
                    (cur_rem.unsigned_abs() as u128) / (SCAN_Q_UNIT as u128)
                } else {
                    0u128
                };
                let prod = (unserved_steps as u128).saturating_mul(w as u128);
                let thresh = 2u128
                    .saturating_add(advance_debt_units)
                    .saturating_mul(total_weight as u128);
                if unserved_calls >= min_calls && prod >= thresh {
                    (unserved_calls / (online_count as u64).max(1)).clamp(2, 1024) as i64
                } else {
                    0i64
                }
            } else {
                0i64
            };
            let boost = cont_boost.max(overdue_boost);
            retry_boost[i] = boost as i16;
            let eff_rem = if overdue_boost >= 2 {
                cur_rem.max(0).saturating_add(SCAN_Q_UNIT)
            } else if cont_boost > 0 && cur_rem < SCAN_Q_UNIT {
                cur_rem.saturating_add(SCAN_Q_UNIT)
            } else {
                cur_rem
            };

            if use_quotas && !is_upfront_contended {
                let num = (w as u128)
                    .saturating_mul(scan_budget as u128)
                    .saturating_mul(SCAN_Q_UNIT as u128);
                let earned = ((num / (uncontended_weight as u128)).min(i64::MAX as u128)) as i64;
                let credit = eff_rem.saturating_add(earned);
                let q = if credit >= SCAN_Q_UNIT {
                    ((credit / SCAN_Q_UNIT) as usize).min(w).min(scan_budget)
                } else {
                    0
                };
                quotas[i] = q;
                assigned = assigned.saturating_add(q);
            }
        }

        // Exact rational weight-normalized comparator over
        // `(cur_rem - q * Q) / cap_w + retry_boost` in `i128` (zero
        // floor-rounding bias and scale-invariant `+1.0` retry priority boost
        // so both zero-credit shards and multi-shard retry sets tie identically
        // regardless of weight and rotate strictly via uniform `dists[i]`).
        let norm_num = |idx: usize, q: usize| -> i128 {
            let cap_w = weights[idx].min(SCAN_REM_CAP_NODES) as i128;
            let base_rem = if retry_boost[idx] >= 2 {
                cur_rems[idx].max(0) as i128
            } else {
                cur_rems[idx] as i128
            };
            base_rem - (q as i128) * (SCAN_Q_UNIT as i128)
                + (retry_boost[idx] as i128) * cap_w * (SCAN_Q_UNIT as i128)
        };
        let norm_gt = |num_a: i128, w_a: usize, d_a: usize, num_b: i128, w_b: usize, d_b: usize| {
            let ca = w_a.min(SCAN_REM_CAP_NODES) as i128;
            let cb = w_b.min(SCAN_REM_CAP_NODES) as i128;
            let lhs = num_a.saturating_mul(cb);
            let rhs = num_b.saturating_mul(ca);
            lhs > rhs || (lhs == rhs && d_a < d_b)
        };
        let norm_lt = |num_a: i128, w_a: usize, d_a: usize, num_b: i128, w_b: usize, d_b: usize| {
            let ca = w_a.min(SCAN_REM_CAP_NODES) as i128;
            let cb = w_b.min(SCAN_REM_CAP_NODES) as i128;
            let lhs = num_a.saturating_mul(cb);
            let rhs = num_b.saturating_mul(ca);
            lhs < rhs || (lhs == rhs && d_a > d_b)
        };

        if use_quotas {
            while assigned < scan_budget {
                let mut avail_count = 0usize;
                let mut best: Option<(usize, i128, usize, usize)> = None;
                for i in 0..online_count {
                    let s = online_shards[i] as usize;
                    if weights[i] == 0
                        || (drain.contended_shards & (1u32 << s)) != 0
                        || quotas[i] >= weights[i]
                    {
                        continue;
                    }
                    avail_count += 1;
                    let num = norm_num(i, quotas[i]);
                    let w = weights[i];
                    let d = dists[i];
                    let better = match best {
                        None => true,
                        Some((_, bn, bw, bd)) => norm_gt(num, w, d, bn, bw, bd),
                    };
                    if better {
                        best = Some((i, num, w, d));
                    }
                }
                let Some((bi, _, _, _)) = best else {
                    break;
                };
                let deficit = scan_budget - assigned;
                let step = (deficit / avail_count.max(1))
                    .max(1)
                    .min(weights[bi] - quotas[bi]);
                quotas[bi] += step;
                assigned += step;
            }

            while assigned > scan_budget {
                let mut gt1_count = 0usize;
                let mut worst_gt1: Option<(usize, i128, usize, usize)> = None;
                let mut pos_count = 0usize;
                let mut worst_any: Option<(usize, i128, usize, usize)> = None;
                for i in 0..online_count {
                    if quotas[i] == 0 {
                        continue;
                    }
                    pos_count += 1;
                    let w = weights[i];
                    let d = dists[i];
                    if quotas[i] > 1 {
                        gt1_count += 1;
                        let num = norm_num(i, quotas[i]);
                        let worse = match worst_gt1 {
                            None => true,
                            Some((_, wn, ww, wd)) => norm_lt(num, w, d, wn, ww, wd),
                        };
                        if worse {
                            worst_gt1 = Some((i, num, w, d));
                        }
                    } else {
                        let num = norm_num(i, 0);
                        let worse = match worst_any {
                            None => true,
                            Some((_, wn, ww, wd)) => norm_lt(num, w, d, wn, ww, wd),
                        };
                        if worse {
                            worst_any = Some((i, num, w, d));
                        }
                    }
                }
                let excess = assigned - scan_budget;
                if let Some((wi, _, _, _)) = worst_gt1 {
                    let step = (excess / gt1_count.max(1)).max(1).min(quotas[wi] - 1);
                    quotas[wi] -= step;
                    assigned -= step;
                } else if let Some((wi, _, _, _)) = worst_any {
                    let step = (excess / pos_count.max(1)).max(1).min(quotas[wi]);
                    quotas[wi] -= step;
                    assigned -= step;
                } else {
                    break;
                }
            }
        }

        // Insertion-sort `visit_order` so positive-quota uncontended shards
        // come first in descending `(cur_rem / cap_w + retry_boost, Reverse(cyclic_dist))`
        // order, followed by zero-quota uncontended shards for contention carry-over.
        let ahead = |a: usize, b: usize| -> bool {
            let a_cont = (drain.contended_shards & (1u32 << (online_shards[a] as usize))) != 0;
            let b_cont = (drain.contended_shards & (1u32 << (online_shards[b] as usize))) != 0;
            if a_cont != b_cont {
                return !a_cont;
            }
            let a_pos = if use_quotas {
                quotas[a] > 0
            } else {
                weights[a] > 0
            };
            let b_pos = if use_quotas {
                quotas[b] > 0
            } else {
                weights[b] > 0
            };
            if a_pos != b_pos {
                return a_pos;
            }
            if (weights[a] > 0) != (weights[b] > 0) {
                return weights[a] > 0;
            }
            if weights[a] == 0 {
                return dists[a] < dists[b];
            }
            norm_gt(
                norm_num(a, 0),
                weights[a],
                dists[a],
                norm_num(b, 0),
                weights[b],
                dists[b],
            )
        };
        for i in 1..online_count {
            let key = visit_order[i];
            let mut pos = i;
            while pos > 0 && ahead(key as usize, visit_order[pos - 1] as usize) {
                visit_order[pos] = visit_order[pos - 1];
                pos -= 1;
            }
            visit_order[pos] = key;
        }
    }

    let mut remaining_budget = scan_budget;
    let mut carry = 0usize;
    let mut collected = 0usize;
    let mut total_scanned = 0usize;
    let mut total_promoted = 0usize;
    let mut total_steps_taken = 0usize;
    let mut actual_steps = [0usize; MAX_LRU_SHARDS];
    let mut unvisited_nodes = [0usize; MAX_LRU_SHARDS];
    let mut visited_mask = 0u32;
    let mut contended_mask = drain.contended_shards;
    let mut runtime_contended = false;
    let mut all_exhausted = drain.contended_shards == 0 && drain.growth_blocked_shards == 0;

    for offset in 0..online_count {
        if remaining_budget == 0 || collected >= out.len() {
            // Any remaining unvisited shard with nodes was not exhausted.
            for rem_off in offset..online_count {
                let rem_idx = visit_order[rem_off] as usize;
                let rem_s = online_shards[rem_idx] as usize;
                if weights[rem_idx] > 0 || SHARD_INACTIVE_NODES[rem_s].load(Ordering::Acquire) > 0 {
                    all_exhausted = false;
                    break;
                }
            }
            break;
        }
        let idx = visit_order[offset] as usize;
        let s = online_shards[idx] as usize;
        let budget = if !use_quotas {
            remaining_budget
        } else {
            let share = if carry > 0 && weights[idx] > 0 && (contended_mask & (1u32 << s)) == 0 {
                // Include ALL uncontended shards with remaining capacity (both
                // not-yet-visited shards in `offset..online_count` AND earlier
                // visited shards with `unvisited_nodes > 0` that will run in
                // the carry-back pass) so a tiny trailing shard never absorbs
                // the entire failed quota of a large contended shard.
                let mut pool_weight = 0usize;
                let mut pool_credit_sum: i128 = 0;
                let mut has_other = false;
                for j in 0..online_count {
                    let j_idx = visit_order[j] as usize;
                    let j_s = online_shards[j_idx] as usize;
                    if (contended_mask & (1u32 << j_s)) != 0 {
                        continue;
                    }
                    let cap_j = if j >= offset {
                        weights[j_idx]
                    } else {
                        unvisited_nodes[j_idx]
                    };
                    if cap_j == 0 {
                        continue;
                    }
                    let adj_j = (cur_rems[j_idx] as i128)
                        - (actual_steps[j_idx] as i128) * (SCAN_Q_UNIT as i128);
                    pool_weight = pool_weight.saturating_add(weights[j_idx]);
                    pool_credit_sum = pool_credit_sum.saturating_add(adj_j);
                    if j != offset {
                        has_other = true;
                    }
                }
                if !has_other || pool_weight == 0 {
                    carry
                } else {
                    let pw = pool_weight as i128;
                    let w = weights[idx] as i128;
                    let adj_self = (cur_rems[idx] as i128)
                        - (actual_steps[idx] as i128) * (SCAN_Q_UNIT as i128);
                    let rel_credit = adj_self - (pool_credit_sum * w) / pw;
                    let carry_earned = ((carry as i128) * w * (SCAN_Q_UNIT as i128)) / pw;
                    let avail = rel_credit.saturating_add(carry_earned);
                    let half = (SCAN_Q_UNIT as i128) / 2;
                    if avail <= -half {
                        0
                    } else {
                        (((avail + half) / (SCAN_Q_UNIT as i128)).max(0) as usize).min(carry)
                    }
                }
            } else {
                0
            };
            let target_q = if out.len() < scan_budget && cur_rems[idx] > 0 && quotas[idx] > 0 {
                let credit_boost = (cur_rems[idx] / SCAN_Q_UNIT) as usize;
                quotas[idx]
                    .saturating_add(credit_boost)
                    .min(out.len())
                    .min(weights[idx])
                    .max(quotas[idx])
            } else {
                quotas[idx]
            };
            let base = target_q.saturating_add(share);
            if base == 0 {
                if weights[idx] > 0 || SHARD_INACTIVE_NODES[s].load(Ordering::Acquire) > 0 {
                    all_exhausted = false;
                }
                continue;
            }
            carry = carry.saturating_sub(share);
            base.min(remaining_budget)
        };
        let shard_growth_blocked = (drain.growth_blocked_shards & (1u32 << s)) != 0;
        if shard_growth_blocked {
            all_exhausted = false;
        }
        if (drain.contended_shards & (1u32 << s)) != 0 {
            all_exhausted = false;
            if use_quotas {
                carry = carry.saturating_add(budget);
            }
            continue;
        }
        match try_with_lru_shard(s, |shard, static_nodes, _| {
            shard.scan_inactive_anon_candidates(static_nodes, budget, &mut out[collected..])
        }) {
            Some((res, steps_taken, init_inactive, _)) => {
                visited_mask |= 1u32 << s;
                if steps_taken > 0 || res.exhausted {
                    retry_clear_mask |= 1u32 << s;
                }
                actual_steps[idx] = steps_taken;
                unvisited_nodes[idx] = if res.exhausted {
                    0
                } else {
                    init_inactive.saturating_sub(steps_taken)
                };
                total_steps_taken = total_steps_taken.saturating_add(steps_taken);
                collected += res.candidates;
                total_scanned = total_scanned.saturating_add(res.scanned);
                total_promoted = total_promoted.saturating_add(res.promoted);
                remaining_budget = remaining_budget.saturating_sub(steps_taken);
                if use_quotas {
                    carry = carry.saturating_add(budget.saturating_sub(steps_taken));
                }
                if !res.exhausted {
                    all_exhausted = false;
                }
            }
            None => {
                contended_mask |= 1u32 << s;
                retry_set_mask |= 1u32 << s;
                runtime_contended = true;
                all_exhausted = false;
                if use_quotas {
                    carry = carry.saturating_add(budget);
                }
            }
        }
    }

    // If a downstream shard hit runtime lock contention after earlier shards
    // already finished their initial quotas (or were skipped with rounded
    // carry share 0 before later shards turned out contended), redistribute
    // any leftover budget to non-exhausted uncontended shards (deduplicating
    // against earlier candidates; `all_exhausted` is already `false`).
    if runtime_contended && remaining_budget > 0 && collected < out.len() {
        let mut carry_contended_mask = contended_mask;
        for _ in 0..online_count {
            if remaining_budget == 0 || collected >= out.len() {
                break;
            }
            let mut progressed_or_contended = false;
            for offset in 0..online_count {
                if remaining_budget == 0 || collected >= out.len() {
                    break;
                }
                let idx = visit_order[offset] as usize;
                let s = online_shards[idx] as usize;
                if (carry_contended_mask & (1u32 << s)) != 0 {
                    continue;
                }
                let rem_unvisited = if (visited_mask & (1u32 << s)) != 0 {
                    unvisited_nodes[idx]
                } else {
                    weights[idx]
                };
                if rem_unvisited == 0 {
                    continue;
                }
                let mut cb_weight = 0usize;
                let mut cb_credit_sum: i128 = 0;
                let mut has_later_cb = false;
                for j in offset..online_count {
                    let j_idx = visit_order[j] as usize;
                    let j_s = online_shards[j_idx] as usize;
                    if (carry_contended_mask & (1u32 << j_s)) != 0 {
                        continue;
                    }
                    let j_unv = if (visited_mask & (1u32 << j_s)) != 0 {
                        unvisited_nodes[j_idx]
                    } else {
                        weights[j_idx]
                    };
                    if j_unv == 0 {
                        continue;
                    }
                    let adj_j = (cur_rems[j_idx] as i128)
                        - (actual_steps[j_idx] as i128) * (SCAN_Q_UNIT as i128);
                    cb_weight = cb_weight.saturating_add(weights[j_idx]);
                    cb_credit_sum = cb_credit_sum.saturating_add(adj_j);
                    if j > offset {
                        has_later_cb = true;
                    }
                }
                let cb_share = if !has_later_cb || cb_weight == 0 {
                    remaining_budget
                } else {
                    let pw = cb_weight as i128;
                    let w = weights[idx] as i128;
                    let adj_self = (cur_rems[idx] as i128)
                        - (actual_steps[idx] as i128) * (SCAN_Q_UNIT as i128);
                    let rel_credit = adj_self - (cb_credit_sum * w) / pw;
                    let earned = ((remaining_budget as i128) * w * (SCAN_Q_UNIT as i128)) / pw;
                    let avail = rel_credit.saturating_add(earned);
                    let half = (SCAN_Q_UNIT as i128) / 2;
                    if avail <= -half {
                        0
                    } else {
                        (((avail + half) / (SCAN_Q_UNIT as i128)).max(0) as usize)
                            .min(remaining_budget)
                    }
                };
                let extra_budget = cb_share.min(rem_unvisited);
                if extra_budget == 0 {
                    continue;
                }
                let base = collected;
                match try_with_lru_shard(s, |shard, static_nodes, _| {
                    shard.scan_inactive_anon_candidates(
                        static_nodes,
                        extra_budget,
                        &mut out[base..],
                    )
                }) {
                    Some((wres, wsteps, winit, _)) => {
                        visited_mask |= 1u32 << s;
                        unvisited_nodes[idx] = if wres.exhausted {
                            0
                        } else {
                            rem_unvisited
                                .saturating_sub(wsteps)
                                .min(winit.saturating_sub(wsteps))
                        };
                        if wsteps > 0 || wres.exhausted {
                            retry_clear_mask |= 1u32 << s;
                            progressed_or_contended = true;
                        }
                        let mut write = base;
                        for r in base..base + wres.candidates {
                            let p = out[r];
                            if !out[..base].contains(&p) {
                                out[write] = p;
                                write += 1;
                            }
                        }
                        collected = write;
                        actual_steps[idx] = actual_steps[idx].saturating_add(wsteps);
                        total_steps_taken = total_steps_taken.saturating_add(wsteps);
                        total_scanned = total_scanned.saturating_add(wres.scanned);
                        total_promoted = total_promoted.saturating_add(wres.promoted);
                        remaining_budget = remaining_budget.saturating_sub(wsteps);
                    }
                    None => {
                        carry_contended_mask |= 1u32 << s;
                        // Only exclude from settlement and grant a contention
                        // retry if this shard received ZERO service in this
                        // scan; otherwise preserve its completed initial-pass
                        // work in zero-sum credit accounting.
                        if actual_steps[idx] == 0 {
                            contended_mask |= 1u32 << s;
                            retry_set_mask |= 1u32 << s;
                        }
                        progressed_or_contended = true;
                    }
                }
            }
            if !progressed_or_contended {
                break;
            }
        }
    }

    // Settle credits strictly zero-sum and update full 64-bit ABA-free retry
    // stamps under `SCAN_SCHED_LOCK` (strict leaf lock; no shard or pagevec
    // lock is held, entry snapshots are 100% lock-free, so zero settlements
    // are aborted under scanner contention). Only shards that stayed in their
    // entry generation (`cur_gen == entry_gens[i]`) participate in credit
    // settlement or retry transitions, and clipped deltas are scaled
    // symmetrically (`S = min(S_neg, S_pos)`) so `sum(applied_deltas) == 0`
    // holds to the exact last Q32 bit even when one of 3+ shards shrinks.
    if online_count > 1 && (total_steps_taken > 0 || (retry_set_mask | retry_clear_mask) != 0) {
        settle_scan_sched_exit(
            online_count,
            &online_shards,
            &weights,
            &entry_gens,
            &entry_retry_stamps,
            &actual_steps,
            &dists,
            total_steps_taken,
            contended_mask,
            retry_set_mask,
            retry_clear_mask,
        );
    }

    let has_pending_adds = PENDING_ADD_CPUS.load(Ordering::Acquire) != 0
        || INFLIGHT_ADD_CPUS.load(Ordering::Acquire) != 0;
    InactiveAnonScan {
        candidates: collected,
        scanned: total_scanned,
        promoted: total_promoted,
        exhausted: all_exhausted && !has_pending_adds,
        contended: contended_mask != 0 || runtime_contended || drain.growth_busy,
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn settle_scan_sched_exit(
    online_count: usize,
    online_shards: &[u8; MAX_LRU_SHARDS],
    weights: &[usize; MAX_LRU_SHARDS],
    entry_gens: &[u64; MAX_LRU_SHARDS],
    entry_retry_stamps: &[u64; MAX_LRU_SHARDS],
    actual_steps: &[usize; MAX_LRU_SHARDS],
    dists: &[usize; MAX_LRU_SHARDS],
    total_steps_taken: usize,
    contended_mask: u32,
    retry_set_mask: u32,
    retry_clear_mask: u32,
) {
    let commit_exit = || {
        let mut sched_guard = SCAN_SCHED_LOCK.0.lock();
        let sched = &mut *sched_guard;
        // First sync every shard whose `SHARD_EMPTY_GEN` advanced to `0`
        // (advancing its 64-bit retry stamp to the next strictly greater
        // even value) and immediately rebalance any resulting non-zero
        // global credit sum back to exact `0` by pulling only opposite-sign
        // entries toward `0` (so emptying positive shards can never trap
        // surviving negative shards in indefinite starvation, e.g. `[2, 1, 1]`).
        for s in 0..MAX_LRU_SHARDS {
            let cur_gen = SHARD_EMPTY_GEN[s].load(Ordering::Acquire);
            if sched.gen[s] < cur_gen {
                sched.gen[s] = cur_gen;
                sched.rem_q32[s] = 0;
                let next_even = sched.retry_stamp[s].wrapping_add(2) & !1u64;
                sched.retry_stamp[s] = next_even;
                sched.unserved_steps[s] = 0;
                SHARD_SCAN_REM_Q32[s].store(0, Ordering::Release);
                SHARD_RETRY_MIRROR[s].store(next_even, Ordering::Release);
                SHARD_UNSERVED_MIRROR[s].store(0, Ordering::Release);
                SHARD_SCAN_GEN_MIRROR[s].store(cur_gen, Ordering::Release);
            } else if sched.rem_q32[s] != 0 {
                // If a shard shrank without emptying, clamp its stored
                // balance immediately to its current residency bound
                // `±cur_w` before the global zero-sum rebalance below so
                // shrunk shards never carry stale multi-round debt.
                let cur_w = SHARD_INACTIVE_NODES[s].load(Ordering::Acquire).max(1);
                let cur_cap = (cur_w.min(SCAN_REM_CAP_NODES) as i64)
                    .saturating_mul(SCAN_Q_UNIT)
                    .min(SCAN_REM_CAP);
                let clamped = sched.rem_q32[s].clamp(-cur_cap, cur_cap);
                if clamped != sched.rem_q32[s] {
                    sched.rem_q32[s] = clamped;
                    SHARD_SCAN_REM_Q32[s].store(clamped, Ordering::Release);
                    SHARD_SCAN_GEN_MIRROR[s].store(sched.gen[s], Ordering::Release);
                }
            }
        }
        let mut net_sum: i128 = 0;
        for s in 0..MAX_LRU_SHARDS {
            net_sum += sched.rem_q32[s] as i128;
        }
        if net_sum != 0 {
            let target_neg = net_sum < 0;
            let mag_to_clear: u128 = net_sum.unsigned_abs();
            let mut side_total: u128 = 0;
            for s in 0..MAX_LRU_SHARDS {
                let v = sched.rem_q32[s];
                if (target_neg && v < 0) || (!target_neg && v > 0) {
                    side_total = side_total.saturating_add(v.unsigned_abs() as u128);
                }
            }
            if side_total > 0 {
                sched.scratch.adj.fill(0);
                sched.scratch.frac.fill(0);
                let mut acc: u128 = 0;
                for s in 0..MAX_LRU_SHARDS {
                    let v = sched.rem_q32[s];
                    if (target_neg && v < 0) || (!target_neg && v > 0) {
                        let m = v.unsigned_abs() as u128;
                        let num = m.saturating_mul(mag_to_clear);
                        let q = (num / side_total).min(m);
                        sched.scratch.frac[s] = num % side_total;
                        sched.scratch.adj[s] = q;
                        acc = acc.saturating_add(q);
                    }
                }
                let mut rem_bits = mag_to_clear.saturating_sub(acc);
                let mut used = 0u32;
                while rem_bits > 0 {
                    let mut best: Option<(usize, u128)> = None;
                    for s in 0..MAX_LRU_SHARDS {
                        if (used & (1u32 << s)) != 0 {
                            continue;
                        }
                        let v = sched.rem_q32[s];
                        if !((target_neg && v < 0) || (!target_neg && v > 0)) {
                            continue;
                        }
                        if sched.scratch.adj[s] >= v.unsigned_abs() as u128 {
                            continue;
                        }
                        let f = sched.scratch.frac[s];
                        if best.is_none_or(|(_, bf)| f > bf) {
                            best = Some((s, f));
                        }
                    }
                    let Some((bs, _)) = best else {
                        break;
                    };
                    sched.scratch.adj[bs] = sched.scratch.adj[bs].saturating_add(1);
                    used |= 1u32 << bs;
                    rem_bits -= 1;
                }
                for s in 0..MAX_LRU_SHARDS {
                    if sched.scratch.adj[s] == 0 {
                        continue;
                    }
                    let delta = sched.scratch.adj[s].min(i64::MAX as u128) as i64;
                    let next = if target_neg {
                        sched.rem_q32[s].saturating_add(delta)
                    } else {
                        sched.rem_q32[s].saturating_sub(delta)
                    };
                    sched.rem_q32[s] = next;
                    SHARD_SCAN_REM_Q32[s].store(next, Ordering::Release);
                    SHARD_SCAN_GEN_MIRROR[s].store(sched.gen[s], Ordering::Release);
                }
            }
        }

        let mut same_gen_mask = 0u32;
        let mut settled_count = 0usize;
        let mut settled_weight = 0usize;
        let mut settled_steps = 0usize;
        let mut emptied_steps = 0usize;
        let mut active_weight_with_emptied = 0usize;

        if total_steps_taken > 0 {
            for i in 0..online_count {
                let s = online_shards[i] as usize;
                let cur_gen = sched.gen[s];
                if weights[i] == 0 || (contended_mask & (1u32 << s)) != 0 {
                    continue;
                }
                if cur_gen != entry_gens[i] {
                    if entry_gens[i] != u64::MAX {
                        emptied_steps = emptied_steps.saturating_add(actual_steps[i]);
                        active_weight_with_emptied =
                            active_weight_with_emptied.saturating_add(weights[i]);
                    }
                    continue;
                }
                same_gen_mask |= 1u32 << s;
                settled_count += 1;
                settled_weight = settled_weight.saturating_add(weights[i]);
                settled_steps = settled_steps.saturating_add(actual_steps[i]);
                active_weight_with_emptied = active_weight_with_emptied.saturating_add(weights[i]);
            }
        }

        let scale_side = |allow: &[u128; MAX_LRU_SHARDS],
                          side_sum: u128,
                          target: u128,
                          out_mag: &mut [i64; MAX_LRU_SHARDS],
                          frac: &mut [u128; MAX_LRU_SHARDS]| {
            out_mag.fill(0);
            if target == 0 || side_sum == 0 {
                return;
            }
            if side_sum == target {
                for i in 0..online_count {
                    out_mag[i] = allow[i].min(i64::MAX as u128) as i64;
                }
                return;
            }
            let mut acc: u128 = 0;
            frac.fill(0);
            for i in 0..online_count {
                if allow[i] == 0 {
                    continue;
                }
                let num = allow[i].saturating_mul(target);
                let q = num / side_sum;
                frac[i] = num % side_sum;
                out_mag[i] = q.min(i64::MAX as u128) as i64;
                acc = acc.saturating_add(q);
            }
            let mut rem_bits = target.saturating_sub(acc);
            let mut used = 0u32;
            while rem_bits > 0 {
                let mut best: Option<(usize, u128, usize)> = None;
                for i in 0..online_count {
                    if allow[i] == 0 || (used & (1u32 << i)) != 0 {
                        continue;
                    }
                    let f = frac[i];
                    let d = dists[i];
                    if best.is_none_or(|(_, bf, bd)| f > bf || (f == bf && d < bd)) {
                        best = Some((i, f, d));
                    }
                }
                let Some((bi, _, _)) = best else {
                    break;
                };
                out_mag[bi] = out_mag[bi].saturating_add(1);
                used |= 1u32 << bi;
                rem_bits -= 1;
            }
        };

        if total_steps_taken > 0 && settled_count > 1 && settled_weight > 0 && settled_steps > 0 {
            let sc = &mut sched.scratch;
            sc.post_weights.fill(0);
            for i in 0..online_count {
                let s = online_shards[i] as usize;
                if (same_gen_mask & (1u32 << s)) == 0 {
                    continue;
                }
                sc.post_weights[i] = SHARD_INACTIVE_NODES[s].load(Ordering::Acquire).max(1);
            }
            let total_q32 = (settled_steps as u128).saturating_mul(SCAN_Q_UNIT as u128);
            sc.earned_arr.fill(0);
            let mut earned_sum: u128 = 0;
            sc.rem_frac.fill(0);
            for i in 0..online_count {
                let s = online_shards[i] as usize;
                if (same_gen_mask & (1u32 << s)) == 0 {
                    continue;
                }
                let num = (weights[i] as u128).saturating_mul(total_q32);
                let q = num / (settled_weight as u128);
                sc.rem_frac[i] = num % (settled_weight as u128);
                sc.earned_arr[i] = q.min(i64::MAX as u128) as i64;
                earned_sum = earned_sum.saturating_add(q);
            }
            let mut leftover = total_q32.saturating_sub(earned_sum);
            let mut given = 0u32;
            while leftover > 0 {
                let mut best: Option<(usize, u128, usize)> = None;
                for i in 0..online_count {
                    let s = online_shards[i] as usize;
                    if (same_gen_mask & (1u32 << s)) == 0 || (given & (1u32 << i)) != 0 {
                        continue;
                    }
                    let rf = sc.rem_frac[i];
                    let d = dists[i];
                    if best.is_none_or(|(_, brf, bd)| rf > brf || (rf == brf && d < bd)) {
                        best = Some((i, rf, d));
                    }
                }
                let Some((bi, _, _)) = best else {
                    break;
                };
                sc.earned_arr[bi] = sc.earned_arr[bi].saturating_add(1);
                given |= 1u32 << bi;
                leftover -= 1;
            }

            sc.raw_delta.fill(0);
            sc.allow_pos.fill(0);
            sc.allow_neg.fill(0);
            let mut sum_pos: u128 = 0;
            let mut sum_neg: u128 = 0;
            for i in 0..online_count {
                let s = online_shards[i] as usize;
                if (same_gen_mask & (1u32 << s)) == 0 {
                    continue;
                }
                let post_w = sc.post_weights[i];
                let cap = (post_w.min(SCAN_REM_CAP_NODES) as i64)
                    .saturating_mul(SCAN_Q_UNIT)
                    .min(SCAN_REM_CAP);
                let cur = sched.rem_q32[s];
                let spent = (actual_steps[i] as i64).saturating_mul(SCAN_Q_UNIT);
                let d = sc.earned_arr[i].saturating_sub(spent);
                sc.raw_delta[i] = d;
                if d > 0 {
                    let room = cap.saturating_sub(cur).max(0) as u128;
                    let a = (d as u128).min(room);
                    sc.allow_pos[i] = a;
                    sum_pos = sum_pos.saturating_add(a);
                } else if d < 0 {
                    let room = cur.saturating_add(cap).max(0) as u128;
                    let a = (d.unsigned_abs() as u128).min(room);
                    sc.allow_neg[i] = a;
                    sum_neg = sum_neg.saturating_add(a);
                }
            }
            let balanced = sum_pos.min(sum_neg);
            sc.applied_pos.fill(0);
            sc.applied_neg.fill(0);
            if balanced > 0 {
                scale_side(
                    &sc.allow_pos,
                    sum_pos,
                    balanced,
                    &mut sc.applied_pos,
                    &mut sc.frac,
                );
                scale_side(
                    &sc.allow_neg,
                    sum_neg,
                    balanced,
                    &mut sc.applied_neg,
                    &mut sc.frac,
                );
            }

            sc.ext_delta.fill(0);
            for (want_ext_neg, active) in [(true, sum_neg > balanced), (false, sum_pos > balanced)]
            {
                if !active {
                    continue;
                }
                let in_allow = if want_ext_neg {
                    &sc.allow_neg
                } else {
                    &sc.allow_pos
                };
                let in_applied_ref = if want_ext_neg {
                    &sc.applied_neg
                } else {
                    &sc.applied_pos
                };
                sc.rem_allow.fill(0);
                let mut rem_sum: u128 = 0;
                for i in 0..online_count {
                    let used_i = in_applied_ref[i].max(0) as u128;
                    let r = in_allow[i].saturating_sub(used_i);
                    sc.rem_allow[i] = r;
                    rem_sum = rem_sum.saturating_add(r);
                }
                if rem_sum == 0 {
                    continue;
                }
                sc.ext_allow.fill(0);
                let mut ext_sum: u128 = 0;
                for s in 0..MAX_LRU_SHARDS {
                    if (same_gen_mask & (1u32 << s)) != 0 {
                        continue;
                    }
                    let v = sched.rem_q32[s];
                    if (want_ext_neg && v < 0) || (!want_ext_neg && v > 0) {
                        let m = v.unsigned_abs() as u128;
                        sc.ext_allow[s] = m;
                        ext_sum = ext_sum.saturating_add(m);
                    }
                }
                let relief = rem_sum.min(ext_sum);
                if relief == 0 {
                    continue;
                }
                scale_side(
                    &sc.rem_allow,
                    rem_sum,
                    relief,
                    &mut sc.extra_in,
                    &mut sc.frac,
                );
                let in_applied = if want_ext_neg {
                    &mut sc.applied_neg
                } else {
                    &mut sc.applied_pos
                };
                for i in 0..online_count {
                    in_applied[i] = in_applied[i].saturating_add(sc.extra_in[i]);
                }
                sc.ext_mag.fill(0);
                if ext_sum == relief {
                    for s in 0..MAX_LRU_SHARDS {
                        sc.ext_mag[s] = sc.ext_allow[s].min(i64::MAX as u128) as i64;
                    }
                } else {
                    let mut acc: u128 = 0;
                    sc.frac.fill(0);
                    for s in 0..MAX_LRU_SHARDS {
                        if sc.ext_allow[s] == 0 {
                            continue;
                        }
                        let num = sc.ext_allow[s].saturating_mul(relief);
                        let q = num / ext_sum;
                        sc.frac[s] = num % ext_sum;
                        sc.ext_mag[s] = q.min(i64::MAX as u128) as i64;
                        acc = acc.saturating_add(q);
                    }
                    let mut rem_bits = relief.saturating_sub(acc);
                    let mut used = 0u32;
                    while rem_bits > 0 {
                        let mut best: Option<(usize, u128)> = None;
                        for s in 0..MAX_LRU_SHARDS {
                            if sc.ext_allow[s] == 0 || (used & (1u32 << s)) != 0 {
                                continue;
                            }
                            let f = sc.frac[s];
                            if best.is_none_or(|(_, bf)| f > bf) {
                                best = Some((s, f));
                            }
                        }
                        let Some((bs, _)) = best else {
                            break;
                        };
                        sc.ext_mag[bs] = sc.ext_mag[bs].saturating_add(1);
                        used |= 1u32 << bs;
                        rem_bits -= 1;
                    }
                }
                for s in 0..MAX_LRU_SHARDS {
                    if sc.ext_mag[s] == 0 {
                        continue;
                    }
                    sc.ext_delta[s] = if want_ext_neg {
                        sc.ext_delta[s].saturating_add(sc.ext_mag[s])
                    } else {
                        sc.ext_delta[s].saturating_sub(sc.ext_mag[s])
                    };
                }
            }

            for i in 0..online_count {
                let s = online_shards[i] as usize;
                if (same_gen_mask & (1u32 << s)) == 0 {
                    continue;
                }
                let delta = if sc.raw_delta[i] > 0 {
                    sc.applied_pos[i]
                } else if sc.raw_delta[i] < 0 {
                    -sc.applied_neg[i]
                } else {
                    0
                };
                if delta == 0 {
                    continue;
                }
                let next = sched.rem_q32[s].saturating_add(delta);
                sched.rem_q32[s] = next;
                SHARD_SCAN_REM_Q32[s].store(next, Ordering::Release);
                SHARD_SCAN_GEN_MIRROR[s].store(sched.gen[s], Ordering::Release);
            }
            for s in 0..MAX_LRU_SHARDS {
                if sc.ext_delta[s] == 0 {
                    continue;
                }
                let next = sched.rem_q32[s].saturating_add(sc.ext_delta[s]);
                sched.rem_q32[s] = next;
                SHARD_SCAN_REM_Q32[s].store(next, Ordering::Release);
                SHARD_SCAN_GEN_MIRROR[s].store(sched.gen[s], Ordering::Release);
            }
        }

        if emptied_steps > 0 && settled_count > 0 && active_weight_with_emptied > 0 {
            let sc = &mut sched.scratch;
            sc.allow_forgive_neg.fill(0);
            let mut sum_forgive_neg: u128 = 0;
            for i in 0..online_count {
                let s = online_shards[i] as usize;
                if (same_gen_mask & (1u32 << s)) == 0 || actual_steps[i] != 0 {
                    continue;
                }
                let cur = sched.rem_q32[s];
                if cur >= 0 {
                    continue;
                }
                let earned = ((weights[i] as u128)
                    .saturating_mul(emptied_steps as u128)
                    .saturating_mul(SCAN_Q_UNIT as u128))
                    / (active_weight_with_emptied as u128);
                let a = earned.min(cur.unsigned_abs() as u128);
                sc.allow_forgive_neg[s] = a;
                sum_forgive_neg = sum_forgive_neg.saturating_add(a);
            }
            if sum_forgive_neg > 0 {
                sc.allow_forgive_pos.fill(0);
                let mut sum_forgive_pos: u128 = 0;
                for s in 0..MAX_LRU_SHARDS {
                    let cur = sched.rem_q32[s];
                    if cur > 0 {
                        let m = cur as u128;
                        sc.allow_forgive_pos[s] = m;
                        sum_forgive_pos = sum_forgive_pos.saturating_add(m);
                    }
                }
                let forgive = sum_forgive_neg.min(sum_forgive_pos);
                if forgive > 0 {
                    let scale_all =
                        |allow: &[u128; MAX_LRU_SHARDS],
                         side_sum: u128,
                         out_mag: &mut [i64; MAX_LRU_SHARDS],
                         frac: &mut [u128; MAX_LRU_SHARDS]| {
                            out_mag.fill(0);
                            if side_sum == forgive {
                                for s in 0..MAX_LRU_SHARDS {
                                    out_mag[s] = allow[s].min(i64::MAX as u128) as i64;
                                }
                                return;
                            }
                            let mut acc: u128 = 0;
                            frac.fill(0);
                            for s in 0..MAX_LRU_SHARDS {
                                if allow[s] == 0 {
                                    continue;
                                }
                                let num = allow[s].saturating_mul(forgive);
                                let q = num / side_sum;
                                frac[s] = num % side_sum;
                                out_mag[s] = q.min(i64::MAX as u128) as i64;
                                acc = acc.saturating_add(q);
                            }
                            let mut rem_bits = forgive.saturating_sub(acc);
                            let mut used = 0u32;
                            while rem_bits > 0 {
                                let mut best: Option<(usize, u128)> = None;
                                for s in 0..MAX_LRU_SHARDS {
                                    if allow[s] == 0 || (used & (1u32 << s)) != 0 {
                                        continue;
                                    }
                                    let f = frac[s];
                                    if best.is_none_or(|(_, bf)| f > bf) {
                                        best = Some((s, f));
                                    }
                                }
                                let Some((bs, _)) = best else {
                                    break;
                                };
                                out_mag[bs] = out_mag[bs].saturating_add(1);
                                used |= 1u32 << bs;
                                rem_bits -= 1;
                            }
                        };
                    scale_all(
                        &sc.allow_forgive_neg,
                        sum_forgive_neg,
                        &mut sc.add_neg,
                        &mut sc.frac,
                    );
                    scale_all(
                        &sc.allow_forgive_pos,
                        sum_forgive_pos,
                        &mut sc.sub_pos,
                        &mut sc.frac,
                    );
                    for s in 0..MAX_LRU_SHARDS {
                        let d = sc.add_neg[s].saturating_sub(sc.sub_pos[s]);
                        if d == 0 {
                            continue;
                        }
                        let next = sched.rem_q32[s].saturating_add(d);
                        sched.rem_q32[s] = next;
                        SHARD_SCAN_REM_Q32[s].store(next, Ordering::Release);
                        SHARD_SCAN_GEN_MIRROR[s].store(sched.gen[s], Ordering::Release);
                    }
                }
            }
        }

        if total_steps_taken > 0 {
            for i in 0..online_count {
                let s = online_shards[i] as usize;
                if weights[i] == 0 || sched.gen[s] != entry_gens[i] {
                    continue;
                }
                let next_unserved = if actual_steps[i] > 0 {
                    0u64
                } else {
                    let prev = sched.unserved_steps[s];
                    let prev_calls = prev >> 32;
                    let prev_steps = prev & 0xffff_ffff;
                    let new_calls = prev_calls.saturating_add(1).min(u32::MAX as u64);
                    let new_steps = prev_steps
                        .saturating_add(total_steps_taken as u64)
                        .min(u32::MAX as u64);
                    (new_calls << 32) | new_steps
                };
                if next_unserved != sched.unserved_steps[s] {
                    sched.unserved_steps[s] = next_unserved;
                    SHARD_UNSERVED_MIRROR[s].store(next_unserved, Ordering::Release);
                    SHARD_SCAN_GEN_MIRROR[s].store(sched.gen[s], Ordering::Release);
                }
            }
        }

        let mut local_retry_set_mask = retry_set_mask;
        if emptied_steps > 0 && settled_steps == 0 && settled_count > 0 {
            for i in 0..online_count {
                let s = online_shards[i] as usize;
                if (same_gen_mask & (1u32 << s)) != 0 && actual_steps[i] == 0 {
                    local_retry_set_mask |= 1u32 << s;
                }
            }
        }
        let retry_touched_mask = local_retry_set_mask | retry_clear_mask;
        if retry_touched_mask != 0 {
            for i in 0..online_count {
                let s = online_shards[i] as usize;
                let bit = 1u32 << s;
                if (retry_touched_mask & bit) == 0 || sched.gen[s] != entry_gens[i] {
                    continue;
                }
                if (local_retry_set_mask & bit) != 0 {
                    let cur = sched.retry_stamp[s];
                    let next = cur.wrapping_add(if (cur & 1) == 0 { 1 } else { 2 });
                    sched.retry_stamp[s] = next;
                    SHARD_RETRY_MIRROR[s].store(next, Ordering::Release);
                    SHARD_SCAN_GEN_MIRROR[s].store(sched.gen[s], Ordering::Release);
                } else if (retry_clear_mask & bit) != 0 {
                    let stamp = entry_retry_stamps[i];
                    if (stamp & 1) != 0 && sched.retry_stamp[s] == stamp {
                        let next = stamp.wrapping_add(1);
                        sched.retry_stamp[s] = next;
                        SHARD_RETRY_MIRROR[s].store(next, Ordering::Release);
                        SHARD_SCAN_GEN_MIRROR[s].store(sched.gen[s], Ordering::Release);
                    }
                }
            }
        }
    };
    #[cfg(feature = "host_harness")]
    commit_exit();
    #[cfg(not(feature = "host_harness"))]
    x86_64::instructions::interrupts::without_interrupts(commit_exit);
}

#[cfg(all(test, feature = "host_harness"))]
pub(crate) fn lru_list_lock_acquisitions_this_thread() -> u64 {
    TLS_LRU_LIST_LOCK_ACQUISITIONS.with(|c| c.get())
}

/// Page compaction state for a single frame in a contiguous zone bitmap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionFrameState {
    Free,
    Movable,
    Pinned,
}

/// Outcome of a two-pointer memory compaction pass (`MemoryCompactor::compact_zone`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CompactionResult {
    pub migrate_scanned: usize,
    pub free_scanned: usize,
    pub pages_migrated: usize,
    pub coalesced_target_order: bool,
}

/// Linux-style two-pointer zone compactor:
/// - `migrate_pfn` scans upward from `0` for `Movable` pages inside partially-occupied
///   blocks to free an entire `1 << target_order`-aligned block.
/// - `free_pfn` scans downward from `zone.len() - 1` for `Free` destination frames.
pub struct MemoryCompactor;

impl MemoryCompactor {
    pub fn compact_zone(zone: &mut [CompactionFrameState], target_order: u32) -> CompactionResult {
        let block_pages = 1usize.checked_shl(target_order).unwrap_or(usize::MAX);
        if block_pages == 0 || zone.len() < block_pages {
            return CompactionResult::default();
        }
        // Fast check: already has a contiguous aligned free block of `target_order`.
        if Self::has_free_aligned_block(zone, block_pages) {
            COMPACT_SUCCESS.fetch_add(1, Ordering::Relaxed);
            return CompactionResult {
                coalesced_target_order: true,
                ..Default::default()
            };
        }

        let mut res = CompactionResult::default();
        let mut blk_start = 0usize;
        let mut free_pfn = zone.len() - 1;

        'compact: while blk_start + block_pages <= zone.len() && blk_start < free_pfn {
            let blk_end = blk_start + block_pages;
            // Inspect each aligned block once up front (mirrors Linux `mm/compaction.c`
            // pageblock skip): skip blocks containing any Pinned frame and count movable
            // frames so coalescing completion is detected in O(1) without rescanning the
            // entire zone after every migrated page.
            let mut has_pinned = false;
            let mut remaining_movable = 0usize;
            for &state in &zone[blk_start..blk_end] {
                match state {
                    CompactionFrameState::Pinned => {
                        has_pinned = true;
                        break;
                    }
                    CompactionFrameState::Movable => {
                        remaining_movable += 1;
                    }
                    CompactionFrameState::Free => {}
                }
            }
            if has_pinned {
                blk_start = blk_end;
                continue;
            }
            if remaining_movable == 0 {
                res.coalesced_target_order = true;
                break;
            }

            for migrate_pfn in blk_start..blk_end {
                if migrate_pfn >= free_pfn {
                    break 'compact;
                }
                res.migrate_scanned += 1;
                if zone[migrate_pfn] != CompactionFrameState::Movable {
                    continue;
                }

                // Find a free destination frame from the high end outside `[blk_start, blk_end)`.
                while free_pfn >= blk_end && zone[free_pfn] != CompactionFrameState::Free {
                    res.free_scanned += 1;
                    if free_pfn == 0 {
                        break;
                    }
                    free_pfn -= 1;
                }
                if free_pfn < blk_end || zone[free_pfn] != CompactionFrameState::Free {
                    break 'compact;
                }
                res.free_scanned += 1;
                zone[free_pfn] = CompactionFrameState::Movable;
                zone[migrate_pfn] = CompactionFrameState::Free;
                res.pages_migrated += 1;
                remaining_movable -= 1;
                free_pfn = free_pfn.saturating_sub(1);

                if remaining_movable == 0 {
                    res.coalesced_target_order = true;
                    break 'compact;
                }
            }
            blk_start = blk_end;
        }

        COMPACT_MIGRATE_SCANNED.fetch_add(res.migrate_scanned as u64, Ordering::Relaxed);
        COMPACT_FREE_SCANNED.fetch_add(res.free_scanned as u64, Ordering::Relaxed);
        if res.coalesced_target_order {
            COMPACT_SUCCESS.fetch_add(1, Ordering::Relaxed);
        } else {
            COMPACT_FAIL.fetch_add(1, Ordering::Relaxed);
        }
        res
    }

    fn has_free_aligned_block(zone: &[CompactionFrameState], block_pages: usize) -> bool {
        let mut base = 0usize;
        while base + block_pages <= zone.len() {
            if zone[base..base + block_pages]
                .iter()
                .all(|&s| s == CompactionFrameState::Free)
            {
                return true;
            }
            base += block_pages;
        }
        false
    }
}

static PGSCAN_KSWAPD: AtomicU64 = AtomicU64::new(0);
static PGSTEAL_KSWAPD: AtomicU64 = AtomicU64::new(0);
static PGSCAN_DIRECT: AtomicU64 = AtomicU64::new(0);
static PGSTEAL_DIRECT: AtomicU64 = AtomicU64::new(0);
static PSWPIN: AtomicU64 = AtomicU64::new(0);
static PSWPOUT: AtomicU64 = AtomicU64::new(0);
static COMPACT_SUCCESS: AtomicU64 = AtomicU64::new(0);
static COMPACT_FAIL: AtomicU64 = AtomicU64::new(0);
static COMPACT_MIGRATE_SCANNED: AtomicU64 = AtomicU64::new(0);
static COMPACT_FREE_SCANNED: AtomicU64 = AtomicU64::new(0);
static COMPACT_FILE_MIGRATED: AtomicU64 = AtomicU64::new(0);
static WORKINGSET_REFAULT_FILE: AtomicU64 = AtomicU64::new(0);
static WORKINGSET_ACTIVATE_FILE: AtomicU64 = AtomicU64::new(0);
static MEMCG_RECLAIMED: AtomicU64 = AtomicU64::new(0);
static SHMEM_SWAPPED_OUT: AtomicU64 = AtomicU64::new(0);
static SHMEM_SWAPPED_IN: AtomicU64 = AtomicU64::new(0);
static COMPACT_WAKE_PENDING: AtomicBool = AtomicBool::new(false);
static COMPACT_TARGET_ORDER: AtomicU32 = AtomicU32::new(0);
static LAST_KSWAPD_MS: AtomicU64 = AtomicU64::new(0);
static KSWAPD_WAKEUP_HOOK: AtomicUsize = AtomicUsize::new(0);
static KSWAPD_CACHE_WAKEUP_HOOK: AtomicUsize = AtomicUsize::new(0);
static DIRECT_SWAP_RECLAIM_HOOK: AtomicUsize = AtomicUsize::new(0);
static DIRECT_SWAP_RUNNING: AtomicBool = AtomicBool::new(false);

/// Reclaim one bounded batch of private anonymous and shmem pages. A
/// contended pass must not be mistaken for proof that swap is exhausted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DirectSwapOutcome {
    pub reclaimed_pages: usize,
    pub scanned_pages: usize,
    pub low_protected_skipped: usize,
    pub contended: bool,
}

/// Caller-local candidate batch retained between pass 1 (`ignore_low == false`)
/// and pass 2 (`ignore_low == true`) of a direct-swap reclaim sequence so
/// concurrent reclaimers never overwrite or clear each other's `memory.low` batch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DirectLowBatch {
    pub frames: [u64; 16],
    pub len: usize,
}

pub type DirectSwapReclaimHook = fn(usize, bool, &mut DirectLowBatch) -> DirectSwapOutcome;

pub fn register_direct_swap_reclaim_hook(hook: DirectSwapReclaimHook) {
    DIRECT_SWAP_RECLAIM_HOOK.store(hook as usize, Ordering::Release);
}

/// Never perform blocking swap I/O from IRQ, allocator or page-table
/// critical sections. The guard covers the entire callback, including
/// allocations by the backing filesystem and any resulting nested OOM.
pub(crate) fn direct_swap_reclaim(
    target: usize,
    ignore_low: bool,
    low_batch: &mut DirectLowBatch,
) -> DirectSwapOutcome {
    let addr = DIRECT_SWAP_RECLAIM_HOOK.load(Ordering::Acquire);
    if addr == 0 || target == 0 || swappiness() == 0 {
        return DirectSwapOutcome::default();
    }
    if !crate::oom_killer::oom_context_safe()
        || !cpu_local::current_cpu_is_preemptible_task_context()
        || DIRECT_SWAP_RUNNING
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
    {
        return DirectSwapOutcome {
            contended: true,
            ..Default::default()
        };
    }
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            DIRECT_SWAP_RUNNING.store(false, Ordering::Release);
        }
    }
    let _reset = Reset;
    // SAFETY: published only by register_direct_swap_reclaim_hook.
    let hook = unsafe { core::mem::transmute::<usize, DirectSwapReclaimHook>(addr) };
    hook(target.min(16), ignore_low, low_batch)
}

/// Raise a lock-free compaction wakeup hint for `kcompactd0` after a high-order
/// (e.g. order-9 / 2 MiB) buddy allocation failure.
///
/// Safe from any lock or IRQ context (pure atomic stores, zero waitqueue locks).
#[inline]
pub fn request_kcompactd(order: u32) {
    let clamped = order.clamp(1, 9);
    COMPACT_TARGET_ORDER.fetch_max(clamped, Ordering::AcqRel);
    COMPACT_WAKE_PENDING.store(true, Ordering::Release);
}

/// Return `true` when an unconsumed high-order allocation failure has asked
/// `kcompactd0` to run a compaction pass.
#[inline]
pub fn has_kcompactd_request() -> bool {
    COMPACT_WAKE_PENDING.load(Ordering::Acquire)
}

/// Atomically consume a pending `kcompactd0` wakeup hint and return the highest
/// requested buddy order (`1..=9`), or `None` if no wakeup was pending.
#[inline]
pub fn take_kcompactd_request() -> Option<u32> {
    if COMPACT_WAKE_PENDING.swap(false, Ordering::AcqRel) {
        let order = COMPACT_TARGET_ORDER.swap(0, Ordering::AcqRel);
        Some(order.clamp(1, 9))
    } else {
        None
    }
}

/// Record `/proc/vmstat` compaction telemetry for one `kcompactd0` pass.
#[inline]
pub fn record_compaction_pass(migrate_scanned: u64, free_scanned: u64, succeeded: bool) {
    if migrate_scanned > 0 {
        COMPACT_MIGRATE_SCANNED.fetch_add(migrate_scanned, Ordering::Relaxed);
    }
    if free_scanned > 0 {
        COMPACT_FREE_SCANNED.fetch_add(free_scanned, Ordering::Relaxed);
    }
    if succeeded {
        COMPACT_SUCCESS.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
    } else {
        COMPACT_FAIL.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
    }
}

/// Hook signature registered by `kernel_core::kswapd` to wake the background
/// `kswapd0` kernel thread when free pages drop below the low watermark.
pub type KswapdWakeupHook = fn();

/// Register the active `kswapd0` kthread wakeup callback.
pub fn register_kswapd_wakeup_hook(hook: KswapdWakeupHook) {
    KSWAPD_WAKEUP_HOOK.store(hook as usize, Ordering::Release);
}

/// Clear the `kswapd0` wakeup callback (e.g., on `kswapd` shutdown).
pub fn clear_kswapd_wakeup_hook() {
    KSWAPD_WAKEUP_HOOK.store(0, Ordering::Release);
}

/// Register the active `kswapd0` cache-only proactive trim wakeup callback.
pub fn register_kswapd_cache_wakeup_hook(hook: KswapdWakeupHook) {
    KSWAPD_CACHE_WAKEUP_HOOK.store(hook as usize, Ordering::Release);
}

/// Clear the `kswapd0` cache-only wakeup callback (e.g., on `kswapd` shutdown).
pub fn clear_kswapd_cache_wakeup_hook() {
    KSWAPD_CACHE_WAKEUP_HOOK.store(0, Ordering::Release);
}

/// Return `true` when the background `kswapd0` kernel thread is active.
#[inline]
pub fn kswapd_is_active() -> bool {
    KSWAPD_WAKEUP_HOOK.load(Ordering::Acquire) != 0
}

/// Wake the background `kswapd0` kernel thread for physical-memory pressure
/// if registered (lock-free, nonblocking, safe from allocator slow paths and
/// process-context ticks).
#[inline]
pub fn wakeup_kswapd() -> bool {
    let addr = KSWAPD_WAKEUP_HOOK.load(Ordering::Acquire);
    if addr == 0 {
        return false;
    }
    // SAFETY: `addr` was published by `register_kswapd_wakeup_hook` from a valid `fn()`.
    let hook: KswapdWakeupHook = unsafe { core::mem::transmute(addr) };
    hook();
    true
}

/// Wake `kswapd0` solely for proactive page-cache trimming without latching
/// physical-pressure reclaim (so free memory in `[low, high)` does not start
/// anonymous swap or `memory.low` breach fallback).
#[inline]
pub fn wakeup_kswapd_for_cache_trim() -> bool {
    let addr = KSWAPD_CACHE_WAKEUP_HOOK.load(Ordering::Acquire);
    if addr == 0 {
        return false;
    }
    // SAFETY: `addr` was published by `register_kswapd_cache_wakeup_hook` from a valid `fn()`.
    let hook: KswapdWakeupHook = unsafe { core::mem::transmute(addr) };
    hook();
    true
}

/// Record scanned and reclaimed page counts performed by the `kswapd0` kthread.
#[inline]
pub fn record_kswapd_scan(scanned: u64, stolen: u64) {
    if scanned > 0 {
        PGSCAN_KSWAPD.fetch_add(scanned, Ordering::Relaxed);
    }
    if stolen > 0 {
        PGSTEAL_KSWAPD.fetch_add(stolen, Ordering::Relaxed);
    }
}

/// Count synchronous reclaim, including the OOM handler's last swap pass.
#[inline]
pub(crate) fn record_direct_scan(scanned: usize, stolen: usize) {
    if scanned > 0 {
        PGSCAN_DIRECT.fetch_add(scanned as u64, Ordering::Relaxed);
    }
    if stolen > 0 {
        PGSTEAL_DIRECT.fetch_add(stolen as u64, Ordering::Relaxed);
    }
}

/// Record pages swapped in from swap storage (`/proc/vmstat` `pswpin`).
#[inline]
pub fn record_swap_in(pages: u64) {
    if pages > 0 {
        PSWPIN.fetch_add(pages, Ordering::Relaxed);
    }
}

/// Record pages swapped out to swap storage (`/proc/vmstat` `pswpout`).
#[inline]
pub fn record_swap_out(pages: u64) {
    if pages > 0 {
        PSWPOUT.fetch_add(pages, Ordering::Relaxed);
    }
}

/// Record a file page workingset refault (`/proc/vmstat` `workingset_refault_file`).
#[inline]
pub fn record_workingset_refault_file() {
    WORKINGSET_REFAULT_FILE.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
}

/// Record a file page workingset refault activation (`/proc/vmstat` `workingset_activate_file`).
#[inline]
pub fn record_workingset_activate_file() {
    WORKINGSET_ACTIVATE_FILE.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
}

/// Record pages reclaimed via targeted per-memcg reclaim (`/proc/vmstat` `memcg_reclaimed`).
#[inline]
pub fn record_memcg_reclaimed(pages: u64) {
    if pages > 0 {
        MEMCG_RECLAIMED.fetch_add(pages, Ordering::Relaxed);
    }
}

/// Record clean file-cache pages migrated by `kcompactd0` (`/proc/vmstat` `compact_file_migrated`).
#[inline]
pub fn record_compact_file_migrated(pages: u64) {
    if pages > 0 {
        COMPACT_FILE_MIGRATED.fetch_add(pages, Ordering::Relaxed);
    }
}

/// Record tmpfs/shmem pages swapped out under memory pressure (`/proc/vmstat` `shmem_swapped_out`).
#[inline]
pub fn record_shmem_swap_out(pages: u64) {
    if pages > 0 {
        SHMEM_SWAPPED_OUT.fetch_add(pages, Ordering::Relaxed);
    }
}

/// Record tmpfs/shmem pages swapped back in (`/proc/vmstat` `shmem_swapped_in`).
#[inline]
pub fn record_shmem_swap_in(pages: u64) {
    if pages > 0 {
        SHMEM_SWAPPED_IN.fetch_add(pages, Ordering::Relaxed);
    }
}

/// Snapshot of `/proc/vmstat` reclaim & compaction counters.
#[derive(Debug, Clone, Copy, Default)]
pub struct VmStatSnapshot {
    pub nr_active_anon: usize,
    pub nr_inactive_anon: usize,
    pub nr_active_file: usize,
    pub nr_inactive_file: usize,
    pub pgscan_kswapd: u64,
    pub pgsteal_kswapd: u64,
    pub pgscan_direct: u64,
    pub pgsteal_direct: u64,
    pub pswpin: u64,
    pub pswpout: u64,
    pub compact_success: u64,
    pub compact_fail: u64,
    pub compact_migrate_scanned: u64,
    pub compact_free_scanned: u64,
    pub compact_file_migrated: u64,
    pub workingset_refault_file: u64,
    pub workingset_activate_file: u64,
    pub memcg_reclaimed: u64,
    pub shmem_swapped_out: u64,
    pub shmem_swapped_in: u64,
}

/// Return a point-in-time snapshot of VM reclaim and compaction telemetry for `/proc/vmstat`.
///
/// File-backed Active/Inactive residency comes directly from `PAGE_CACHE`
/// (covering every resident entry up to the runtime RAM cap with zero tracking
/// ceiling), while anonymous Active/Inactive counts come from `GLOBAL_LRU`.
pub fn vmstat_snapshot() -> VmStatSnapshot {
    let (aa, ia) = active_inactive_anon_counts();
    let (af, inf) = crate::page_cache::active_inactive_file_counts();
    VmStatSnapshot {
        nr_active_anon: aa,
        nr_inactive_anon: ia,
        nr_active_file: af,
        nr_inactive_file: inf,
        pgscan_kswapd: PGSCAN_KSWAPD.load(Ordering::Relaxed),
        pgsteal_kswapd: PGSTEAL_KSWAPD.load(Ordering::Relaxed),
        pgscan_direct: PGSCAN_DIRECT.load(Ordering::Relaxed),
        pgsteal_direct: PGSTEAL_DIRECT.load(Ordering::Relaxed),
        pswpin: PSWPIN.load(Ordering::Relaxed),
        pswpout: PSWPOUT.load(Ordering::Relaxed),
        compact_success: COMPACT_SUCCESS.load(Ordering::Relaxed),
        compact_fail: COMPACT_FAIL.load(Ordering::Relaxed),
        compact_migrate_scanned: COMPACT_MIGRATE_SCANNED.load(Ordering::Relaxed),
        compact_free_scanned: COMPACT_FREE_SCANNED.load(Ordering::Relaxed),
        compact_file_migrated: COMPACT_FILE_MIGRATED.load(Ordering::Relaxed),
        workingset_refault_file: WORKINGSET_REFAULT_FILE.load(Ordering::Relaxed),
        workingset_activate_file: WORKINGSET_ACTIVATE_FILE.load(Ordering::Relaxed),
        memcg_reclaimed: MEMCG_RECLAIMED.load(Ordering::Relaxed),
        shmem_swapped_out: SHMEM_SWAPPED_OUT.load(Ordering::Relaxed),
        shmem_swapped_in: SHMEM_SWAPPED_IN.load(Ordering::Relaxed),
    }
}

/// Non-blocking `kswapd` background reclaim trigger invoked periodically from
/// process-context housekeeping. When the real `kswapd0` kthread is running,
/// wakes it asynchronously; otherwise falls back to a throttled (250 ms)
/// inline clean-page reclaim pass.
pub fn maybe_run_kswapd(now_ms: u64, free_pages: usize, total_pages: usize) -> usize {
    let wm = ZoneWatermarks::from_total_pages(total_pages);
    if !wm.needs_kswapd(free_pages) {
        return 0;
    }
    if wakeup_kswapd() {
        return 0;
    }
    let last = LAST_KSWAPD_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(last) < 250 {
        return 0;
    }
    if LAST_KSWAPD_MS
        .compare_exchange(last, now_ms, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return 0;
    }
    let target = wm.kswapd_target(free_pages).clamp(1, 64);
    let anon_age_budget = target.min(16);
    let (anon_aged_scanned, _) = lru_age_active_counted(anon_age_budget);
    let rem_after_anon = 64usize.saturating_sub(anon_aged_scanned);
    let age_budget = target.min(rem_after_anon / 2);
    let (aged_scanned, _) = crate::page_cache::age_active_pages(age_budget);
    let evict_budget = rem_after_anon.saturating_sub(aged_scanned);
    let out = crate::page_cache::reclaim_pages_budgeted(target, evict_budget, false);
    let lru_stolen = out.reclaimed;
    let mut reclaimed = lru_stolen;
    if reclaimed < target {
        reclaimed = reclaimed.saturating_add(crate::memory::reclaim_slab_caches_budgeted(
            target - reclaimed,
        ));
    }
    record_kswapd_scan(
        anon_aged_scanned
            .saturating_add(aged_scanned)
            .saturating_add(out.scanned) as u64,
        lru_stolen as u64,
    );
    reclaimed
}

/// Detailed outcome of a synchronous direct-reclaim pass ([`direct_reclaim_with_status`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DirectReclaimOutcome {
    /// Total 4 KiB pages reclaimed back to the buddy/slab allocators.
    pub reclaimed_pages: usize,
    /// Entries examined by aging, eviction and swap scans.
    pub scanned_pages: usize,
    /// `true` if a second pass breached soft `memory.low` protection (still honoring `memory.min`).
    pub breached_low_protection: bool,
    /// A busy cache or swap path left work for another pass.
    pub contended: bool,
    /// `true` if dirty pages exist in the page cache that writeback may free.
    pub has_dirty_pages: bool,
}

/// Pure helper deciding whether direct reclaim should run a second pass that
/// breaches soft `memory.low` protection (still respecting hard `memory.min`).
#[inline]
pub fn should_breach_low_protection_for_direct_reclaim(
    reclaimed: usize,
    target: usize,
    low_protected_skipped: usize,
) -> bool {
    reclaimed < target && low_protected_skipped > 0
}

/// Synchronous direct reclaim under acute memory pressure (`free_pages < min`),
/// returning structured reclaim/contention/dirty telemetry so `#PF` callers can
/// decide whether to retry immediately, yield for `kswapd0`/writeback, or fail.
pub fn direct_reclaim_with_status(target_pages: usize) -> DirectReclaimOutcome {
    let target = target_pages.clamp(1, 128);
    let _ = wakeup_kswapd();
    let scan_budget = target.saturating_mul(2).clamp(64, 256);
    let anon_age_budget = target.min(scan_budget / 4);
    let (anon_aged_scanned, _) = lru_age_active_counted(anon_age_budget);
    let rem_after_anon = scan_budget.saturating_sub(anon_aged_scanned);
    let file_age_budget = target.min(rem_after_anon / 2);
    let (aged_scanned, _) = crate::page_cache::age_active_pages(file_age_budget);
    let evict_budget = rem_after_anon.saturating_sub(aged_scanned);

    // Pass 1: honor soft `memory.low` protection first.
    let out = crate::page_cache::reclaim_pages_budgeted_with_low(target, evict_budget, true, false);
    let mut scanned = anon_aged_scanned
        .saturating_add(aged_scanned)
        .saturating_add(out.scanned);
    let mut lru_stolen = out.reclaimed;
    let mut reclaimed = lru_stolen;
    let mut contended = out.contended;
    let mut low_skipped = out.low_protected_skipped;

    if reclaimed < target {
        reclaimed = reclaimed.saturating_add(crate::memory::reclaim_slab_caches_budgeted(
            target - reclaimed,
        ));
        if reclaimed < target {
            let rem = target.saturating_sub(reclaimed);
            let out2 =
                crate::page_cache::reclaim_pages_budgeted_with_low(rem, scan_budget, true, false);
            scanned = scanned.saturating_add(out2.scanned);
            lru_stolen = lru_stolen.saturating_add(out2.reclaimed);
            reclaimed = reclaimed.saturating_add(out2.reclaimed);
            contended |= out2.contended;
            low_skipped = low_skipped.saturating_add(out2.low_protected_skipped);
        }
    }

    let mut swap_low_batch = DirectLowBatch::default();
    let swap = direct_swap_reclaim(target.saturating_sub(reclaimed), false, &mut swap_low_batch);
    scanned = scanned.saturating_add(swap.scanned_pages);
    lru_stolen = lru_stolen.saturating_add(swap.reclaimed_pages);
    reclaimed = reclaimed.saturating_add(swap.reclaimed_pages);
    contended |= swap.contended;

    // Pass 2: under genuine physical exhaustion, breach soft `memory.low`
    // (still strictly honoring hard `memory.min`) rather than failing with OOM.
    let mut breached_low_protection = false;
    if should_breach_low_protection_for_direct_reclaim(reclaimed, target, low_skipped) {
        let rem = target.saturating_sub(reclaimed);
        let out_low =
            crate::page_cache::reclaim_pages_budgeted_with_low(rem, scan_budget, true, true);
        scanned = scanned.saturating_add(out_low.scanned);
        lru_stolen = lru_stolen.saturating_add(out_low.reclaimed);
        reclaimed = reclaimed.saturating_add(out_low.reclaimed);
        contended |= out_low.contended;
        breached_low_protection = out_low.reclaimed > 0;
    }
    if should_breach_low_protection_for_direct_reclaim(
        reclaimed,
        target,
        swap.low_protected_skipped,
    ) {
        let retry = direct_swap_reclaim(target - reclaimed, true, &mut swap_low_batch);
        scanned = scanned.saturating_add(retry.scanned_pages);
        lru_stolen = lru_stolen.saturating_add(retry.reclaimed_pages);
        reclaimed = reclaimed.saturating_add(retry.reclaimed_pages);
        contended |= retry.contended;
        breached_low_protection |= retry.reclaimed_pages > 0;
    }

    record_direct_scan(scanned, lru_stolen);
    DirectReclaimOutcome {
        reclaimed_pages: reclaimed,
        scanned_pages: scanned,
        breached_low_protection,
        contended,
        has_dirty_pages: crate::page_cache::dirty_page_count() > 0,
    }
}

/// Synchronous direct reclaim under acute memory pressure (`free_pages < min`).
pub fn direct_reclaim(target_pages: usize) -> usize {
    direct_reclaim_with_status(target_pages).reclaimed_pages
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[cfg(feature = "host_harness")]
    pub(crate) fn with_test_swap_hook(hook: DirectSwapReclaimHook, test: impl FnOnce()) {
        let _guard = GLOBAL_LRU_TEST_LOCK.lock();
        struct Restore(usize, u32);
        impl Drop for Restore {
            fn drop(&mut self) {
                DIRECT_SWAP_RECLAIM_HOOK.store(self.0, Ordering::Release);
                set_swappiness(self.1).unwrap();
            }
        }
        let _restore = Restore(
            DIRECT_SWAP_RECLAIM_HOOK.load(Ordering::Acquire),
            swappiness(),
        );
        set_swappiness(DEFAULT_SWAPPINESS).unwrap();
        register_direct_swap_reclaim_hook(hook);
        test();
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn direct_reclaim_swaps_only_the_shortfall_and_rejects_recursion() {
        fn swap(
            target: usize,
            ignore_low: bool,
            low_batch: &mut DirectLowBatch,
        ) -> DirectSwapOutcome {
            assert_eq!(target, 16);
            let mut nested = DirectLowBatch::default();
            assert!(direct_swap_reclaim(1, false, &mut nested).contended);
            if !ignore_low {
                low_batch.frames[0] = 0x5555_0000;
                low_batch.len = 1;
            } else {
                assert_eq!(low_batch.len, 1);
                assert_eq!(low_batch.frames[0], 0x5555_0000);
            }
            DirectSwapOutcome {
                reclaimed_pages: if ignore_low { 2 } else { 3 },
                scanned_pages: target,
                low_protected_skipped: if ignore_low { 0 } else { 2 },
                ..Default::default()
            }
        }
        with_test_swap_hook(swap, || {
            let mut batch = DirectLowBatch::default();
            set_swappiness(0).unwrap();
            assert_eq!(
                direct_swap_reclaim(1, false, &mut batch),
                DirectSwapOutcome::default()
            );
            set_swappiness(60).unwrap();
            assert_eq!(
                direct_swap_reclaim(0, false, &mut batch),
                DirectSwapOutcome::default()
            );
            let outcome = direct_reclaim_with_status(64);
            assert_eq!(outcome.reclaimed_pages, 5);
            assert!(outcome.scanned_pages >= 32);
            assert!(outcome.breached_low_protection);
        });
    }

    #[test]
    fn zone_watermarks_match_buddy_and_restore_reclaim_headroom() {
        use crate::buddy_allocator::{compute_low_watermark_pages, compute_min_watermark_pages};
        for total in (0..=256)
            .chain([512, 2048, 131071, 131072, 262143, 262144, usize::MAX])
            .chain([64, 128, 256, 512, 1024, 4096, 65536].map(|mib| mib * 256))
        {
            let wm = ZoneWatermarks::from_total_pages(total);
            assert_eq!(wm.min_pages, compute_min_watermark_pages(total));
            assert_eq!(wm.low_pages, compute_low_watermark_pages(total));
            if total < 64 {
                assert_eq!(wm.min_pages, total / 4);
            }
            if total >= 3 {
                assert!(
                    wm.min_pages < wm.low_pages
                        && wm.low_pages < wm.high_pages
                        && wm.high_pages < total,
                    "total={total} {wm:?}"
                );
                assert!(wm.needs_kswapd(wm.low_pages - 1));
                assert!(!wm.needs_kswapd(wm.high_pages));
            }
            if total >= 64 * 256 {
                assert!(has_watermark_headroom(
                    wm.high_pages,
                    wm.low_pages,
                    LRU_CHUNK_PAGES
                ));
            }
        }
        let wm = ZoneWatermarks::from_total_pages(512 * 256);
        assert_eq!(
            (wm.min_pages, wm.low_pages, wm.high_pages),
            (2048, 4096, 6144)
        );
    }

    #[test]
    fn lru_chunk_order_zero_scales_across_groups() {
        assert_eq!(LRU_CHUNK_PAGES, 1);
        assert!(core::mem::size_of::<LruChunk>() <= 4096);
        assert!(LRU_CHUNK_GROUPS * CHUNKS_PER_GROUP * LRU_CHUNK_LEN >= 4_194_304);
        let mut shard = DynamicLruShard::new();
        for i in 0..=CHUNKS_PER_GROUP {
            let chunk = try_alloc_lru_chunk_blocking().unwrap();
            let start = i * LRU_CHUNK_LEN;
            assert!(shard.attach_chunk(0, chunk, start + 1).is_none());
            for idx in [start, start + LRU_CHUNK_MASK] {
                shard.node_mut(&mut [], idx as u32).phys_addr = (idx + 1) as u64 * 4096;
            }
        }
        for i in 0..=CHUNKS_PER_GROUP {
            for idx in [i * LRU_CHUNK_LEN, (i + 1) * LRU_CHUNK_LEN - 1] {
                assert_eq!(
                    shard.node(&[], idx as u32).phys_addr,
                    (idx + 1) as u64 * 4096
                );
            }
        }
    }

    #[test]
    fn fragmented_lru_bucket_growth_requests_kcompactd() {
        use crate::buddy_allocator::AllocError::{Busy, Exhausted};
        let _serial = GLOBAL_LRU_TEST_LOCK.lock();
        let _ = take_kcompactd_request();
        bucket_alloc_error(Busy, 8, 512, 128, 0);
        bucket_alloc_error(Exhausted, 1, 512, 128, 0);
        bucket_alloc_error(Exhausted, 8, 128, 128, 0);
        bucket_alloc_error(Exhausted, 8, 196, 128, 192);
        assert_eq!(take_kcompactd_request(), None);
        bucket_alloc_error(Exhausted, 8, 512, 128, 192);
        assert_eq!(take_kcompactd_request(), Some(3));
    }

    #[test]
    fn active_inactive_lru_second_chance_and_eviction() {
        let mut lru = ActiveInactiveLru::new(16);
        lru.add_new_page(0x1000, LruPageKind::File);
        lru.add_new_page(0x2000, LruPageKind::Anon);
        assert_eq!(lru.inactive_len(), 2);
        assert_eq!(lru.active_len(), 0);
        assert_eq!(lru.counts_by_kind(), (0, 1, 0, 1));

        // First access marks referenced; second access promotes to Active!
        assert!(lru.mark_accessed(0x1000));
        assert_eq!(lru.active_len(), 0);
        assert!(lru.mark_accessed(0x1000));
        assert_eq!(lru.active_len(), 1);
        assert_eq!(lru.inactive_len(), 1);
        assert_eq!(lru.counts_by_kind(), (0, 1, 1, 0));

        // Cold eviction reclaims unreferenced 0x2000 first while sparing active 0x1000.
        let mut evicted = [LruPage {
            phys_addr: 0,
            kind: LruPageKind::File,
            referenced: false,
        }; 2];
        assert_eq!(lru.evict_cold_collect(&mut evicted[..1]), 1);
        assert_eq!(evicted[0].phys_addr, 0x2000);
        assert_eq!(evicted[0].kind, LruPageKind::Anon);
        assert_eq!(lru.inactive_len(), 0);
        assert_eq!(lru.active_len(), 1);
        assert_eq!(lru.counts_by_kind(), (0, 0, 1, 0));

        // Aging demotes 0x1000 back to Inactive, after which it can be evicted.
        assert_eq!(lru.shrink_active_list(4), 1);
        assert_eq!(lru.active_len(), 0);
        assert_eq!(lru.inactive_len(), 1);
        assert_eq!(lru.counts_by_kind(), (0, 0, 0, 1));
        assert_eq!(lru.evict_cold(1), 1);
        assert_eq!(lru.inactive_len(), 0);
        assert_eq!(lru.counts_by_kind(), (0, 0, 0, 0));
    }

    #[test]
    fn active_inactive_lru_o1_remove_dedup_and_capacity_bound() {
        let mut lru = ActiveInactiveLru::new(8);
        for i in 0..8u64 {
            let kind = if i % 2 == 0 {
                LruPageKind::File
            } else {
                LruPageKind::Anon
            };
            lru.add_new_page((i + 1) * 0x1000, kind);
        }
        assert_eq!(lru.inactive_len(), 8);
        assert_eq!(lru.counts_by_kind(), (0, 4, 0, 4));

        // Duplicate insert updates in place without exceeding capacity or duplicating counts.
        lru.add_new_page(0x3000, LruPageKind::Anon);
        assert_eq!(lru.inactive_len(), 8);
        assert_eq!(lru.counts_by_kind(), (0, 5, 0, 3));

        // O(1) remove head, middle, and tail cleanly.
        assert!(lru.remove_page(0x3000));
        assert!(lru.remove_page(0x1000));
        assert!(lru.remove_page(0x8000));
        assert!(!lru.remove_page(0x3000));
        assert_eq!(lru.inactive_len(), 5);

        // Inserting beyond capacity evicts coldest entries and stays strictly bounded at 8.
        for i in 20..32u64 {
            lru.add_new_page(i * 0x1000, LruPageKind::File);
        }
        assert_eq!(lru.inactive_len() + lru.active_len(), 8);

        // Resident anonymous accounting via `total_resident_anon` must remain
        // exact across tracking-table overflow and debit cleanly on final unmap.
        let mut spilled = ActiveInactiveLru::new(8);
        for i in 1..=20u64 {
            spilled.core.total_resident_anon += 1;
            spilled.core.upsert_page(
                &mut spilled.nodes,
                &mut spilled.buckets,
                i * 0x1000,
                LruPageKind::Anon,
                false,
                false,
            );
            let (aa, ia, _, _) = spilled.counts_by_kind();
            assert_eq!(aa + ia, i as usize);
        }
        for i in 1..=20u64 {
            spilled.core.total_resident_anon -= 1;
            let _ = spilled.remove_page(i * 0x1000);
            let (aa, ia, _, _) = spilled.counts_by_kind();
            assert_eq!(aa + ia, (20 - i) as usize);
        }
        assert_eq!(spilled.counts_by_kind(), (0, 0, 0, 0));
    }

    #[test]
    fn memory_compactor_coalesces_order2_block_around_pinned_pages() {
        use CompactionFrameState::*;
        // Block 0 (frames 0..4) has a Pinned frame -> cannot coalesce.
        // Block 1 (frames 4..8) has 2 Movable + 2 Free -> can coalesce using Free frames in Block 2 (8..12)!
        let mut zone = [
            Pinned, Free, Free, Free, // Block 0: uncompactable
            Movable, Free, Movable, Free, // Block 1: target for compaction
            Movable, Free, Free, Movable, // Block 2: provides 2 free destination slots
        ];
        let res = MemoryCompactor::compact_zone(&mut zone, 2); // order 2 = 4 contiguous frames
        assert!(res.coalesced_target_order);
        assert_eq!(res.pages_migrated, 2);
        assert!(zone[4..8].iter().all(|&s| s == Free));
    }

    #[test]
    fn swappiness_knob_and_reclaim_budget_split() {
        let _guard = GLOBAL_LRU_TEST_LOCK.lock();
        let orig = swappiness();
        assert!(set_swappiness(0).is_ok());
        assert_eq!(swappiness(), 0);
        assert!(set_swappiness(200).is_ok());
        assert_eq!(swappiness(), 200);
        assert!(set_swappiness(201).is_err());
        assert_eq!(swappiness(), 200);
        assert!(set_swappiness(orig).is_ok());

        // Disabled swap or swappiness == 0 gives entire budget to file reclaim.
        assert_eq!(split_reclaim_scan_budget(100, 60, false, 50, 50), (0, 100));
        assert_eq!(split_reclaim_scan_budget(100, 0, true, 50, 50), (0, 100));
        assert_eq!(split_reclaim_scan_budget(100, 60, true, 0, 50), (0, 100));
        // Balanced split at default swappiness=60 -> 30% anon, 70% file.
        assert_eq!(split_reclaim_scan_budget(100, 60, true, 50, 50), (30, 70));
        // Equal split at swappiness=100 -> 50% anon, 50% file.
        assert_eq!(split_reclaim_scan_budget(100, 100, true, 80, 80), (50, 50));
        // Excess anon budget overflows cleanly to file when inactive_anon is small.
        assert_eq!(split_reclaim_scan_budget(100, 200, true, 10, 80), (10, 90));
        // Active-only file cache (total_file > 0) with 512 inactive anon base pages
        // (e.g. one 2 MiB huge page) STILL preserves 70% file aging budget at swappiness=60!
        assert_eq!(split_reclaim_scan_budget(100, 60, true, 512, 16), (30, 70));
        // No file pages at all -> anon uses up to inactive_anon.
        assert_eq!(split_reclaim_scan_budget(64, 60, true, 20, 0), (20, 44));
    }

    #[test]
    fn inactive_anon_candidate_scan_promotes_skips_huge_and_preserves_residency() {
        let mut lru = ActiveInactiveLru::new(16);
        // Track 4 pages: p1 (cold 4K), p2 (referenced 4K), p3 (cold 2M huge), p4 (cold 4K).
        lru.add_new_page(0x10_0000, LruPageKind::Anon);
        lru.add_new_page(0x10_1000, LruPageKind::Anon);
        lru.core.upsert_page(
            &mut lru.nodes,
            &mut lru.buckets,
            0x20_0000,
            LruPageKind::Anon,
            true,
            false,
        );
        lru.add_new_page(0x10_2000, LruPageKind::Anon);
        // Mark p2 referenced (single access sets referenced=true while keeping it on Inactive).
        assert!(lru.mark_accessed(0x10_1000));
        // Keep p2 near tail by adding one more cold page at head.
        lru.add_new_page(0x10_3000, LruPageKind::Anon);

        let before = lru.counts_by_kind();
        let mut cands = [0u64; 8];
        let scan = lru
            .core
            .scan_inactive_anon_candidates(&mut lru.nodes, 16, &mut cands);
        // p1, p4, p5 collected (3 cold 4K anon); p2 promoted to Active; p3 (2M huge) skipped.
        assert_eq!(scan.candidates, 3);
        assert_eq!(scan.promoted, 1);
        assert!(scan.exhausted);
        assert!(cands[..scan.candidates].contains(&0x10_0000));
        assert!(cands[..scan.candidates].contains(&0x10_2000));
        assert!(cands[..scan.candidates].contains(&0x10_3000));
        assert!(!cands[..scan.candidates].contains(&0x10_1000));
        assert!(!cands[..scan.candidates].contains(&0x20_0000));

        // Total anonymous residency (active + inactive) must remain unchanged!
        let after = lru.counts_by_kind();
        assert_eq!(after.0 + after.1, before.0 + before.1);
        assert_eq!(after.0, before.0 + 1);
    }

    #[test]
    fn direct_reclaim_low_protection_fallback_policy() {
        // Reclaimed nothing while clean pages were skipped for soft memory.low -> breach memory.low.
        assert!(should_breach_low_protection_for_direct_reclaim(0, 64, 12));
        // Partial progress below target with low-protected pages remaining -> breach memory.low.
        assert!(should_breach_low_protection_for_direct_reclaim(16, 64, 4));
        // Target already satisfied -> never breach memory.low.
        assert!(!should_breach_low_protection_for_direct_reclaim(64, 64, 8));
        // No pages skipped for memory.low -> no redundant second pass.
        assert!(!should_breach_low_protection_for_direct_reclaim(0, 64, 0));
    }

    #[test]
    fn evict_cold_evicts_all_referenced_active_pages_after_second_chance() {
        let mut lru = ActiveInactiveLru::new(16);
        for i in 0..8u64 {
            let phys = 0x50_0000 + i * 0x1000;
            lru.add_new_page(phys, LruPageKind::File);
            // 1st hit marks referenced on Inactive, 2nd promotes to Active,
            // 3rd marks referenced on Active.
            assert!(lru.mark_accessed(phys));
            assert!(lru.mark_accessed(phys));
            assert!(lru.mark_accessed(phys));
        }
        assert_eq!(lru.inactive_len(), 0);
        assert_eq!(lru.active_len(), 8);

        // Must clear Active reference bits, demote to Inactive, and evict all 8
        // instead of aborting with 0 after the first aging pass.
        assert_eq!(lru.evict_cold(8), 8);
        assert_eq!(lru.active_len(), 0);
        assert_eq!(lru.inactive_len(), 0);
    }

    #[test]
    fn compact_zone_skips_pinned_prefix_and_coalesces_in_single_pass() {
        // 8 aligned blocks of order-2 (4 frames each) + 2 trailing partial frames:
        // blocks 0..4 have a Pinned frame, block 4 has 2 Movable frames, and the
        // tail holds Free destination frames.
        let mut zone = [CompactionFrameState::Movable; 34];
        for blk in 0..4 {
            zone[blk * 4 + 1] = CompactionFrameState::Pinned;
        }
        zone[16] = CompactionFrameState::Free;
        zone[17] = CompactionFrameState::Movable;
        zone[18] = CompactionFrameState::Free;
        zone[19] = CompactionFrameState::Movable;
        zone[32] = CompactionFrameState::Free;
        zone[33] = CompactionFrameState::Free;

        let res = MemoryCompactor::compact_zone(&mut zone, 2);
        assert!(res.coalesced_target_order);
        assert_eq!(res.pages_migrated, 2);
        assert!(zone[16..20]
            .iter()
            .all(|&s| s == CompactionFrameState::Free));
        assert_eq!(zone[32], CompactionFrameState::Movable);
        assert_eq!(zone[33], CompactionFrameState::Movable);
    }

    #[cfg(test)]
    pub(crate) static GLOBAL_LRU_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[cfg(feature = "host_harness")]
    #[test]
    fn spilled_anon_probe_excludes_active_and_pending_pages() {
        let _serial = GLOBAL_LRU_TEST_LOCK.lock();
        let tracked = 0x58_0000_0000;
        let spilled = tracked + 4096;
        // One resident page has a node, the other could not allocate one.
        lru_anon_account_add_sync(tracked, false, true, 2);
        drain_all_pagevecs();
        assert!(has_spilled_anon());
        assert!(is_spilled_anon(spilled));
        assert!(!is_spilled_anon(tracked));
        lru_anon_account_add_sync(spilled, false, false, 0);
        assert!(!is_spilled_anon(spilled));
        drain_all_pagevecs();
        assert!(!is_spilled_anon(spilled));
        lru_anon_account_remove_sync(spilled, 1);
        lru_anon_account_remove_sync(tracked, 1);
        drain_all_pagevecs();
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn global_lru_retains_cold_pages_beyond_100k_anon_frames() {
        let _serial = GLOBAL_LRU_TEST_LOCK.lock();
        const TOTAL: usize = 100_000;
        const COLD_PREFIX: usize = 1_000;
        const HOT_SUFFIX: usize = 1_000;
        const BASE: u64 = 0x40_0000_0000;

        struct Cleanup {
            count: usize,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let mut batch = [0u64; 512];
                let mut i = 0usize;
                while i < self.count {
                    let n = (self.count - i).min(batch.len());
                    for j in 0..n {
                        batch[j] = BASE + ((i + j) as u64) * 4096;
                    }
                    lru_anon_account_batch_sync(&[], &batch[..n], false);
                    i += n;
                }
            }
        }

        let _cleanup = Cleanup { count: TOTAL };

        for i in 0..TOTAL {
            let phys = BASE + (i as u64) * 4096;
            lru_anon_account_add_sync(phys, false, false, 1);
        }

        // Touch the last 1,000 frames twice so they are promoted to Active.
        for i in (TOTAL - HOT_SUFFIX)..TOTAL {
            let phys = BASE + (i as u64) * 4096;
            assert!(lru_mark_accessed_sync(phys));
            assert!(lru_mark_accessed_sync(phys));
        }

        // Scan inactive tail: cold frames from the first 1,000 MUST still be
        // present and returned as swap-out candidates (never forgotten on
        // 16,384-node overflow), and none of the active hot suffix may appear.
        let cold_end = BASE + (COLD_PREFIX as u64) * 4096;
        let hot_start = BASE + ((TOTAL - HOT_SUFFIX) as u64) * 4096;
        let hot_end = BASE + (TOTAL as u64) * 4096;

        let mut cold_hits = 0usize;
        let mut cands = [0u64; 256];
        for _ in 0..32 {
            let scan = lru_scan_inactive_anon_candidates(256, &mut cands);
            assert!(scan.candidates > 0, "expected cold anon candidates");
            for &p in &cands[..scan.candidates] {
                assert!(
                    !(p >= hot_start && p < hot_end),
                    "active hot frame {:#x} must not be returned as cold candidate",
                    p
                );
                if p >= BASE && p < cold_end {
                    cold_hits += 1;
                }
            }
            if cold_hits >= COLD_PREFIX {
                break;
            }
        }
        assert!(
            cold_hits >= COLD_PREFIX,
            "expected at least {} cold frames from first 1,000, got {}",
            COLD_PREFIX,
            cold_hits
        );
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn global_lru_pagevec_batches_single_page_adds_below_n_div_15_locks() {
        let _serial = GLOBAL_LRU_TEST_LOCK.lock();
        const N: usize = 3_100;
        const BASE: u64 = 0x50_0000_0000;

        struct Cleanup {
            count: usize,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let mut batch = [0u64; 512];
                let mut i = 0usize;
                while i < self.count {
                    let n = (self.count - i).min(batch.len());
                    for j in 0..n {
                        batch[j] = BASE + ((i + j) as u64) * 4096;
                    }
                    lru_anon_account_batch_sync(&[], &batch[..n], false);
                    i += n;
                }
            }
        }

        drain_all_pagevecs();
        let _cleanup = Cleanup { count: N };

        let locks_before = lru_list_lock_acquisitions_this_thread();
        for i in 0..N {
            let phys = BASE + (i as u64) * 4096;
            lru_anon_account_add_sync(phys, false, false, 1);
        }
        let locks_used = lru_list_lock_acquisitions_this_thread() - locks_before;
        assert!(
            locks_used <= (N / 15) as u64,
            "expected <= {} list lock acquisitions for {} single-page adds, got {}",
            N / 15,
            N,
            locks_used
        );

        // A single-page add followed immediately by mark_accessed and remove on
        // the same CPU stays inside the local pagevec with 0 list locks.
        let extra = BASE + (N as u64) * 4096;
        let before_local = lru_list_lock_acquisitions_this_thread();
        lru_anon_account_add_sync(extra, false, false, 1);
        assert!(lru_mark_accessed_sync(extra));
        assert!(lru_mark_accessed_sync(extra));
        lru_anon_account_remove_sync(extra, 1);
        assert!(!lru_mark_accessed_sync(extra));
        let local_locks = lru_list_lock_acquisitions_this_thread() - before_local;
        assert_eq!(local_locks, 0);
    }
}

#[cfg(all(test, feature = "host_harness"))]
#[path = "regression_tests/anon_lru_batch.rs"]
mod anon_lru_batch_regression_tests;
