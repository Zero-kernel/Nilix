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

use alloc::boxed::Box;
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
    /// Total anonymous inactive nodes examined (including promoted/huge/collected).
    pub scanned: usize,
    /// Number of referenced inactive anonymous nodes promoted back to `ActiveAnon`.
    pub promoted: usize,
    /// `true` if no further unexamined inactive anonymous nodes remain in this pass.
    pub exhausted: bool,
}

/// Zone free-page watermarks (`min < low < high`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZoneWatermarks {
    pub min_pages: usize,
    pub low_pages: usize,
    pub high_pages: usize,
}

impl ZoneWatermarks {
    /// Compute watermarks for a zone of `total_pages` (matching Linux `min_free_kbytes`
    /// proportions: `min ~ 1.5%`, `low ~ 3%`, `high ~ 5%`, clamped safely).
    #[inline]
    pub const fn from_total_pages(total_pages: usize) -> Self {
        let min_pages = if total_pages < 256 {
            16
        } else {
            let m = total_pages / 64;
            if m < 32 {
                32
            } else if m > 4096 {
                4096
            } else {
                m
            }
        };
        let low_pages = min_pages.saturating_mul(5) / 4;
        let high_pages = min_pages.saturating_mul(3) / 2;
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

/// Number of NUMA-partitioned global LRU shards (one per ACPI NUMA node).
const MAX_LRU_SHARDS: usize = crate::numa::MAX_ACPI_NUMA_NODES;
/// Static `.bss` initial capacity for NUMA node 0 (zero heap before slab init).
const GLOBAL_LRU_STATIC_CAPACITY: usize = 16_384;
const GLOBAL_LRU_STATIC_BUCKETS: usize = 16_384;
/// Dynamic chunk geometry for unbounded anonymous/file LRU growth (4,096 nodes
/// = 96 KiB per chunk; up to 1,024 dynamic chunks = 4,194,304 extra nodes =
/// 16 GiB of 4 KiB pages per NUMA node).
const LRU_CHUNK_SHIFT: usize = 12;
const LRU_CHUNK_LEN: usize = 1 << LRU_CHUNK_SHIFT;
const LRU_CHUNK_MASK: usize = LRU_CHUNK_LEN - 1;
const MAX_DYNAMIC_CHUNKS: usize = 1024;
const MAX_LRU_BUCKETS: usize = 1 << 22;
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
fn current_lru_cpu_id() -> usize {
    cpu_local::current_cpu_id() % cpu_local::MAX_CPUS
}

#[inline]
fn shard_for_phys(phys_addr: u64) -> usize {
    let node = crate::numa::node_for_phys_addr(phys_addr) as usize;
    if node < MAX_LRU_SHARDS {
        node
    } else {
        0
    }
}

#[inline]
fn active_lru_shard_count() -> usize {
    crate::numa::online_node_count().clamp(1, MAX_LRU_SHARDS)
}

#[inline]
fn atomic_sub_saturating(counter: &AtomicUsize, amount: usize) {
    if amount == 0 {
        return;
    }
    let _ = counter.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
        Some(cur.saturating_sub(amount))
    });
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

fn try_alloc_lru_chunk() -> Option<Box<[LruNode; LRU_CHUNK_LEN]>> {
    let mut v = Vec::new();
    v.try_reserve_exact(LRU_CHUNK_LEN).ok()?;
    v.resize(LRU_CHUNK_LEN, LruNode::empty());
    let boxed: Box<[LruNode]> = v.into_boxed_slice();
    boxed.try_into().ok()
}

fn try_alloc_lru_buckets(len: usize) -> Option<Box<[u32]>> {
    if len == 0 || !len.is_power_of_two() || len > MAX_LRU_BUCKETS {
        return None;
    }
    let mut v = Vec::new();
    v.try_reserve_exact(len).ok()?;
    v.resize(len, LRU_NONE);
    Some(v.into_boxed_slice())
}

/// Chunked O(1) 2-list Active/Inactive LRU shard that starts from an optional
/// zero-heap `.bss` static slice and grows dynamically in 4,096-node chunks
/// outside its spinlock so cold anonymous pages are never forgotten when
/// resident memory exceeds 64 MiB.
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
    active_file: usize,
    inactive_file: usize,
    num_dyn_chunks: usize,
    dyn_chunks: [Option<Box<[LruNode; LRU_CHUNK_LEN]>>; MAX_DYNAMIC_CHUNKS],
    dyn_buckets: Option<Box<[u32]>>,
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
            active_file: 0,
            inactive_file: 0,
            num_dyn_chunks: 0,
            dyn_chunks: [const { None }; MAX_DYNAMIC_CHUNKS],
            dyn_buckets: None,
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
            &self.dyn_chunks[chunk].as_deref().unwrap()[off]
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
            &mut self.dyn_chunks[chunk].as_deref_mut().unwrap()[off]
        }
    }

    #[inline]
    fn tracked_nodes(&self) -> usize {
        self.active_nodes.saturating_add(self.inactive_nodes)
    }

    #[inline]
    fn can_grow_chunks(&self) -> bool {
        self.num_dyn_chunks < MAX_DYNAMIC_CHUNKS
    }

    #[inline]
    fn desired_buckets_len(&self, static_buckets: &[u32]) -> usize {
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
        mut chunk: Box<[LruNode; LRU_CHUNK_LEN]>,
    ) -> Option<Box<[LruNode; LRU_CHUNK_LEN]>> {
        if self.num_dyn_chunks >= MAX_DYNAMIC_CHUNKS {
            return Some(chunk);
        }
        // If another CPU already grew plenty of headroom while we dropped the
        // lock, hand the redundant chunk back to be dropped outside the lock.
        if self.free_nodes >= LRU_CHUNK_LEN {
            return Some(chunk);
        }
        let chunk_idx = self.num_dyn_chunks;
        let base = static_len + chunk_idx * LRU_CHUNK_LEN;
        for (off, node) in chunk.iter_mut().enumerate() {
            *node = LruNode::empty();
            node.next = if off + 1 < LRU_CHUNK_LEN {
                (base + off + 1) as u32
            } else {
                self.free_head
            };
        }
        self.dyn_chunks[chunk_idx] = Some(chunk);
        self.num_dyn_chunks += 1;
        self.free_head = base as u32;
        self.free_nodes = self.free_nodes.saturating_add(LRU_CHUNK_LEN);
        None
    }

    fn install_buckets(
        &mut self,
        static_nodes: &mut [LruNode],
        static_buckets: &[u32],
        new_buckets: Box<[u32]>,
    ) -> Option<Box<[u32]>> {
        if new_buckets.len() <= self.buckets_len(static_buckets) {
            return Some(new_buckets);
        }
        let old = self.dyn_buckets.replace(new_buckets);
        let bucket_len = self.dyn_buckets.as_deref().unwrap().len();
        let mut cur = self.inactive_head;
        while cur != LRU_NONE {
            let (phys, next) = {
                let n = self.node(static_nodes, cur);
                (n.phys_addr, n.next)
            };
            let b = LruCore::bucket_idx(phys, bucket_len);
            let head = self.dyn_buckets.as_deref().unwrap()[b];
            self.node_mut(static_nodes, cur).hash_next = head;
            self.dyn_buckets.as_deref_mut().unwrap()[b] = cur;
            cur = next;
        }
        let mut cur = self.active_head;
        while cur != LRU_NONE {
            let (phys, next) = {
                let n = self.node(static_nodes, cur);
                (n.phys_addr, n.next)
            };
            let b = LruCore::bucket_idx(phys, bucket_len);
            let head = self.dyn_buckets.as_deref().unwrap()[b];
            self.node_mut(static_nodes, cur).hash_next = head;
            self.dyn_buckets.as_deref_mut().unwrap()[b] = cur;
            cur = next;
        }
        old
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

    fn free_slot(&mut self, static_nodes: &mut [LruNode], static_buckets: &mut [u32], idx: u32) {
        let phys = self.node(static_nodes, idx).phys_addr;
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
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn try_upsert_page(
        &mut self,
        static_nodes: &mut [LruNode],
        static_buckets: &mut [u32],
        phys_aligned: u64,
        kind: LruPageKind,
        is_huge_2m: bool,
        active_hint: bool,
        referenced: bool,
    ) -> bool {
        self.ensure_init(static_nodes, static_buckets);
        if let Some(existing) = self.hash_find(static_nodes, static_buckets, phys_aligned) {
            let cur = *self.node(static_nodes, existing);
            let want_list = if active_hint { LIST_ACTIVE } else { cur.list };
            let want_ref = cur.referenced || referenced;
            if cur.kind == kind
                && cur.is_huge_2m == is_huge_2m
                && cur.list == want_list
                && cur.referenced == want_ref
            {
                return true;
            }
            self.list_unlink(static_nodes, existing);
            {
                let slot = self.node_mut(static_nodes, existing);
                slot.kind = kind;
                slot.is_huge_2m = is_huge_2m;
                slot.referenced = want_ref;
            }
            self.list_push_front(static_nodes, existing, want_list);
            return true;
        }
        let target_list = if active_hint {
            LIST_ACTIVE
        } else {
            LIST_INACTIVE
        };
        self.try_insert_fresh_node(
            static_nodes,
            static_buckets,
            phys_aligned,
            kind,
            is_huge_2m,
            target_list,
            referenced,
        )
    }

    fn try_add_new_page(
        &mut self,
        static_nodes: &mut [LruNode],
        static_buckets: &mut [u32],
        phys_aligned: u64,
        kind: LruPageKind,
        active_hint: bool,
        referenced: bool,
    ) -> bool {
        self.ensure_init(static_nodes, static_buckets);
        let target_list = if active_hint {
            LIST_ACTIVE
        } else {
            LIST_INACTIVE
        };
        if let Some(existing) = self.hash_find(static_nodes, static_buckets, phys_aligned) {
            self.list_unlink(static_nodes, existing);
            {
                let slot = self.node_mut(static_nodes, existing);
                slot.kind = kind;
                slot.referenced = referenced;
                slot.is_huge_2m = false;
            }
            self.list_push_front(static_nodes, existing, target_list);
            return true;
        }
        self.try_insert_fresh_node(
            static_nodes,
            static_buckets,
            phys_aligned,
            kind,
            false,
            target_list,
            referenced,
        )
    }

    fn remove_page(
        &mut self,
        static_nodes: &mut [LruNode],
        static_buckets: &mut [u32],
        phys_addr: u64,
    ) -> bool {
        let phys_aligned = phys_addr & !0xfff;
        let Some(idx) = self.hash_find(static_nodes, static_buckets, phys_aligned) else {
            return false;
        };
        self.free_slot(static_nodes, static_buckets, idx);
        true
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
                if huge_head == phys_aligned {
                    return false;
                }
                match self.hash_find(static_nodes, static_buckets, huge_head) {
                    Some(hi) if self.node(static_nodes, hi).is_huge_2m => hi,
                    _ => return false,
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
            return (false, false);
        };
        let cur = *self.node(static_nodes, idx);
        let was_active = cur.list == LIST_ACTIVE;
        if keep_page0_4k {
            if cur.is_huge_2m || cur.kind != LruPageKind::Anon {
                let prev_list = cur.list;
                let prev_ref = cur.referenced;
                self.list_unlink(static_nodes, idx);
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
            let was_ref = self.node(static_nodes, idx).referenced;
            self.list_unlink(static_nodes, idx);
            if was_ref {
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
    ) -> InactiveAnonScan {
        if !self.initialized || scan_budget == 0 || out.is_empty() || self.inactive_nodes == 0 {
            return InactiveAnonScan {
                candidates: 0,
                scanned: 0,
                promoted: 0,
                exhausted: self.inactive_nodes == 0,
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
            let node = *self.node(static_nodes, idx);
            self.list_unlink(static_nodes, idx);
            if node.kind != LruPageKind::Anon {
                self.list_push_front(static_nodes, idx, LIST_INACTIVE);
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

        InactiveAnonScan {
            candidates: collected,
            scanned: anon_scanned,
            promoted,
            exhausted: steps >= self.inactive_nodes,
        }
    }
}

struct Shard0Lru {
    shard: DynamicLruShard,
    static_nodes: [LruNode; GLOBAL_LRU_STATIC_CAPACITY],
    static_buckets: [u32; GLOBAL_LRU_STATIC_BUCKETS],
}

impl Shard0Lru {
    const fn new() -> Self {
        Self {
            shard: DynamicLruShard::new(),
            static_nodes: [LruNode::zeroed(); GLOBAL_LRU_STATIC_CAPACITY],
            static_buckets: [0; GLOBAL_LRU_STATIC_BUCKETS],
        }
    }
}

static GLOBAL_LRU_SHARD0: CacheAligned<Mutex<Shard0Lru>> =
    CacheAligned(Mutex::new(Shard0Lru::new()));
static GLOBAL_LRU_EXTRA_SHARDS: [CacheAligned<Mutex<DynamicLruShard>>; MAX_LRU_SHARDS - 1] =
    [const { CacheAligned(Mutex::new(DynamicLruShard::new())) }; MAX_LRU_SHARDS - 1];

/// Exact global resident anonymous base-page total maintained atomically across
/// per-CPU pagevecs and NUMA LRU shards.
static TOTAL_RESIDENT_ANON: AtomicUsize = AtomicUsize::new(0);
/// Round-robin cursor across active NUMA shards for `kswapd` scanning/aging.
static SCAN_SHARD_CURSOR: AtomicUsize = AtomicUsize::new(0);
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
fn with_lru_shard<R>(
    shard_id: usize,
    f: impl FnOnce(&mut DynamicLruShard, &mut [LruNode], &mut [u32]) -> R,
) -> R {
    let run = || {
        record_lru_list_lock_acquisition();
        if shard_id == 0 || shard_id >= MAX_LRU_SHARDS {
            let mut g = GLOBAL_LRU_SHARD0.0.lock();
            let g = &mut *g;
            f(&mut g.shard, &mut g.static_nodes, &mut g.static_buckets)
        } else {
            let mut g = GLOBAL_LRU_EXTRA_SHARDS[shard_id - 1].0.lock();
            f(&mut g, &mut [], &mut [])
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
    let run = || {
        if shard_id == 0 || shard_id >= MAX_LRU_SHARDS {
            let mut g = GLOBAL_LRU_SHARD0.0.try_lock()?;
            record_lru_list_lock_acquisition();
            let g = &mut *g;
            Some(f(&mut g.shard, &mut g.static_nodes, &mut g.static_buckets))
        } else {
            let mut g = GLOBAL_LRU_EXTRA_SHARDS[shard_id - 1].0.try_lock()?;
            record_lru_list_lock_acquisition();
            Some(f(&mut g, &mut [], &mut []))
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

#[derive(Clone, Copy)]
enum PagevecOp {
    Upsert {
        phys_aligned: u64,
        kind: LruPageKind,
        is_huge_2m: bool,
        active_hint: bool,
        referenced: bool,
    },
    AddNew {
        phys_aligned: u64,
        kind: LruPageKind,
        active_hint: bool,
        referenced: bool,
    },
    Remove {
        phys_aligned: u64,
    },
}

impl PagevecOp {
    const fn empty() -> Self {
        Self::Remove { phys_aligned: 0 }
    }

    #[inline]
    fn phys_aligned(&self) -> u64 {
        match *self {
            Self::Upsert { phys_aligned, .. }
            | Self::AddNew { phys_aligned, .. }
            | Self::Remove { phys_aligned } => phys_aligned,
        }
    }

    #[inline]
    fn is_huge_2m(&self) -> bool {
        matches!(
            *self,
            Self::Upsert {
                is_huge_2m: true,
                ..
            }
        )
    }
}

struct LruPagevec {
    len: usize,
    entries: [PagevecOp; LRU_PAGEVEC_CAP],
}

impl LruPagevec {
    const fn new() -> Self {
        Self {
            len: 0,
            entries: [PagevecOp::empty(); LRU_PAGEVEC_CAP],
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
        if let Some(i) = self.find_idx(phys_aligned) {
            return Some(i);
        }
        let huge_head = phys_aligned & !0x1f_ffff;
        if huge_head != phys_aligned {
            if let Some(i) = self.find_idx(huge_head) {
                if self.entries[i].is_huge_2m() {
                    return Some(i);
                }
            }
        }
        None
    }
}

#[repr(align(64))]
struct PerCpuPagevecSlot {
    pv: Mutex<LruPagevec>,
    add_bloom: AtomicU64,
    remove_bloom: AtomicU64,
}

impl PerCpuPagevecSlot {
    const fn new() -> Self {
        Self {
            pv: Mutex::new(LruPagevec::new()),
            add_bloom: AtomicU64::new(0),
            remove_bloom: AtomicU64::new(0),
        }
    }
}

static PER_CPU_PAGEVECS: [PerCpuPagevecSlot; cpu_local::MAX_CPUS] =
    [const { PerCpuPagevecSlot::new() }; cpu_local::MAX_CPUS];
static PENDING_ADD_CPUS: AtomicU64 = AtomicU64::new(0);
static PENDING_REMOVE_CPUS: AtomicU64 = AtomicU64::new(0);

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
fn clear_slot_pending_flags(cpu_id: usize, slot: &PerCpuPagevecSlot) {
    slot.add_bloom.store(0, Ordering::Release);
    slot.remove_bloom.store(0, Ordering::Release);
    let bit = !(1u64 << cpu_id);
    PENDING_ADD_CPUS.fetch_and(bit, Ordering::Release);
    PENDING_REMOVE_CPUS.fetch_and(bit, Ordering::Release);
}

/// Apply one `PagevecOp` to `shard`. Returns `false` if storage needs growth.
#[inline]
fn apply_op_locked(
    shard: &mut DynamicLruShard,
    static_nodes: &mut [LruNode],
    static_buckets: &mut [u32],
    op: PagevecOp,
) -> bool {
    match op {
        PagevecOp::Upsert {
            phys_aligned,
            kind,
            is_huge_2m,
            active_hint,
            referenced,
        } => shard.try_upsert_page(
            static_nodes,
            static_buckets,
            phys_aligned,
            kind,
            is_huge_2m,
            active_hint,
            referenced,
        ),
        PagevecOp::AddNew {
            phys_aligned,
            kind,
            active_hint,
            referenced,
        } => shard.try_add_new_page(
            static_nodes,
            static_buckets,
            phys_aligned,
            kind,
            active_hint,
            referenced,
        ),
        PagevecOp::Remove { phys_aligned } => {
            let _ = shard.remove_page(static_nodes, static_buckets, phys_aligned);
            true
        }
    }
}

/// Flush a slice of operations targeting a single NUMA shard, performing any
/// chunk or hash-bucket growth strictly outside the shard spinlock.
fn flush_ops_for_shard(shard_id: usize, ops: &[PagevecOp]) {
    if ops.is_empty() {
        return;
    }
    let mut next_idx = 0usize;
    let mut growth_failed = false;

    let mut pending_chunk: Option<Box<[LruNode; LRU_CHUNK_LEN]>> = None;
    let mut pending_buckets: Option<Box<[u32]>> = None;

    loop {
        let mut need_chunk = false;
        let mut need_buckets_len = 0usize;
        let mut drop_chunk: Option<Box<[LruNode; LRU_CHUNK_LEN]>> = None;
        let mut drop_buckets: Option<Box<[u32]>> = None;

        with_lru_shard(shard_id, |shard, static_nodes, static_buckets| {
            shard.ensure_init(static_nodes, static_buckets);
            if let Some(chunk) = pending_chunk.take() {
                drop_chunk = shard.attach_chunk(static_nodes.len(), chunk);
            }
            if let Some(buckets) = pending_buckets.take() {
                drop_buckets = shard.install_buckets(static_nodes, static_buckets, buckets);
            }

            while next_idx < ops.len() {
                if apply_op_locked(shard, static_nodes, static_buckets, ops[next_idx]) {
                    next_idx += 1;
                } else if !growth_failed && heap_ready_for_lru_growth() {
                    if shard.free_head == LRU_NONE && shard.can_grow_chunks() {
                        need_chunk = true;
                    }
                    need_buckets_len = shard.desired_buckets_len(static_buckets);
                    if !need_chunk && need_buckets_len == 0 {
                        // Max chunk capacity reached: preserve cold `inactive_tail`
                        // rather than dropping cold swap candidates.
                        next_idx += 1;
                    } else {
                        break;
                    }
                } else {
                    // Allocation unavailable (early boot or true OOM): preserve
                    // existing cold `inactive_tail` candidates intact.
                    next_idx += 1;
                }
            }

            if next_idx >= ops.len() && !growth_failed && heap_ready_for_lru_growth() {
                need_buckets_len = shard.desired_buckets_len(static_buckets);
            }
        });

        drop(drop_chunk);
        drop(drop_buckets);

        if !need_chunk && need_buckets_len == 0 {
            break;
        }

        if need_chunk {
            pending_chunk = try_alloc_lru_chunk();
            if pending_chunk.is_none() {
                growth_failed = true;
            }
        }
        if need_buckets_len > 0 {
            pending_buckets = try_alloc_lru_buckets(need_buckets_len);
            if pending_buckets.is_none() && !need_chunk {
                break;
            }
        }
        if pending_chunk.is_none() && pending_buckets.is_none() {
            if next_idx >= ops.len() {
                break;
            }
            // Retry with `growth_failed = true` to finish any remaining ops
            // (e.g., removals or updates to already-tracked pages) without
            // dropping cold pages.
        }
    }
}

/// Flush a stack-copied pagevec batch grouped by NUMA shard (1 list lock per
/// touched NUMA node; 1 single lock on single-node systems).
fn flush_pagevec_ops(ops: &[PagevecOp]) {
    if ops.is_empty() {
        return;
    }
    if active_lru_shard_count() == 1 {
        flush_ops_for_shard(0, ops);
        return;
    }
    let mut shard_mask: u32 = 0;
    let mut op_shards = [0u8; LRU_PAGEVEC_CAP];
    for (i, op) in ops.iter().enumerate() {
        let s = shard_for_phys(op.phys_aligned());
        op_shards[i] = s as u8;
        shard_mask |= 1u32 << s;
    }
    if shard_mask.count_ones() == 1 {
        flush_ops_for_shard(shard_mask.trailing_zeros() as usize, ops);
        return;
    }
    let mut mask = shard_mask;
    while mask != 0 {
        let s = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let mut grouped = [PagevecOp::empty(); LRU_PAGEVEC_CAP];
        let mut count = 0usize;
        for (i, &op) in ops.iter().enumerate() {
            if op_shards[i] as usize == s {
                grouped[count] = op;
                count += 1;
            }
        }
        flush_ops_for_shard(s, &grouped[..count]);
    }
}

/// Drain a single CPU's pagevec into the shard LRU lists (strictly drops the
/// per-CPU pagevec lock before acquiring any shard lock).
fn drain_cpu_pagevec(cpu_id: usize) {
    let mut batch = [PagevecOp::empty(); LRU_PAGEVEC_CAP];
    let len = with_cpu_pagevec(cpu_id, |pv, slot| {
        let n = pv.len;
        if n > 0 {
            batch[..n].copy_from_slice(&pv.entries[..n]);
            pv.len = 0;
            clear_slot_pending_flags(cpu_id, slot);
        }
        n
    });
    if len > 0 {
        flush_pagevec_ops(&batch[..len]);
    }
}

/// Drain all non-empty per-CPU pagevecs (used by cold-path scanners/queries
/// such as `kswapd`, `/proc/vmstat`, and bulk THP operations).
fn drain_all_pagevecs() {
    let mut mask =
        PENDING_ADD_CPUS.load(Ordering::Acquire) | PENDING_REMOVE_CPUS.load(Ordering::Acquire);
    while mask != 0 {
        let cpu = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        drain_cpu_pagevec(cpu);
    }
}

/// Drain any CPU pagevec (excluding `skip_cpu` when `Some`) whose pending
/// bloom intersects `bloom_mask`.
#[inline]
fn drain_conflicting_pagevecs(
    skip_cpu: Option<usize>,
    bloom_mask: u64,
    check_adds: bool,
    check_removes: bool,
) {
    let mut mask = 0u64;
    if check_adds {
        mask |= PENDING_ADD_CPUS.load(Ordering::Acquire);
    }
    if check_removes {
        mask |= PENDING_REMOVE_CPUS.load(Ordering::Acquire);
    }
    if let Some(cpu) = skip_cpu {
        mask &= !(1u64 << cpu);
    }
    while mask != 0 {
        let cpu = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let slot = &PER_CPU_PAGEVECS[cpu];
        let hit = (check_adds && (slot.add_bloom.load(Ordering::Acquire) & bloom_mask) != 0)
            || (check_removes && (slot.remove_bloom.load(Ordering::Acquire) & bloom_mask) != 0);
        if hit {
            drain_cpu_pagevec(cpu);
        }
    }
}

#[inline]
fn enqueue_pagevec_op(cpu_id: usize, op: PagevecOp, is_remove: bool) {
    let phys_aligned = op.phys_aligned();
    let bbit = pagevec_bloom_bit(phys_aligned);
    let mut flush_batch = [PagevecOp::empty(); LRU_PAGEVEC_CAP];
    let flush_len = with_cpu_pagevec(cpu_id, |pv, slot| {
        if let Some(existing_idx) = pv.find_idx(phys_aligned) {
            pv.entries[existing_idx] = op;
        } else {
            pv.entries[pv.len] = op;
            pv.len += 1;
        }
        if is_remove {
            slot.remove_bloom.fetch_or(bbit, Ordering::Release);
            let cpu_bit = 1u64 << cpu_id;
            if (PENDING_REMOVE_CPUS.load(Ordering::Relaxed) & cpu_bit) == 0 {
                PENDING_REMOVE_CPUS.fetch_or(cpu_bit, Ordering::Release);
            }
        } else {
            slot.add_bloom.fetch_or(bbit, Ordering::Release);
            let cpu_bit = 1u64 << cpu_id;
            if (PENDING_ADD_CPUS.load(Ordering::Relaxed) & cpu_bit) == 0 {
                PENDING_ADD_CPUS.fetch_or(cpu_bit, Ordering::Release);
            }
        }
        if pv.len >= LRU_PAGEVEC_CAP {
            let n = pv.len;
            flush_batch[..n].copy_from_slice(&pv.entries[..n]);
            pv.len = 0;
            clear_slot_pending_flags(cpu_id, slot);
            n
        } else {
            0
        }
    });
    if flush_len > 0 {
        flush_pagevec_ops(&flush_batch[..flush_len]);
    }
}

#[inline]
fn apply_mark_accessed_in_local_pagevec(cpu_id: usize, phys_aligned: u64) -> Option<bool> {
    with_cpu_pagevec(cpu_id, |pv, _| {
        let idx = pv.find_idx_or_huge_head(phys_aligned)?;
        match &mut pv.entries[idx] {
            PagevecOp::Upsert {
                active_hint,
                referenced,
                ..
            }
            | PagevecOp::AddNew {
                active_hint,
                referenced,
                ..
            } => {
                if *active_hint {
                    *referenced = true;
                } else if *referenced {
                    *referenced = false;
                    *active_hint = true;
                } else {
                    *referenced = true;
                }
                Some(true)
            }
            PagevecOp::Remove { .. } => Some(false),
        }
    })
}

#[inline]
fn try_apply_mark_accessed_in_local_pagevec(cpu_id: usize, phys_aligned: u64) -> Option<bool> {
    try_with_cpu_pagevec(cpu_id, |pv, _| {
        let idx = pv.find_idx_or_huge_head(phys_aligned)?;
        match &mut pv.entries[idx] {
            PagevecOp::Upsert {
                active_hint,
                referenced,
                ..
            }
            | PagevecOp::AddNew {
                active_hint,
                referenced,
                ..
            } => {
                if *active_hint {
                    *referenced = true;
                } else if *referenced {
                    *referenced = false;
                    *active_hint = true;
                } else {
                    *referenced = true;
                }
                Some(true)
            }
            PagevecOp::Remove { .. } => Some(false),
        }
    })
    .flatten()
}

/// Track a newly cached/faulted physical frame in the global 2-list LRU
/// (nonblocking per-CPU pagevec batching; skips cleanly on transient contention).
pub fn lru_track_page(phys_addr: u64, kind: LruPageKind) {
    let phys_aligned = phys_addr & !0xfff;
    let cpu_id = current_lru_cpu_id();
    let bbit = pagevec_bloom_bit(phys_aligned);
    let mut flush_batch = [PagevecOp::empty(); LRU_PAGEVEC_CAP];
    let flush_len = try_with_cpu_pagevec(cpu_id, |pv, slot| {
        let op = PagevecOp::AddNew {
            phys_aligned,
            kind,
            active_hint: false,
            referenced: false,
        };
        if let Some(existing_idx) = pv.find_idx(phys_aligned) {
            pv.entries[existing_idx] = op;
        } else {
            pv.entries[pv.len] = op;
            pv.len += 1;
        }
        slot.add_bloom.fetch_or(bbit, Ordering::Release);
        let cpu_bit = 1u64 << cpu_id;
        if (PENDING_ADD_CPUS.load(Ordering::Relaxed) & cpu_bit) == 0 {
            PENDING_ADD_CPUS.fetch_or(cpu_bit, Ordering::Release);
        }
        if pv.len >= LRU_PAGEVEC_CAP {
            let n = pv.len;
            flush_batch[..n].copy_from_slice(&pv.entries[..n]);
            pv.len = 0;
            clear_slot_pending_flags(cpu_id, slot);
            n
        } else {
            0
        }
    })
    .unwrap_or(0);
    if flush_len > 0 {
        flush_pagevec_ops(&flush_batch[..flush_len]);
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
    if credit_pages > 0 {
        TOTAL_RESIDENT_ANON.fetch_add(credit_pages, Ordering::Relaxed);
    }
    let phys_aligned = phys_addr & !0xfff;
    let cpu_id = current_lru_cpu_id();
    // Preserve linearizability if another CPU recently queued a Remove for
    // this exact recycled frame before flushing.
    drain_conflicting_pagevecs(Some(cpu_id), pagevec_bloom_bit(phys_aligned), false, true);
    enqueue_pagevec_op(
        cpu_id,
        PagevecOp::Upsert {
            phys_aligned,
            kind: LruPageKind::Anon,
            is_huge_2m,
            active_hint,
            referenced: false,
        },
        false,
    );
}

/// Synchronously debit `debit_pages` from `TOTAL_RESIDENT_ANON` and batch-queue
/// removal of `phys_addr` in the current CPU's LRU pagevec.
pub(crate) fn lru_anon_account_remove_sync(phys_addr: u64, debit_pages: usize) {
    atomic_sub_saturating(&TOTAL_RESIDENT_ANON, debit_pages);
    let phys_aligned = phys_addr & !0xfff;
    let cpu_id = current_lru_cpu_id();
    // Preserve linearizability if another CPU recently queued an Add for this
    // frame before flushing.
    drain_conflicting_pagevecs(Some(cpu_id), pagevec_bloom_bit(phys_aligned), true, false);
    enqueue_pagevec_op(cpu_id, PagevecOp::Remove { phys_aligned }, true);
}

/// Synchronously apply a batch of 4 KiB anonymous subpage LRU additions and
/// removals under a single NUMA shard lock acquisition per touched node.
pub(crate) fn lru_anon_account_batch_sync(
    add_phys: &[u64],
    remove_phys: &[u64],
    active_hint: bool,
) {
    if add_phys.is_empty() && remove_phys.is_empty() {
        return;
    }
    if !add_phys.is_empty() {
        TOTAL_RESIDENT_ANON.fetch_add(add_phys.len(), Ordering::Relaxed);
    }
    if !remove_phys.is_empty() {
        atomic_sub_saturating(&TOTAL_RESIDENT_ANON, remove_phys.len());
    }
    // Bulk THP split / fork batch: flush pending per-CPU pagevecs first so
    // ordering between queued single-page ops and this bulk update is exact.
    drain_all_pagevecs();

    if active_lru_shard_count() == 1 {
        let mut ops = [PagevecOp::empty(); LRU_PAGEVEC_CAP];
        let mut i = 0usize;
        while i < add_phys.len() {
            let chunk = (add_phys.len() - i).min(LRU_PAGEVEC_CAP);
            for j in 0..chunk {
                ops[j] = PagevecOp::Upsert {
                    phys_aligned: add_phys[i + j] & !0xfff,
                    kind: LruPageKind::Anon,
                    is_huge_2m: false,
                    active_hint,
                    referenced: false,
                };
            }
            flush_ops_for_shard(0, &ops[..chunk]);
            i += chunk;
        }
        let mut j = 0usize;
        while j < remove_phys.len() {
            let chunk = (remove_phys.len() - j).min(LRU_PAGEVEC_CAP);
            for k in 0..chunk {
                ops[k] = PagevecOp::Remove {
                    phys_aligned: remove_phys[j + k] & !0xfff,
                };
            }
            flush_ops_for_shard(0, &ops[..chunk]);
            j += chunk;
        }
        return;
    }

    // Multi-NUMA batch path: feed chunks through `flush_pagevec_ops`.
    let mut ops = [PagevecOp::empty(); LRU_PAGEVEC_CAP];
    let mut i = 0usize;
    while i < add_phys.len() {
        let chunk = (add_phys.len() - i).min(LRU_PAGEVEC_CAP);
        for j in 0..chunk {
            ops[j] = PagevecOp::Upsert {
                phys_aligned: add_phys[i + j] & !0xfff,
                kind: LruPageKind::Anon,
                is_huge_2m: false,
                active_hint,
                referenced: false,
            };
        }
        flush_pagevec_ops(&ops[..chunk]);
        i += chunk;
    }
    let mut j = 0usize;
    while j < remove_phys.len() {
        let chunk = (remove_phys.len() - j).min(LRU_PAGEVEC_CAP);
        for k in 0..chunk {
            ops[k] = PagevecOp::Remove {
                phys_aligned: remove_phys[j + k] & !0xfff,
            };
        }
        flush_pagevec_ops(&ops[..chunk]);
        j += chunk;
    }
}

/// Synchronously demote or remove a 2 MiB anonymous huge head node under the
/// NUMA shard's IRQ-safe lock when its last covering 2 MiB rmap entry disappears.
/// Debits `TOTAL_RESIDENT_ANON` by 511 (if `keep_page0_4k`) or 512 (otherwise).
/// Returns `true` if the huge node was on `LIST_ACTIVE` prior to transition.
pub(crate) fn lru_demote_huge_head_sync(base_phys: u64, keep_page0_4k: bool) -> bool {
    let debit = if keep_page0_4k {
        HUGE_2M_BASE_PAGES - 1
    } else {
        HUGE_2M_BASE_PAGES
    };
    atomic_sub_saturating(&TOTAL_RESIDENT_ANON, debit);
    let base_aligned = base_phys & !0x1f_ffff;
    drain_conflicting_pagevecs(None, pagevec_bloom_bit(base_aligned), true, true);
    let shard_id = shard_for_phys(base_aligned);
    let (was_active, needs_growth) =
        with_lru_shard(shard_id, |shard, static_nodes, static_buckets| {
            shard.demote_huge_head(static_nodes, static_buckets, base_aligned, keep_page0_4k)
        });
    if needs_growth && keep_page0_4k {
        flush_ops_for_shard(
            shard_id,
            &[PagevecOp::Upsert {
                phys_aligned: base_aligned,
                kind: LruPageKind::Anon,
                is_huge_2m: false,
                active_hint: false,
                referenced: false,
            }],
        );
    }
    was_active
}

/// Record an access to `phys_addr` in the global 2-list LRU (second-chance promotion).
pub fn lru_mark_accessed(phys_addr: u64) -> bool {
    let phys_aligned = phys_addr & !0xfff;
    let cpu_id = current_lru_cpu_id();
    if let Some(hit) = try_apply_mark_accessed_in_local_pagevec(cpu_id, phys_aligned) {
        return hit;
    }
    let shard_id = shard_for_phys(phys_aligned);
    try_with_lru_shard(shard_id, |shard, static_nodes, static_buckets| {
        shard.mark_accessed(static_nodes, static_buckets, phys_aligned)
    })
    .unwrap_or(false)
}

/// Synchronously record an access to `phys_addr` under the IRQ-safe leaf lock
/// (used from rmap transitions serialized under `RmapShard`).
pub(crate) fn lru_mark_accessed_sync(phys_addr: u64) -> bool {
    let phys_aligned = phys_addr & !0xfff;
    let cpu_id = current_lru_cpu_id();
    if let Some(hit) = apply_mark_accessed_in_local_pagevec(cpu_id, phys_aligned) {
        return hit;
    }
    drain_conflicting_pagevecs(Some(cpu_id), pagevec_bloom_mask(phys_aligned), true, true);
    let shard_id = shard_for_phys(phys_aligned);
    with_lru_shard(shard_id, |shard, static_nodes, static_buckets| {
        shard.mark_accessed(static_nodes, static_buckets, phys_aligned)
    })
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

/// Remove `phys_addr` from the global 2-list LRU when freed or evicted.
/// Uses the IRQ-safe leaf lock so freed frames never leave stale entries.
pub fn lru_untrack_page(phys_addr: u64) -> bool {
    let phys_aligned = phys_addr & !0xfff;
    drain_conflicting_pagevecs(None, pagevec_bloom_bit(phys_aligned), true, true);
    let shard_id = shard_for_phys(phys_aligned);
    with_lru_shard(shard_id, |shard, static_nodes, static_buckets| {
        shard.remove_page(static_nodes, static_buckets, phys_aligned)
    })
}

/// Age up to `nr_to_scan` pages from the global Active list into Inactive,
/// returning `(scanned, demoted)` so callers can include anonymous aging in
/// per-round scan budgets and `pgscan_*` counters.
pub fn lru_age_active_counted(nr_to_scan: usize) -> (usize, usize) {
    if nr_to_scan == 0 {
        return (0, 0);
    }
    drain_all_pagevecs();
    let shards = active_lru_shard_count();
    let start = if shards > 1 {
        // lint-fetch-add: allow (round-robin shard scan cursor)
        SCAN_SHARD_CURSOR.fetch_add(1, Ordering::Relaxed) % shards
    } else {
        0
    };
    let mut remaining = nr_to_scan;
    let mut total_scanned = 0usize;
    let mut total_demoted = 0usize;
    for offset in 0..shards {
        if remaining == 0 {
            break;
        }
        let s = (start + offset) % shards;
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

/// Return current `(active_anon, inactive_anon)` base-page counts across all
/// NUMA LRU shards.
pub fn active_inactive_anon_counts() -> (usize, usize) {
    drain_all_pagevecs();
    let shards = active_lru_shard_count();
    let mut active_anon = 0usize;
    let mut inactive_anon = 0usize;
    for s in 0..shards {
        let (aa, ia) = with_lru_shard(s, |shard, _, _| (shard.active_anon, shard.inactive_anon));
        active_anon = active_anon.saturating_add(aa);
        inactive_anon = inactive_anon.saturating_add(ia);
    }
    let tracked = active_anon.saturating_add(inactive_anon);
    let total_res = TOTAL_RESIDENT_ANON.load(Ordering::Relaxed);
    let spilled = total_res.saturating_sub(tracked);
    (active_anon, inactive_anon.saturating_add(spilled))
}

/// Return current `(active_nodes, inactive_nodes)` tracked across all NUMA LRU
/// shards (1 node per tracked 4 KiB or 2 MiB entry, excluding untracked overflow).
/// Used by `kswapd` to size bounded no-progress sweeps in scannable node units.
pub fn active_inactive_tracked_node_counts() -> (usize, usize) {
    drain_all_pagevecs();
    let shards = active_lru_shard_count();
    let mut active = 0usize;
    let mut inactive = 0usize;
    for s in 0..shards {
        let (a, i) = with_lru_shard(s, |shard, _, _| (shard.active_nodes, shard.inactive_nodes));
        active = active.saturating_add(a);
        inactive = inactive.saturating_add(i);
    }
    (active, inactive)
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
        };
    }
    drain_all_pagevecs();
    let shards = active_lru_shard_count();
    let start = if shards > 1 {
        // lint-fetch-add: allow (round-robin shard scan cursor)
        SCAN_SHARD_CURSOR.fetch_add(1, Ordering::Relaxed) % shards
    } else {
        0
    };
    let mut remaining_budget = scan_budget;
    let mut collected = 0usize;
    let mut total_scanned = 0usize;
    let mut total_promoted = 0usize;
    let mut all_exhausted = true;
    for offset in 0..shards {
        if remaining_budget == 0 || collected >= out.len() {
            break;
        }
        let s = (start + offset) % shards;
        match try_with_lru_shard(s, |shard, static_nodes, _| {
            shard.scan_inactive_anon_candidates(
                static_nodes,
                remaining_budget,
                &mut out[collected..],
            )
        }) {
            Some(res) => {
                collected += res.candidates;
                total_scanned = total_scanned.saturating_add(res.scanned);
                total_promoted = total_promoted.saturating_add(res.promoted);
                remaining_budget = remaining_budget.saturating_sub(res.scanned);
                if !res.exhausted {
                    all_exhausted = false;
                }
            }
            None => {
                all_exhausted = false;
            }
        }
    }
    InactiveAnonScan {
        candidates: collected,
        scanned: total_scanned,
        promoted: total_promoted,
        exhausted: all_exhausted && remaining_budget > 0,
    }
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
    /// Total cache entries scanned across active aging and eviction passes.
    pub scanned_pages: usize,
    /// `true` if a second pass breached soft `memory.low` protection (still honoring `memory.min`).
    pub breached_low_protection: bool,
    /// `true` if page-cache lock contention cut a nonblocking scan short.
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

    PGSCAN_DIRECT.fetch_add(scanned as u64, Ordering::Relaxed);
    PGSTEAL_DIRECT.fetch_add(lru_stolen as u64, Ordering::Relaxed);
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
mod tests {
    use super::*;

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

    #[cfg(feature = "host_harness")]
    static GLOBAL_LRU_TEST_LOCK: Mutex<()> = Mutex::new(());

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
