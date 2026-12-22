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

    /// Transition a 2 MiB huge head node when its last covering 2 MiB anon
    /// mapping is removed or split:
    /// - If `keep_page0_4k` is `true`, shrinks its weight from 512 to 1 in place
    ///   while preserving its Active/Inactive list placement.
    /// - Otherwise removes the head node completely.
    /// Returns `true` if the huge head was on `LIST_ACTIVE` prior to transition.
    fn demote_huge_head(
        &mut self,
        nodes: &mut [LruNode],
        buckets: &mut [u32],
        base_phys: u64,
        keep_page0_4k: bool,
    ) -> bool {
        let debit = if keep_page0_4k {
            HUGE_2M_BASE_PAGES - 1
        } else {
            HUGE_2M_BASE_PAGES
        };
        self.total_resident_anon = self.total_resident_anon.saturating_sub(debit);
        let base_aligned = base_phys & !0x1f_ffff;
        let Some(idx) = self.hash_find(nodes, buckets, base_aligned) else {
            if keep_page0_4k {
                self.ensure_init(nodes, buckets);
                self.insert_fresh_node(
                    nodes,
                    buckets,
                    base_aligned,
                    LruPageKind::Anon,
                    false,
                    LIST_INACTIVE,
                );
            }
            return false;
        };
        let cur = nodes[idx as usize];
        let was_active = cur.list == LIST_ACTIVE;
        if keep_page0_4k {
            if cur.is_huge_2m || cur.kind != LruPageKind::Anon {
                let prev_list = cur.list;
                let prev_ref = cur.referenced;
                self.list_unlink(nodes, idx);
                nodes[idx as usize].kind = LruPageKind::Anon;
                nodes[idx as usize].is_huge_2m = false;
                nodes[idx as usize].referenced = prev_ref;
                self.list_push_front(nodes, idx, prev_list);
            }
        } else {
            self.free_slot(nodes, buckets, idx);
        }
        was_active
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

/// Fixed-capacity `.bss` global LRU backing `/proc/vmstat` and `kswapd` aging
/// with zero heap allocation (16,384 pages = 64 MiB tracked directly).
const GLOBAL_LRU_CAPACITY: usize = 16_384;
const GLOBAL_LRU_BUCKETS: usize = 16_384;

struct StaticGlobalLru {
    core: LruCore,
    nodes: [LruNode; GLOBAL_LRU_CAPACITY],
    buckets: [u32; GLOBAL_LRU_BUCKETS],
}

impl StaticGlobalLru {
    const fn new() -> Self {
        Self {
            core: LruCore::new(),
            nodes: [LruNode::zeroed(); GLOBAL_LRU_CAPACITY],
            buckets: [0; GLOBAL_LRU_BUCKETS],
        }
    }
}

static GLOBAL_LRU: Mutex<StaticGlobalLru> = Mutex::new(StaticGlobalLru::new());

#[inline]
fn with_global_lru<R>(f: impl FnOnce(&mut StaticGlobalLru) -> R) -> R {
    #[cfg(feature = "host_harness")]
    {
        let mut guard = GLOBAL_LRU.lock();
        f(&mut guard)
    }
    #[cfg(not(feature = "host_harness"))]
    {
        x86_64::instructions::interrupts::without_interrupts(|| {
            let mut guard = GLOBAL_LRU.lock();
            f(&mut guard)
        })
    }
}

#[inline]
fn try_with_global_lru<R>(f: impl FnOnce(&mut StaticGlobalLru) -> R) -> Option<R> {
    #[cfg(feature = "host_harness")]
    {
        let mut guard = GLOBAL_LRU.try_lock()?;
        Some(f(&mut guard))
    }
    #[cfg(not(feature = "host_harness"))]
    {
        x86_64::instructions::interrupts::without_interrupts(|| {
            let mut guard = GLOBAL_LRU.try_lock()?;
            Some(f(&mut guard))
        })
    }
}

/// Track a newly cached/faulted physical frame in the global 2-list LRU
/// (nonblocking leaf lock; skips cleanly on transient contention).
pub fn lru_track_page(phys_addr: u64, kind: LruPageKind) {
    let _ = try_with_global_lru(|g| {
        g.core
            .add_new_page(&mut g.nodes, &mut g.buckets, phys_addr, kind);
    });
}

/// Synchronously account and track an anonymous physical frame (4 KiB or 2 MiB
/// huge page) in `GLOBAL_LRU` under the IRQ-safe leaf lock. `credit_pages` is
/// added to `total_resident_anon` so residency totals remain exact even if older
/// tracking nodes spill out of the bounded `.bss` table.
pub(crate) fn lru_anon_account_add_sync(
    phys_addr: u64,
    is_huge_2m: bool,
    active_hint: bool,
    credit_pages: usize,
) {
    with_global_lru(|g| {
        g.core.total_resident_anon = g.core.total_resident_anon.saturating_add(credit_pages);
        g.core.upsert_page(
            &mut g.nodes,
            &mut g.buckets,
            phys_addr,
            LruPageKind::Anon,
            is_huge_2m,
            active_hint,
        );
    });
}

/// Synchronously debit `debit_pages` from `total_resident_anon` and remove
/// `phys_addr` from `GLOBAL_LRU` if still present in the tracking table.
pub(crate) fn lru_anon_account_remove_sync(phys_addr: u64, debit_pages: usize) {
    with_global_lru(|g| {
        g.core.total_resident_anon = g.core.total_resident_anon.saturating_sub(debit_pages);
        let _ = g.core.remove_page(&mut g.nodes, &mut g.buckets, phys_addr);
    });
}

/// Synchronously apply a batch of 4 KiB anonymous subpage LRU additions and
/// removals under a single `GLOBAL_LRU` lock acquisition (used by batched THP
/// 2 MiB splits and subpage reconciliation to avoid ~1,000 lock round-trips).
pub(crate) fn lru_anon_account_batch_sync(
    add_phys: &[u64],
    remove_phys: &[u64],
    active_hint: bool,
) {
    if add_phys.is_empty() && remove_phys.is_empty() {
        return;
    }
    with_global_lru(|g| {
        if !add_phys.is_empty() {
            g.core.total_resident_anon = g.core.total_resident_anon.saturating_add(add_phys.len());
            for &phys_addr in add_phys {
                g.core.upsert_page(
                    &mut g.nodes,
                    &mut g.buckets,
                    phys_addr,
                    LruPageKind::Anon,
                    false,
                    active_hint,
                );
            }
        }
        if !remove_phys.is_empty() {
            g.core.total_resident_anon =
                g.core.total_resident_anon.saturating_sub(remove_phys.len());
            for &phys_addr in remove_phys {
                let _ = g.core.remove_page(&mut g.nodes, &mut g.buckets, phys_addr);
            }
        }
    });
}

/// Synchronously demote or remove a 2 MiB anonymous huge head node under the
/// IRQ-safe leaf lock when its last covering 2 MiB rmap entry disappears.
/// Debits `total_resident_anon` by 511 (if `keep_page0_4k`) or 512 (otherwise).
/// Returns `true` if the huge node was on `LIST_ACTIVE` prior to transition.
pub(crate) fn lru_demote_huge_head_sync(base_phys: u64, keep_page0_4k: bool) -> bool {
    with_global_lru(|g| {
        g.core
            .demote_huge_head(&mut g.nodes, &mut g.buckets, base_phys, keep_page0_4k)
    })
}

/// Record an access to `phys_addr` in the global 2-list LRU (second-chance promotion).
pub fn lru_mark_accessed(phys_addr: u64) -> bool {
    try_with_global_lru(|g| g.core.mark_accessed(&mut g.nodes, &g.buckets, phys_addr))
        .unwrap_or(false)
}

/// Synchronously record an access to `phys_addr` under the IRQ-safe leaf lock
/// (used from rmap transitions serialized under `RmapShard`).
pub(crate) fn lru_mark_accessed_sync(phys_addr: u64) -> bool {
    with_global_lru(|g| g.core.mark_accessed(&mut g.nodes, &g.buckets, phys_addr))
}

#[cfg(test)]
pub(crate) fn lru_anon_pages_in_range(start_phys: u64, pages: usize) -> (usize, usize) {
    with_global_lru(|g| {
        let mut active = 0usize;
        let mut inactive = 0usize;
        let base = start_phys & !0xfff;
        for i in 0..pages {
            let p = base + (i as u64) * 4096;
            if let Some(idx) = g.core.hash_find(&g.nodes, &g.buckets, p) {
                let node = g.nodes[idx as usize];
                if node.kind == LruPageKind::Anon {
                    match node.list {
                        LIST_ACTIVE => active += node.page_weight(),
                        LIST_INACTIVE => inactive += node.page_weight(),
                        _ => {}
                    }
                }
            }
        }
        (active, inactive)
    })
}

/// Remove `phys_addr` from the global 2-list LRU when freed or evicted.
/// Uses the IRQ-safe leaf lock so freed frames never leave stale entries.
pub fn lru_untrack_page(phys_addr: u64) -> bool {
    with_global_lru(|g| g.core.remove_page(&mut g.nodes, &mut g.buckets, phys_addr))
}

/// Age up to `nr_to_scan` pages from the global Active list into Inactive,
/// returning `(scanned, demoted)` so callers can include anonymous aging in
/// per-round scan budgets and `pgscan_*` counters.
pub fn lru_age_active_counted(nr_to_scan: usize) -> (usize, usize) {
    try_with_global_lru(|g| g.core.shrink_active_list_counted(&mut g.nodes, nr_to_scan))
        .unwrap_or((0, 0))
}

/// Age up to `nr_to_scan` pages from the global Active list into Inactive
/// (invoked by `kswapd` during background reclaim cycles).
pub fn lru_age_active(nr_to_scan: usize) -> usize {
    lru_age_active_counted(nr_to_scan).1
}

/// Return current `(active_anon, inactive_anon)` base-page counts from `GLOBAL_LRU`.
pub fn active_inactive_anon_counts() -> (usize, usize) {
    let (aa, ia, _, _) = with_global_lru(|g| g.core.counts_by_kind());
    (aa, ia)
}

/// Return current `(active_nodes, inactive_nodes)` tracked in `GLOBAL_LRU`
/// (1 node per tracked 4 KiB or 2 MiB entry, excluding untracked overflow).
/// Used by `kswapd` to size bounded no-progress sweeps in scannable node units.
pub fn active_inactive_tracked_node_counts() -> (usize, usize) {
    with_global_lru(|g| (g.core.active_nodes, g.core.inactive_nodes))
}

/// Scan up to `scan_budget` nodes from the global `InactiveAnon` tail for cold
/// 4 KiB swap-out candidates (nonblocking leaf lock; skips cleanly on transient
/// contention).
pub fn lru_scan_inactive_anon_candidates(scan_budget: usize, out: &mut [u64]) -> InactiveAnonScan {
    try_with_global_lru(|g| {
        g.core
            .scan_inactive_anon_candidates(&mut g.nodes, scan_budget, out)
    })
    .unwrap_or(InactiveAnonScan {
        candidates: 0,
        scanned: 0,
        promoted: 0,
        exhausted: false,
    })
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
    let (aa, ia, _, _) = with_global_lru(|g| g.core.counts_by_kind());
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
}
