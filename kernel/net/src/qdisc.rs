// SPDX-License-Identifier: MIT
//! Linux `sch_fq`-style Fair Queueing (FQ) + Earliest Departure Time (EDT) pacing qdisc.
//!
//! Provides per-flow DRR (Deficit Round-Robin) fair queueing with bounded new-flow
//! priority and nanosecond EDT pacing driven by TCP BBR / CUBIC `pacing_rate_bps`.
//! All internal queues use bounded, fallible heap-admitted containers so traffic
//! bursts or memory pressure degrade cleanly via tail drops and statistics.

use crate::admitted::WirePacket;
use crate::ipv4::Ipv4Addr;
use spin::{Mutex, Once};

/// Maximum concurrent active flow buckets per FQ qdisc instance.
pub const FQ_MAX_FLOWS: usize = 1024;
/// Maximum concurrent active flow buckets for a single non-root namespace.
pub const FQ_MAX_FLOWS_PER_NS: usize = FQ_MAX_FLOWS / 4; // 256
/// Flow buckets reserved for the root namespace (`net_ns_id == 0`).
pub const FQ_ROOT_RESERVE_FLOWS: usize = FQ_MAX_FLOWS / 4; // 256
/// Default maximum queued packets per individual flow.
pub const FQ_DEFAULT_FLOW_PLIMIT: usize = 64;
/// Default global maximum queued packets across all flows in one qdisc.
pub const FQ_DEFAULT_PLIMIT: usize = 4096;
/// Maximum queued packets for a single non-root namespace (1/4 of default plimit).
pub const FQ_MAX_PACKETS_PER_NS: usize = FQ_DEFAULT_PLIMIT / 4; // 1024
/// Global packet slots reserved for the root namespace (`net_ns_id == 0`).
pub const FQ_ROOT_RESERVE_PACKETS: usize = FQ_DEFAULT_PLIMIT / 4; // 1024
/// Default DRR byte quantum per flow round (matches Linux `sch_fq` 2 * 1514).
pub const FQ_DEFAULT_QUANTUM: u32 = 3028;
/// Default initial credit granted to newly active flows (Linux `initial_quantum`).
pub const FQ_DEFAULT_INITIAL_QUANTUM: u32 = 10 * 1514;
/// Default maximum EDT horizon in nanoseconds (10 seconds, matching Linux `sch_fq`).
pub const FQ_DEFAULT_HORIZON_NS: u64 = 10_000_000_000;

/// Configuration parameters for [`FqPacingQdisc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FqConfig {
    pub plimit: usize,
    pub flow_plimit: usize,
    pub quantum: u32,
    pub initial_quantum: u32,
    pub horizon_ns: u64,
    pub max_rate_bps: u64,
}

impl Default for FqConfig {
    fn default() -> Self {
        Self {
            plimit: FQ_DEFAULT_PLIMIT,
            flow_plimit: FQ_DEFAULT_FLOW_PLIMIT,
            quantum: FQ_DEFAULT_QUANTUM,
            initial_quantum: FQ_DEFAULT_INITIAL_QUANTUM,
            horizon_ns: FQ_DEFAULT_HORIZON_NS,
            max_rate_bps: 0, // 0 = unlimited (honor per-flow BBR/CUBIC pacing_rate_bps)
        }
    }
}

/// Errors returned when [`FqPacingQdisc::enqueue`] drops a packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FqEnqueueError {
    /// Global packet limit reached.
    GlobalLimit,
    /// Per-flow packet limit reached.
    FlowLimit,
    /// Active flow table full (`FQ_MAX_FLOWS`).
    FlowTableFull,
    /// Computed departure time exceeds `horizon_ns` or representable EDT range.
    HorizonExceeded,
    /// Heap admission failure while growing flow queue.
    NoMemory,
}

/// Snapshot of FQ qdisc operational counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FqStats {
    pub enqueued: u64,
    pub dequeued: u64,
    pub throttled: u64,
    pub drops_limit: u64,
    pub drops_flow_limit: u64,
    pub drops_horizon: u64,
    pub drops_nomem: u64,
    pub active_flows: usize,
    pub queued_packets: usize,
}

/// One queued packet stamped with its Earliest Departure Time (EDT).
#[derive(Debug)]
pub struct FqPacket<T> {
    pub edt_ns: u64,
    pub pkt_len: u32,
    pub payload: T,
}

/// Dequeued packet metadata returned by [`FqPacingQdisc::dequeue`].
#[derive(Debug)]
pub struct FqDequeueItem<T> {
    pub flow_hash: u64,
    pub edt_ns: u64,
    pub pkt_len: u32,
    pub payload: T,
}

const LIST_NONE: u32 = u32::MAX;
const HASH_NONE: u32 = 0;

/// Number of hash buckets for expected O(1) `(net_ns_id, flow_hash)` lookup (power of two).
const FQ_FLOW_HASH_BUCKETS: usize = 1024;
/// Number of hash buckets for expected O(1) `net_ns_id` lookup (power of two).
const FQ_NS_HASH_BUCKETS: usize = 128;

/// Maximum consecutive `new_active` dequeues while runnable `old_active` flows
/// are waiting (deliberate local fairness extension preventing old-flow starvation).
const FQ_NEW_FLOW_BURST_LIMIT: u32 = 8;

/// Default idle-flow GC budget run after each `fq_drain_ready_tcp_v4_scoped` pass.
const FQ_DRAIN_GC_BUDGET: usize = 32;

/// Default idle-flow GC budget per network timer tick (`handle_timer_tick`).
pub const FQ_TIMER_GC_BUDGET: usize = 64;

#[inline]
const fn encode_hash_idx(slot_idx: u32) -> u32 {
    slot_idx + 1
}

#[inline]
const fn decode_hash_idx(encoded: u32) -> Option<u32> {
    if encoded == HASH_NONE {
        None
    } else {
        Some(encoded - 1)
    }
}

#[inline]
const fn hash_flow_bucket(net_ns_id: u64, flow_hash: u64) -> usize {
    let mut x = flow_hash ^ net_ns_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    (x as usize) & (FQ_FLOW_HASH_BUCKETS - 1)
}

#[inline]
const fn hash_ns_bucket(net_ns_id: u64) -> usize {
    let mut x = net_ns_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    (x as usize) & (FQ_NS_HASH_BUCKETS - 1)
}

#[derive(Debug, Clone, Copy)]
struct ListLinks {
    prev: u32,
    next: u32,
}

impl ListLinks {
    const NONE: Self = Self {
        prev: LIST_NONE,
        next: LIST_NONE,
    };
}

#[derive(Debug, Clone, Copy)]
struct ListHead {
    head: u32,
    tail: u32,
    len: usize,
}

impl ListHead {
    const EMPTY: Self = Self {
        head: LIST_NONE,
        tail: LIST_NONE,
        len: 0,
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FlowListState {
    NewActive,
    OldActive,
    Throttled,
    Idle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeapKind {
    Ready,
    Throttled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LinkDim {
    Sched,
    NsIdle,
    NonRootIdle,
}

#[derive(Debug, Clone, Copy)]
struct NsFqState {
    net_ns_id: u64,
    packets: usize,
    flows: usize,
    idle: ListHead,
    /// Encoded (`0 = none`, `idx + 1`) doubly-linked hash chain links in `ns_buckets`.
    hash_prev: u32,
    hash_next: u32,
}

impl NsFqState {
    const fn new(net_ns_id: u64) -> Self {
        Self {
            net_ns_id,
            packets: 0,
            flows: 0,
            idle: ListHead::EMPTY,
            hash_prev: HASH_NONE,
            hash_next: HASH_NONE,
        }
    }
}

enum NsSlot {
    Occupied(NsFqState),
    Vacant { next_free: u32 },
}

#[inline]
fn ns_slot_ref(slots: &[NsSlot], idx: u32) -> Option<&NsFqState> {
    match slots.get(idx as usize) {
        Some(NsSlot::Occupied(ns)) => Some(ns),
        _ => None,
    }
}

#[inline]
fn ns_slot_mut(slots: &mut [NsSlot], idx: u32) -> Option<&mut NsFqState> {
    match slots.get_mut(idx as usize) {
        Some(NsSlot::Occupied(ns)) => Some(ns),
        _ => None,
    }
}

struct FqFlow<T> {
    net_ns_id: u64,
    ns_slot: u32,
    flow_hash: u64,
    pacing_rate_bps: u64,
    time_next_packet_ns: u64,
    credit: i64,
    is_new_flow: bool,
    list_state: FlowListState,
    /// Encoded (`0 = none`, `idx + 1`) doubly-linked hash chain links in `flow_buckets`.
    hash_prev: u32,
    hash_next: u32,
    /// Intrusive link in `new_active`, `old_active`, or `global_idle` (`NONE` when `Throttled`).
    sched_links: ListLinks,
    /// Intrusive link in `ns_slots[ns_slot].idle` (only when `Idle`).
    ns_idle_links: ListLinks,
    /// Intrusive link in `non_root_idle` (only when `Idle` and `net_ns_id != 0`).
    non_root_idle_links: ListLinks,
    /// Current position in `ready_heap` (when `NewActive`/`OldActive`) or `throttled_heap`
    /// (when `Throttled`), or `LIST_NONE` when `Idle`.
    heap_pos: u32,
    queue: mm::AdmittedDeque<FqPacket<T>>,
}

impl<T> FqFlow<T> {
    #[inline]
    fn links(&self, dim: LinkDim) -> ListLinks {
        match dim {
            LinkDim::Sched => self.sched_links,
            LinkDim::NsIdle => self.ns_idle_links,
            LinkDim::NonRootIdle => self.non_root_idle_links,
        }
    }

    #[inline]
    fn links_mut(&mut self, dim: LinkDim) -> &mut ListLinks {
        match dim {
            LinkDim::Sched => &mut self.sched_links,
            LinkDim::NsIdle => &mut self.ns_idle_links,
            LinkDim::NonRootIdle => &mut self.non_root_idle_links,
        }
    }
}

enum FqSlot<T> {
    Occupied(FqFlow<T>),
    Vacant { next_free: u32 },
}

#[inline]
fn slot_ref<T>(slots: &[FqSlot<T>], idx: u32) -> Option<&FqFlow<T>> {
    match slots.get(idx as usize) {
        Some(FqSlot::Occupied(flow)) => Some(flow),
        _ => None,
    }
}

#[inline]
fn slot_mut<T>(slots: &mut [FqSlot<T>], idx: u32) -> Option<&mut FqFlow<T>> {
    match slots.get_mut(idx as usize) {
        Some(FqSlot::Occupied(flow)) => Some(flow),
        _ => None,
    }
}

fn list_push_back<T>(slots: &mut [FqSlot<T>], list: &mut ListHead, idx: u32, dim: LinkDim) {
    let old_tail = list.tail;
    if let Some(flow) = slot_mut(slots, idx) {
        *flow.links_mut(dim) = ListLinks {
            prev: old_tail,
            next: LIST_NONE,
        };
    } else {
        return;
    }
    if old_tail != LIST_NONE {
        if let Some(tail_flow) = slot_mut(slots, old_tail) {
            tail_flow.links_mut(dim).next = idx;
        }
    } else {
        list.head = idx;
    }
    list.tail = idx;
    list.len = list.len.saturating_add(1);
}

fn list_unlink<T>(slots: &mut [FqSlot<T>], list: &mut ListHead, idx: u32, dim: LinkDim) {
    let links = match slot_ref(slots, idx) {
        Some(flow) => flow.links(dim),
        None => return,
    };
    if links.prev != LIST_NONE {
        if let Some(prev_flow) = slot_mut(slots, links.prev) {
            prev_flow.links_mut(dim).next = links.next;
        }
    } else if list.head == idx {
        list.head = links.next;
    }
    if links.next != LIST_NONE {
        if let Some(next_flow) = slot_mut(slots, links.next) {
            next_flow.links_mut(dim).prev = links.prev;
        }
    } else if list.tail == idx {
        list.tail = links.prev;
    }
    if let Some(flow) = slot_mut(slots, idx) {
        *flow.links_mut(dim) = ListLinks::NONE;
    }
    list.len = list.len.saturating_sub(1);
}

/// Linux `sch_fq`-style Fair Queueing + EDT pacing qdisc.
pub struct FqPacingQdisc<T> {
    cfg: FqConfig,
    /// Slab owning all live flow buckets (indexed by `u32`).
    slots: mm::AdmittedVec<FqSlot<T>>,
    free_head: u32,
    live_flows: usize,
    /// Intrusive expected-O(1) chained hash table mapping `(net_ns_id, flow_hash) -> slot_idx`
    /// (`0 = empty`, `idx + 1 = slot`).
    flow_buckets: [u32; FQ_FLOW_HASH_BUCKETS],
    /// Slab owning active per-namespace counters and idle-flow list heads.
    ns_slots: mm::AdmittedVec<NsSlot>,
    ns_free_head: u32,
    live_ns: usize,
    /// Intrusive expected-O(1) chained hash table mapping `net_ns_id -> ns_slot_idx`
    /// (`0 = empty`, `idx + 1 = slot`).
    ns_buckets: [u32; FQ_NS_HASH_BUCKETS],
    /// Runnable (non-empty, matured) new-flow DRR list.
    new_active: ListHead,
    /// Runnable (non-empty, matured) old-flow DRR list.
    old_active: ListHead,
    /// Consecutive `new_active` dequeues while `old_active` was non-empty.
    new_flow_streak: u32,
    /// Global list of empty (idle) flow buckets awaiting reuse or GC.
    global_idle: ListHead,
    /// Global list of non-root idle flow buckets for quota-scoped reclamation.
    non_root_idle: ListHead,
    /// Disjoint indexed binary min-heap of `(head_edt_ns, slot_idx)` for runnable flows
    /// (`NewActive` + `OldActive`).
    ready_heap: mm::AdmittedVec<(u64, u32)>,
    /// Disjoint indexed binary min-heap of `(head_edt_ns, slot_idx)` for future-paced
    /// (`Throttled`) flows.
    throttled_heap: mm::AdmittedVec<(u64, u32)>,
    total_packets: usize,
    non_root_packets: usize,
    non_root_flows: usize,
    stats: FqStats,
    #[cfg(test)]
    op_visits: usize,
    #[cfg(test)]
    fail_prepare_at: Option<u8>,
}

impl<T> FqPacingQdisc<T> {
    /// Create a new FQ pacing qdisc with the given [`FqConfig`].
    pub const fn new(cfg: FqConfig) -> Self {
        Self {
            cfg,
            slots: mm::AdmittedVec::new(mm::HeapClass::SocketPayload),
            free_head: LIST_NONE,
            live_flows: 0,
            flow_buckets: [HASH_NONE; FQ_FLOW_HASH_BUCKETS],
            ns_slots: mm::AdmittedVec::new(mm::HeapClass::SocketPayload),
            ns_free_head: LIST_NONE,
            live_ns: 0,
            ns_buckets: [HASH_NONE; FQ_NS_HASH_BUCKETS],
            new_active: ListHead::EMPTY,
            old_active: ListHead::EMPTY,
            new_flow_streak: 0,
            global_idle: ListHead::EMPTY,
            non_root_idle: ListHead::EMPTY,
            ready_heap: mm::AdmittedVec::new(mm::HeapClass::SocketPayload),
            throttled_heap: mm::AdmittedVec::new(mm::HeapClass::SocketPayload),
            total_packets: 0,
            non_root_packets: 0,
            non_root_flows: 0,
            stats: FqStats {
                enqueued: 0,
                dequeued: 0,
                throttled: 0,
                drops_limit: 0,
                drops_flow_limit: 0,
                drops_horizon: 0,
                drops_nomem: 0,
                active_flows: 0,
                queued_packets: 0,
            },
            #[cfg(test)]
            op_visits: 0,
            #[cfg(test)]
            fail_prepare_at: None,
        }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.total_packets
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.total_packets == 0
    }

    /// Total number of live flow buckets (both active and idle).
    #[inline]
    pub const fn live_flow_count(&self) -> usize {
        self.live_flows
    }

    /// Number of currently idle (empty) flow buckets awaiting reuse or GC.
    #[inline]
    pub const fn idle_flow_count(&self) -> usize {
        self.global_idle.len
    }

    #[inline]
    fn active_flow_count(&self) -> usize {
        self.ready_heap.len() + self.throttled_heap.len()
    }

    // ------------------------------------------------------------------------
    // Intrusive O(1) Flow & Namespace Hash Indices
    // ------------------------------------------------------------------------

    fn flow_lookup(&self, net_ns_id: u64, flow_hash: u64) -> Option<u32> {
        let bucket = hash_flow_bucket(net_ns_id, flow_hash);
        let mut cur = decode_hash_idx(self.flow_buckets[bucket]);
        while let Some(idx) = cur {
            let flow = slot_ref(self.slots.as_slice(), idx)?;
            if flow.net_ns_id == net_ns_id && flow.flow_hash == flow_hash {
                return Some(idx);
            }
            cur = decode_hash_idx(flow.hash_next);
        }
        None
    }

    /// Returns `true` if `(net_ns_id, flow_hash)` currently has a live (queued or
    /// cooling) flow bucket in this qdisc.
    pub(crate) fn has_live_flow(&self, net_ns_id: u64, flow_hash: u64) -> bool {
        self.flow_lookup(net_ns_id, flow_hash).is_some()
    }

    fn flow_hash_insert(&mut self, slot_idx: u32, net_ns_id: u64, flow_hash: u64) {
        let bucket = hash_flow_bucket(net_ns_id, flow_hash);
        let old_head = self.flow_buckets[bucket];
        let enc = encode_hash_idx(slot_idx);
        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_idx) {
            f.hash_prev = HASH_NONE;
            f.hash_next = old_head;
        }
        if let Some(old_idx) = decode_hash_idx(old_head) {
            if let Some(old_f) = slot_mut(self.slots.as_mut_slice(), old_idx) {
                old_f.hash_prev = enc;
            }
        }
        self.flow_buckets[bucket] = enc;
    }

    fn flow_hash_unlink(&mut self, slot_idx: u32, net_ns_id: u64, flow_hash: u64) {
        let (prev_enc, next_enc) = match slot_ref(self.slots.as_slice(), slot_idx) {
            Some(f) => (f.hash_prev, f.hash_next),
            None => return,
        };
        if let Some(prev_idx) = decode_hash_idx(prev_enc) {
            if let Some(prev_f) = slot_mut(self.slots.as_mut_slice(), prev_idx) {
                prev_f.hash_next = next_enc;
            }
        } else {
            let bucket = hash_flow_bucket(net_ns_id, flow_hash);
            if self.flow_buckets[bucket] == encode_hash_idx(slot_idx) {
                self.flow_buckets[bucket] = next_enc;
            }
        }
        if let Some(next_idx) = decode_hash_idx(next_enc) {
            if let Some(next_f) = slot_mut(self.slots.as_mut_slice(), next_idx) {
                next_f.hash_prev = prev_enc;
            }
        }
        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_idx) {
            f.hash_prev = HASH_NONE;
            f.hash_next = HASH_NONE;
        }
    }

    fn ns_lookup(&self, net_ns_id: u64) -> Option<u32> {
        let bucket = hash_ns_bucket(net_ns_id);
        let mut cur = decode_hash_idx(self.ns_buckets[bucket]);
        while let Some(idx) = cur {
            let ns = ns_slot_ref(self.ns_slots.as_slice(), idx)?;
            if ns.net_ns_id == net_ns_id {
                return Some(idx);
            }
            cur = decode_hash_idx(ns.hash_next);
        }
        None
    }

    /// Insert a new namespace record using pre-reserved capacity or free list.
    fn ns_alloc_reserved(&mut self, net_ns_id: u64) -> Option<u32> {
        let bucket = hash_ns_bucket(net_ns_id);
        let old_head = self.ns_buckets[bucket];
        let mut entry = NsFqState::new(net_ns_id);
        entry.hash_next = old_head;

        let idx = if self.ns_free_head != LIST_NONE {
            let free_idx = self.ns_free_head;
            let next_free = match self.ns_slots.as_slice().get(free_idx as usize) {
                Some(NsSlot::Vacant { next_free }) => *next_free,
                _ => LIST_NONE,
            };
            self.ns_free_head = next_free;
            self.ns_slots.as_mut_slice()[free_idx as usize] = NsSlot::Occupied(entry);
            free_idx
        } else {
            let next_idx = self.ns_slots.len() as u32;
            self.ns_slots.push_reserved(NsSlot::Occupied(entry)).ok()?;
            next_idx
        };

        let enc = encode_hash_idx(idx);
        if let Some(old_idx) = decode_hash_idx(old_head) {
            if let Some(old_ns) = ns_slot_mut(self.ns_slots.as_mut_slice(), old_idx) {
                old_ns.hash_prev = enc;
            }
        }
        self.ns_buckets[bucket] = enc;
        self.live_ns += 1;
        Some(idx)
    }

    fn ns_remove_slot(&mut self, ns_slot: u32) {
        let (net_ns_id, prev_enc, next_enc) = match ns_slot_ref(self.ns_slots.as_slice(), ns_slot) {
            Some(ns) => (ns.net_ns_id, ns.hash_prev, ns.hash_next),
            None => return,
        };
        if let Some(prev_idx) = decode_hash_idx(prev_enc) {
            if let Some(prev_ns) = ns_slot_mut(self.ns_slots.as_mut_slice(), prev_idx) {
                prev_ns.hash_next = next_enc;
            }
        } else {
            let bucket = hash_ns_bucket(net_ns_id);
            if self.ns_buckets[bucket] == encode_hash_idx(ns_slot) {
                self.ns_buckets[bucket] = next_enc;
            }
        }
        if let Some(next_idx) = decode_hash_idx(next_enc) {
            if let Some(next_ns) = ns_slot_mut(self.ns_slots.as_mut_slice(), next_idx) {
                next_ns.hash_prev = prev_enc;
            }
        }
        if let Some(entry) = self.ns_slots.as_mut_slice().get_mut(ns_slot as usize) {
            *entry = NsSlot::Vacant {
                next_free: self.ns_free_head,
            };
            self.ns_free_head = ns_slot;
            self.live_ns = self.live_ns.saturating_sub(1);
        }
    }

    // ------------------------------------------------------------------------
    // Disjoint Indexed Min-Heaps (`ready_heap` & `throttled_heap`)
    // ------------------------------------------------------------------------

    #[inline]
    fn heap_slice(&self, kind: HeapKind) -> &[(u64, u32)] {
        match kind {
            HeapKind::Ready => self.ready_heap.as_slice(),
            HeapKind::Throttled => self.throttled_heap.as_slice(),
        }
    }

    #[inline]
    fn heap_swap(&mut self, kind: HeapKind, a: usize, b: usize) {
        if a == b {
            return;
        }
        let (slot_a, slot_b) = {
            let heap = match kind {
                HeapKind::Ready => self.ready_heap.as_mut_slice(),
                HeapKind::Throttled => self.throttled_heap.as_mut_slice(),
            };
            heap.swap(a, b);
            (heap[a].1, heap[b].1)
        };
        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_a) {
            f.heap_pos = a as u32;
        }
        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_b) {
            f.heap_pos = b as u32;
        }
    }

    fn heap_sift_up(&mut self, kind: HeapKind, mut pos: usize) {
        while pos > 0 {
            let parent = (pos - 1) / 2;
            let heap = self.heap_slice(kind);
            if heap[pos].0 < heap[parent].0 {
                self.heap_swap(kind, pos, parent);
                pos = parent;
            } else {
                break;
            }
        }
    }

    fn heap_sift_down(&mut self, kind: HeapKind, mut pos: usize) {
        let len = self.heap_slice(kind).len();
        loop {
            let left = 2 * pos + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let heap = self.heap_slice(kind);
            let smallest = if right < len && heap[right].0 < heap[left].0 {
                right
            } else {
                left
            };
            if heap[smallest].0 < heap[pos].0 {
                self.heap_swap(kind, pos, smallest);
                pos = smallest;
            } else {
                break;
            }
        }
    }

    #[cfg(test)]
    fn should_fail_prepare(&mut self, stage: u8) -> bool {
        if self.fail_prepare_at == Some(stage) {
            self.fail_prepare_at = None;
            true
        } else {
            false
        }
    }

    /// Prepare detached capacity for both disjoint heaps so `target_active`
    /// flows can move between `ready_heap` and `throttled_heap` without any
    /// allocation during `dequeue()`, while leaving live backing untouched if
    /// any subsequent preparation step fails.
    fn prepare_both_heaps_for(
        &mut self,
        target_active: usize,
    ) -> Result<
        (
            Option<mm::PreparedAdmittedVecCapacity<(u64, u32)>>,
            Option<mm::PreparedAdmittedVecCapacity<(u64, u32)>>,
        ),
        mm::AdmittedAllocError,
    > {
        #[cfg(test)]
        if self.should_fail_prepare(2) {
            return Err(mm::AdmittedAllocError::CapacityInvariant);
        }
        let need_ready = target_active.saturating_sub(self.ready_heap.len());
        let prep_ready = if need_ready > 0 {
            self.ready_heap.prepare_capacity_for(need_ready)?
        } else {
            None
        };
        #[cfg(test)]
        if self.should_fail_prepare(3) {
            return Err(mm::AdmittedAllocError::CapacityInvariant);
        }
        let need_throttled = target_active.saturating_sub(self.throttled_heap.len());
        let prep_throttled = if need_throttled > 0 {
            self.throttled_heap.prepare_capacity_for(need_throttled)?
        } else {
            None
        };
        Ok((prep_ready, prep_throttled))
    }

    fn install_prepared_heaps(
        &mut self,
        prep_ready: Option<mm::PreparedAdmittedVecCapacity<(u64, u32)>>,
        prep_throttled: Option<mm::PreparedAdmittedVecCapacity<(u64, u32)>>,
    ) {
        if let Some(p) = prep_ready {
            let _ = self.ready_heap.install_prepared(p);
        }
        if let Some(p) = prep_throttled {
            let _ = self.throttled_heap.install_prepared(p);
        }
    }

    /// Insert `(edt_ns, slot_idx)` into `kind` heap using pre-reserved capacity.
    fn heap_insert_reserved(&mut self, kind: HeapKind, slot_idx: u32, edt_ns: u64) -> bool {
        let pos = self.heap_slice(kind).len();
        let res = match kind {
            HeapKind::Ready => self.ready_heap.push_reserved((edt_ns, slot_idx)),
            HeapKind::Throttled => self.throttled_heap.push_reserved((edt_ns, slot_idx)),
        };
        if res.is_err() {
            return false;
        }
        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_idx) {
            f.heap_pos = pos as u32;
        }
        self.heap_sift_up(kind, pos);
        true
    }

    fn heap_update(&mut self, kind: HeapKind, slot_idx: u32, new_edt_ns: u64) {
        let pos = match slot_ref(self.slots.as_slice(), slot_idx) {
            Some(f) if f.heap_pos != LIST_NONE => f.heap_pos as usize,
            _ => return,
        };
        let old_edt = {
            let heap = match kind {
                HeapKind::Ready => self.ready_heap.as_mut_slice(),
                HeapKind::Throttled => self.throttled_heap.as_mut_slice(),
            };
            if pos >= heap.len() {
                return;
            }
            let old = heap[pos].0;
            heap[pos].0 = new_edt_ns;
            old
        };
        if new_edt_ns < old_edt {
            self.heap_sift_up(kind, pos);
        } else if new_edt_ns > old_edt {
            self.heap_sift_down(kind, pos);
        }
    }

    /// Remove `slot_idx` from `kind` heap while retaining already-admitted capacity
    /// so cooling flows can reactivate without reallocating.
    fn heap_remove_retaining_capacity(&mut self, kind: HeapKind, slot_idx: u32) {
        let pos = match slot_ref(self.slots.as_slice(), slot_idx) {
            Some(f) if f.heap_pos != LIST_NONE => f.heap_pos as usize,
            _ => return,
        };
        let last = match self.heap_slice(kind).len().checked_sub(1) {
            Some(l) if pos <= l => l,
            _ => return,
        };
        if pos != last {
            self.heap_swap(kind, pos, last);
        }
        match kind {
            HeapKind::Ready => {
                let _ = self.ready_heap.remove_retaining_capacity(last);
            }
            HeapKind::Throttled => {
                let _ = self.throttled_heap.remove_retaining_capacity(last);
            }
        }
        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_idx) {
            f.heap_pos = LIST_NONE;
        }
        if pos < self.heap_slice(kind).len() {
            self.heap_sift_up(kind, pos);
            self.heap_sift_down(kind, pos);
        }
    }

    // ------------------------------------------------------------------------
    // Intrusive Active / Throttled / Idle List Management
    // ------------------------------------------------------------------------

    fn link_idle(&mut self, slot_idx: u32, ns_slot: u32, net_ns_id: u64) {
        list_push_back(
            self.slots.as_mut_slice(),
            &mut self.global_idle,
            slot_idx,
            LinkDim::Sched,
        );
        if let Some(ns) = ns_slot_mut(self.ns_slots.as_mut_slice(), ns_slot) {
            list_push_back(
                self.slots.as_mut_slice(),
                &mut ns.idle,
                slot_idx,
                LinkDim::NsIdle,
            );
        }
        if net_ns_id != 0 {
            list_push_back(
                self.slots.as_mut_slice(),
                &mut self.non_root_idle,
                slot_idx,
                LinkDim::NonRootIdle,
            );
        }
        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_idx) {
            f.list_state = FlowListState::Idle;
        }
    }

    fn unlink_idle(&mut self, slot_idx: u32, ns_slot: u32, net_ns_id: u64) {
        list_unlink(
            self.slots.as_mut_slice(),
            &mut self.global_idle,
            slot_idx,
            LinkDim::Sched,
        );
        if let Some(ns) = ns_slot_mut(self.ns_slots.as_mut_slice(), ns_slot) {
            list_unlink(
                self.slots.as_mut_slice(),
                &mut ns.idle,
                slot_idx,
                LinkDim::NsIdle,
            );
        }
        if net_ns_id != 0 {
            list_unlink(
                self.slots.as_mut_slice(),
                &mut self.non_root_idle,
                slot_idx,
                LinkDim::NonRootIdle,
            );
        }
    }

    fn link_active(&mut self, slot_idx: u32, is_new: bool) {
        let target_list = if is_new {
            &mut self.new_active
        } else {
            &mut self.old_active
        };
        list_push_back(
            self.slots.as_mut_slice(),
            target_list,
            slot_idx,
            LinkDim::Sched,
        );
        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_idx) {
            f.is_new_flow = is_new;
            f.list_state = if is_new {
                FlowListState::NewActive
            } else {
                FlowListState::OldActive
            };
        }
    }

    fn unlink_active(&mut self, slot_idx: u32, state: FlowListState) {
        let list = match state {
            FlowListState::NewActive => &mut self.new_active,
            FlowListState::OldActive => &mut self.old_active,
            FlowListState::Throttled | FlowListState::Idle => return,
        };
        list_unlink(self.slots.as_mut_slice(), list, slot_idx, LinkDim::Sched);
    }

    fn move_ready_to_throttled(&mut self, slot_idx: u32, state: FlowListState, head_edt_ns: u64) {
        self.unlink_active(slot_idx, state);
        self.heap_remove_retaining_capacity(HeapKind::Ready, slot_idx);
        let _ = self.heap_insert_reserved(HeapKind::Throttled, slot_idx, head_edt_ns);
        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_idx) {
            f.list_state = FlowListState::Throttled;
        }
    }

    /// Promote all throttled flows whose head EDT has matured (`<= now_ns`) into
    /// their preserved runnable DRR class (`NewActive` or `OldActive`).
    fn promote_matured_throttled(&mut self, now_ns: u64) {
        while let Some(&(edt_ns, slot_idx)) = self.throttled_heap.as_slice().first() {
            if edt_ns > now_ns {
                break;
            }
            self.heap_remove_retaining_capacity(HeapKind::Throttled, slot_idx);
            let is_new = match slot_ref(self.slots.as_slice(), slot_idx) {
                Some(f) => f.is_new_flow,
                None => continue,
            };
            self.link_active(slot_idx, is_new);
            let _ = self.heap_insert_reserved(HeapKind::Ready, slot_idx, edt_ns);
        }
    }

    /// Release all heap-admitted backing storage once every live flow has been
    /// reclaimed so an idle qdisc does not permanently retain peak quota.
    fn reclaim_backing_if_empty(&mut self) {
        if self.live_flows != 0 {
            return;
        }
        self.slots.clear();
        self.free_head = LIST_NONE;
        self.ns_slots.clear();
        self.ns_free_head = LIST_NONE;
        self.live_ns = 0;
        self.ready_heap.clear();
        self.throttled_heap.clear();
        self.new_flow_streak = 0;
    }

    /// Remove an idle flow bucket without releasing slab backing (safe inside a
    /// replacement enqueue transaction).
    fn remove_idle_slot_retaining_backing(&mut self, slot_idx: u32) -> bool {
        let (net_ns_id, ns_slot, flow_hash) = match slot_ref(self.slots.as_slice(), slot_idx) {
            Some(f) if f.list_state == FlowListState::Idle && f.queue.is_empty() => {
                (f.net_ns_id, f.ns_slot, f.flow_hash)
            }
            _ => return false,
        };
        self.unlink_idle(slot_idx, ns_slot, net_ns_id);
        self.flow_hash_unlink(slot_idx, net_ns_id, flow_hash);
        let remove_ns = if let Some(ns) = ns_slot_mut(self.ns_slots.as_mut_slice(), ns_slot) {
            ns.flows = ns.flows.saturating_sub(1);
            ns.flows == 0 && ns.packets == 0
        } else {
            false
        };
        if remove_ns {
            self.ns_remove_slot(ns_slot);
        }
        if net_ns_id != 0 {
            self.non_root_flows = self.non_root_flows.saturating_sub(1);
        }
        if let Some(entry) = self.slots.as_mut_slice().get_mut(slot_idx as usize) {
            *entry = FqSlot::Vacant {
                next_free: self.free_head,
            };
            self.free_head = slot_idx;
            self.live_flows = self.live_flows.saturating_sub(1);
        }
        true
    }

    /// Completely remove an idle flow bucket in O(1), releasing empty slab/heap
    /// backing once the final live flow disappears.
    fn remove_idle_slot(&mut self, slot_idx: u32) -> bool {
        if !self.remove_idle_slot_retaining_backing(slot_idx) {
            return false;
        }
        self.reclaim_backing_if_empty();
        true
    }

    /// Scan `dim`'s idle list (bounded by `max_steps <= FQ_MAX_FLOWS`) for an
    /// expired idle bucket (`Idle && queue.is_empty() && time_next_packet_ns <= now_ns`).
    /// Fast-paths in 1 visit when the head is expired, and never falsely reports
    /// `FlowTableFull` behind a prefix of cooling flows.
    fn find_reclaimable_idle(
        &mut self,
        head_idx: u32,
        dim: LinkDim,
        now_ns: u64,
        max_steps: usize,
    ) -> Option<u32> {
        let mut cur = head_idx;
        let mut steps = 0usize;
        while cur != LIST_NONE && steps < max_steps {
            steps += 1;
            #[cfg(test)]
            {
                self.op_visits += 1;
            }
            let (ready, next) = match slot_ref(self.slots.as_slice(), cur) {
                Some(f) => (
                    f.list_state == FlowListState::Idle
                        && f.queue.is_empty()
                        && f.time_next_packet_ns <= now_ns,
                    f.links(dim).next,
                ),
                None => break,
            };
            if ready {
                return Some(cur);
            }
            cur = next;
        }
        None
    }

    /// Compute the effective pacing rate (bytes/sec) applying the optional
    /// qdisc-wide `max_rate_bps` ceiling on top of the socket's BBR/CUBIC rate.
    #[inline]
    fn effective_rate_bps(&self, flow_rate_bps: u64) -> u64 {
        match (flow_rate_bps, self.cfg.max_rate_bps) {
            (0, 0) => 0,
            (0, cap) => cap,
            (r, 0) => r,
            (r, cap) => r.min(cap),
        }
    }

    /// Compute serialization duration in nanoseconds for `pkt_len` bytes at `rate_bps`.
    #[inline]
    pub fn pacing_delay_ns(pkt_len: usize, rate_bps: u64) -> u64 {
        if rate_bps == 0 || pkt_len == 0 {
            return 0;
        }
        let num = (pkt_len as u128).saturating_mul(1_000_000_000u128);
        let ns = num / (rate_bps as u128);
        ns.max(1).min(u64::MAX as u128) as u64
    }

    /// Enqueue `payload` belonging to `flow_hash` with wire length `pkt_len` and
    /// socket pacing rate `pacing_rate_bps` (bytes/sec, 0 = unpaced) at `now_ns`.
    ///
    /// Returns `Ok(edt_ns)` (the assigned Earliest Departure Time) or drops the
    /// packet with an [`FqEnqueueError`].
    pub fn enqueue(
        &mut self,
        flow_hash: u64,
        payload: T,
        pkt_len: usize,
        pacing_rate_bps: u64,
        now_ns: u64,
    ) -> Result<u64, (FqEnqueueError, T)> {
        self.enqueue_for_ns(0, flow_hash, payload, pkt_len, pacing_rate_bps, now_ns)
    }

    /// Enqueue a packet for `net_ns_id` with per-namespace flow/packet quotas and
    /// a root-namespace reserve so a non-root tenant cannot starve the host or
    /// sibling namespaces.
    pub fn enqueue_for_ns(
        &mut self,
        net_ns_id: u64,
        flow_hash: u64,
        payload: T,
        pkt_len: usize,
        pacing_rate_bps: u64,
        now_ns: u64,
    ) -> Result<u64, (FqEnqueueError, T)> {
        if self.cfg.flow_plimit == 0 {
            self.stats.drops_flow_limit += 1;
            return Err((FqEnqueueError::FlowLimit, payload));
        }
        if self.total_packets >= self.cfg.plimit {
            self.stats.drops_limit += 1;
            return Err((FqEnqueueError::GlobalLimit, payload));
        }
        // Reserve `u64::MAX` exclusively for the empty-wakeup sentinel.
        if now_ns == u64::MAX {
            self.stats.drops_horizon += 1;
            return Err((FqEnqueueError::HorizonExceeded, payload));
        }
        let existing_ns_slot = self.ns_lookup(net_ns_id);
        if net_ns_id != 0 {
            let root_reserve_pkts = (self.cfg.plimit / 4).min(FQ_ROOT_RESERVE_PACKETS);
            let non_root_cap = self.cfg.plimit.saturating_sub(root_reserve_pkts);
            let ns_pkts = existing_ns_slot
                .and_then(|s| ns_slot_ref(self.ns_slots.as_slice(), s))
                .map_or(0, |s| s.packets);
            let per_ns_pkt_cap = (self.cfg.plimit / 4).max(1).min(FQ_MAX_PACKETS_PER_NS);
            if ns_pkts >= per_ns_pkt_cap || self.non_root_packets >= non_root_cap {
                self.stats.drops_limit += 1;
                return Err((FqEnqueueError::GlobalLimit, payload));
            }
        }

        let eff_rate = self.effective_rate_bps(pacing_rate_bps);
        let len_u32 = pkt_len.min(u32::MAX as usize) as u32;
        let delay_ns = Self::pacing_delay_ns(len_u32 as usize, eff_rate);

        // O(1) expected lookup by `(net_ns_id, flow_hash)`.
        if let Some(slot_idx) = self.flow_lookup(net_ns_id, flow_hash) {
            #[cfg(test)]
            {
                self.op_visits += 1;
            }
            let (was_idle, edt_ns, next_pkt_time, was_new, past_cooldown, ns_slot) = {
                let Some(flow) = slot_ref(self.slots.as_slice(), slot_idx) else {
                    self.stats.drops_nomem += 1;
                    return Err((FqEnqueueError::NoMemory, payload));
                };
                if flow.queue.len() >= self.cfg.flow_plimit {
                    self.stats.drops_flow_limit += 1;
                    return Err((FqEnqueueError::FlowLimit, payload));
                }
                // Preserve outstanding pacing debt even when rate transitions to 0.
                let edt_ns = flow.time_next_packet_ns.max(now_ns);
                let next_pkt_time = match edt_ns.checked_add(delay_ns) {
                    Some(t) if t < u64::MAX => t,
                    _ => {
                        self.stats.drops_horizon += 1;
                        return Err((FqEnqueueError::HorizonExceeded, payload));
                    }
                };
                if edt_ns == u64::MAX
                    || (self.cfg.horizon_ns > 0
                        && edt_ns.saturating_sub(now_ns) > self.cfg.horizon_ns)
                {
                    self.stats.drops_horizon += 1;
                    return Err((FqEnqueueError::HorizonExceeded, payload));
                }
                (
                    flow.list_state == FlowListState::Idle,
                    edt_ns,
                    next_pkt_time,
                    flow.is_new_flow,
                    flow.time_next_packet_ns <= now_ns,
                    flow.ns_slot,
                )
            };

            let prepared_heaps = if was_idle {
                let target_active = self.active_flow_count().saturating_add(1);
                match self.prepare_both_heaps_for(target_active) {
                    Ok(pair) => Some(pair),
                    Err(_) => {
                        self.stats.drops_nomem += 1;
                        return Err((FqEnqueueError::NoMemory, payload));
                    }
                }
            } else {
                None
            };

            let pkt = FqPacket {
                edt_ns,
                pkt_len: len_u32,
                payload,
            };
            let Some(flow) = slot_mut(self.slots.as_mut_slice(), slot_idx) else {
                return Err((FqEnqueueError::NoMemory, pkt.payload));
            };
            if let Err((_, rejected)) = flow.queue.try_push_back(pkt) {
                self.stats.drops_nomem += 1;
                return Err((FqEnqueueError::NoMemory, rejected.payload));
            }
            flow.pacing_rate_bps = eff_rate;
            if was_idle && past_cooldown {
                flow.is_new_flow = true;
                flow.credit = i64::from(self.cfg.initial_quantum);
            }
            flow.time_next_packet_ns = next_pkt_time;
            let become_new = if past_cooldown { true } else { was_new };

            if let Some((prep_ready, prep_throttled)) = prepared_heaps {
                self.install_prepared_heaps(prep_ready, prep_throttled);
                self.unlink_idle(slot_idx, ns_slot, net_ns_id);
                if edt_ns > now_ns {
                    if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_idx) {
                        f.is_new_flow = become_new;
                        f.list_state = FlowListState::Throttled;
                    }
                    let _ = self.heap_insert_reserved(HeapKind::Throttled, slot_idx, edt_ns);
                } else {
                    self.link_active(slot_idx, become_new);
                    let _ = self.heap_insert_reserved(HeapKind::Ready, slot_idx, edt_ns);
                }
            }

            if let Some(ns) = ns_slot_mut(self.ns_slots.as_mut_slice(), ns_slot) {
                ns.packets = ns.packets.saturating_add(1);
            }
            if net_ns_id != 0 {
                self.non_root_packets = self.non_root_packets.saturating_add(1);
            }
            self.total_packets += 1;
            self.stats.enqueued += 1;
            return Ok(edt_ns);
        }

        // New flow bucket creation: transactional admission.
        // 1. Identify any quota-scoped eviction victim without mutating state yet.
        let mut victim: Option<u32> = None;
        if net_ns_id != 0 {
            let (ns_flows, ns_idle_head, ns_idle_len) = existing_ns_slot
                .and_then(|s| ns_slot_ref(self.ns_slots.as_slice(), s))
                .map_or((0, LIST_NONE, 0), |s| (s.flows, s.idle.head, s.idle.len));
            if ns_flows >= FQ_MAX_FLOWS_PER_NS {
                if let Some(v) = self.find_reclaimable_idle(
                    ns_idle_head,
                    LinkDim::NsIdle,
                    now_ns,
                    ns_idle_len.min(FQ_MAX_FLOWS),
                ) {
                    victim = Some(v);
                } else {
                    self.stats.drops_limit += 1;
                    return Err((FqEnqueueError::FlowTableFull, payload));
                }
            } else if self.non_root_flows >= FQ_MAX_FLOWS.saturating_sub(FQ_ROOT_RESERVE_FLOWS) {
                let nr_head = self.non_root_idle.head;
                let nr_len = self.non_root_idle.len.min(FQ_MAX_FLOWS);
                if let Some(v) =
                    self.find_reclaimable_idle(nr_head, LinkDim::NonRootIdle, now_ns, nr_len)
                {
                    victim = Some(v);
                } else {
                    self.stats.drops_limit += 1;
                    return Err((FqEnqueueError::FlowTableFull, payload));
                }
            }
        }

        if victim.is_none() && self.live_flows >= FQ_MAX_FLOWS {
            let idle_head = self.global_idle.head;
            let idle_len = self.global_idle.len.min(FQ_MAX_FLOWS);
            if let Some(v) = self.find_reclaimable_idle(idle_head, LinkDim::Sched, now_ns, idle_len)
            {
                victim = Some(v);
            } else {
                self.stats.drops_limit += 1;
                return Err((FqEnqueueError::FlowTableFull, payload));
            }
        }

        let edt_ns = now_ns;
        let next_pkt_time = match edt_ns.checked_add(delay_ns) {
            Some(t) if t < u64::MAX => t,
            _ => {
                self.stats.drops_horizon += 1;
                return Err((FqEnqueueError::HorizonExceeded, payload));
            }
        };

        // 2. Prepare packet queue and all detached backing capacities before mutating
        //    any live qdisc state so failed admission leaves zero retained charges.
        let need_ns = existing_ns_slot.is_none();
        let need_ns_push = need_ns && self.ns_free_head == LIST_NONE;
        let need_slot_push = victim.is_none() && self.free_head == LIST_NONE;
        let target_active = self.active_flow_count().saturating_add(1);

        let mut queue = mm::AdmittedDeque::new(mm::HeapClass::SocketPayload);
        let pkt = FqPacket {
            edt_ns,
            pkt_len: len_u32,
            payload,
        };
        if let Err((_, rejected)) = queue.try_push_back(pkt) {
            self.stats.drops_nomem += 1;
            return Err((FqEnqueueError::NoMemory, rejected.payload));
        }

        let prep_ns = if need_ns_push {
            #[cfg(test)]
            if self.should_fail_prepare(0) {
                self.stats.drops_nomem += 1;
                let rejected = queue.pop_front_retaining_capacity().unwrap();
                return Err((FqEnqueueError::NoMemory, rejected.payload));
            }
            match self.ns_slots.prepare_capacity_for(1) {
                Ok(p) => p,
                Err(_) => {
                    self.stats.drops_nomem += 1;
                    let rejected = queue.pop_front_retaining_capacity().unwrap();
                    return Err((FqEnqueueError::NoMemory, rejected.payload));
                }
            }
        } else {
            None
        };

        let prep_slots = if need_slot_push {
            #[cfg(test)]
            if self.should_fail_prepare(1) {
                self.stats.drops_nomem += 1;
                let rejected = queue.pop_front_retaining_capacity().unwrap();
                return Err((FqEnqueueError::NoMemory, rejected.payload));
            }
            match self.slots.prepare_capacity_for(1) {
                Ok(p) => p,
                Err(_) => {
                    self.stats.drops_nomem += 1;
                    let rejected = queue.pop_front_retaining_capacity().unwrap();
                    return Err((FqEnqueueError::NoMemory, rejected.payload));
                }
            }
        } else {
            None
        };

        let (prep_ready, prep_throttled) = match self.prepare_both_heaps_for(target_active) {
            Ok(pair) => pair,
            Err(_) => {
                self.stats.drops_nomem += 1;
                let rejected = queue.pop_front_retaining_capacity().unwrap();
                return Err((FqEnqueueError::NoMemory, rejected.payload));
            }
        };

        // 3. Commit prepared storage and publish strictly via allocation-free ops.
        if let Some(p) = prep_ns {
            let _ = self.ns_slots.install_prepared(p);
        }
        if let Some(p) = prep_slots {
            let _ = self.slots.install_prepared(p);
        }
        self.install_prepared_heaps(prep_ready, prep_throttled);

        if let Some(v) = victim {
            self.remove_idle_slot_retaining_backing(v);
        }

        // Re-resolve namespace slot after victim removal (victim may have been the
        // sole flow in `net_ns_id`, which freed that ns slot onto `ns_free_head`).
        let ns_slot = match self.ns_lookup(net_ns_id) {
            Some(s) => s,
            None => match self.ns_alloc_reserved(net_ns_id) {
                Some(s) => s,
                None => {
                    self.reclaim_backing_if_empty();
                    self.stats.drops_nomem += 1;
                    let rejected = queue.pop_front_retaining_capacity().unwrap();
                    return Err((FqEnqueueError::NoMemory, rejected.payload));
                }
            },
        };

        let flow = FqFlow {
            net_ns_id,
            ns_slot,
            flow_hash,
            pacing_rate_bps: eff_rate,
            time_next_packet_ns: next_pkt_time,
            credit: i64::from(self.cfg.initial_quantum),
            is_new_flow: true,
            list_state: FlowListState::NewActive,
            hash_prev: HASH_NONE,
            hash_next: HASH_NONE,
            sched_links: ListLinks::NONE,
            ns_idle_links: ListLinks::NONE,
            non_root_idle_links: ListLinks::NONE,
            heap_pos: LIST_NONE,
            queue,
        };

        let slot_idx = if self.free_head != LIST_NONE {
            let idx = self.free_head;
            let next_free = match self.slots.as_slice().get(idx as usize) {
                Some(FqSlot::Vacant { next_free }) => *next_free,
                _ => LIST_NONE,
            };
            self.free_head = next_free;
            self.slots.as_mut_slice()[idx as usize] = FqSlot::Occupied(flow);
            idx
        } else {
            let idx = self.slots.len() as u32;
            if let Err(FqSlot::Occupied(mut flow)) =
                self.slots.push_reserved(FqSlot::Occupied(flow))
            {
                if need_ns {
                    self.ns_remove_slot(ns_slot);
                }
                self.reclaim_backing_if_empty();
                self.stats.drops_nomem += 1;
                let rejected = flow.queue.pop_front_retaining_capacity().unwrap();
                return Err((FqEnqueueError::NoMemory, rejected.payload));
            }
            idx
        };

        self.live_flows += 1;
        self.flow_hash_insert(slot_idx, net_ns_id, flow_hash);
        self.link_active(slot_idx, true);
        let _ = self.heap_insert_reserved(HeapKind::Ready, slot_idx, edt_ns);
        if let Some(ns) = ns_slot_mut(self.ns_slots.as_mut_slice(), ns_slot) {
            ns.flows = ns.flows.saturating_add(1);
            ns.packets = ns.packets.saturating_add(1);
        }
        if net_ns_id != 0 {
            self.non_root_flows = self.non_root_flows.saturating_add(1);
            self.non_root_packets = self.non_root_packets.saturating_add(1);
        }
        self.total_packets += 1;
        self.stats.enqueued += 1;
        #[cfg(test)]
        {
            self.op_visits += 1;
        }
        Ok(edt_ns)
    }

    /// Dequeue the next eligible packet whose `edt_ns <= now_ns` using fair
    /// DRR scheduling (bounded new-flow priority over old flows, with shared-round
    /// deficit recovery so runnable packets never falsely throttle).
    ///
    /// Returns `None` if empty or if all queued packets are currently throttled
    /// (`edt_ns > now_ns`).
    pub fn dequeue(&mut self, now_ns: u64) -> Option<FqDequeueItem<T>> {
        if self.total_packets == 0 {
            return None;
        }
        // O(1) min-heap fast reject when every active flow is paced in the future.
        if self
            .next_wakeup_ns()
            .is_none_or(|earliest| earliest > now_ns)
        {
            self.stats.throttled += 1;
            return None;
        }

        // Promote any throttled flows whose head EDT has matured.
        self.promote_matured_throttled(now_ns);

        if self.old_active.len == 0 {
            self.new_flow_streak = 0;
        }

        // Bounded new-flow priority: after `FQ_NEW_FLOW_BURST_LIMIT` consecutive
        // new-flow transmissions while runnable old flows wait, serve one old flow.
        if self.old_active.len > 0 && self.new_flow_streak >= FQ_NEW_FLOW_BURST_LIMIT {
            if let Some(item) = self.dequeue_old_with_recovery(now_ns) {
                self.new_flow_streak = 0;
                return Some(item);
            }
            // All previously-old flows were stale-clock demoted to throttled.
            self.new_flow_streak = 0;
        }

        // Pass 1: try runnable `new_active` flows first.
        if let Some(item) = self.dequeue_single_pass(true, now_ns) {
            if self.old_active.len > 0 {
                self.new_flow_streak = self.new_flow_streak.saturating_add(1);
            } else {
                self.new_flow_streak = 0;
            }
            return Some(item);
        }

        // Pass 2 (+ shared-round deficit recovery if needed): serve `old_active`.
        if let Some(item) = self.dequeue_old_with_recovery(now_ns) {
            self.new_flow_streak = 0;
            return Some(item);
        }

        self.stats.throttled += 1;
        None
    }

    fn dequeue_old_with_recovery(&mut self, now_ns: u64) -> Option<FqDequeueItem<T>> {
        if self.old_active.len == 0 {
            return None;
        }
        if let Some(item) = self.dequeue_single_pass(false, now_ns) {
            return Some(item);
        }
        if self.old_active.len == 0 {
            return None;
        }
        // Every remaining flow in `old_active` was verified runnable (`edt_ns <= now_ns`)
        // during the pass above. Compute the minimum shared rounds required to bring at
        // least one competitor to positive credit while preserving relative byte debt.
        let quantum = i64::from(self.cfg.quantum.max(1));
        let mut min_rounds: i64 = i64::MAX;
        let mut cur = self.old_active.head;
        let mut remaining = self.old_active.len;
        while cur != LIST_NONE && remaining > 0 {
            remaining -= 1;
            let Some(f) = slot_ref(self.slots.as_slice(), cur) else {
                break;
            };
            let rounds = if f.credit > 0 {
                0
            } else {
                let deficit: i128 = -i128::from(f.credit);
                let q = i128::from(quantum);
                ((deficit / q) + 1).min(i128::from(i64::MAX)) as i64
            };
            if rounds < min_rounds {
                min_rounds = rounds;
                if min_rounds == 0 {
                    break;
                }
            }
            cur = f.sched_links.next;
        }
        if min_rounds > 0 && min_rounds < i64::MAX {
            let add_credit = min_rounds.saturating_mul(quantum);
            let mut cur = self.old_active.head;
            let mut remaining = self.old_active.len;
            while cur != LIST_NONE && remaining > 0 {
                remaining -= 1;
                let next = match slot_mut(self.slots.as_mut_slice(), cur) {
                    Some(f) => {
                        f.credit = f.credit.saturating_add(add_credit);
                        f.sched_links.next
                    }
                    None => break,
                };
                cur = next;
            }
        }
        self.dequeue_single_pass(false, now_ns)
    }

    fn dequeue_single_pass(&mut self, want_new: bool, now_ns: u64) -> Option<FqDequeueItem<T>> {
        let quantum = i64::from(self.cfg.quantum.max(1));
        let pass_len = if want_new {
            self.new_active.len
        } else {
            self.old_active.len
        };
        if pass_len == 0 {
            return None;
        }

        let mut cur = if want_new {
            self.new_active.head
        } else {
            self.old_active.head
        };
        for _ in 0..pass_len {
            if cur == LIST_NONE {
                break;
            }
            #[cfg(test)]
            {
                self.op_visits += 1;
            }
            let next = match slot_ref(self.slots.as_slice(), cur) {
                Some(f) => f.sched_links.next,
                None => break,
            };

            enum VisitAction {
                StaleThrottled {
                    head_edt_ns: u64,
                    state: FlowListState,
                },
                RefillAndRotate {
                    state: FlowListState,
                },
                Serve,
            }

            let action = {
                let Some(flow) = slot_mut(self.slots.as_mut_slice(), cur) else {
                    break;
                };
                let Some(head) = flow.queue.front() else {
                    cur = next;
                    continue;
                };
                if head.edt_ns > now_ns {
                    VisitAction::StaleThrottled {
                        head_edt_ns: head.edt_ns,
                        state: flow.list_state,
                    }
                } else if flow.credit <= 0 {
                    // Exact Linux `sch_fq` rule: refill one quantum and rotate/demote to
                    // `old_active` tail before serving.
                    flow.credit = flow.credit.saturating_add(quantum);
                    VisitAction::RefillAndRotate {
                        state: flow.list_state,
                    }
                } else {
                    VisitAction::Serve
                }
            };

            match action {
                VisitAction::StaleThrottled { head_edt_ns, state } => {
                    self.move_ready_to_throttled(cur, state, head_edt_ns);
                    cur = next;
                    continue;
                }
                VisitAction::RefillAndRotate { state } => {
                    self.unlink_active(cur, state);
                    self.link_active(cur, false);
                    cur = next;
                    continue;
                }
                VisitAction::Serve => {}
            }

            // Pop the ready packet from `cur`.
            let (pkt, flow_hash, net_ns_id, ns_slot, new_head_edt, list_state) = {
                let flow = slot_mut(self.slots.as_mut_slice(), cur)?;
                let pkt = flow.queue.pop_front_retaining_capacity()?;
                flow.credit = flow.credit.saturating_sub(i64::from(pkt.pkt_len));
                let new_head_edt = flow.queue.front().map(|p| p.edt_ns);
                (
                    pkt,
                    flow.flow_hash,
                    flow.net_ns_id,
                    flow.ns_slot,
                    new_head_edt,
                    flow.list_state,
                )
            };

            // Keep an exhausted flow at its current list head without double-rotating;
            // the single canonical refill+rotation occurs on the next visit when
            // `flow.credit <= 0` (matching Linux `sch_fq` exact 1:1 byte fairness).
            if let Some(next_edt) = new_head_edt {
                if next_edt > now_ns {
                    self.move_ready_to_throttled(cur, list_state, next_edt);
                } else {
                    self.heap_update(HeapKind::Ready, cur, next_edt);
                }
            } else {
                self.unlink_active(cur, list_state);
                self.heap_remove_retaining_capacity(HeapKind::Ready, cur);
                self.link_idle(cur, ns_slot, net_ns_id);
            }

            if let Some(ns) = ns_slot_mut(self.ns_slots.as_mut_slice(), ns_slot) {
                ns.packets = ns.packets.saturating_sub(1);
            }
            if net_ns_id != 0 {
                self.non_root_packets = self.non_root_packets.saturating_sub(1);
            }
            self.total_packets -= 1;
            self.stats.dequeued += 1;
            return Some(FqDequeueItem {
                flow_hash,
                edt_ns: pkt.edt_ns,
                pkt_len: pkt.pkt_len,
                payload: pkt.payload,
            });
        }
        None
    }

    /// Return the earliest `edt_ns` among all queued packets in O(1) time
    /// across both disjoint EDT min-heaps (used to arm the next TX pacing timer).
    #[inline]
    pub fn next_wakeup_ns(&self) -> Option<u64> {
        let ready = self.ready_heap.as_slice().first().map(|&(edt, _)| edt);
        let delayed = self.throttled_heap.as_slice().first().map(|&(edt, _)| edt);
        match (ready, delayed) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// Return a snapshot of qdisc counters in O(1) time.
    pub fn stats(&self) -> FqStats {
        FqStats {
            active_flows: self.active_flow_count(),
            queued_packets: self.total_packets,
            ..self.stats
        }
    }

    /// Purge up to `budget` idle flow buckets whose queues are empty and whose
    /// pacing EDT is at or before `now_ns`. Returns the number of reclaimed flows.
    pub fn gc_idle_flows_budgeted(&mut self, now_ns: u64, budget: usize) -> usize {
        if budget == 0 || self.global_idle.len == 0 {
            return 0;
        }
        let mut reclaimed = 0usize;
        let max_steps = self.global_idle.len.min(budget);
        let mut cur = self.global_idle.head;
        for _ in 0..max_steps {
            if cur == LIST_NONE {
                break;
            }
            let (idle_ready, next) = match slot_ref(self.slots.as_slice(), cur) {
                Some(f) => (
                    f.list_state == FlowListState::Idle
                        && f.queue.is_empty()
                        && f.time_next_packet_ns <= now_ns,
                    f.sched_links.next,
                ),
                None => break,
            };
            if idle_ready {
                if self.remove_idle_slot(cur) {
                    reclaimed += 1;
                }
            } else {
                // Rotate still-cooling idle flow to tail so expired flows behind it
                // can be reclaimed on subsequent bounded passes.
                list_unlink(
                    self.slots.as_mut_slice(),
                    &mut self.global_idle,
                    cur,
                    LinkDim::Sched,
                );
                list_push_back(
                    self.slots.as_mut_slice(),
                    &mut self.global_idle,
                    cur,
                    LinkDim::Sched,
                );
            }
            cur = next;
        }
        reclaimed
    }

    /// Purge all idle flow buckets whose queues are empty and whose EDT is in the past.
    pub fn gc_idle_flows(&mut self, now_ns: u64) {
        let _ = self.gc_idle_flows_budgeted(now_ns, usize::MAX);
    }
}

/// Lock-free mirror of idle flow buckets in `FQ_TX_QDISC` so periodic timer
/// ticks skip locking `FQ_TX_QDISC` when no idle flows exist.
static FQ_TX_IDLE_FLOWS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Lock-free mirror of total live flow buckets in `FQ_TX_QDISC` so unpaced
/// (`pacing_rate_bps == 0`) fast paths skip locking when no flow state exists.
static FQ_TX_LIVE_FLOWS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Paced outbound TCPv4 segment stored inside the global [`FQ_TX_QDISC`].
pub struct FqTxTcpSegment {
    pub src_ip: Option<Ipv4Addr>,
    pub dst_ip: Ipv4Addr,
    pub net_ns_id: u64,
    pub ttl: u8,
    pub tx_device_pin: Option<(u32, u64)>,
    pub segment: WirePacket,
}

struct FqTxState {
    qdisc: FqPacingQdisc<FqTxTcpSegment>,
    /// Single-drainer ownership flag protecting per-flow TX ordering across
    /// unlocked device transmission and final batch flush.
    drain_active: bool,
    /// Set by concurrent callers while `drain_active` is held so the active
    /// drainer performs a follow-up pass before releasing ownership.
    drain_pending: bool,
    /// Monotonically increasing timestamp published by concurrent drain callers.
    drain_pending_now_ns: u64,
}

impl FqTxState {
    const fn new(cfg: FqConfig) -> Self {
        Self {
            qdisc: FqPacingQdisc::new(cfg),
            drain_active: false,
            drain_pending: false,
            drain_pending_now_ns: 0,
        }
    }

    #[inline]
    fn publish_mirrors(&self) {
        FQ_TX_NEXT_WAKEUP_NS.store(
            self.qdisc.next_wakeup_ns().unwrap_or(u64::MAX),
            core::sync::atomic::Ordering::Release,
        );
        FQ_TX_IDLE_FLOWS.store(
            self.qdisc.idle_flow_count(),
            core::sync::atomic::Ordering::Release,
        );
        FQ_TX_LIVE_FLOWS.store(
            self.qdisc.live_flow_count(),
            core::sync::atomic::Ordering::Release,
        );
    }
}

static FQ_TX_QDISC: Mutex<FqTxState> = Mutex::new(FqTxState::new(FqConfig {
    plimit: FQ_DEFAULT_PLIMIT,
    flow_plimit: FQ_DEFAULT_FLOW_PLIMIT,
    quantum: FQ_DEFAULT_QUANTUM,
    initial_quantum: FQ_DEFAULT_INITIAL_QUANTUM,
    horizon_ns: FQ_DEFAULT_HORIZON_NS,
    max_rate_bps: 0,
}));

/// Compute a 64-bit flow hash for a TCPv4 4-tuple + namespace ID.
#[inline]
pub fn fq_flow_hash_v4(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ net_ns_id;
    let mix = |acc: u64, v: u64| -> u64 { (acc ^ v).wrapping_mul(0x0000_0100_0000_01b3) };
    h = mix(h, u32::from_be_bytes(src_ip.0) as u64);
    h = mix(h, u32::from_be_bytes(dst_ip.0) as u64);
    h = mix(h, ((src_port as u64) << 16) | (dst_port as u64));
    h
}

/// Lock-free mirror of the earliest pending EDT timestamp in `FQ_TX_QDISC`
/// (`u64::MAX` when empty), safe to inspect from IRQ context and `NO_HZ_IDLE`.
static FQ_TX_NEXT_WAKEUP_NS: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(u64::MAX);

/// Lock-free mirror indicating an active single-drainer may hold dequeued but
/// not-yet-flushed TX batch segments (prevents zero-rate direct TX overtaking).
static FQ_TX_DRAIN_ACTIVE: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Set when a bounded drain hits its packet budget while eligible work or a
/// concurrent handoff request remains, ensuring `SoftirqVec::NetTx` reschedules.
static FQ_TX_RESCHED_PENDING: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Optional kernel callback raised when a bounded paced TX drain exhausts its
/// budget with pending eligible work remaining (wired during boot to
/// `softirq::raise_softirq(SoftirqVec::NetTx)`).
static NET_TX_SOFTIRQ_HOOK: Once<fn()> = Once::new();

#[cfg(test)]
static TEST_NET_TX_SOFTIRQ_HOOK: Mutex<Option<fn()>> = Mutex::new(None);

/// Register the kernel softirq wakeup hook for paced `SoftirqVec::NetTx` continuation.
pub fn register_net_tx_softirq_hook(cb: fn()) {
    NET_TX_SOFTIRQ_HOOK.call_once(|| cb);
}

/// Returns `true` if a previous bounded paced TX drain exhausted its budget
/// with eligible segments or a pending handoff still waiting to be drained.
#[inline]
pub fn fq_tx_resched_pending() -> bool {
    FQ_TX_RESCHED_PENDING.load(core::sync::atomic::Ordering::Acquire)
}

#[inline]
fn raise_net_tx_softirq() {
    #[cfg(test)]
    {
        let cb = *TEST_NET_TX_SOFTIRQ_HOOK.lock();
        if let Some(cb) = cb {
            cb();
            return;
        }
    }
    if let Some(cb) = NET_TX_SOFTIRQ_HOOK.get() {
        cb();
    }
}

/// Fast lock-free check indicating whether zero-rate TX must inspect
/// `FQ_TX_QDISC` (either live flow buckets exist or a drainer holds in-flight
/// segments awaiting final batch flush).
#[inline]
pub(crate) fn fq_needs_zero_rate_check() -> bool {
    FQ_TX_LIVE_FLOWS.load(core::sync::atomic::Ordering::Acquire) > 0
        || FQ_TX_DRAIN_ACTIVE.load(core::sync::atomic::Ordering::Acquire)
}

/// Returns `true` if `(net_ns_id, flow_hash)` currently has queued or cooling
/// state in `FQ_TX_QDISC`, or if a drainer is actively flushing segments that
/// could belong to this flow (forbidding out-of-order direct TX bypass).
pub(crate) fn fq_has_live_or_inflight_flow_v4(net_ns_id: u64, flow_hash: u64) -> bool {
    if !fq_needs_zero_rate_check() {
        return false;
    }
    let state = FQ_TX_QDISC.lock();
    state.drain_active || state.qdisc.has_live_flow(net_ns_id, flow_hash)
}

/// Enqueue a TCPv4 segment into the global FQ pacing qdisc using `pacing_rate_bps`
/// computed from BBR or CUBIC.
pub fn fq_enqueue_tcp_v4(
    flow_hash: u64,
    item: FqTxTcpSegment,
    pacing_rate_bps: u64,
    now_ns: u64,
) -> Result<u64, (FqEnqueueError, FqTxTcpSegment)> {
    // `item.segment` already carries the serialized TCP header + payload; add
    // Ethernet (14B) + IPv4 (20B) header overhead once for wire-length pacing.
    let wire_len = item.segment.len().saturating_add(34);
    let net_ns_id = item.net_ns_id;
    let mut state = FQ_TX_QDISC.lock();
    let res = state.qdisc.enqueue_for_ns(
        net_ns_id,
        flow_hash,
        item,
        wire_len,
        pacing_rate_bps,
        now_ns,
    );
    state.publish_mirrors();
    res
}

struct FqDrainGuard {
    armed: bool,
}

impl Drop for FqDrainGuard {
    fn drop(&mut self) {
        if self.armed {
            let mut state = FQ_TX_QDISC.lock();
            state.drain_active = false;
            state.drain_pending = false;
            FQ_TX_DRAIN_ACTIVE.store(false, core::sync::atomic::Ordering::Release);
            state.publish_mirrors();
        }
    }
}

/// Drain up to `budget` ready (`edt_ns <= now_ns`) segments from the global FQ
/// pacing qdisc under a single-drainer claim, invoking `on_event(Some(pkt))`
/// for each ready packet strictly outside the qdisc lock and `on_event(None)`
/// before releasing the drainer claim.
///
/// Concurrent callers arriving while a drain is active record a pending handoff
/// and their latest timestamp under the qdisc lock so the active drainer runs a
/// bounded follow-up pass before releasing ownership, or explicitly raises a
/// deferred `NetTx` softirq when the hard `budget` is exhausted with eligible
/// work still remaining.
pub fn fq_drain_ready_tcp_v4_scoped<F>(now_ns: u64, budget: usize, mut on_event: F) -> usize
where
    F: FnMut(Option<FqTxTcpSegment>),
{
    if budget == 0 {
        return 0;
    }
    let mut effective_now_ns = now_ns;
    let mut guard = FqDrainGuard { armed: false };
    let first_item = {
        let mut state = FQ_TX_QDISC.lock();
        if state.drain_active {
            state.drain_pending = true;
            state.drain_pending_now_ns = state.drain_pending_now_ns.max(now_ns);
            return 0;
        }
        state.drain_active = true;
        state.drain_pending = false;
        state.drain_pending_now_ns = now_ns;
        FQ_TX_RESCHED_PENDING.store(false, core::sync::atomic::Ordering::Release);
        FQ_TX_DRAIN_ACTIVE.store(true, core::sync::atomic::Ordering::Release);
        guard.armed = true;
        let item = state.qdisc.dequeue(effective_now_ns);
        state.publish_mirrors();
        item
    };
    let mut sent = 0usize;
    let mut next_item = first_item;
    let need_kick;

    loop {
        while let Some(item) = next_item {
            on_event(Some(item.payload));
            sent += 1;
            if sent >= budget {
                break;
            }
            next_item = {
                let mut state = FQ_TX_QDISC.lock();
                effective_now_ns = effective_now_ns.max(state.drain_pending_now_ns);
                if let Some(mono) = crate::socket::socket_wait_hooks_monotonic_ns() {
                    effective_now_ns = effective_now_ns.max(mono);
                }
                let item = state.qdisc.dequeue(effective_now_ns);
                state.publish_mirrors();
                item
            };
        }

        // Flush any accumulated TX batch strictly before idle GC, follow-up
        // handoff, or releasing drainer ownership so packet ordering is preserved.
        on_event(None);

        let mut state = FQ_TX_QDISC.lock();
        effective_now_ns = effective_now_ns.max(state.drain_pending_now_ns);
        if let Some(mono) = crate::socket::socket_wait_hooks_monotonic_ns() {
            effective_now_ns = effective_now_ns.max(mono);
        }
        if sent < budget && state.drain_pending {
            state.drain_pending = false;
            next_item = state.qdisc.dequeue(effective_now_ns);
            state.publish_mirrors();
            if next_item.is_some() {
                continue;
            }
        }
        let still_due = state
            .qdisc
            .next_wakeup_ns()
            .is_some_and(|w| w <= effective_now_ns);
        // Use the authoritative eligibility check under the qdisc lock (after
        // incorporating `drain_pending_now_ns` and refreshing monotonic time) so
        // an already-drained empty or future-only queue never leaves
        // `FQ_TX_RESCHED_PENDING` asserted.
        let kick = still_due;
        FQ_TX_RESCHED_PENDING.store(kick, core::sync::atomic::Ordering::Release);
        if state.qdisc.idle_flow_count() > 0 {
            let _ = state
                .qdisc
                .gc_idle_flows_budgeted(effective_now_ns, FQ_DRAIN_GC_BUDGET);
        }
        state.drain_active = false;
        state.drain_pending = false;
        FQ_TX_DRAIN_ACTIVE.store(false, core::sync::atomic::Ordering::Release);
        state.publish_mirrors();
        guard.armed = false;
        need_kick = kick;
        break;
    }

    if need_kick {
        raise_net_tx_softirq();
    }
    sent
}

/// Reclaim up to `budget` idle flow buckets from the global `FQ_TX_QDISC`.
///
/// Invoked from periodic network timer maintenance (`handle_timer_tick`) so
/// short-lived TCP connections do not leave empty flow buckets resident until
/// `FQ_MAX_FLOWS` is reached.
pub fn fq_gc_idle_flows(now_ns: u64, budget: usize) -> usize {
    if budget == 0 || FQ_TX_IDLE_FLOWS.load(core::sync::atomic::Ordering::Acquire) == 0 {
        return 0;
    }
    let mut state = FQ_TX_QDISC.lock();
    let reclaimed = state.qdisc.gc_idle_flows_budgeted(now_ns, budget);
    state.publish_mirrors();
    reclaimed
}

/// Drain up to `budget` ready (`edt_ns <= now_ns`) segments from the global FQ
/// pacing qdisc, invoking `tx_fn` strictly outside the qdisc lock.
pub fn fq_drain_ready_tcp_v4<F>(now_ns: u64, budget: usize, mut tx_fn: F) -> usize
where
    F: FnMut(FqTxTcpSegment),
{
    fq_drain_ready_tcp_v4_scoped(now_ns, budget, |ev| {
        if let Some(pkt) = ev {
            tx_fn(pkt);
        }
    })
}

/// Earliest pending EDT wakeup timestamp across the global FQ TX qdisc (lock-free,
/// safe to call from IRQ context and `NO_HZ_IDLE`).
#[inline]
pub fn fq_tx_next_wakeup_ns() -> Option<u64> {
    let wake = FQ_TX_NEXT_WAKEUP_NS.load(core::sync::atomic::Ordering::Acquire);
    (wake != u64::MAX).then_some(wake)
}

/// Snapshot global FQ TX qdisc counters.
pub fn fq_tx_stats() -> FqStats {
    FQ_TX_QDISC.lock().qdisc.stats()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serialize tests that exercise the global `FQ_TX_QDISC` singleton so
    /// default-parallel `cargo test` runs stay 100% deterministic.
    static GLOBAL_FQ_TEST_LOCK: Mutex<()> = Mutex::new(());

    /// Structural invariant verifier for randomized and regression tests.
    fn assert_qdisc_invariants<T>(q: &FqPacingQdisc<T>) {
        let mut occupied = 0usize;
        let mut vacant = 0usize;
        let mut active_scan = 0usize;
        let mut idle_scan = 0usize;
        let mut non_root_idle_scan = 0usize;
        let mut total_pkts_scan = 0usize;
        let mut min_edt_scan: Option<u64> = None;
        let mut non_root_flows_scan = 0usize;
        let mut non_root_pkts_scan = 0usize;

        let mut per_ns_flows = alloc::vec![0usize; q.ns_slots.len()];
        let mut per_ns_pkts = alloc::vec![0usize; q.ns_slots.len()];
        let mut per_ns_idle = alloc::vec![0usize; q.ns_slots.len()];

        for (i, slot) in q.slots.as_slice().iter().enumerate() {
            match slot {
                FqSlot::Vacant { .. } => {
                    vacant += 1;
                }
                FqSlot::Occupied(f) => {
                    occupied += 1;
                    assert_eq!(q.flow_lookup(f.net_ns_id, f.flow_hash), Some(i as u32));
                    let ns = ns_slot_ref(q.ns_slots.as_slice(), f.ns_slot).expect("valid ns_slot");
                    assert_eq!(ns.net_ns_id, f.net_ns_id);
                    per_ns_flows[f.ns_slot as usize] += 1;
                    per_ns_pkts[f.ns_slot as usize] += f.queue.len();
                    total_pkts_scan += f.queue.len();
                    if f.net_ns_id != 0 {
                        non_root_flows_scan += 1;
                        non_root_pkts_scan += f.queue.len();
                    }
                    match f.list_state {
                        FlowListState::NewActive | FlowListState::OldActive => {
                            active_scan += 1;
                            let head = f.queue.front().expect("active flow must be non-empty");
                            min_edt_scan =
                                Some(min_edt_scan.map_or(head.edt_ns, |m| m.min(head.edt_ns)));
                            let hp = f.heap_pos as usize;
                            assert_eq!(q.ready_heap.as_slice()[hp], (head.edt_ns, i as u32));
                        }
                        FlowListState::Throttled => {
                            active_scan += 1;
                            let head = f.queue.front().expect("throttled flow must be non-empty");
                            min_edt_scan =
                                Some(min_edt_scan.map_or(head.edt_ns, |m| m.min(head.edt_ns)));
                            let hp = f.heap_pos as usize;
                            assert_eq!(q.throttled_heap.as_slice()[hp], (head.edt_ns, i as u32));
                        }
                        FlowListState::Idle => {
                            idle_scan += 1;
                            per_ns_idle[f.ns_slot as usize] += 1;
                            if f.net_ns_id != 0 {
                                non_root_idle_scan += 1;
                            }
                            assert!(f.queue.is_empty());
                            assert_eq!(f.heap_pos, LIST_NONE);
                        }
                    }
                }
            }
        }

        // Verify flow free-list coverage and uniqueness.
        let mut free_seen = alloc::vec![false; q.slots.len()];
        let mut free_count = 0usize;
        let mut fcur = q.free_head;
        while fcur != LIST_NONE {
            let idx = fcur as usize;
            assert!(!free_seen[idx], "cycle in flow free list");
            free_seen[idx] = true;
            free_count += 1;
            match q.slots.as_slice()[idx] {
                FqSlot::Vacant { next_free } => fcur = next_free,
                FqSlot::Occupied(_) => panic!("occupied slot in flow free list"),
            }
        }
        assert_eq!(free_count, vacant);

        // Verify bidirectional flow hash chains cover all occupied slots uniquely.
        let mut hash_seen = alloc::vec![false; q.slots.len()];
        let mut hash_count = 0usize;
        for (b, &head) in q.flow_buckets.iter().enumerate() {
            let mut prev = HASH_NONE;
            let mut cur = head;
            while let Some(idx) = decode_hash_idx(cur) {
                assert!(!hash_seen[idx as usize], "duplicate/cycle in flow hash");
                hash_seen[idx as usize] = true;
                hash_count += 1;
                let f = slot_ref(q.slots.as_slice(), idx).expect("occupied hash entry");
                assert_eq!(hash_flow_bucket(f.net_ns_id, f.flow_hash), b);
                assert_eq!(f.hash_prev, prev);
                prev = cur;
                cur = f.hash_next;
            }
        }
        assert_eq!(hash_count, occupied);

        // Verify namespace slab, counts, hash chains, and free list.
        let mut ns_occ = 0usize;
        let mut ns_vac = 0usize;
        for (i, slot) in q.ns_slots.as_slice().iter().enumerate() {
            match slot {
                NsSlot::Vacant { .. } => ns_vac += 1,
                NsSlot::Occupied(ns) => {
                    ns_occ += 1;
                    assert_eq!(q.ns_lookup(ns.net_ns_id), Some(i as u32));
                    assert_eq!(ns.flows, per_ns_flows[i]);
                    assert_eq!(ns.packets, per_ns_pkts[i]);
                    assert_eq!(ns.idle.len, per_ns_idle[i]);
                    verify_list(
                        q.slots.as_slice(),
                        ns.idle,
                        LinkDim::NsIdle,
                        FlowListState::Idle,
                    );
                }
            }
        }
        assert_eq!(q.live_ns, ns_occ);
        let mut ns_hash_seen = alloc::vec![false; q.ns_slots.len()];
        let mut ns_hash_count = 0usize;
        for (b, &head) in q.ns_buckets.iter().enumerate() {
            let mut prev = HASH_NONE;
            let mut cur = head;
            while let Some(idx) = decode_hash_idx(cur) {
                assert!(!ns_hash_seen[idx as usize], "duplicate/cycle in ns hash");
                ns_hash_seen[idx as usize] = true;
                ns_hash_count += 1;
                let ns = ns_slot_ref(q.ns_slots.as_slice(), idx).expect("occupied ns hash entry");
                assert_eq!(hash_ns_bucket(ns.net_ns_id), b);
                assert_eq!(ns.hash_prev, prev);
                prev = cur;
                cur = ns.hash_next;
            }
        }
        assert_eq!(ns_hash_count, ns_occ);
        let mut ns_free_seen = alloc::vec![false; q.ns_slots.len()];
        let mut ns_free_count = 0usize;
        let mut ncur = q.ns_free_head;
        while ncur != LIST_NONE {
            let idx = ncur as usize;
            assert!(!ns_free_seen[idx], "cycle in ns free list");
            ns_free_seen[idx] = true;
            ns_free_count += 1;
            match q.ns_slots.as_slice()[idx] {
                NsSlot::Vacant { next_free } => ncur = next_free,
                NsSlot::Occupied(_) => panic!("occupied slot in ns free list"),
            }
        }
        assert_eq!(ns_free_count, ns_vac);

        // Verify active and idle intrusive doubly-linked lists.
        verify_list(
            q.slots.as_slice(),
            q.new_active,
            LinkDim::Sched,
            FlowListState::NewActive,
        );
        verify_list(
            q.slots.as_slice(),
            q.old_active,
            LinkDim::Sched,
            FlowListState::OldActive,
        );
        verify_list(
            q.slots.as_slice(),
            q.global_idle,
            LinkDim::Sched,
            FlowListState::Idle,
        );
        verify_list(
            q.slots.as_slice(),
            q.non_root_idle,
            LinkDim::NonRootIdle,
            FlowListState::Idle,
        );

        assert_eq!(q.live_flows, occupied);
        assert_eq!(q.live_flows, active_scan + idle_scan);
        assert_eq!(active_scan, q.ready_heap.len() + q.throttled_heap.len());
        assert_eq!(q.ready_heap.len(), q.new_active.len + q.old_active.len);
        assert_eq!(idle_scan, q.global_idle.len);
        assert_eq!(non_root_idle_scan, q.non_root_idle.len);
        assert_eq!(q.total_packets, total_pkts_scan);
        assert_eq!(q.non_root_flows, non_root_flows_scan);
        assert_eq!(q.non_root_packets, non_root_pkts_scan);
        assert_eq!(q.next_wakeup_ns(), min_edt_scan);
        assert!(q.ready_heap.capacity() >= active_scan);
        assert!(q.throttled_heap.capacity() >= active_scan);

        // Verify heap property for both disjoint heaps.
        for heap in [q.ready_heap.as_slice(), q.throttled_heap.as_slice()] {
            for idx in 1..heap.len() {
                let parent = (idx - 1) / 2;
                assert!(heap[parent].0 <= heap[idx].0, "min-heap order violated");
            }
        }
    }

    fn verify_list<T>(
        slots: &[FqSlot<T>],
        list: ListHead,
        dim: LinkDim,
        expected_state: FlowListState,
    ) {
        let mut count = 0usize;
        let mut prev = LIST_NONE;
        let mut cur = list.head;
        while cur != LIST_NONE {
            let f = slot_ref(slots, cur).expect("list node must be occupied");
            assert_eq!(f.list_state, expected_state);
            let links = f.links(dim);
            assert_eq!(links.prev, prev);
            prev = cur;
            cur = links.next;
            count += 1;
            assert!(count <= slots.len(), "cycle in intrusive list");
        }
        assert_eq!(count, list.len);
        assert_eq!(prev, list.tail);
    }

    #[test]
    fn fq_edt_pacing_enforces_inter_packet_spacing_and_wakeup() {
        mm::publish_heap_budgets();
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        // Rate = 1_000_000 bytes/sec (1 byte per microsecond) -> 1000B packet = 1_000_000 ns spacing.
        let rate_bps = 1_000_000u64;
        let t0 = 10_000_000u64;

        let edt1 = q.enqueue(1, 101, 1000, rate_bps, t0).unwrap();
        let edt2 = q.enqueue(1, 102, 1000, rate_bps, t0).unwrap();
        let edt3 = q.enqueue(1, 103, 1000, rate_bps, t0).unwrap();

        assert_eq!(edt1, t0);
        assert_eq!(edt2, t0 + 1_000_000);
        assert_eq!(edt3, t0 + 2_000_000);
        assert_qdisc_invariants(&q);

        // At t0, only pkt 101 is ready; pkt 102 is throttled until t0 + 1ms.
        assert_eq!(q.dequeue(t0).unwrap().payload, 101);
        assert!(q.dequeue(t0 + 500_000).is_none());
        assert_eq!(q.next_wakeup_ns(), Some(t0 + 1_000_000));
        assert_eq!(q.stats().throttled, 1);
        assert_qdisc_invariants(&q);

        // At t0 + 1ms, pkt 102 releases; at t0 + 2ms, pkt 103 releases.
        assert_eq!(q.dequeue(t0 + 1_000_000).unwrap().payload, 102);
        assert_eq!(q.dequeue(t0 + 2_000_000).unwrap().payload, 103);
        assert!(q.is_empty());
        assert_eq!(q.next_wakeup_ns(), None);
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_drr_new_flow_priority_and_fair_round_robin() {
        mm::publish_heap_budgets();
        let cfg = FqConfig {
            quantum: 1500,
            initial_quantum: 1500,
            ..FqConfig::default()
        };
        let mut q: FqPacingQdisc<&'static str> = FqPacingQdisc::new(cfg);
        let now = 1_000_000u64;

        // Flow A (bulk) enqueues 3 large packets; first dequeue consumes its initial
        // quantum and demotes Flow A to `old_flows`.
        q.enqueue(10, "A1", 1500, 0, now).unwrap();
        q.enqueue(10, "A2", 1500, 0, now).unwrap();
        q.enqueue(10, "A3", 1500, 0, now).unwrap();
        assert_eq!(q.dequeue(now).unwrap().payload, "A1");

        // Flow B (interactive) arrives: gets `new_flow` priority ahead of A2/A3!
        q.enqueue(20, "B1", 500, 0, now).unwrap();
        assert_eq!(q.dequeue(now).unwrap().payload, "B1");

        // Remaining Flow A packets drain cleanly.
        assert_eq!(q.dequeue(now).unwrap().payload, "A2");
        assert_eq!(q.dequeue(now).unwrap().payload, "A3");
        assert!(q.is_empty());
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_horizon_and_limit_drops_are_accounted() {
        mm::publish_heap_budgets();
        let cfg = FqConfig {
            plimit: 4,
            flow_plimit: 2,
            horizon_ns: 5_000_000, // 5ms horizon
            ..FqConfig::default()
        };
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(cfg);
        let now = 1_000u64;

        // Slow pacing rate (1000B / 100_000 B/s = 10ms > 5ms horizon for 2nd pkt).
        assert!(q.enqueue(1, 1, 1000, 100_000, now).is_ok());
        assert_eq!(
            q.enqueue(1, 2, 1000, 100_000, now).unwrap_err().0,
            FqEnqueueError::HorizonExceeded
        );
        assert_eq!(q.stats().drops_horizon, 1);

        // Per-flow packet limit (flow_plimit = 2).
        assert!(q.enqueue(2, 10, 100, 0, now).is_ok());
        assert!(q.enqueue(2, 11, 100, 0, now).is_ok());
        assert_eq!(
            q.enqueue(2, 12, 100, 0, now).unwrap_err().0,
            FqEnqueueError::FlowLimit
        );
        assert_eq!(q.stats().drops_flow_limit, 1);
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_per_namespace_quota_preserves_root_reserve() {
        mm::publish_heap_budgets();
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        let now = 1_000_000u64;
        // Tenant namespace 10 cannot exceed FQ_MAX_FLOWS_PER_NS active flows.
        for f in 0..FQ_MAX_FLOWS_PER_NS {
            assert!(q
                .enqueue_for_ns(10, f as u64, f as u32, 1000, 0, now)
                .is_ok());
        }
        assert_eq!(
            q.enqueue_for_ns(10, 999, 999, 1000, 0, now).unwrap_err().0,
            FqEnqueueError::FlowTableFull
        );
        // Root namespace (0) and another namespace (11) remain unaffected.
        assert!(q.enqueue_for_ns(0, 1, 1, 1000, 0, now).is_ok());
        assert!(q.enqueue_for_ns(11, 2, 2, 1000, 0, now).is_ok());
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_gc_idle_flows_reclaims_1000_flows_and_ops_stay_constant_time() {
        mm::publish_heap_budgets();
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        let t0 = 10_000_000u64;
        let rate_bps = 10_000_000u64; // 10 MB/s -> 1000B = 100us spacing

        // 1. Create 1,000 distinct paced flows and drain all of them.
        for f in 1..=1000u64 {
            assert!(q.enqueue(f, f as u32, 1000, rate_bps, t0).is_ok());
        }
        assert_eq!(q.live_flow_count(), 1000);
        assert_eq!(q.stats().active_flows, 1000);
        for _ in 0..1000 {
            assert!(q.dequeue(t0).is_some());
        }
        assert!(q.is_empty());
        assert_eq!(q.stats().active_flows, 0);
        assert_eq!(q.idle_flow_count(), 1000);
        assert_eq!(q.next_wakeup_ns(), None);
        assert_qdisc_invariants(&q);

        // 2. Even BEFORE idle GC runs, enqueue + dequeue of one segment visits
        // a constant number of buckets (never scanning the 1,000 idle buckets).
        q.op_visits = 0;
        let t_active = t0 + 1_000_000;
        assert!(q.enqueue(9999, 42, 1000, rate_bps, t_active).is_ok());
        assert_eq!(q.next_wakeup_ns(), Some(t_active));
        assert_eq!(q.dequeue(t_active).unwrap().payload, 42);
        assert!(
            q.op_visits <= 4,
            "enqueue + dequeue with 1,000 idle flows must visit O(1) buckets, got {}",
            q.op_visits
        );

        // 3. Advancing time past pacing cooldown and running budgeted timer GC
        // reclaims every single idle bucket and releases empty slab/heap backing.
        let t_gc = t_active + 10_000_000;
        let mut total_reclaimed = 0usize;
        for _ in 0..32 {
            let n = q.gc_idle_flows_budgeted(t_gc, FQ_TIMER_GC_BUDGET);
            total_reclaimed += n;
            if n == 0 {
                break;
            }
        }
        assert_eq!(total_reclaimed, 1001);
        assert_eq!(q.live_flow_count(), 0);
        assert_eq!(q.idle_flow_count(), 0);
        assert_eq!(q.slots.capacity(), 0);
        assert_eq!(q.ns_slots.capacity(), 0);
        assert_eq!(q.ready_heap.capacity(), 0);
        assert_eq!(q.throttled_heap.capacity(), 0);
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_min_heap_tracks_earliest_edt_and_non_root_reclaims_idle_in_o1() {
        mm::publish_heap_budgets();
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        let t0 = 1_000_000u64;

        // Enqueue 3 flows with distinct future EDTs and verify O(1) min-heap order.
        // Flow 1: 2nd pkt at t0 + 3ms; Flow 2: 2nd pkt at t0 + 1ms; Flow 3: 2nd pkt at t0 + 2ms.
        assert!(q.enqueue(1, 10, 1000, 333_334, t0).is_ok());
        assert!(q.enqueue(1, 11, 1000, 333_334, t0).is_ok());
        assert!(q.enqueue(2, 20, 1000, 1_000_000, t0).is_ok());
        assert!(q.enqueue(2, 21, 1000, 1_000_000, t0).is_ok());
        assert!(q.enqueue(3, 30, 1000, 500_000, t0).is_ok());
        assert!(q.enqueue(3, 31, 1000, 500_000, t0).is_ok());

        // Drain the 3 immediate packets at t0.
        for _ in 0..3 {
            assert!(q.dequeue(t0).is_some());
        }
        assert_qdisc_invariants(&q);
        // Earliest wakeup must be Flow 2's 2nd packet (t0 + 1_000_000).
        assert_eq!(q.next_wakeup_ns(), Some(t0 + 1_000_000));
        // Dequeue while all throttled visits 0 buckets thanks to min-heap fast reject.
        q.op_visits = 0;
        assert!(q.dequeue(t0 + 500_000).is_none());
        assert_eq!(q.op_visits, 0);

        // Drain remaining in EDT order and verify next_wakeup_ns tracks each step.
        assert_eq!(q.dequeue(t0 + 1_000_000).unwrap().payload, 21);
        assert_eq!(q.next_wakeup_ns(), Some(t0 + 2_000_000));
        assert_eq!(q.dequeue(t0 + 2_000_000).unwrap().payload, 31);
        assert_eq!(q.next_wakeup_ns(), Some(t0 + 2_999_994));
        assert_eq!(q.dequeue(t0 + 3_000_000).unwrap().payload, 11);
        assert_eq!(q.next_wakeup_ns(), None);
        assert_qdisc_invariants(&q);

        // Non-root namespace hits FQ_MAX_FLOWS_PER_NS, drains them, and reclaims
        // its own idle buckets in O(1) without blocking new flows.
        let ns = 42u64;
        for f in 0..FQ_MAX_FLOWS_PER_NS {
            assert!(q
                .enqueue_for_ns(ns, f as u64, f as u32, 1000, 0, t0)
                .is_ok());
        }
        for _ in 0..FQ_MAX_FLOWS_PER_NS {
            assert!(q.dequeue(t0).is_some());
        }
        q.op_visits = 0;
        assert!(q
            .enqueue_for_ns(ns, 9999, 9999, 1000, 0, t0 + 1_000_000)
            .is_ok());
        assert!(
            q.op_visits <= 4,
            "non-root idle reclamation must be O(1), got {}",
            q.op_visits
        );
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_cooling_prefix_never_blocks_expired_idle_reclamation() {
        mm::publish_heap_budgets();
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        let t0 = 1_000_000u64;
        let ns = 77u64;

        // Fill non-root ns quota: first 32 flows have long cooldown (10s),
        // remaining 224 flows are unpaced (immediately expired at t0).
        for f in 0..32u64 {
            assert!(q.enqueue_for_ns(ns, f, f as u32, 1000, 100, t0).is_ok());
        }
        for f in 32..(FQ_MAX_FLOWS_PER_NS as u64) {
            assert!(q.enqueue_for_ns(ns, f, f as u32, 1000, 0, t0).is_ok());
        }
        for _ in 0..FQ_MAX_FLOWS_PER_NS {
            assert!(q.dequeue(t0).is_some());
        }

        // Despite 32 cooling flows at the head of `ns.idle`, new flow must find
        // and reclaim an expired bucket behind them rather than returning FlowTableFull.
        assert!(q
            .enqueue_for_ns(ns, 10_000, 10_000, 1000, 0, t0 + 1000)
            .is_ok());
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_flow_plimit_zero_rejects_new_flows_before_allocation() {
        mm::publish_heap_budgets();
        let cfg = FqConfig {
            flow_plimit: 0,
            ..FqConfig::default()
        };
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(cfg);
        assert_eq!(
            q.enqueue(1, 42, 100, 0, 1_000).unwrap_err().0,
            FqEnqueueError::FlowLimit
        );
        assert_eq!(q.stats().drops_flow_limit, 1);
        assert_eq!(q.live_flow_count(), 0);
        assert_eq!(q.slots.len(), 0);
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_mixed_throttled_and_ready_flows_dequeue_in_o1_without_scanning_throttled() {
        mm::publish_heap_budgets();
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        let t0 = 10_000_000u64;
        let rate = 1_000_000u64; // 1ms per 1000B

        // Create 500 paced flows, each with 2 packets (1st ready at t0, 2nd at t0 + 1ms).
        for f in 1..=500u64 {
            assert!(q.enqueue(f, (f as u32) * 10, 1000, rate, t0).is_ok());
            assert!(q.enqueue(f, (f as u32) * 10 + 1, 1000, rate, t0).is_ok());
        }
        // Drain the 500 immediate packets -> all 500 flows move to `throttled_heap`.
        for _ in 0..500 {
            assert!(q.dequeue(t0).is_some());
        }
        assert_eq!(q.throttled_heap.len(), 500);
        assert_eq!(q.ready_heap.len(), 0);

        // Enqueue 1 unpaced ready flow at t0 + 100us (still before the 500 throttled flows).
        let t_mid = t0 + 100_000;
        assert!(q.enqueue(9999, 777, 1000, 0, t_mid).is_ok());
        assert_eq!(q.next_wakeup_ns(), Some(t_mid));

        q.op_visits = 0;
        let item = q
            .dequeue(t_mid)
            .expect("ready flow must dequeue immediately");
        assert_eq!(item.payload, 777);
        assert!(
            q.op_visits <= 2,
            "dequeuing ready flow must not scan 500 throttled flows, got {} visits",
            q.op_visits
        );
        assert_eq!(q.next_wakeup_ns(), Some(t0 + 1_000_000));
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_drr_deep_deficit_and_zero_quantum_recover_fairly_without_false_throttle() {
        mm::publish_heap_budgets();
        let cfg = FqConfig {
            quantum: 100,
            initial_quantum: 1,
            ..FqConfig::default()
        };
        let mut q: FqPacingQdisc<&'static str> = FqPacingQdisc::new(cfg);
        let now = 1_000u64;

        // Flow A sends a 1000B jumbo -> credit drops to -999 (10 rounds of debt).
        q.enqueue(1, "A1", 1000, 0, now).unwrap();
        q.enqueue(1, "A2", 50, 0, now).unwrap();
        assert_eq!(q.dequeue(now).unwrap().payload, "A1");

        // Flow B sends a 150B pkt -> credit drops to -149 (2 rounds of debt).
        q.enqueue(2, "B1", 150, 0, now).unwrap();
        q.enqueue(2, "B2", 50, 0, now).unwrap();
        assert_eq!(q.dequeue(now).unwrap().payload, "B1");

        // Flow C sends a 50B pkt -> credit drops to -49 (1 round of debt).
        q.enqueue(3, "C1", 50, 0, now).unwrap();
        q.enqueue(3, "C2", 50, 0, now).unwrap();
        assert_eq!(q.dequeue(now).unwrap().payload, "C1");

        // All three are in `old_active` with negative credit: shared-round recovery
        // must serve C2 first, then B2, then A2 with ZERO false throttles!
        assert_eq!(q.dequeue(now).unwrap().payload, "C2");
        assert_eq!(q.dequeue(now).unwrap().payload, "B2");
        assert_eq!(q.dequeue(now).unwrap().payload, "A2");
        assert_eq!(q.stats().throttled, 0);
        assert_qdisc_invariants(&q);

        // Also verify `quantum == 0` clamps safely to 1 and never stalls.
        let mut qz: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig {
            quantum: 0,
            initial_quantum: 1,
            ..FqConfig::default()
        });
        qz.enqueue(1, 1, 50, 0, now).unwrap();
        qz.enqueue(1, 2, 50, 0, now).unwrap();
        assert_eq!(qz.dequeue(now).unwrap().payload, 1);
        assert_eq!(qz.dequeue(now).unwrap().payload, 2);
        assert_eq!(qz.stats().throttled, 0);
        assert_qdisc_invariants(&qz);
    }

    #[test]
    fn fq_new_flow_burst_is_bounded_so_old_flows_never_starve() {
        mm::publish_heap_budgets();
        let cfg = FqConfig {
            quantum: 1000,
            initial_quantum: 1000,
            ..FqConfig::default()
        };
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(cfg);
        let now = 1_000u64;

        // Flow 1 becomes an old flow with pending work.
        q.enqueue(1, 100, 1000, 0, now).unwrap();
        q.enqueue(1, 101, 1000, 0, now).unwrap();
        assert_eq!(q.dequeue(now).unwrap().payload, 100);

        // Continuously inject new flows: after FQ_NEW_FLOW_BURST_LIMIT new-flow
        // dequeues, old flow 1 must be guaranteed service.
        let mut served_old = false;
        for i in 0..=(FQ_NEW_FLOW_BURST_LIMIT + 2) {
            q.enqueue(1000 + u64::from(i), 2000 + i, 100, 0, now)
                .unwrap();
            let item = q.dequeue(now).unwrap();
            if item.payload == 101 {
                served_old = true;
                break;
            }
        }
        assert!(served_old, "old flow must not starve under new-flow churn");
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_zero_rate_preserves_pacing_debt_and_rejects_sentinel_edt() {
        mm::publish_heap_budgets();
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        let t0 = 5_000_000u64;

        // First packet at 1 MB/s (1000B -> 1ms debt).
        let edt1 = q.enqueue(7, 1, 1000, 1_000_000, t0).unwrap();
        assert_eq!(edt1, t0);
        // Transition to rate=0 must respect existing debt instead of jumping backwards.
        let edt2 = q.enqueue(7, 2, 1000, 0, t0 + 200_000).unwrap();
        assert_eq!(edt2, t0 + 1_000_000);
        // Sentinel `u64::MAX` timestamp is rejected so empty sentinel never collides.
        assert_eq!(
            q.enqueue(8, 3, 100, 0, u64::MAX).unwrap_err().0,
            FqEnqueueError::HorizonExceeded
        );
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_stale_dequeue_clock_demotes_without_early_transmission() {
        mm::publish_heap_budgets();
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        assert!(q.enqueue(1, 10, 100, 0, 2_000).is_ok());
        assert!(q.enqueue(2, 20, 100, 0, 1_000).is_ok());
        // Calling dequeue with an older clock (1_500) must demote flow 1 (edt=2_000)
        // and only serve flow 2 (edt=1_000).
        assert_eq!(q.dequeue(1_500).unwrap().payload, 20);
        assert!(q.dequeue(1_500).is_none());
        assert_eq!(q.dequeue(2_000).unwrap().payload, 10);
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_scoped_drain_handoff_runs_followup_pass_for_concurrent_caller() {
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        // Reset any leftover state from other tests.
        let _ = fq_drain_ready_tcp_v4(u64::MAX - 1, FQ_DEFAULT_PLIMIT, |_| {});
        let _ = fq_gc_idle_flows(u64::MAX - 1, FQ_MAX_FLOWS);

        let t0 = 50_000_000u64;
        let flow = fq_flow_hash_v4(
            0,
            Ipv4Addr([10, 0, 0, 1]),
            Ipv4Addr([10, 0, 0, 2]),
            1234,
            80,
        );
        let mk_seg = |tag: u8| {
            let pkt = WirePacket::try_copy_from_slice(&[tag; 20]).unwrap();
            FqTxTcpSegment {
                src_ip: Some(Ipv4Addr([10, 0, 0, 1])),
                dst_ip: Ipv4Addr([10, 0, 0, 2]),
                net_ns_id: 0,
                ttl: 64,
                tx_device_pin: None,
                segment: pkt,
            }
        };

        assert!(fq_enqueue_tcp_v4(flow, mk_seg(1), 1_000_000, t0).is_ok());
        let mut seen = alloc::vec::Vec::new();
        let mut injected = false;
        let drained = fq_drain_ready_tcp_v4_scoped(t0, 8, |ev| {
            if let Some(pkt) = ev {
                let tag = pkt.segment.as_slice()[0];
                seen.push(tag);
                if !injected {
                    injected = true;
                    // Enqueue a second packet maturing at t0 + 2ms and simulate a
                    // concurrent drainer arriving while ownership is held.
                    assert!(fq_enqueue_tcp_v4(flow, mk_seg(2), 1_000_000, t0).is_ok());
                    let r = fq_drain_ready_tcp_v4_scoped(t0 + 2_000_000, 8, |_| {
                        panic!("concurrent drainer must hand off, not transmit directly");
                    });
                    assert_eq!(r, 0);
                }
            }
        });
        assert_eq!(drained, 2);
        assert_eq!(seen, alloc::vec![1, 2]);
        let _ = fq_gc_idle_flows(t0 + 10_000_000, FQ_MAX_FLOWS);
    }

    #[test]
    fn fq_randomized_operations_preserve_all_invariants() {
        mm::publish_heap_budgets();
        let cfg = FqConfig {
            plimit: 128,
            flow_plimit: 8,
            quantum: 600,
            initial_quantum: 1200,
            horizon_ns: 20_000_000,
            max_rate_bps: 0,
        };
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(cfg);
        let mut seed = 0x5eed_cafe_1234_5678u64;
        let mut next_rand = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let mut now_ns = 10_000_000u64;
        for step in 0..800u32 {
            let r = next_rand();
            match r % 10 {
                0..=4 => {
                    let ns = if (r >> 8) % 3 == 0 {
                        0
                    } else {
                        ((r >> 12) % 5) + 1
                    };
                    let flow = (r >> 20) % 32;
                    let pkt_len = (((r >> 28) % 3000) + 64) as usize;
                    let rate = match (r >> 40) % 4 {
                        0 => 0,
                        1 => 500_000,
                        2 => 2_000_000,
                        _ => 10_000_000,
                    };
                    let _ = q.enqueue_for_ns(ns, flow, step, pkt_len, rate, now_ns);
                }
                5..=7 => {
                    // Occasionally probe with slightly older clock to stress stale-clock demotion.
                    let dq_now = if (r >> 8) % 9 == 0 {
                        now_ns.saturating_sub(250_000)
                    } else {
                        now_ns
                    };
                    let _ = q.dequeue(dq_now);
                }
                8 => {
                    let budget = (((r >> 8) % 16) + 1) as usize;
                    let _ = q.gc_idle_flows_budgeted(now_ns, budget);
                }
                _ => {
                    now_ns = now_ns.saturating_add(((r >> 8) % 1_500_000) + 10_000);
                }
            }
            assert_qdisc_invariants(&q);
        }

        // Drain everything and GC to complete emptiness -> backing must release.
        now_ns = now_ns.saturating_add(100_000_000);
        while q.dequeue(now_ns).is_some() {
            assert_qdisc_invariants(&q);
        }
        q.gc_idle_flows(now_ns.saturating_add(100_000_000));
        assert_eq!(q.live_flow_count(), 0);
        assert_eq!(q.slots.capacity(), 0);
        assert_eq!(q.ns_slots.capacity(), 0);
        assert_eq!(q.ready_heap.capacity(), 0);
        assert_eq!(q.throttled_heap.capacity(), 0);
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_drr_sustained_mixed_packet_sizes_achieve_exact_byte_fairness() {
        mm::publish_heap_budgets();
        for (pkt_a, pkt_b) in [(100usize, 200usize), (100usize, 300usize)] {
            let cfg = FqConfig {
                quantum: 100,
                initial_quantum: 100,
                ..FqConfig::default()
            };
            let mut q: FqPacingQdisc<u8> = FqPacingQdisc::new(cfg);
            let now = 1_000u64;
            let mut bytes_a = 0usize;
            let mut bytes_b = 0usize;

            for _ in 0..4 {
                q.enqueue(1, 1, pkt_a, 0, now).unwrap();
                q.enqueue(2, 2, pkt_b, 0, now).unwrap();
            }

            // Continuously replenish both flows across 240 transmissions and verify
            // cumulative byte divergence remains bounded (exact 1:1 long-run fairness).
            for _ in 0..240 {
                let item = q.dequeue(now).unwrap();
                if item.payload == 1 {
                    bytes_a += pkt_a;
                    q.enqueue(1, 1, pkt_a, 0, now).unwrap();
                } else {
                    bytes_b += pkt_b;
                    q.enqueue(2, 2, pkt_b, 0, now).unwrap();
                }
            }
            let diff = bytes_a.abs_diff(bytes_b);
            assert!(
                diff <= pkt_b,
                "DRR byte fairness drifted for ({pkt_a}B vs {pkt_b}B): A={bytes_a}B, B={bytes_b}B, diff={diff}"
            );
            assert_eq!(q.stats().throttled, 0);
            assert_qdisc_invariants(&q);
        }
    }

    #[test]
    fn fq_drain_budget_exhaustion_kicks_softirq_and_post_flush_handoff_preserves_order() {
        use core::sync::atomic::{AtomicUsize, Ordering};
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let _ = fq_drain_ready_tcp_v4(u64::MAX - 1, FQ_DEFAULT_PLIMIT, |_| {});
        let _ = fq_gc_idle_flows(u64::MAX - 1, FQ_MAX_FLOWS);

        static KICK_COUNT: AtomicUsize = AtomicUsize::new(0);
        fn test_kick() {
            KICK_COUNT.fetch_add(1, Ordering::AcqRel);
        }
        KICK_COUNT.store(0, Ordering::Release);
        *TEST_NET_TX_SOFTIRQ_HOOK.lock() = Some(test_kick);
        struct HookReset;
        impl Drop for HookReset {
            fn drop(&mut self) {
                *TEST_NET_TX_SOFTIRQ_HOOK.lock() = None;
            }
        }
        let _hook_reset = HookReset;

        let t0 = 60_000_000u64;
        let flow = fq_flow_hash_v4(
            0,
            Ipv4Addr([10, 0, 0, 1]),
            Ipv4Addr([10, 0, 0, 2]),
            4000,
            443,
        );
        let mk_seg = |tag: u8| {
            let pkt = WirePacket::try_copy_from_slice(&[tag; 20]).unwrap();
            FqTxTcpSegment {
                src_ip: Some(Ipv4Addr([10, 0, 0, 1])),
                dst_ip: Ipv4Addr([10, 0, 0, 2]),
                net_ns_id: 0,
                ttl: 64,
                tx_device_pin: None,
                segment: pkt,
            }
        };

        // Case A: budget = 1 exhausted while concurrent caller injects ready packet B1.
        // Ownership release must set `fq_tx_resched_pending()` and invoke the TX softirq hook.
        assert!(fq_enqueue_tcp_v4(flow, mk_seg(1), 0, t0).is_ok());
        let mut injected = false;
        let drained = fq_drain_ready_tcp_v4_scoped(t0, 1, |ev| {
            if ev.is_some() && !injected {
                injected = true;
                assert!(fq_enqueue_tcp_v4(flow, mk_seg(2), 0, t0).is_ok());
                let r = fq_drain_ready_tcp_v4_scoped(t0, 4, |_| {
                    panic!("concurrent caller must hand off");
                });
                assert_eq!(r, 0);
            }
        });
        assert_eq!(drained, 1);
        assert!(fq_tx_resched_pending());
        assert_eq!(KICK_COUNT.load(Ordering::Acquire), 1);

        // Follow-up drain consumes packet 2 and clears `fq_tx_resched_pending()`.
        let mut got = alloc::vec::Vec::new();
        let drained2 = fq_drain_ready_tcp_v4(t0, 4, |pkt| got.push(pkt.segment.as_slice()[0]));
        assert_eq!(drained2, 1);
        assert_eq!(got, alloc::vec![2]);
        assert!(!fq_tx_resched_pending());

        // Case B: inject ready packet + handoff during `on_event(None)` flush with remaining
        // budget -> forces the post-flush handoff branch and preserves exact event order.
        assert!(fq_enqueue_tcp_v4(flow, mk_seg(10), 0, t0 + 1_000).is_ok());
        let mut events = alloc::vec::Vec::new();
        let mut injected_on_flush = false;
        let drained3 = fq_drain_ready_tcp_v4_scoped(t0 + 1_000, 4, |ev| match ev {
            Some(pkt) => events.push(pkt.segment.as_slice()[0]),
            None => {
                events.push(0);
                if !injected_on_flush {
                    injected_on_flush = true;
                    assert!(fq_enqueue_tcp_v4(flow, mk_seg(20), 0, t0 + 1_000).is_ok());
                    let r = fq_drain_ready_tcp_v4_scoped(t0 + 1_000, 4, |_| {
                        panic!("concurrent caller during flush must hand off");
                    });
                    assert_eq!(r, 0);
                }
            }
        });
        assert_eq!(drained3, 2);
        assert_eq!(events, alloc::vec![10, 0, 20, 0]);
        assert!(!fq_tx_resched_pending());

        // Case C: budget = 2 where concurrent caller injects packet 2 during the first
        // callback and the active drainer consumes BOTH packets (queue empty at budget
        // exhaustion) -> must NOT set `fq_tx_resched_pending()` or fire softirq hook.
        let kicks_before_c = KICK_COUNT.load(Ordering::Acquire);
        assert!(fq_enqueue_tcp_v4(flow, mk_seg(30), 0, t0 + 2_000).is_ok());
        let mut injected_c = false;
        let drained_c = fq_drain_ready_tcp_v4_scoped(t0 + 2_000, 2, |ev| {
            if ev.is_some() && !injected_c {
                injected_c = true;
                assert!(fq_enqueue_tcp_v4(flow, mk_seg(31), 0, t0 + 2_000).is_ok());
                let r = fq_drain_ready_tcp_v4_scoped(t0 + 2_000, 2, |_| {
                    panic!("concurrent caller must hand off");
                });
                assert_eq!(r, 0);
            }
        });
        assert_eq!(drained_c, 2);
        assert_eq!(fq_tx_next_wakeup_ns(), None);
        assert!(!fq_tx_resched_pending());
        assert_eq!(KICK_COUNT.load(Ordering::Acquire), kicks_before_c);

        // Case D: budget = 1 with single ready packet and concurrent no-op drain during
        // `on_event(None)` -> queue empty, no stale resched flag, no extra kick.
        assert!(fq_enqueue_tcp_v4(flow, mk_seg(40), 0, t0 + 3_000).is_ok());
        let drained_d = fq_drain_ready_tcp_v4_scoped(t0 + 3_000, 1, |ev| {
            if ev.is_none() {
                let r = fq_drain_ready_tcp_v4_scoped(t0 + 3_000, 1, |_| {
                    panic!("concurrent caller during flush must hand off");
                });
                assert_eq!(r, 0);
            }
        });
        assert_eq!(drained_d, 1);
        assert_eq!(fq_tx_next_wakeup_ns(), None);
        assert!(!fq_tx_resched_pending());
        assert_eq!(KICK_COUNT.load(Ordering::Acquire), kicks_before_c);

        // Case E: budget = 1 with one ready packet + one future-paced packet remaining,
        // plus concurrent drain during flush -> preserves exact future wakeup without
        // immediate resched/kick.
        let t_e = t0 + 5_000_000;
        let edt1 = fq_enqueue_tcp_v4(flow, mk_seg(50), 1_000_000, t_e)
            .ok()
            .unwrap();
        let edt2 = fq_enqueue_tcp_v4(flow, mk_seg(51), 1_000_000, t_e)
            .ok()
            .unwrap();
        assert_eq!(edt1, t_e);
        assert!(edt2 > t_e);
        let drained_e = fq_drain_ready_tcp_v4_scoped(t_e, 1, |ev| {
            if ev.is_none() {
                let r = fq_drain_ready_tcp_v4_scoped(t_e, 1, |_| {
                    panic!("concurrent caller during flush must hand off");
                });
                assert_eq!(r, 0);
            }
        });
        assert_eq!(drained_e, 1);
        assert_eq!(fq_tx_next_wakeup_ns(), Some(edt2));
        assert!(!fq_tx_resched_pending());
        assert_eq!(KICK_COUNT.load(Ordering::Acquire), kicks_before_c);

        // Clean up the remaining future-paced packet and idle bucket.
        assert_eq!(fq_drain_ready_tcp_v4(edt2, 4, |_| {}), 1);
        assert_eq!(fq_tx_next_wakeup_ns(), None);
        let _ = fq_gc_idle_flows(edt2 + 10_000_000, FQ_MAX_FLOWS);
    }

    #[test]
    fn fq_zero_rate_bypass_blocked_while_drainer_holds_unflushed_batch() {
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let _ = fq_drain_ready_tcp_v4(u64::MAX - 1, FQ_DEFAULT_PLIMIT, |_| {});
        let _ = fq_gc_idle_flows(u64::MAX - 1, FQ_MAX_FLOWS);

        let t0 = 70_000_000u64;
        let flow = fq_flow_hash_v4(
            0,
            Ipv4Addr([10, 0, 0, 5]),
            Ipv4Addr([10, 0, 0, 6]),
            5555,
            80,
        );
        let pkt = WirePacket::try_copy_from_slice(&[9u8; 20]).unwrap();
        let seg = FqTxTcpSegment {
            src_ip: Some(Ipv4Addr([10, 0, 0, 5])),
            dst_ip: Ipv4Addr([10, 0, 0, 6]),
            net_ns_id: 0,
            ttl: 64,
            tx_device_pin: None,
            segment: pkt,
        };
        assert!(fq_enqueue_tcp_v4(flow, seg, 0, t0).is_ok());
        assert!(fq_has_live_or_inflight_flow_v4(0, flow));

        let mut observed_during_batch = false;
        let mut observed_after_gc_during_flush = false;
        let drained = fq_drain_ready_tcp_v4_scoped(t0, 4, |ev| match ev {
            Some(_) => {
                // Even if periodic timer GC removes the empty idle bucket while this
                // segment sits buffered in `batch_segs`, zero-rate bypass MUST remain blocked!
                let reclaimed = fq_gc_idle_flows(t0 + 10_000_000, FQ_MAX_FLOWS);
                assert_eq!(reclaimed, 1);
                observed_during_batch =
                    fq_needs_zero_rate_check() && fq_has_live_or_inflight_flow_v4(0, flow);
            }
            None => {
                observed_after_gc_during_flush =
                    fq_needs_zero_rate_check() && fq_has_live_or_inflight_flow_v4(0, flow);
            }
        });
        assert_eq!(drained, 1);
        assert!(observed_during_batch);
        assert!(observed_after_gc_during_flush);
        // Once drainer releases ownership and idle flow is gone, fast-path bypass re-opens.
        assert!(!fq_needs_zero_rate_check());
        assert!(!fq_has_live_or_inflight_flow_v4(0, flow));
    }

    #[test]
    fn fq_failed_admission_releases_all_backing_capacities_and_charges() {
        mm::publish_heap_budgets();
        for stage in 0..=3u8 {
            let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
            q.fail_prepare_at = Some(stage);
            assert_eq!(
                q.enqueue_for_ns(5, 42, 99, 1000, 1_000_000, 1_000_000)
                    .unwrap_err()
                    .0,
                FqEnqueueError::NoMemory
            );
            assert_eq!(q.live_flow_count(), 0);
            assert_eq!(q.slots.capacity(), 0, "stage {stage} leaked slots capacity");
            assert_eq!(
                q.ns_slots.capacity(),
                0,
                "stage {stage} leaked ns_slots capacity"
            );
            assert_eq!(
                q.ready_heap.capacity(),
                0,
                "stage {stage} leaked ready_heap capacity"
            );
            assert_eq!(
                q.throttled_heap.capacity(),
                0,
                "stage {stage} leaked throttled_heap capacity"
            );
            assert_qdisc_invariants(&q);
        }
    }
}
