// SPDX-License-Identifier: MIT
//! Linux `sch_fq`-style Fair Queueing (FQ) + Earliest Departure Time (EDT) pacing qdisc.
//!
//! Provides per-flow DRR (Deficit Round-Robin) fair queueing with new-flow
//! priority and nanosecond EDT pacing driven by TCP BBR / CUBIC `pacing_rate_bps`.
//! All internal queues use bounded, fallible heap-admitted containers so traffic
//! bursts or memory pressure degrade cleanly via tail drops and statistics.

use crate::admitted::WirePacket;
use crate::ipv4::Ipv4Addr;
use spin::Mutex;

/// Maximum concurrent active flow buckets per FQ qdisc instance.
pub const FQ_MAX_FLOWS: usize = 1024;
/// Maximum concurrent active flow buckets for a single non-root namespace.
pub const FQ_MAX_FLOWS_PER_NS: usize = FQ_MAX_FLOWS / 4; // 16
/// Flow buckets reserved for the root namespace (`net_ns_id == 0`).
pub const FQ_ROOT_RESERVE_FLOWS: usize = FQ_MAX_FLOWS / 4; // 16
/// Default maximum queued packets per individual flow.
pub const FQ_DEFAULT_FLOW_PLIMIT: usize = 64;
/// Default global maximum queued packets across all flows in one qdisc.
pub const FQ_DEFAULT_PLIMIT: usize = 4096;
/// Maximum queued packets for a single non-root namespace (1/4 of default plimit).
pub const FQ_MAX_PACKETS_PER_NS: usize = FQ_DEFAULT_PLIMIT / 4; // 128
/// Global packet slots reserved for the root namespace (`net_ns_id == 0`).
pub const FQ_ROOT_RESERVE_PACKETS: usize = FQ_DEFAULT_PLIMIT / 4; // 128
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
    /// Computed departure time exceeds `horizon_ns`.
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

/// Default idle-flow GC budget run after each `fq_drain_ready_tcp_v4_scoped` pass.
const FQ_DRAIN_GC_BUDGET: usize = 32;

/// Default idle-flow GC budget per network timer tick (`handle_timer_tick`).
pub const FQ_TIMER_GC_BUDGET: usize = 64;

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
    Idle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LinkDim {
    Sched,
    NsIdle,
    NonRootIdle,
}

#[derive(Debug, Clone, Copy)]
struct NsFqState {
    packets: usize,
    flows: usize,
    idle: ListHead,
}

impl NsFqState {
    const EMPTY: Self = Self {
        packets: 0,
        flows: 0,
        idle: ListHead::EMPTY,
    };
}

struct FqFlow<T> {
    net_ns_id: u64,
    flow_hash: u64,
    pacing_rate_bps: u64,
    time_next_packet_ns: u64,
    credit: i32,
    is_new_flow: bool,
    list_state: FlowListState,
    /// Intrusive link in `new_active`, `old_active`, or `global_idle`.
    sched_links: ListLinks,
    /// Intrusive link in `ns_state[net_ns_id].idle` (only when `Idle`).
    ns_idle_links: ListLinks,
    /// Intrusive link in `non_root_idle` (only when `Idle` and `net_ns_id != 0`).
    non_root_idle_links: ListLinks,
    /// Current position in `edt_heap`, or `LIST_NONE` when idle.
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
    /// O(log F) index mapping `(net_ns_id, flow_hash) -> slot_idx`.
    flow_index: mm::AdmittedMap<(u64, u64), u32>,
    /// Per-namespace O(1) packet/flow counters and idle-flow lists.
    ns_state: mm::AdmittedMap<u64, NsFqState>,
    /// Active (non-empty) new-flow DRR list.
    new_active: ListHead,
    /// Active (non-empty) old-flow DRR list.
    old_active: ListHead,
    /// Global list of empty (idle) flow buckets awaiting reuse or GC.
    global_idle: ListHead,
    /// Global list of non-root idle flow buckets for O(1) non-root reclamation.
    non_root_idle: ListHead,
    /// Indexed binary min-heap of `(head_edt_ns, slot_idx)` for O(1) `next_wakeup_ns()`.
    edt_heap: mm::AdmittedVec<(u64, u32)>,
    total_packets: usize,
    non_root_packets: usize,
    non_root_flows: usize,
    stats: FqStats,
    #[cfg(test)]
    op_visits: usize,
}

impl<T> FqPacingQdisc<T> {
    /// Create a new FQ pacing qdisc with the given [`FqConfig`].
    pub const fn new(cfg: FqConfig) -> Self {
        Self {
            cfg,
            slots: mm::AdmittedVec::new(mm::HeapClass::SocketPayload),
            free_head: LIST_NONE,
            flow_index: mm::AdmittedMap::new(mm::HeapClass::SocketPayload),
            ns_state: mm::AdmittedMap::new(mm::HeapClass::SocketPayload),
            new_active: ListHead::EMPTY,
            old_active: ListHead::EMPTY,
            global_idle: ListHead::EMPTY,
            non_root_idle: ListHead::EMPTY,
            edt_heap: mm::AdmittedVec::new(mm::HeapClass::SocketPayload),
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
    pub fn live_flow_count(&self) -> usize {
        self.flow_index.len()
    }

    /// Number of currently idle (empty) flow buckets awaiting reuse or GC.
    #[inline]
    pub fn idle_flow_count(&self) -> usize {
        self.global_idle.len
    }

    #[inline]
    fn heap_swap(&mut self, a: usize, b: usize) {
        if a == b {
            return;
        }
        let heap = self.edt_heap.as_mut_slice();
        heap.swap(a, b);
        let slot_a = heap[a].1;
        let slot_b = heap[b].1;
        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_a) {
            f.heap_pos = a as u32;
        }
        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_b) {
            f.heap_pos = b as u32;
        }
    }

    fn heap_sift_up(&mut self, mut pos: usize) {
        while pos > 0 {
            let parent = (pos - 1) / 2;
            let heap = self.edt_heap.as_slice();
            if heap[pos].0 < heap[parent].0 {
                self.heap_swap(pos, parent);
                pos = parent;
            } else {
                break;
            }
        }
    }

    fn heap_sift_down(&mut self, mut pos: usize) {
        let len = self.edt_heap.len();
        loop {
            let left = 2 * pos + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let heap = self.edt_heap.as_slice();
            let smallest = if right < len && heap[right].0 < heap[left].0 {
                right
            } else {
                left
            };
            if heap[smallest].0 < heap[pos].0 {
                self.heap_swap(pos, smallest);
                pos = smallest;
            } else {
                break;
            }
        }
    }

    /// Insert `(edt_ns, slot_idx)` into the EDT min-heap. Caller must have
    /// pre-reserved `edt_heap` capacity if needed.
    fn heap_insert(&mut self, slot_idx: u32, edt_ns: u64) -> bool {
        let pos = self.edt_heap.len();
        if self.edt_heap.try_push((edt_ns, slot_idx)).is_err() {
            return false;
        }
        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_idx) {
            f.heap_pos = pos as u32;
        }
        self.heap_sift_up(pos);
        true
    }

    fn heap_update(&mut self, slot_idx: u32, new_edt_ns: u64) {
        let pos = match slot_ref(self.slots.as_slice(), slot_idx) {
            Some(f) if f.heap_pos != LIST_NONE => f.heap_pos as usize,
            _ => return,
        };
        if pos >= self.edt_heap.len() {
            return;
        }
        let old_edt = self.edt_heap.as_slice()[pos].0;
        self.edt_heap.as_mut_slice()[pos].0 = new_edt_ns;
        if new_edt_ns < old_edt {
            self.heap_sift_up(pos);
        } else if new_edt_ns > old_edt {
            self.heap_sift_down(pos);
        }
    }

    fn heap_remove(&mut self, slot_idx: u32) {
        let pos = match slot_ref(self.slots.as_slice(), slot_idx) {
            Some(f) if f.heap_pos != LIST_NONE => f.heap_pos as usize,
            _ => return,
        };
        let last = match self.edt_heap.len().checked_sub(1) {
            Some(l) if pos <= l => l,
            _ => return,
        };
        if pos != last {
            self.heap_swap(pos, last);
        }
        let _ = self.edt_heap.pop();
        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_idx) {
            f.heap_pos = LIST_NONE;
        }
        if pos < self.edt_heap.len() {
            self.heap_sift_up(pos);
            self.heap_sift_down(pos);
        }
    }

    fn link_idle(&mut self, slot_idx: u32, net_ns_id: u64) {
        list_push_back(
            self.slots.as_mut_slice(),
            &mut self.global_idle,
            slot_idx,
            LinkDim::Sched,
        );
        if let Some(ns) = self.ns_state.get_mut(&net_ns_id) {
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

    fn unlink_idle(&mut self, slot_idx: u32, net_ns_id: u64) {
        list_unlink(
            self.slots.as_mut_slice(),
            &mut self.global_idle,
            slot_idx,
            LinkDim::Sched,
        );
        if let Some(ns) = self.ns_state.get_mut(&net_ns_id) {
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
            FlowListState::Idle => return,
        };
        list_unlink(self.slots.as_mut_slice(), list, slot_idx, LinkDim::Sched);
    }

    /// Completely remove an idle flow bucket, freeing its queue backing and
    /// updating all indices and per-namespace counters in O(log F).
    fn remove_idle_slot(&mut self, slot_idx: u32) -> bool {
        let (net_ns_id, flow_hash) = match slot_ref(self.slots.as_slice(), slot_idx) {
            Some(f) if f.list_state == FlowListState::Idle && f.queue.is_empty() => {
                (f.net_ns_id, f.flow_hash)
            }
            _ => return false,
        };
        self.unlink_idle(slot_idx, net_ns_id);
        self.flow_index.remove(&(net_ns_id, flow_hash));
        let remove_ns = if let Some(ns) = self.ns_state.get_mut(&net_ns_id) {
            ns.flows = ns.flows.saturating_sub(1);
            ns.flows == 0 && ns.packets == 0
        } else {
            false
        };
        if remove_ns {
            self.ns_state.remove(&net_ns_id);
        }
        if net_ns_id != 0 {
            self.non_root_flows = self.non_root_flows.saturating_sub(1);
        }
        if let Some(entry) = self.slots.as_mut_slice().get_mut(slot_idx as usize) {
            *entry = FqSlot::Vacant {
                next_free: self.free_head,
            };
            self.free_head = slot_idx;
        }
        true
    }

    /// Find an expired idle bucket (`time_next_packet_ns <= now_ns`) from the
    /// head of `dim`'s idle list in bounded O(1) probes.
    fn find_reclaimable_idle(
        &mut self,
        head_idx: u32,
        dim: LinkDim,
        now_ns: u64,
        max_probes: usize,
    ) -> Option<u32> {
        let mut cur = head_idx;
        let mut probes = 0usize;
        while cur != LIST_NONE && probes < max_probes {
            probes += 1;
            #[cfg(test)]
            {
                self.op_visits += 1;
            }
            let (ready, next) = match slot_ref(self.slots.as_slice(), cur) {
                Some(f) => (
                    f.queue.is_empty() && f.time_next_packet_ns <= now_ns,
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
        if self.total_packets >= self.cfg.plimit {
            self.stats.drops_limit += 1;
            return Err((FqEnqueueError::GlobalLimit, payload));
        }
        if net_ns_id != 0 {
            let root_reserve_pkts = (self.cfg.plimit / 4).min(FQ_ROOT_RESERVE_PACKETS);
            let non_root_cap = self.cfg.plimit.saturating_sub(root_reserve_pkts);
            let ns_pkts = self.ns_state.get(&net_ns_id).map_or(0, |s| s.packets);
            let per_ns_pkt_cap = (self.cfg.plimit / 4).max(1).min(FQ_MAX_PACKETS_PER_NS);
            if ns_pkts >= per_ns_pkt_cap || self.non_root_packets >= non_root_cap {
                self.stats.drops_limit += 1;
                return Err((FqEnqueueError::GlobalLimit, payload));
            }
        }

        let eff_rate = self.effective_rate_bps(pacing_rate_bps);
        let delay_ns = Self::pacing_delay_ns(pkt_len, eff_rate);
        let len_u32 = pkt_len.min(u32::MAX as usize) as u32;

        // O(log F) lookup by `(net_ns_id, flow_hash)`.
        if let Some(&slot_idx) = self.flow_index.get(&(net_ns_id, flow_hash)) {
            #[cfg(test)]
            {
                self.op_visits += 1;
            }
            let (was_idle, edt_ns, was_new, past_cooldown) = {
                let Some(flow) = slot_ref(self.slots.as_slice(), slot_idx) else {
                    self.stats.drops_nomem += 1;
                    return Err((FqEnqueueError::NoMemory, payload));
                };
                if flow.queue.len() >= self.cfg.flow_plimit {
                    self.stats.drops_flow_limit += 1;
                    return Err((FqEnqueueError::FlowLimit, payload));
                }
                let edt_ns = if eff_rate == 0 {
                    now_ns
                } else {
                    flow.time_next_packet_ns.max(now_ns)
                };
                if self.cfg.horizon_ns > 0 && edt_ns.saturating_sub(now_ns) > self.cfg.horizon_ns {
                    self.stats.drops_horizon += 1;
                    return Err((FqEnqueueError::HorizonExceeded, payload));
                }
                (
                    flow.queue.is_empty(),
                    edt_ns,
                    flow.is_new_flow,
                    flow.time_next_packet_ns <= now_ns,
                )
            };

            if was_idle && self.edt_heap.try_reserve(1).is_err() {
                self.stats.drops_nomem += 1;
                return Err((FqEnqueueError::NoMemory, payload));
            }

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
                flow.credit = self.cfg.initial_quantum as i32;
            }
            flow.time_next_packet_ns = edt_ns.saturating_add(delay_ns);
            let become_new = if past_cooldown { true } else { was_new };

            if was_idle {
                self.unlink_idle(slot_idx, net_ns_id);
                self.link_active(slot_idx, become_new);
                let _ = self.heap_insert(slot_idx, edt_ns);
            }

            if let Some(ns) = self.ns_state.get_mut(&net_ns_id) {
                ns.packets = ns.packets.saturating_add(1);
            }
            if net_ns_id != 0 {
                self.non_root_packets = self.non_root_packets.saturating_add(1);
            }
            self.total_packets += 1;
            self.stats.enqueued += 1;
            return Ok(edt_ns);
        }

        // New flow bucket creation: enforce quotas and reclaim idle buckets in O(1).
        const MAX_RECLAIM_PROBES: usize = 16;
        if net_ns_id != 0 {
            let ns_flows = self.ns_state.get(&net_ns_id).map_or(0, |s| s.flows);
            if ns_flows >= FQ_MAX_FLOWS_PER_NS {
                let ns_idle_head = self
                    .ns_state
                    .get(&net_ns_id)
                    .map_or(LIST_NONE, |s| s.idle.head);
                if let Some(victim) = self.find_reclaimable_idle(
                    ns_idle_head,
                    LinkDim::NsIdle,
                    now_ns,
                    MAX_RECLAIM_PROBES,
                ) {
                    self.remove_idle_slot(victim);
                } else {
                    self.stats.drops_limit += 1;
                    return Err((FqEnqueueError::FlowTableFull, payload));
                }
            } else if self.non_root_flows >= FQ_MAX_FLOWS.saturating_sub(FQ_ROOT_RESERVE_FLOWS) {
                let nr_head = self.non_root_idle.head;
                if let Some(victim) = self.find_reclaimable_idle(
                    nr_head,
                    LinkDim::NonRootIdle,
                    now_ns,
                    MAX_RECLAIM_PROBES,
                ) {
                    self.remove_idle_slot(victim);
                } else {
                    self.stats.drops_limit += 1;
                    return Err((FqEnqueueError::FlowTableFull, payload));
                }
            }
        }

        if self.flow_index.len() >= FQ_MAX_FLOWS {
            let idle_head = self.global_idle.head;
            if let Some(victim) =
                self.find_reclaimable_idle(idle_head, LinkDim::Sched, now_ns, MAX_RECLAIM_PROBES)
            {
                self.remove_idle_slot(victim);
            } else {
                self.stats.drops_limit += 1;
                return Err((FqEnqueueError::FlowTableFull, payload));
            }
        }

        let edt_ns = now_ns;
        if self.cfg.horizon_ns > 0 && edt_ns.saturating_sub(now_ns) > self.cfg.horizon_ns {
            self.stats.drops_horizon += 1;
            return Err((FqEnqueueError::HorizonExceeded, payload));
        }

        // Pre-reserve all backing before mutating qdisc state.
        let need_ns = self.ns_state.get(&net_ns_id).is_none();
        let need_slot_push = self.free_head == LIST_NONE;
        if self.flow_index.try_reserve(1).is_err()
            || (need_ns && self.ns_state.try_reserve(1).is_err())
            || (need_slot_push && self.slots.try_reserve(1).is_err())
            || self.edt_heap.try_reserve(1).is_err()
        {
            self.stats.drops_nomem += 1;
            return Err((FqEnqueueError::NoMemory, payload));
        }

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

        if need_ns
            && self
                .ns_state
                .try_insert(net_ns_id, NsFqState::EMPTY)
                .is_err()
        {
            self.stats.drops_nomem += 1;
            let rejected = queue.pop_front_retaining_capacity().unwrap();
            return Err((FqEnqueueError::NoMemory, rejected.payload));
        }

        let flow = FqFlow {
            net_ns_id,
            flow_hash,
            pacing_rate_bps: eff_rate,
            time_next_packet_ns: edt_ns.saturating_add(delay_ns),
            credit: self.cfg.initial_quantum as i32,
            is_new_flow: true,
            list_state: FlowListState::NewActive,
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
            if let Err((_, FqSlot::Occupied(mut flow))) =
                self.slots.try_push(FqSlot::Occupied(flow))
            {
                if need_ns {
                    self.ns_state.remove(&net_ns_id);
                }
                self.stats.drops_nomem += 1;
                let rejected = flow.queue.pop_front_retaining_capacity().unwrap();
                return Err((FqEnqueueError::NoMemory, rejected.payload));
            }
            idx
        };

        let _ = self.flow_index.try_insert((net_ns_id, flow_hash), slot_idx);
        self.link_active(slot_idx, true);
        let _ = self.heap_insert(slot_idx, edt_ns);
        if let Some(ns) = self.ns_state.get_mut(&net_ns_id) {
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
    /// DRR scheduling (prioritizing `new_flows` before `old_flows`).
    ///
    /// Returns `None` if empty or if all queued packets are currently throttled
    /// (`edt_ns > now_ns`).
    pub fn dequeue(&mut self, now_ns: u64) -> Option<FqDequeueItem<T>> {
        if self.total_packets == 0 {
            return None;
        }
        // O(1) min-heap fast reject when every active flow is paced in the future.
        if self
            .edt_heap
            .as_slice()
            .first()
            .is_none_or(|&(earliest, _)| earliest > now_ns)
        {
            self.stats.throttled += 1;
            return None;
        }
        // Pass 1: try ready `new_active` flows first (Linux `sch_fq` low-latency priority).
        if let Some(item) = self.dequeue_from_class(true, now_ns) {
            return Some(item);
        }
        // Pass 2: try ready `old_active` flows.
        if let Some(item) = self.dequeue_from_class(false, now_ns) {
            return Some(item);
        }
        self.stats.throttled += 1;
        None
    }

    fn dequeue_from_class(&mut self, want_new: bool, now_ns: u64) -> Option<FqDequeueItem<T>> {
        let quantum = self.cfg.quantum as i32;
        let active_len = if want_new {
            self.new_active.len
        } else {
            self.old_active.len
        };
        if active_len == 0 {
            return None;
        }

        // Up to 2 passes over ONLY active flows in this class (idle buckets are never visited).
        for _round in 0..2 {
            let pass_len = if want_new {
                self.new_active.len
            } else {
                self.old_active.len
            };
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
                let (ready, credit_ok, demote_to_old) = {
                    let Some(flow) = slot_mut(self.slots.as_mut_slice(), cur) else {
                        break;
                    };
                    let Some(head) = flow.queue.front() else {
                        cur = next;
                        continue;
                    };
                    if head.edt_ns > now_ns {
                        (false, false, false)
                    } else if flow.credit <= 0 {
                        flow.credit = flow.credit.saturating_add(quantum);
                        if flow.is_new_flow {
                            (true, false, true)
                        } else {
                            (true, flow.credit > 0, false)
                        }
                    } else {
                        (true, true, false)
                    }
                };

                if !ready {
                    cur = next;
                    continue;
                }

                if demote_to_old {
                    self.unlink_active(cur, FlowListState::NewActive);
                    self.link_active(cur, false);
                    cur = next;
                    continue;
                }

                if !credit_ok {
                    // Rotate exhausted old flow to tail for fair DRR progress.
                    self.unlink_active(cur, FlowListState::OldActive);
                    self.link_active(cur, false);
                    cur = next;
                    continue;
                }

                // Pop the ready packet from `cur`.
                let (pkt, flow_hash, net_ns_id, new_head_edt, remaining_credit, list_state) = {
                    let flow = slot_mut(self.slots.as_mut_slice(), cur)?;
                    let pkt = flow.queue.pop_front_retaining_capacity()?;
                    flow.credit = flow.credit.saturating_sub(pkt.pkt_len as i32);
                    let new_head_edt = flow.queue.front().map(|p| p.edt_ns);
                    (
                        pkt,
                        flow.flow_hash,
                        flow.net_ns_id,
                        new_head_edt,
                        flow.credit,
                        flow.list_state,
                    )
                };

                if let Some(next_edt) = new_head_edt {
                    self.heap_update(cur, next_edt);
                    if remaining_credit <= 0 {
                        if list_state == FlowListState::NewActive {
                            self.unlink_active(cur, FlowListState::NewActive);
                            self.link_active(cur, false);
                        } else {
                            self.unlink_active(cur, FlowListState::OldActive);
                            self.link_active(cur, false);
                        }
                    }
                } else {
                    // Flow became empty -> remove from active list & heap, link into idle lists.
                    if remaining_credit <= 0 && list_state == FlowListState::NewActive {
                        if let Some(f) = slot_mut(self.slots.as_mut_slice(), cur) {
                            f.is_new_flow = false;
                        }
                    }
                    self.unlink_active(cur, list_state);
                    self.heap_remove(cur);
                    self.link_idle(cur, net_ns_id);
                }

                if let Some(ns) = self.ns_state.get_mut(&net_ns_id) {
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
        }
        None
    }

    /// Return the earliest `edt_ns` among all queued packets in O(1) time
    /// via the indexed min-heap (used to arm the next TX pacing wakeup timer).
    #[inline]
    pub fn next_wakeup_ns(&self) -> Option<u64> {
        self.edt_heap.as_slice().first().map(|&(edt, _)| edt)
    }

    /// Return a snapshot of qdisc counters in O(1) time.
    pub fn stats(&self) -> FqStats {
        FqStats {
            active_flows: self.new_active.len + self.old_active.len,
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
                    f.queue.is_empty() && f.time_next_packet_ns <= now_ns,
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

/// Paced outbound TCPv4 segment stored inside the global [`FQ_TX_QDISC`].
pub struct FqTxTcpSegment {
    pub src_ip: Option<Ipv4Addr>,
    pub dst_ip: Ipv4Addr,
    pub net_ns_id: u64,
    pub ttl: u8,
    pub tx_device_pin: Option<(u32, u64)>,
    pub segment: WirePacket,
}

static FQ_TX_QDISC: Mutex<FqPacingQdisc<FqTxTcpSegment>> =
    Mutex::new(FqPacingQdisc::new(FqConfig {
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
    let mut qdisc = FQ_TX_QDISC.lock();
    let res = qdisc.enqueue_for_ns(
        net_ns_id,
        flow_hash,
        item,
        wire_len,
        pacing_rate_bps,
        now_ns,
    );
    FQ_TX_NEXT_WAKEUP_NS.store(
        qdisc.next_wakeup_ns().unwrap_or(u64::MAX),
        core::sync::atomic::Ordering::Release,
    );
    FQ_TX_IDLE_FLOWS.store(
        qdisc.idle_flow_count(),
        core::sync::atomic::Ordering::Release,
    );
    res
}

/// Serializes concurrent `fq_drain_ready_tcp_v4` callers across dequeue and TX
/// submission so two ready packets of one flow are never transmitted out of order
/// while keeping `FQ_TX_QDISC` unlocked during device TX.
static FQ_TX_DRAINING: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

struct FqDrainGuard;
impl Drop for FqDrainGuard {
    fn drop(&mut self) {
        FQ_TX_DRAINING.store(false, core::sync::atomic::Ordering::Release);
    }
}

/// Drain up to `budget` ready (`edt_ns <= now_ns`) segments from the global FQ
/// pacing qdisc under a single-drainer claim, invoking `on_event(Some(pkt))`
/// for each ready packet strictly outside the qdisc lock and `on_event(None)`
/// once before releasing the drainer claim.
pub fn fq_drain_ready_tcp_v4_scoped<F>(now_ns: u64, budget: usize, mut on_event: F) -> usize
where
    F: FnMut(Option<FqTxTcpSegment>),
{
    if FQ_TX_DRAINING
        .compare_exchange(
            false,
            true,
            core::sync::atomic::Ordering::Acquire,
            core::sync::atomic::Ordering::Relaxed,
        )
        .is_err()
    {
        return 0;
    }
    let _guard = FqDrainGuard;
    let mut sent = 0usize;
    while sent < budget {
        let next = {
            let mut qdisc = FQ_TX_QDISC.lock();
            let item = qdisc.dequeue(now_ns);
            FQ_TX_NEXT_WAKEUP_NS.store(
                qdisc.next_wakeup_ns().unwrap_or(u64::MAX),
                core::sync::atomic::Ordering::Release,
            );
            FQ_TX_IDLE_FLOWS.store(
                qdisc.idle_flow_count(),
                core::sync::atomic::Ordering::Release,
            );
            item
        };
        let Some(item) = next else {
            break;
        };
        on_event(Some(item.payload));
        sent += 1;
    }
    if FQ_TX_IDLE_FLOWS.load(core::sync::atomic::Ordering::Acquire) > 0 {
        let mut qdisc = FQ_TX_QDISC.lock();
        let _ = qdisc.gc_idle_flows_budgeted(now_ns, FQ_DRAIN_GC_BUDGET);
        FQ_TX_IDLE_FLOWS.store(
            qdisc.idle_flow_count(),
            core::sync::atomic::Ordering::Release,
        );
    }
    on_event(None);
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
    let mut qdisc = FQ_TX_QDISC.lock();
    let reclaimed = qdisc.gc_idle_flows_budgeted(now_ns, budget);
    FQ_TX_IDLE_FLOWS.store(
        qdisc.idle_flow_count(),
        core::sync::atomic::Ordering::Release,
    );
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
    FQ_TX_QDISC.lock().stats()
}

#[cfg(test)]
mod tests {
    use super::*;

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

        // At t0, only pkt 101 is ready; pkt 102 is throttled until t0 + 1ms.
        assert_eq!(q.dequeue(t0).unwrap().payload, 101);
        assert!(q.dequeue(t0 + 500_000).is_none());
        assert_eq!(q.next_wakeup_ns(), Some(t0 + 1_000_000));
        assert_eq!(q.stats().throttled, 1);

        // At t0 + 1ms, pkt 102 releases; at t0 + 2ms, pkt 103 releases.
        assert_eq!(q.dequeue(t0 + 1_000_000).unwrap().payload, 102);
        assert_eq!(q.dequeue(t0 + 2_000_000).unwrap().payload, 103);
        assert!(q.is_empty());
        assert_eq!(q.next_wakeup_ns(), None);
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
        // reclaims every single idle bucket until the flow list is empty.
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
    }
}
