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
    /// Pinned TX device ownership generation became stale before admission.
    DeviceStale,
    /// Connection generation was terminally purged while in-flight packets drained.
    ConnectionPurged,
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
    /// Terminal device-dispatch failures during paced TX drain (non-`QueueFull`
    /// errors or unrecoverable unwind releases).
    pub drops_dispatch: u64,
    /// Packets proactively purged due to device revocation/move, stale device pin,
    /// or terminal connection teardown.
    pub drops_purged: u64,
    pub active_flows: usize,
    pub queued_packets: usize,
}

/// One queued packet stamped with its Earliest Departure Time (EDT).
#[derive(Debug)]
pub struct FqPacket<T> {
    pub edt_ns: u64,
    /// Post-serialization pacing horizon (`edt_ns + delay_ns`) attributed to
    /// this packet so partial device-purge preserves surviving in-flight debt.
    next_pkt_time_ns: u64,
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

/// Maximum matured throttled flows promoted in a single `dequeue()` lock hold
/// so simultaneous multi-flow maturation stays bounded under `FQ_TX_QDISC.lock()`.
const FQ_PROMOTE_BUDGET_PER_DEQUEUE: usize = 64;

/// Maximum coalesced segments accumulated per TX batch flush in `drain_paced_tx_queue`
/// so settled commit tokens fit inline on the stack with zero fallible allocation.
pub(crate) const FQ_MAX_COALESCE_BATCH: usize = 32;

/// Retry deferral applied to a flow that hit `TxError::QueueFull` so unrelated
/// healthy devices/flows continue making progress while the saturated NIC drains.
pub(crate) const FQ_BACKPRESSURE_DEFER_NS: u64 = 250_000;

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
const fn hash_flow_bucket(net_ns_id: u64, flow_hash: u64, conn_gen: u64) -> usize {
    let mut x = flow_hash
        ^ net_ns_id.wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ conn_gen.wrapping_mul(0x517c_c1b7_2722_0a95);
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    (x as usize) & (FQ_FLOW_HASH_BUCKETS - 1)
}

#[inline]
const fn hash_conn_bucket(net_ns_id: u64, conn_gen: u64) -> usize {
    let mut x = conn_gen ^ net_ns_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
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
    /// Queue is empty while one or more dequeued packets remain in-flight awaiting
    /// unlocked device dispatch commit or rollback; protected from idle GC and eviction.
    InFlight,
    Idle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeapKind {
    Ready,
    Throttled,
    Idle,
    NonRootIdle,
    Horizon,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LinkDim {
    Sched,
    NonRootIdle,
    InFlight,
}

struct NsFqState {
    net_ns_id: u64,
    packets: usize,
    flows: usize,
    /// Per-namespace indexed binary min-heap of `(time_next_packet_ns, slot_idx)`
    /// for all `Idle` flows in this namespace, providing O(1) earliest-expiry
    /// lookup and O(log FQ_MAX_FLOWS_PER_NS) maintenance under any timestamp order.
    idle_heap: mm::AdmittedVec<(u64, u32)>,
    /// Encoded (`0 = none`, `idx + 1`) doubly-linked hash chain links in `ns_buckets`.
    hash_prev: u32,
    hash_next: u32,
}

impl NsFqState {
    fn new(net_ns_id: u64, idle_heap: mm::AdmittedVec<(u64, u32)>) -> Self {
        Self {
            net_ns_id,
            packets: 0,
            flows: 0,
            idle_heap,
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
    conn_gen: u64,
    time_next_packet_ns: u64,
    /// Optional `(sock_id, wake_at_ns)` armed when TSQ admission/poll rejects
    /// due to `horizon_ns` so writers and pollers wake once pacing debt drains
    /// below the horizon even if `queue` is empty.
    horizon_waiter: Option<(u64, u64)>,
    /// Marked when `purge_connection` tears down this connection while packets
    /// are still in-flight so commit/rollback immediately drops & reclaims the
    /// slot once `in_flight` hits 0.
    conn_purged: bool,
    credit: i64,
    /// Cumulative DRR quantum/shared-round refills applied while this flow had
    /// uncommitted in-flight packets (`in_flight > 0`), canceled on rollback
    /// and cleared on commit so earned refills from completed drains are never
    /// lost while speculative refills cannot inflate credit.
    pending_refill_credit: i64,
    /// Dequeue-call epoch + refill delta for refills applied while `in_flight == 0`
    /// during the same `dequeue_inflight` call that serves this flow.
    call_refill_epoch: u64,
    call_refill_credit: i64,
    /// Count of packets popped by `dequeue_inflight` awaiting unlocked TX commit
    /// or rollback. While > 0, the flow's quota slots remain reserved and the
    /// flow cannot enter `Idle` or be evicted/GC'd.
    in_flight: u32,
    /// Maximum `next_pkt_time_ns` among packets currently in flight for this flow
    /// so partial device purges of queued successors preserve in-flight pacing debt.
    inflight_time_next_packet_ns: u64,
    /// Maximum `next_pkt_time_ns` among packets already transmitted and committed
    /// for this flow so purging queued successors preserves committed pacing debt
    /// while discarding uncommitted stale in-flight tokens does not retain phantom debt.
    committed_time_next_packet_ns: u64,
    /// Set when this flow's head packet was deferred by retryable TX backpressure
    /// (`rollback_inflight` with `defer_ns > 0`), cleared when that head packet is
    /// dequeued again or purged.
    backpressure_deferred: bool,
    is_new_flow: bool,
    list_state: FlowListState,
    /// Encoded (`0 = none`, `idx + 1`) doubly-linked hash chain links in `flow_buckets`.
    hash_prev: u32,
    hash_next: u32,
    /// Encoded (`0 = none`, `idx + 1`) doubly-linked secondary hash chain links in
    /// `conn_buckets` (linked iff `conn_gen != 0`) for expected-O(1) `purge_connection`.
    conn_hash_prev: u32,
    conn_hash_next: u32,
    /// Intrusive link in `new_active`, `old_active`, or `global_idle` (`NONE` when `Throttled`/`InFlight`).
    sched_links: ListLinks,
    /// Intrusive link in `non_root_idle` (only when `Idle` and `net_ns_id != 0`).
    non_root_idle_links: ListLinks,
    /// Intrusive link in `inflight_flows` (only while `in_flight > 0`) for O(k)
    /// scoped-drain commit and unwind cleanup without scanning the flow slab.
    inflight_links: ListLinks,
    /// Current position in `ready_heap` (when `NewActive`/`OldActive`),
    /// `throttled_heap` (when `Throttled`), `idle_heap` (when `Idle`), or `LIST_NONE` (`InFlight`).
    heap_pos: u32,
    /// Current position in `non_root_idle_heap` (when `Idle` and `net_ns_id != 0`),
    /// or `LIST_NONE` otherwise.
    non_root_idle_heap_pos: u32,
    /// Current position in `ns_slots[ns_slot].idle_heap` (when `Idle`), or `LIST_NONE`.
    ns_idle_heap_pos: u32,
    /// Current position in `horizon_heap` (when `horizon_waiter.is_some()`), or `LIST_NONE`.
    horizon_heap_pos: u32,
    queue: mm::AdmittedDeque<FqPacket<T>>,
}

/// Dequeued item carrying reserved in-flight ownership and exact DRR credit delta
/// until the caller either commits transmission or rolls back on `QueueFull`.
#[derive(Debug)]
pub(crate) struct FqInflightItem<T> {
    pub item: FqDequeueItem<T>,
    pub net_ns_id: u64,
    pub slot_idx: u32,
    pub(crate) next_pkt_time_ns: u64,
    pub(crate) credit_delta: i64,
    pub(crate) prev_new_flow_streak: u32,
}

impl<T> FqFlow<T> {
    #[inline]
    fn links(&self, dim: LinkDim) -> ListLinks {
        match dim {
            LinkDim::Sched => self.sched_links,
            LinkDim::NonRootIdle => self.non_root_idle_links,
            LinkDim::InFlight => self.inflight_links,
        }
    }

    #[inline]
    fn links_mut(&mut self, dim: LinkDim) -> &mut ListLinks {
        match dim {
            LinkDim::Sched => &mut self.sched_links,
            LinkDim::NonRootIdle => &mut self.non_root_idle_links,
            LinkDim::InFlight => &mut self.inflight_links,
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

fn list_push_front<T>(slots: &mut [FqSlot<T>], list: &mut ListHead, idx: u32, dim: LinkDim) {
    let old_head = list.head;
    if let Some(flow) = slot_mut(slots, idx) {
        *flow.links_mut(dim) = ListLinks {
            prev: LIST_NONE,
            next: old_head,
        };
    } else {
        return;
    }
    if old_head != LIST_NONE {
        if let Some(head_flow) = slot_mut(slots, old_head) {
            head_flow.links_mut(dim).prev = idx;
        }
    } else {
        list.tail = idx;
    }
    list.head = idx;
    list.len = list.len.saturating_add(1);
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
    /// Intrusive expected-O(1) chained hash table mapping `(net_ns_id, flow_hash, conn_gen) -> slot_idx`
    /// (`0 = empty`, `idx + 1 = slot`).
    flow_buckets: [u32; FQ_FLOW_HASH_BUCKETS],
    /// Intrusive expected-O(1) secondary hash table mapping `(net_ns_id, conn_gen) -> slot_idx`
    /// (`conn_gen != 0` only) so `purge_connection` avoids scanning the flow slab.
    conn_buckets: [u32; FQ_FLOW_HASH_BUCKETS],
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
    /// Disjoint indexed binary min-heap of `(time_next_packet_ns, slot_idx)` for
    /// all `Idle` flows, enabling O(1) earliest-expiry lookup for global quota
    /// reclamation and O(k log N) budgeted idle GC without scanning cooling flows.
    idle_heap: mm::AdmittedVec<(u64, u32)>,
    /// Indexed binary min-heap of `(time_next_packet_ns, slot_idx)` for non-root
    /// (`net_ns_id != 0`) `Idle` flows, enabling O(1) non-root quota reclamation.
    non_root_idle_heap: mm::AdmittedVec<(u64, u32)>,
    /// Indexed binary min-heap of `(wake_at_ns, slot_idx)` for flows with an armed
    /// TSQ `horizon_waiter`, keeping `next_wakeup_ns()` O(1) and due collection O(k log N).
    horizon_heap: mm::AdmittedVec<(u64, u32)>,
    /// Total queued + in-flight reserved packets across all flows.
    total_packets: usize,
    /// Subset of `total_packets` currently popped for unlocked dispatch.
    total_in_flight: usize,
    /// Number of live flows currently in `FlowListState::InFlight` (empty queue, `in_flight > 0`).
    in_flight_empty_flows: usize,
    /// Intrusive list of flows with `in_flight > 0` for O(k) commit/unwind.
    inflight_flows: ListHead,
    /// Count of live flows whose head packet is currently deferred due to retryable
    /// NIC TX ring backpressure (`rollback_inflight` with `defer_ns > 0`).
    backpressure_deferred_flows: usize,
    /// Monotonic counter incremented per `dequeue_inflight` call to separate
    /// same-call speculative refills from refills earned in earlier calls.
    dequeue_epoch: u64,
    non_root_packets: usize,
    non_root_flows: usize,
    stats: FqStats,
    #[cfg(test)]
    op_visits: core::sync::atomic::AtomicUsize,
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
            conn_buckets: [HASH_NONE; FQ_FLOW_HASH_BUCKETS],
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
            idle_heap: mm::AdmittedVec::new(mm::HeapClass::SocketPayload),
            non_root_idle_heap: mm::AdmittedVec::new(mm::HeapClass::SocketPayload),
            horizon_heap: mm::AdmittedVec::new(mm::HeapClass::SocketPayload),
            total_packets: 0,
            total_in_flight: 0,
            in_flight_empty_flows: 0,
            inflight_flows: ListHead::EMPTY,
            backpressure_deferred_flows: 0,
            dequeue_epoch: 0,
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
                drops_dispatch: 0,
                drops_purged: 0,
                active_flows: 0,
                queued_packets: 0,
            },
            #[cfg(test)]
            op_visits: core::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            fail_prepare_at: None,
        }
    }

    #[cfg(test)]
    #[inline]
    fn record_visit(&self) {
        self.op_visits
            .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    }

    #[cfg(test)]
    #[inline]
    fn reset_visits(&self) {
        self.op_visits
            .store(0, core::sync::atomic::Ordering::Relaxed);
    }

    #[cfg(test)]
    #[inline]
    fn visits(&self) -> usize {
        self.op_visits.load(core::sync::atomic::Ordering::Relaxed)
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.total_packets.saturating_sub(self.total_in_flight)
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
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

    /// Returns `true` if at least one live flow is currently deferred by TX backpressure.
    #[inline]
    pub(crate) const fn has_backpressure_deferred(&self) -> bool {
        self.backpressure_deferred_flows > 0
    }

    #[inline]
    fn active_flow_count(&self) -> usize {
        self.ready_heap.len() + self.throttled_heap.len()
    }

    // ------------------------------------------------------------------------
    // Intrusive O(1) Flow & Namespace Hash Indices
    // ------------------------------------------------------------------------

    fn flow_lookup(&self, net_ns_id: u64, flow_hash: u64) -> Option<u32> {
        self.flow_lookup_gen(net_ns_id, flow_hash, 0)
    }

    fn flow_lookup_gen(&self, net_ns_id: u64, flow_hash: u64, conn_gen: u64) -> Option<u32> {
        let bucket = hash_flow_bucket(net_ns_id, flow_hash, conn_gen);
        let mut cur = decode_hash_idx(self.flow_buckets[bucket]);
        while let Some(idx) = cur {
            #[cfg(test)]
            self.record_visit();
            let flow = slot_ref(self.slots.as_slice(), idx)?;
            if flow.net_ns_id == net_ns_id
                && flow.flow_hash == flow_hash
                && flow.conn_gen == conn_gen
            {
                return Some(idx);
            }
            cur = decode_hash_idx(flow.hash_next);
        }
        None
    }

    /// Returns `true` if `(net_ns_id, flow_hash)` currently has a live (queued or
    /// cooling) flow bucket in this qdisc.
    pub(crate) fn has_live_flow(&self, net_ns_id: u64, flow_hash: u64) -> bool {
        self.has_live_flow_gen(net_ns_id, flow_hash, 0)
    }

    /// Returns `true` if `(net_ns_id, flow_hash, conn_gen)` currently has a live
    /// (queued, in-flight, or cooling) flow bucket in this qdisc.
    pub(crate) fn has_live_flow_gen(&self, net_ns_id: u64, flow_hash: u64, conn_gen: u64) -> bool {
        self.flow_lookup_gen(net_ns_id, flow_hash, conn_gen)
            .is_some()
    }

    fn flow_hash_insert(&mut self, slot_idx: u32, net_ns_id: u64, flow_hash: u64, conn_gen: u64) {
        let bucket = hash_flow_bucket(net_ns_id, flow_hash, conn_gen);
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

    fn flow_hash_unlink(&mut self, slot_idx: u32, net_ns_id: u64, flow_hash: u64, conn_gen: u64) {
        let (prev_enc, next_enc) = match slot_ref(self.slots.as_slice(), slot_idx) {
            Some(f) => (f.hash_prev, f.hash_next),
            None => return,
        };
        if let Some(prev_idx) = decode_hash_idx(prev_enc) {
            if let Some(prev_f) = slot_mut(self.slots.as_mut_slice(), prev_idx) {
                prev_f.hash_next = next_enc;
            }
        } else {
            let bucket = hash_flow_bucket(net_ns_id, flow_hash, conn_gen);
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

    /// Returns `true` if any live in-flight slot for `(net_ns_id, conn_gen)` has
    /// already been marked `conn_purged` (preventing cross-hash resurrection while
    /// a purged connection still has in-flight tokens).
    fn is_conn_purged(&self, net_ns_id: u64, conn_gen: u64) -> bool {
        if conn_gen == 0 {
            return false;
        }
        let bucket = hash_conn_bucket(net_ns_id, conn_gen);
        let mut cur = decode_hash_idx(self.conn_buckets[bucket]);
        while let Some(idx) = cur {
            #[cfg(test)]
            self.record_visit();
            let Some(flow) = slot_ref(self.slots.as_slice(), idx) else {
                break;
            };
            if flow.net_ns_id == net_ns_id && flow.conn_gen == conn_gen && flow.conn_purged {
                return true;
            }
            cur = decode_hash_idx(flow.conn_hash_next);
        }
        false
    }

    fn conn_hash_insert(&mut self, slot_idx: u32, net_ns_id: u64, conn_gen: u64) {
        if conn_gen == 0 {
            return;
        }
        let bucket = hash_conn_bucket(net_ns_id, conn_gen);
        let old_head = self.conn_buckets[bucket];
        let enc = encode_hash_idx(slot_idx);
        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_idx) {
            f.conn_hash_prev = HASH_NONE;
            f.conn_hash_next = old_head;
        }
        if let Some(old_idx) = decode_hash_idx(old_head) {
            if let Some(old_f) = slot_mut(self.slots.as_mut_slice(), old_idx) {
                old_f.conn_hash_prev = enc;
            }
        }
        self.conn_buckets[bucket] = enc;
    }

    fn conn_hash_unlink(&mut self, slot_idx: u32, net_ns_id: u64, conn_gen: u64) {
        if conn_gen == 0 {
            return;
        }
        let (prev_enc, next_enc) = match slot_ref(self.slots.as_slice(), slot_idx) {
            Some(f) => (f.conn_hash_prev, f.conn_hash_next),
            None => return,
        };
        if let Some(prev_idx) = decode_hash_idx(prev_enc) {
            if let Some(prev_f) = slot_mut(self.slots.as_mut_slice(), prev_idx) {
                prev_f.conn_hash_next = next_enc;
            }
        } else {
            let bucket = hash_conn_bucket(net_ns_id, conn_gen);
            if self.conn_buckets[bucket] == encode_hash_idx(slot_idx) {
                self.conn_buckets[bucket] = next_enc;
            }
        }
        if let Some(next_idx) = decode_hash_idx(next_enc) {
            if let Some(next_f) = slot_mut(self.slots.as_mut_slice(), next_idx) {
                next_f.conn_hash_prev = prev_enc;
            }
        }
        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_idx) {
            f.conn_hash_prev = HASH_NONE;
            f.conn_hash_next = HASH_NONE;
        }
    }

    fn ns_lookup(&self, net_ns_id: u64) -> Option<u32> {
        let bucket = hash_ns_bucket(net_ns_id);
        let mut cur = decode_hash_idx(self.ns_buckets[bucket]);
        while let Some(idx) = cur {
            #[cfg(test)]
            self.record_visit();
            let ns = ns_slot_ref(self.ns_slots.as_slice(), idx)?;
            if ns.net_ns_id == net_ns_id {
                return Some(idx);
            }
            cur = decode_hash_idx(ns.hash_next);
        }
        None
    }

    /// Insert a new namespace record using pre-reserved capacity or free list.
    fn ns_alloc_reserved(
        &mut self,
        net_ns_id: u64,
        idle_heap: mm::AdmittedVec<(u64, u32)>,
    ) -> Option<u32> {
        let bucket = hash_ns_bucket(net_ns_id);
        let old_head = self.ns_buckets[bucket];
        let mut entry = NsFqState::new(net_ns_id, idle_heap);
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
    // Disjoint Indexed Min-Heaps (`ready_heap`, `throttled_heap`, `idle_heap`, `non_root_idle_heap`)
    // ------------------------------------------------------------------------

    #[inline]
    fn heap_slice(&self, kind: HeapKind) -> &[(u64, u32)] {
        match kind {
            HeapKind::Ready => self.ready_heap.as_slice(),
            HeapKind::Throttled => self.throttled_heap.as_slice(),
            HeapKind::Idle => self.idle_heap.as_slice(),
            HeapKind::NonRootIdle => self.non_root_idle_heap.as_slice(),
            HeapKind::Horizon => self.horizon_heap.as_slice(),
        }
    }

    #[inline]
    fn heap_pos_get(&self, kind: HeapKind, slot_idx: u32) -> u32 {
        match slot_ref(self.slots.as_slice(), slot_idx) {
            Some(f) => match kind {
                HeapKind::NonRootIdle => f.non_root_idle_heap_pos,
                HeapKind::Horizon => f.horizon_heap_pos,
                HeapKind::Ready | HeapKind::Throttled | HeapKind::Idle => f.heap_pos,
            },
            None => LIST_NONE,
        }
    }

    #[inline]
    fn heap_pos_set(&mut self, kind: HeapKind, slot_idx: u32, pos: u32) {
        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_idx) {
            match kind {
                HeapKind::NonRootIdle => f.non_root_idle_heap_pos = pos,
                HeapKind::Horizon => f.horizon_heap_pos = pos,
                HeapKind::Ready | HeapKind::Throttled | HeapKind::Idle => f.heap_pos = pos,
            }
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
                HeapKind::Idle => self.idle_heap.as_mut_slice(),
                HeapKind::NonRootIdle => self.non_root_idle_heap.as_mut_slice(),
                HeapKind::Horizon => self.horizon_heap.as_mut_slice(),
            };
            heap.swap(a, b);
            (heap[a].1, heap[b].1)
        };
        self.heap_pos_set(kind, slot_a, a as u32);
        self.heap_pos_set(kind, slot_b, b as u32);
    }

    fn heap_sift_up(&mut self, kind: HeapKind, mut pos: usize) {
        while pos > 0 {
            #[cfg(test)]
            self.record_visit();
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
            #[cfg(test)]
            self.record_visit();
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

    /// Prepare detached capacity for all indexed heaps so active/throttled/idle
    /// transitions during `dequeue()` never allocate, while leaving live backing
    /// untouched if any preparation step fails.
    fn prepare_heaps_for(
        &mut self,
        target_active: usize,
        target_live: usize,
        target_non_root: usize,
    ) -> Result<
        (
            Option<mm::PreparedAdmittedVecCapacity<(u64, u32)>>,
            Option<mm::PreparedAdmittedVecCapacity<(u64, u32)>>,
            Option<mm::PreparedAdmittedVecCapacity<(u64, u32)>>,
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
            self.ready_heap.prepare_capacity_unowned(need_ready)?
        } else {
            None
        };
        #[cfg(test)]
        if self.should_fail_prepare(3) {
            return Err(mm::AdmittedAllocError::CapacityInvariant);
        }
        let need_throttled = target_active.saturating_sub(self.throttled_heap.len());
        let prep_throttled = if need_throttled > 0 {
            self.throttled_heap
                .prepare_capacity_unowned(need_throttled)?
        } else {
            None
        };
        #[cfg(test)]
        if self.should_fail_prepare(4) {
            return Err(mm::AdmittedAllocError::CapacityInvariant);
        }
        let need_idle = target_live.saturating_sub(self.idle_heap.len());
        let prep_idle = if need_idle > 0 {
            self.idle_heap.prepare_capacity_unowned(need_idle)?
        } else {
            None
        };
        #[cfg(test)]
        if self.should_fail_prepare(5) {
            return Err(mm::AdmittedAllocError::CapacityInvariant);
        }
        let need_nr_idle = target_non_root.saturating_sub(self.non_root_idle_heap.len());
        let prep_nr_idle = if need_nr_idle > 0 {
            self.non_root_idle_heap
                .prepare_capacity_unowned(need_nr_idle)?
        } else {
            None
        };
        #[cfg(test)]
        if self.should_fail_prepare(9) {
            return Err(mm::AdmittedAllocError::CapacityInvariant);
        }
        let need_horizon = target_live.saturating_sub(self.horizon_heap.len());
        let prep_horizon = if need_horizon > 0 {
            self.horizon_heap.prepare_capacity_unowned(need_horizon)?
        } else {
            None
        };
        Ok((
            prep_ready,
            prep_throttled,
            prep_idle,
            prep_nr_idle,
            prep_horizon,
        ))
    }

    fn install_prepared_heaps(
        &mut self,
        prep_ready: Option<mm::PreparedAdmittedVecCapacity<(u64, u32)>>,
        prep_throttled: Option<mm::PreparedAdmittedVecCapacity<(u64, u32)>>,
        prep_idle: Option<mm::PreparedAdmittedVecCapacity<(u64, u32)>>,
        prep_nr_idle: Option<mm::PreparedAdmittedVecCapacity<(u64, u32)>>,
        prep_horizon: Option<mm::PreparedAdmittedVecCapacity<(u64, u32)>>,
    ) {
        if let Some(p) = prep_ready {
            let _ = self.ready_heap.install_prepared(p);
        }
        if let Some(p) = prep_throttled {
            let _ = self.throttled_heap.install_prepared(p);
        }
        if let Some(p) = prep_idle {
            let _ = self.idle_heap.install_prepared(p);
        }
        if let Some(p) = prep_nr_idle {
            let _ = self.non_root_idle_heap.install_prepared(p);
        }
        if let Some(p) = prep_horizon {
            let _ = self.horizon_heap.install_prepared(p);
        }
    }

    /// Insert `(key_ns, slot_idx)` into `kind` heap using pre-reserved capacity.
    fn heap_insert_reserved(&mut self, kind: HeapKind, slot_idx: u32, key_ns: u64) -> bool {
        let pos = self.heap_slice(kind).len();
        let res = match kind {
            HeapKind::Ready => self.ready_heap.push_reserved((key_ns, slot_idx)),
            HeapKind::Throttled => self.throttled_heap.push_reserved((key_ns, slot_idx)),
            HeapKind::Idle => self.idle_heap.push_reserved((key_ns, slot_idx)),
            HeapKind::NonRootIdle => self.non_root_idle_heap.push_reserved((key_ns, slot_idx)),
            HeapKind::Horizon => self.horizon_heap.push_reserved((key_ns, slot_idx)),
        };
        if res.is_err() {
            return false;
        }
        self.heap_pos_set(kind, slot_idx, pos as u32);
        self.heap_sift_up(kind, pos);
        true
    }

    fn heap_update(&mut self, kind: HeapKind, slot_idx: u32, new_key_ns: u64) {
        let raw_pos = self.heap_pos_get(kind, slot_idx);
        if raw_pos == LIST_NONE {
            return;
        }
        let pos = raw_pos as usize;
        let old_key = {
            let heap = match kind {
                HeapKind::Ready => self.ready_heap.as_mut_slice(),
                HeapKind::Throttled => self.throttled_heap.as_mut_slice(),
                HeapKind::Idle => self.idle_heap.as_mut_slice(),
                HeapKind::NonRootIdle => self.non_root_idle_heap.as_mut_slice(),
                HeapKind::Horizon => self.horizon_heap.as_mut_slice(),
            };
            if pos >= heap.len() {
                return;
            }
            let old = heap[pos].0;
            heap[pos].0 = new_key_ns;
            old
        };
        if new_key_ns < old_key {
            self.heap_sift_up(kind, pos);
        } else if new_key_ns > old_key {
            self.heap_sift_down(kind, pos);
        }
    }

    /// Remove `slot_idx` from `kind` heap while retaining already-admitted capacity
    /// so flows can transition states without reallocating.
    fn heap_remove_retaining_capacity(&mut self, kind: HeapKind, slot_idx: u32) {
        let raw_pos = self.heap_pos_get(kind, slot_idx);
        if raw_pos == LIST_NONE {
            return;
        }
        let pos = raw_pos as usize;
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
            HeapKind::Idle => {
                let _ = self.idle_heap.remove_retaining_capacity(last);
            }
            HeapKind::NonRootIdle => {
                let _ = self.non_root_idle_heap.remove_retaining_capacity(last);
            }
            HeapKind::Horizon => {
                let _ = self.horizon_heap.remove_retaining_capacity(last);
            }
        }
        self.heap_pos_set(kind, slot_idx, LIST_NONE);
        if pos < self.heap_slice(kind).len() {
            self.heap_sift_up(kind, pos);
            self.heap_sift_down(kind, pos);
        }
    }

    // ------------------------------------------------------------------------
    // Per-Namespace Indexed Min-Heap (`ns_slots[ns_slot].idle_heap`)
    // ------------------------------------------------------------------------

    #[inline]
    fn ns_idle_heap_swap(&mut self, ns_slot: u32, a: usize, b: usize) {
        if a == b {
            return;
        }
        let Some((slot_a, slot_b)) = ns_slot_mut(self.ns_slots.as_mut_slice(), ns_slot).map(|ns| {
            let heap = ns.idle_heap.as_mut_slice();
            heap.swap(a, b);
            (heap[a].1, heap[b].1)
        }) else {
            return;
        };
        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_a) {
            f.ns_idle_heap_pos = a as u32;
        }
        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_b) {
            f.ns_idle_heap_pos = b as u32;
        }
    }

    fn ns_idle_heap_sift_up(&mut self, ns_slot: u32, mut pos: usize) {
        while pos > 0 {
            #[cfg(test)]
            self.record_visit();
            let parent = (pos - 1) / 2;
            let should_swap = ns_slot_ref(self.ns_slots.as_slice(), ns_slot).is_some_and(|ns| {
                let heap = ns.idle_heap.as_slice();
                heap[pos].0 < heap[parent].0
            });
            if should_swap {
                self.ns_idle_heap_swap(ns_slot, pos, parent);
                pos = parent;
            } else {
                break;
            }
        }
    }

    fn ns_idle_heap_sift_down(&mut self, ns_slot: u32, mut pos: usize) {
        let len = match ns_slot_ref(self.ns_slots.as_slice(), ns_slot) {
            Some(ns) => ns.idle_heap.len(),
            None => return,
        };
        loop {
            let left = 2 * pos + 1;
            if left >= len {
                break;
            }
            #[cfg(test)]
            self.record_visit();
            let right = left + 1;
            let smallest = match ns_slot_ref(self.ns_slots.as_slice(), ns_slot) {
                Some(ns) => {
                    let heap = ns.idle_heap.as_slice();
                    let best = if right < len && heap[right].0 < heap[left].0 {
                        right
                    } else {
                        left
                    };
                    if heap[best].0 < heap[pos].0 {
                        Some(best)
                    } else {
                        None
                    }
                }
                None => None,
            };
            if let Some(child) = smallest {
                self.ns_idle_heap_swap(ns_slot, pos, child);
                pos = child;
            } else {
                break;
            }
        }
    }

    fn ns_idle_heap_insert_reserved(&mut self, ns_slot: u32, slot_idx: u32, key_ns: u64) -> bool {
        let pos = match ns_slot_mut(self.ns_slots.as_mut_slice(), ns_slot) {
            Some(ns) => {
                let p = ns.idle_heap.len();
                if ns.idle_heap.push_reserved((key_ns, slot_idx)).is_err() {
                    return false;
                }
                p
            }
            None => return false,
        };
        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_idx) {
            f.ns_idle_heap_pos = pos as u32;
        }
        self.ns_idle_heap_sift_up(ns_slot, pos);
        true
    }

    fn ns_idle_heap_remove_retaining_capacity(&mut self, ns_slot: u32, slot_idx: u32) {
        let raw_pos = match slot_ref(self.slots.as_slice(), slot_idx) {
            Some(f) => f.ns_idle_heap_pos,
            None => return,
        };
        if raw_pos == LIST_NONE {
            return;
        }
        let pos = raw_pos as usize;
        let last = match ns_slot_ref(self.ns_slots.as_slice(), ns_slot)
            .and_then(|ns| ns.idle_heap.len().checked_sub(1))
        {
            Some(l) if pos <= l => l,
            _ => return,
        };
        if pos != last {
            self.ns_idle_heap_swap(ns_slot, pos, last);
        }
        let new_len = if let Some(ns) = ns_slot_mut(self.ns_slots.as_mut_slice(), ns_slot) {
            let _ = ns.idle_heap.remove_retaining_capacity(last);
            ns.idle_heap.len()
        } else {
            0
        };
        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_idx) {
            f.ns_idle_heap_pos = LIST_NONE;
        }
        if pos < new_len {
            self.ns_idle_heap_sift_up(ns_slot, pos);
            self.ns_idle_heap_sift_down(ns_slot, pos);
        }
    }

    fn ns_idle_heap_update(&mut self, ns_slot: u32, slot_idx: u32, new_key_ns: u64) {
        let raw_pos = match slot_ref(self.slots.as_slice(), slot_idx) {
            Some(f) => f.ns_idle_heap_pos,
            None => return,
        };
        if raw_pos == LIST_NONE {
            return;
        }
        let pos = raw_pos as usize;
        let old_key = match ns_slot_mut(self.ns_slots.as_mut_slice(), ns_slot) {
            Some(ns) => {
                let heap = ns.idle_heap.as_mut_slice();
                if pos >= heap.len() {
                    return;
                }
                let old = heap[pos].0;
                heap[pos].0 = new_key_ns;
                old
            }
            None => return,
        };
        if new_key_ns < old_key {
            self.ns_idle_heap_sift_up(ns_slot, pos);
        } else if new_key_ns > old_key {
            self.ns_idle_heap_sift_down(ns_slot, pos);
        }
    }

    // ------------------------------------------------------------------------
    // Intrusive Active / Throttled / Idle List Management
    // ------------------------------------------------------------------------

    #[inline]
    fn flow_idle_heap_key(flow: &FqFlow<T>) -> u64 {
        if flow.horizon_waiter.is_some() {
            u64::MAX
        } else {
            flow.time_next_packet_ns
        }
    }

    fn update_idle_heap_keys(&mut self, slot_idx: u32, ns_slot: u32, net_ns_id: u64, key_ns: u64) {
        self.heap_update(HeapKind::Idle, slot_idx, key_ns);
        if net_ns_id != 0 {
            self.heap_update(HeapKind::NonRootIdle, slot_idx, key_ns);
        }
        self.ns_idle_heap_update(ns_slot, slot_idx, key_ns);
    }

    fn link_idle(&mut self, slot_idx: u32, ns_slot: u32, net_ns_id: u64) {
        let expiry_ns = match slot_ref(self.slots.as_slice(), slot_idx) {
            Some(f) => Self::flow_idle_heap_key(f),
            None => return,
        };
        list_push_back(
            self.slots.as_mut_slice(),
            &mut self.global_idle,
            slot_idx,
            LinkDim::Sched,
        );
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
        let _ = self.heap_insert_reserved(HeapKind::Idle, slot_idx, expiry_ns);
        if net_ns_id != 0 {
            let _ = self.heap_insert_reserved(HeapKind::NonRootIdle, slot_idx, expiry_ns);
        }
        let _ = self.ns_idle_heap_insert_reserved(ns_slot, slot_idx, expiry_ns);
    }

    fn unlink_idle(&mut self, slot_idx: u32, ns_slot: u32, net_ns_id: u64) {
        self.heap_remove_retaining_capacity(HeapKind::Idle, slot_idx);
        if net_ns_id != 0 {
            self.heap_remove_retaining_capacity(HeapKind::NonRootIdle, slot_idx);
        }
        self.ns_idle_heap_remove_retaining_capacity(ns_slot, slot_idx);
        list_unlink(
            self.slots.as_mut_slice(),
            &mut self.global_idle,
            slot_idx,
            LinkDim::Sched,
        );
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

    fn link_active_front(&mut self, slot_idx: u32, is_new: bool) {
        let target_list = if is_new {
            &mut self.new_active
        } else {
            &mut self.old_active
        };
        list_push_front(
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
            FlowListState::Throttled | FlowListState::InFlight | FlowListState::Idle => return,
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

    /// Promote up to `max_promotions` throttled flows whose head EDT has matured
    /// (`<= now_ns`) into their preserved runnable DRR class (`NewActive` or `OldActive`).
    /// Bounding each pass caps the critical-section duration when many flows mature
    /// simultaneously while `next_wakeup_ns()` keeps remaining matured flows eligible.
    fn promote_matured_throttled(&mut self, now_ns: u64, max_promotions: usize) {
        let mut promoted = 0usize;
        while promoted < max_promotions {
            let Some(&(edt_ns, slot_idx)) = self.throttled_heap.as_slice().first() else {
                break;
            };
            if edt_ns > now_ns {
                break;
            }
            #[cfg(test)]
            self.record_visit();
            self.heap_remove_retaining_capacity(HeapKind::Throttled, slot_idx);
            let is_new = match slot_ref(self.slots.as_slice(), slot_idx) {
                Some(f) => f.is_new_flow,
                None => continue,
            };
            self.link_active(slot_idx, is_new);
            let _ = self.heap_insert_reserved(HeapKind::Ready, slot_idx, edt_ns);
            promoted += 1;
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
        self.idle_heap.clear();
        self.non_root_idle_heap.clear();
        self.horizon_heap.clear();
        self.backpressure_deferred_flows = 0;
        self.new_flow_streak = 0;
    }

    /// Remove an idle flow bucket without releasing slab backing (safe inside a
    /// replacement enqueue transaction).
    fn remove_idle_slot_retaining_backing(&mut self, slot_idx: u32) -> bool {
        let (net_ns_id, ns_slot, flow_hash, conn_gen, was_deferred) =
            match slot_ref(self.slots.as_slice(), slot_idx) {
                Some(f)
                    if f.list_state == FlowListState::Idle
                        && f.queue.is_empty()
                        && f.horizon_waiter.is_none() =>
                {
                    (
                        f.net_ns_id,
                        f.ns_slot,
                        f.flow_hash,
                        f.conn_gen,
                        f.backpressure_deferred,
                    )
                }
                _ => return false,
            };
        if was_deferred {
            self.backpressure_deferred_flows = self.backpressure_deferred_flows.saturating_sub(1);
        }
        self.unlink_idle(slot_idx, ns_slot, net_ns_id);
        self.flow_hash_unlink(slot_idx, net_ns_id, flow_hash, conn_gen);
        self.conn_hash_unlink(slot_idx, net_ns_id, conn_gen);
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

    /// Completely remove an idle flow bucket in O(log N), releasing empty slab/heap
    /// backing once the final live flow disappears.
    fn remove_idle_slot(&mut self, slot_idx: u32) -> bool {
        if !self.remove_idle_slot_retaining_backing(slot_idx) {
            return false;
        }
        self.reclaim_backing_if_empty();
        true
    }

    /// O(1) earliest-expiry lookup in `ns_slots[ns_slot].idle_heap`.
    #[inline]
    fn find_reclaimable_ns_idle(&self, ns_slot: u32, now_ns: u64) -> Option<u32> {
        #[cfg(test)]
        self.record_visit();
        let ns = ns_slot_ref(self.ns_slots.as_slice(), ns_slot)?;
        match ns.idle_heap.as_slice().first() {
            Some(&(expiry_ns, slot_idx)) if expiry_ns != u64::MAX && expiry_ns <= now_ns => {
                Some(slot_idx)
            }
            _ => None,
        }
    }

    /// O(1) earliest-expiry lookup in `idle_heap` or `non_root_idle_heap`.
    #[inline]
    fn find_reclaimable_heap_idle(&self, kind: HeapKind, now_ns: u64) -> Option<u32> {
        #[cfg(test)]
        self.record_visit();
        match self.heap_slice(kind).first() {
            Some(&(expiry_ns, slot_idx)) if expiry_ns != u64::MAX && expiry_ns <= now_ns => {
                Some(slot_idx)
            }
            _ => None,
        }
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
        self.enqueue_for_ns_gen(
            net_ns_id,
            flow_hash,
            0,
            payload,
            pkt_len,
            pacing_rate_bps,
            now_ns,
        )
    }

    /// Enqueue a packet scoped to `(net_ns_id, flow_hash, conn_gen)` so a
    /// replacement connection on the same 4-tuple starts with isolated pacing
    /// state and terminal teardown can purge only its own connection generation.
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_for_ns_gen(
        &mut self,
        net_ns_id: u64,
        flow_hash: u64,
        conn_gen: u64,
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

        // O(1) expected lookup by `(net_ns_id, flow_hash, conn_gen)`.
        if let Some(slot_idx) = self.flow_lookup_gen(net_ns_id, flow_hash, conn_gen) {
            let (old_state, edt_ns, next_pkt_time, was_new, past_cooldown, ns_slot) = {
                let Some(flow) = slot_ref(self.slots.as_slice(), slot_idx) else {
                    self.stats.drops_nomem += 1;
                    return Err((FqEnqueueError::NoMemory, payload));
                };
                if flow.conn_purged {
                    self.stats.drops_purged = self.stats.drops_purged.saturating_add(1);
                    return Err((FqEnqueueError::ConnectionPurged, payload));
                }
                if flow.queue.len().saturating_add(flow.in_flight as usize) >= self.cfg.flow_plimit
                {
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
                if self.cfg.horizon_ns > 0 && edt_ns.saturating_sub(now_ns) > self.cfg.horizon_ns {
                    self.stats.drops_horizon += 1;
                    return Err((FqEnqueueError::HorizonExceeded, payload));
                }
                (
                    flow.list_state,
                    edt_ns,
                    next_pkt_time,
                    flow.is_new_flow,
                    flow.time_next_packet_ns <= now_ns,
                    flow.ns_slot,
                )
            };

            let was_idle = old_state == FlowListState::Idle;
            let was_inflight_empty = old_state == FlowListState::InFlight;
            let prepared_heaps = if was_idle || was_inflight_empty {
                let target_active = self
                    .active_flow_count()
                    .saturating_add(self.in_flight_empty_flows)
                    .saturating_add(usize::from(was_idle));
                match self.prepare_heaps_for(target_active, self.live_flows, self.non_root_flows) {
                    Ok(quad) => Some(quad),
                    Err(_) => {
                        self.stats.drops_nomem += 1;
                        return Err((FqEnqueueError::NoMemory, payload));
                    }
                }
            } else {
                None
            };

            #[cfg(test)]
            if self.should_fail_prepare(6) {
                self.stats.drops_nomem += 1;
                return Err((FqEnqueueError::NoMemory, payload));
            }

            let pkt = FqPacket {
                edt_ns,
                next_pkt_time_ns: next_pkt_time,
                pkt_len: len_u32,
                payload,
            };
            let Some(flow) = slot_mut(self.slots.as_mut_slice(), slot_idx) else {
                return Err((FqEnqueueError::NoMemory, pkt.payload));
            };
            let reserve_needed = (flow.in_flight as usize).saturating_add(1);
            if flow.queue.try_reserve_unowned(reserve_needed).is_err() {
                self.stats.drops_nomem += 1;
                return Err((FqEnqueueError::NoMemory, pkt.payload));
            }
            if let Err(rejected) = flow.queue.push_back_reserved(pkt) {
                self.stats.drops_nomem += 1;
                return Err((FqEnqueueError::NoMemory, rejected.payload));
            }
            if was_idle && past_cooldown {
                flow.is_new_flow = true;
                flow.credit = i64::from(self.cfg.initial_quantum);
                flow.pending_refill_credit = 0;
            }
            if flow.committed_time_next_packet_ns <= now_ns {
                flow.committed_time_next_packet_ns = 0;
            }
            flow.time_next_packet_ns = next_pkt_time;
            let become_new = if was_idle && past_cooldown {
                true
            } else {
                was_new
            };

            if let Some((prep_ready, prep_throttled, prep_idle, prep_nr_idle, prep_horizon)) =
                prepared_heaps
            {
                self.install_prepared_heaps(
                    prep_ready,
                    prep_throttled,
                    prep_idle,
                    prep_nr_idle,
                    prep_horizon,
                );
                if was_idle {
                    self.unlink_idle(slot_idx, ns_slot, net_ns_id);
                } else if was_inflight_empty {
                    self.in_flight_empty_flows = self.in_flight_empty_flows.saturating_sub(1);
                }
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

        // New flow bucket creation: reject cross-hash resurrection of a purged
        // connection generation that still has in-flight tokens.
        if self.is_conn_purged(net_ns_id, conn_gen) {
            self.stats.drops_purged = self.stats.drops_purged.saturating_add(1);
            return Err((FqEnqueueError::ConnectionPurged, payload));
        }

        // New flow bucket creation: transactional admission.
        // 1. Identify any quota-scoped eviction victim without mutating state yet.
        let mut victim: Option<u32> = None;
        if net_ns_id != 0 {
            let ns_flows = existing_ns_slot
                .and_then(|s| ns_slot_ref(self.ns_slots.as_slice(), s))
                .map_or(0, |s| s.flows);
            if ns_flows >= FQ_MAX_FLOWS_PER_NS {
                if let Some(v) =
                    existing_ns_slot.and_then(|s| self.find_reclaimable_ns_idle(s, now_ns))
                {
                    victim = Some(v);
                } else {
                    self.stats.drops_limit += 1;
                    return Err((FqEnqueueError::FlowTableFull, payload));
                }
            } else if self.non_root_flows >= FQ_MAX_FLOWS.saturating_sub(FQ_ROOT_RESERVE_FLOWS) {
                if let Some(v) = self.find_reclaimable_heap_idle(HeapKind::NonRootIdle, now_ns) {
                    victim = Some(v);
                } else {
                    self.stats.drops_limit += 1;
                    return Err((FqEnqueueError::FlowTableFull, payload));
                }
            }
        }

        if victim.is_none() && self.live_flows >= FQ_MAX_FLOWS {
            if let Some(v) = self.find_reclaimable_heap_idle(HeapKind::Idle, now_ns) {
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
        let victim_frees_ns = victim.is_some_and(|v| {
            slot_ref(self.slots.as_slice(), v)
                .and_then(|f| ns_slot_ref(self.ns_slots.as_slice(), f.ns_slot))
                .is_some_and(|ns| ns.flows == 1 && ns.packets == 0)
        });
        let victim_is_non_root = victim
            .is_some_and(|v| slot_ref(self.slots.as_slice(), v).is_some_and(|f| f.net_ns_id != 0));
        let need_ns = existing_ns_slot.is_none();
        let need_ns_push = need_ns && self.ns_free_head == LIST_NONE && !victim_frees_ns;
        let need_slot_push = victim.is_none() && self.free_head == LIST_NONE;
        let target_active = self
            .active_flow_count()
            .saturating_add(self.in_flight_empty_flows)
            .saturating_add(1);
        let target_live = if victim.is_some() {
            self.live_flows
        } else {
            self.live_flows.saturating_add(1)
        };
        let target_non_root = self
            .non_root_flows
            .saturating_sub(usize::from(victim_is_non_root))
            .saturating_add(usize::from(net_ns_id != 0));

        // Queue slots are shared scheduler metadata. The segment's WirePacket
        // retains its independent payload charge as it moves through the queue.
        let mut queue = mm::AdmittedDeque::new(mm::HeapClass::SocketPayload);
        if queue.try_reserve_unowned(1).is_err() {
            self.stats.drops_nomem += 1;
            return Err((FqEnqueueError::NoMemory, payload));
        }
        let pkt = FqPacket {
            edt_ns,
            next_pkt_time_ns: next_pkt_time,
            pkt_len: len_u32,
            payload,
        };
        if let Err(rejected) = queue.push_back_reserved(pkt) {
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
            match self.ns_slots.prepare_capacity_unowned(1) {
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
            match self.slots.prepare_capacity_unowned(1) {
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

        let victim_frees_same_ns = victim_frees_ns
            && victim.is_some_and(|v| {
                slot_ref(self.slots.as_slice(), v).is_some_and(|f| f.net_ns_id == net_ns_id)
            });
        let need_fresh_ns_idle = need_ns || victim_frees_same_ns;
        let mut fresh_ns_idle = if need_fresh_ns_idle {
            #[cfg(test)]
            if self.should_fail_prepare(7) {
                self.stats.drops_nomem += 1;
                let rejected = queue.pop_front_retaining_capacity().unwrap();
                return Err((FqEnqueueError::NoMemory, rejected.payload));
            }
            let mut v: mm::AdmittedVec<(u64, u32)> =
                mm::AdmittedVec::new(mm::HeapClass::SocketPayload);
            if v.try_reserve_unowned(1).is_err() {
                self.stats.drops_nomem += 1;
                let rejected = queue.pop_front_retaining_capacity().unwrap();
                return Err((FqEnqueueError::NoMemory, rejected.payload));
            }
            Some(v)
        } else {
            None
        };
        let prep_ns_idle = if let Some(s) = existing_ns_slot.filter(|_| !need_fresh_ns_idle) {
            let victim_in_same_ns = victim.is_some_and(|v| {
                slot_ref(self.slots.as_slice(), v).is_some_and(|f| f.ns_slot == s)
            });
            let need = ns_slot_ref(self.ns_slots.as_slice(), s).map_or(0, |ns| {
                let target_ns_flows = ns
                    .flows
                    .saturating_sub(usize::from(victim_in_same_ns))
                    .saturating_add(1);
                target_ns_flows.saturating_sub(ns.idle_heap.len())
            });
            if need > 0 {
                #[cfg(test)]
                if self.should_fail_prepare(8) {
                    self.stats.drops_nomem += 1;
                    let rejected = queue.pop_front_retaining_capacity().unwrap();
                    return Err((FqEnqueueError::NoMemory, rejected.payload));
                }
                match ns_slot_mut(self.ns_slots.as_mut_slice(), s) {
                    Some(ns) => match ns.idle_heap.prepare_capacity_unowned(need) {
                        Ok(p) => p,
                        Err(_) => {
                            self.stats.drops_nomem += 1;
                            let rejected = queue.pop_front_retaining_capacity().unwrap();
                            return Err((FqEnqueueError::NoMemory, rejected.payload));
                        }
                    },
                    None => None,
                }
            } else {
                None
            }
        } else {
            None
        };

        let (prep_ready, prep_throttled, prep_idle, prep_nr_idle, prep_horizon) =
            match self.prepare_heaps_for(target_active, target_live, target_non_root) {
                Ok(quint) => quint,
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
        if let (Some(s), Some(p)) = (existing_ns_slot, prep_ns_idle) {
            if let Some(ns) = ns_slot_mut(self.ns_slots.as_mut_slice(), s) {
                let _ = ns.idle_heap.install_prepared(p);
            }
        }
        self.install_prepared_heaps(
            prep_ready,
            prep_throttled,
            prep_idle,
            prep_nr_idle,
            prep_horizon,
        );

        if let Some(v) = victim {
            self.remove_idle_slot_retaining_backing(v);
        }

        // Re-resolve namespace slot after victim removal (victim may have been the
        // sole flow in `net_ns_id`, which freed that ns slot onto `ns_free_head`).
        let ns_slot = match self.ns_lookup(net_ns_id) {
            Some(s) => s,
            None => match self.ns_alloc_reserved(
                net_ns_id,
                fresh_ns_idle
                    .take()
                    .unwrap_or_else(|| mm::AdmittedVec::new(mm::HeapClass::SocketPayload)),
            ) {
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
            conn_gen,
            time_next_packet_ns: next_pkt_time,
            horizon_waiter: None,
            conn_purged: false,
            credit: i64::from(self.cfg.initial_quantum),
            pending_refill_credit: 0,
            call_refill_epoch: 0,
            call_refill_credit: 0,
            in_flight: 0,
            inflight_time_next_packet_ns: 0,
            committed_time_next_packet_ns: 0,
            backpressure_deferred: false,
            is_new_flow: true,
            list_state: FlowListState::NewActive,
            hash_prev: HASH_NONE,
            hash_next: HASH_NONE,
            conn_hash_prev: HASH_NONE,
            conn_hash_next: HASH_NONE,
            sched_links: ListLinks::NONE,
            non_root_idle_links: ListLinks::NONE,
            inflight_links: ListLinks::NONE,
            heap_pos: LIST_NONE,
            non_root_idle_heap_pos: LIST_NONE,
            ns_idle_heap_pos: LIST_NONE,
            horizon_heap_pos: LIST_NONE,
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
        self.flow_hash_insert(slot_idx, net_ns_id, flow_hash, conn_gen);
        self.conn_hash_insert(slot_idx, net_ns_id, conn_gen);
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
        self.record_visit();
        Ok(edt_ns)
    }

    /// Compute the exact number of `wire_len`-byte segments that can be enqueued
    /// for `(net_ns_id, flow_hash)` at `now_ns` without hitting per-flow
    /// `flow_plimit`, `horizon_ns`, or timestamp representability limits (TCP
    /// Small Queues / TSQ pacing backpressure). Global/per-namespace packet and
    /// flow-table quotas are intentionally enforced at enqueue time rather than
    /// here because no global-quota wakeup waiter exists for them.
    pub fn flow_available_slots(
        &self,
        net_ns_id: u64,
        flow_hash: u64,
        wire_len: usize,
        pacing_rate_bps: u64,
        now_ns: u64,
    ) -> usize {
        self.flow_available_slots_inner(net_ns_id, flow_hash, 0, wire_len, pacing_rate_bps, now_ns)
            .0
    }

    /// Compute available TSQ slots for `(net_ns_id, flow_hash, conn_gen)` and,
    /// when `horizon_ns` is the active blocker and `sock_id` is supplied, arm a
    /// horizon wakeup deadline on the flow so blocking writers / pollers wake
    /// once `time_next_packet_ns - horizon_ns` is reached even on an empty queue.
    #[allow(clippy::too_many_arguments)]
    pub fn flow_available_slots_for_conn(
        &mut self,
        net_ns_id: u64,
        flow_hash: u64,
        conn_gen: u64,
        sock_id: Option<u64>,
        wire_len: usize,
        pacing_rate_bps: u64,
        now_ns: u64,
    ) -> usize {
        let (avail, horizon_blocked_wake_ns) = self.flow_available_slots_inner(
            net_ns_id,
            flow_hash,
            conn_gen,
            wire_len,
            pacing_rate_bps,
            now_ns,
        );
        if avail == 0 {
            if let (Some(sid), Some(wake_at_ns)) = (sock_id, horizon_blocked_wake_ns) {
                if let Some(slot_idx) = self.flow_lookup_gen(net_ns_id, flow_hash, conn_gen) {
                    let (had_waiter, is_idle, ns_slot, flow_ns) =
                        match slot_mut(self.slots.as_mut_slice(), slot_idx) {
                            Some(flow) if !flow.conn_purged => {
                                let had = flow.horizon_waiter.is_some();
                                flow.horizon_waiter = Some((sid, wake_at_ns));
                                (
                                    had,
                                    flow.list_state == FlowListState::Idle,
                                    flow.ns_slot,
                                    flow.net_ns_id,
                                )
                            }
                            _ => return avail,
                        };
                    if had_waiter {
                        self.heap_update(HeapKind::Horizon, slot_idx, wake_at_ns);
                    } else {
                        let _ = self.heap_insert_reserved(HeapKind::Horizon, slot_idx, wake_at_ns);
                        if is_idle {
                            self.update_idle_heap_keys(slot_idx, ns_slot, flow_ns, u64::MAX);
                        }
                    }
                }
            }
        }
        avail
    }

    fn flow_available_slots_inner(
        &self,
        net_ns_id: u64,
        flow_hash: u64,
        conn_gen: u64,
        wire_len: usize,
        pacing_rate_bps: u64,
        now_ns: u64,
    ) -> (usize, Option<u64>) {
        if self.cfg.flow_plimit == 0 || now_ns == u64::MAX {
            return (0, None);
        }
        let eff_rate = self.effective_rate_bps(pacing_rate_bps);
        let len_u32 = wire_len.min(u32::MAX as usize) as u32;
        let delay_ns = Self::pacing_delay_ns(len_u32 as usize, eff_rate);
        let (flow_len, flow_next_ns) = match self
            .flow_lookup_gen(net_ns_id, flow_hash, conn_gen)
            .and_then(|idx| slot_ref(self.slots.as_slice(), idx))
        {
            Some(f) if f.conn_purged => return (0, None),
            Some(f) => (
                f.queue.len().saturating_add(f.in_flight as usize),
                f.time_next_packet_ns,
            ),
            None => {
                if self.is_conn_purged(net_ns_id, conn_gen) {
                    return (0, None);
                }
                (0usize, now_ns)
            }
        };
        let plimit_avail = self.cfg.flow_plimit.saturating_sub(flow_len);
        if plimit_avail == 0 {
            return (0, None);
        }
        // Preserve outstanding pacing debt even when `eff_rate == 0`, matching `enqueue_for_ns_gen`.
        let first_edt = flow_next_ns.max(now_ns);
        if first_edt
            .checked_add(delay_ns)
            .is_none_or(|t| t == u64::MAX)
        {
            return (0, None);
        }
        let max_rep = if delay_ns > 0 {
            (((u64::MAX - 1) - first_edt) / delay_ns).min(usize::MAX as u64) as usize
        } else {
            plimit_avail
        };
        if self.cfg.horizon_ns > 0 {
            let lead_ns = first_edt.saturating_sub(now_ns);
            if lead_ns > self.cfg.horizon_ns {
                return (0, Some(first_edt.saturating_sub(self.cfg.horizon_ns)));
            }
            if delay_ns > 0 {
                let rem_horizon = self.cfg.horizon_ns.saturating_sub(lead_ns);
                let horizon_avail =
                    1usize.saturating_add((rem_horizon / delay_ns).min(usize::MAX as u64) as usize);
                return (plimit_avail.min(max_rep).min(horizon_avail), None);
            }
        }
        (plimit_avail.min(max_rep), None)
    }

    /// When a flow's `time_next_packet_ns` decreases (due to stripped
    /// uncommitted pacing debt or partial purge), advance any armed
    /// `horizon_waiter` deadline so blocked writers wake as soon as the reduced
    /// debt falls within `horizon_ns`.
    fn reconcile_horizon_waiter_after_debt_drop(&mut self, slot_idx: u32) {
        let updated = match slot_mut(self.slots.as_mut_slice(), slot_idx) {
            Some(flow) => {
                if let Some((sid, old_wake_ns)) = flow.horizon_waiter {
                    let new_wake_ns = flow.time_next_packet_ns.saturating_sub(self.cfg.horizon_ns);
                    if new_wake_ns < old_wake_ns {
                        flow.horizon_waiter = Some((sid, new_wake_ns));
                        Some(new_wake_ns)
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            None => None,
        };
        if let Some(new_wake_ns) = updated {
            self.heap_update(HeapKind::Horizon, slot_idx, new_wake_ns);
        }
    }

    /// Dequeue the next eligible packet whose `edt_ns <= now_ns` using fair
    /// DRR scheduling and immediately commit its slot/quota release.
    pub fn dequeue(&mut self, now_ns: u64) -> Option<FqDequeueItem<T>> {
        let tok = self.dequeue_inflight(now_ns)?;
        self.commit_inflight(tok.slot_idx, tok.net_ns_id, true, tok.next_pkt_time_ns);
        Some(tok.item)
    }

    /// Dequeue the next eligible packet while keeping its packet quota and flow
    /// bucket pinned (`in_flight > 0`) until the caller finishes unlocked device
    /// dispatch and invokes [`Self::commit_inflight`] or [`Self::rollback_inflight`].
    pub(crate) fn dequeue_inflight(&mut self, now_ns: u64) -> Option<FqInflightItem<T>> {
        if self.len() == 0 {
            return None;
        }
        // O(1) min-heap fast reject when every active flow is paced in the future.
        if self
            .next_packet_wakeup_ns()
            .is_none_or(|earliest| earliest > now_ns)
        {
            self.stats.throttled += 1;
            return None;
        }

        // Promote a bounded batch of matured throttled flows so simultaneous
        // multi-flow maturation stays bounded under the qdisc spinlock.
        self.promote_matured_throttled(now_ns, FQ_PROMOTE_BUDGET_PER_DEQUEUE);
        self.dequeue_epoch = self.dequeue_epoch.wrapping_add(1);
        if self.dequeue_epoch == 0 {
            self.dequeue_epoch = 1;
        }

        if self.old_active.len == 0 {
            self.new_flow_streak = 0;
        }

        // Bounded new-flow priority: after `FQ_NEW_FLOW_BURST_LIMIT` consecutive
        // new-flow transmissions while runnable old flows wait, serve one old flow.
        let prev_streak = self.new_flow_streak;
        if self.old_active.len > 0 && self.new_flow_streak >= FQ_NEW_FLOW_BURST_LIMIT {
            if let Some(mut item) = self.dequeue_old_with_recovery(now_ns) {
                item.prev_new_flow_streak = prev_streak;
                self.new_flow_streak = 0;
                return Some(item);
            }
            // All previously-old flows were stale-clock demoted to throttled.
            self.new_flow_streak = 0;
        }

        // Pass 1: try runnable `new_active` flows first.
        if let Some(mut item) = self.dequeue_single_pass(true, now_ns) {
            item.prev_new_flow_streak = prev_streak;
            if self.old_active.len > 0 {
                self.new_flow_streak = self.new_flow_streak.saturating_add(1);
            } else {
                self.new_flow_streak = 0;
            }
            return Some(item);
        }

        // Pass 2 (+ shared-round deficit recovery if needed): serve `old_active`.
        if let Some(mut item) = self.dequeue_old_with_recovery(now_ns) {
            item.prev_new_flow_streak = prev_streak;
            self.new_flow_streak = 0;
            return Some(item);
        }

        self.stats.throttled += 1;
        None
    }

    fn dequeue_old_with_recovery(&mut self, now_ns: u64) -> Option<FqInflightItem<T>> {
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
            let epoch = self.dequeue_epoch;
            let mut cur = self.old_active.head;
            let mut remaining = self.old_active.len;
            while cur != LIST_NONE && remaining > 0 {
                remaining -= 1;
                let next = match slot_mut(self.slots.as_mut_slice(), cur) {
                    Some(f) => {
                        f.credit = f.credit.saturating_add(add_credit);
                        if f.in_flight > 0 {
                            f.pending_refill_credit =
                                f.pending_refill_credit.saturating_add(add_credit);
                        } else if f.call_refill_epoch == epoch {
                            f.call_refill_credit = f.call_refill_credit.saturating_add(add_credit);
                        } else {
                            f.call_refill_epoch = epoch;
                            f.call_refill_credit = add_credit;
                        }
                        f.sched_links.next
                    }
                    None => break,
                };
                cur = next;
            }
        }
        self.dequeue_single_pass(false, now_ns)
    }

    fn dequeue_single_pass(&mut self, want_new: bool, now_ns: u64) -> Option<FqInflightItem<T>> {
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
            self.record_visit();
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
                    if flow.in_flight > 0 {
                        flow.pending_refill_credit =
                            flow.pending_refill_credit.saturating_add(quantum);
                    } else if flow.call_refill_epoch == self.dequeue_epoch {
                        flow.call_refill_credit = flow.call_refill_credit.saturating_add(quantum);
                    } else {
                        flow.call_refill_epoch = self.dequeue_epoch;
                        flow.call_refill_credit = quantum;
                    }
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

            // Pop the ready packet from `cur` while reserving its in-flight slot.
            let epoch = self.dequeue_epoch;
            let (
                pkt,
                flow_hash,
                net_ns_id,
                new_head_edt,
                list_state,
                credit_delta,
                first_inflight,
                was_bp_deferred,
            ) = {
                let flow = slot_mut(self.slots.as_mut_slice(), cur)?;
                let pkt = flow.queue.pop_front_retaining_capacity()?;
                let was_bp_deferred = core::mem::take(&mut flow.backpressure_deferred);
                let same_call_refill = if flow.call_refill_epoch == epoch {
                    core::mem::take(&mut flow.call_refill_credit)
                } else {
                    0
                };
                let inflight_refill = core::mem::take(&mut flow.pending_refill_credit);
                let refill_used = same_call_refill.saturating_add(inflight_refill);
                flow.credit = flow.credit.saturating_sub(i64::from(pkt.pkt_len));
                let credit_delta = refill_used.saturating_sub(i64::from(pkt.pkt_len));
                let first_inflight = flow.in_flight == 0;
                flow.in_flight = flow.in_flight.saturating_add(1);
                flow.inflight_time_next_packet_ns =
                    flow.inflight_time_next_packet_ns.max(pkt.next_pkt_time_ns);
                let new_head_edt = flow.queue.front().map(|p| p.edt_ns);
                (
                    pkt,
                    flow.flow_hash,
                    flow.net_ns_id,
                    new_head_edt,
                    flow.list_state,
                    credit_delta,
                    first_inflight,
                    was_bp_deferred,
                )
            };
            if was_bp_deferred {
                self.backpressure_deferred_flows =
                    self.backpressure_deferred_flows.saturating_sub(1);
            }
            if first_inflight {
                list_push_back(
                    self.slots.as_mut_slice(),
                    &mut self.inflight_flows,
                    cur,
                    LinkDim::InFlight,
                );
            }
            self.total_in_flight = self.total_in_flight.saturating_add(1);

            if let Some(next_edt) = new_head_edt {
                if next_edt > now_ns {
                    self.move_ready_to_throttled(cur, list_state, next_edt);
                } else {
                    self.heap_update(HeapKind::Ready, cur, next_edt);
                }
            } else {
                self.unlink_active(cur, list_state);
                self.heap_remove_retaining_capacity(HeapKind::Ready, cur);
                if let Some(f) = slot_mut(self.slots.as_mut_slice(), cur) {
                    f.list_state = FlowListState::InFlight;
                }
                self.in_flight_empty_flows = self.in_flight_empty_flows.saturating_add(1);
            }

            return Some(FqInflightItem {
                item: FqDequeueItem {
                    flow_hash,
                    edt_ns: pkt.edt_ns,
                    pkt_len: pkt.pkt_len,
                    payload: pkt.payload,
                },
                net_ns_id,
                slot_idx: cur,
                next_pkt_time_ns: pkt.next_pkt_time_ns,
                credit_delta,
                prev_new_flow_streak: 0,
            });
        }
        None
    }

    /// Commit or drop a previously dequeued in-flight packet, releasing its
    /// reserved packet quota and transitioning an emptied flow into `Idle`.
    /// When `count_dequeued` is `true`, advances `committed_time_next_packet_ns`
    /// with `next_pkt_time_ns`; when `false` (stale discard / terminal drop /
    /// unwind), strips any phantom uncommitted pacing debt once `in_flight`
    /// reaches 0 and immediately reclaims the flow if no pacing debt remains.
    pub(crate) fn commit_inflight(
        &mut self,
        slot_idx: u32,
        net_ns_id: u64,
        count_dequeued: bool,
        next_pkt_time_ns: u64,
    ) {
        let (ns_slot, become_idle, last_inflight, immediate_reclaim) =
            match slot_mut(self.slots.as_mut_slice(), slot_idx) {
                Some(flow) if flow.in_flight > 0 => {
                    if count_dequeued && !flow.conn_purged {
                        flow.committed_time_next_packet_ns =
                            flow.committed_time_next_packet_ns.max(next_pkt_time_ns);
                    }
                    flow.in_flight -= 1;
                    let last_inflight = flow.in_flight == 0;
                    if last_inflight {
                        flow.inflight_time_next_packet_ns = 0;
                        // All in-flight packets for this flow settled: any DRR
                        // refill earned while they were in flight is now
                        // committed credit and must not be canceled by a later drain.
                        flow.pending_refill_credit = 0;
                        if flow.conn_purged {
                            flow.committed_time_next_packet_ns = 0;
                            flow.time_next_packet_ns = 0;
                        } else {
                            let tail_next = flow.queue.back().map_or(0, |p| p.next_pkt_time_ns);
                            flow.time_next_packet_ns =
                                tail_next.max(flow.committed_time_next_packet_ns);
                        }
                    }
                    let become_idle = last_inflight && flow.list_state == FlowListState::InFlight;
                    if become_idle {
                        flow.queue.reclaim_empty_capacity();
                    }
                    let immediate_reclaim = become_idle
                        && flow.horizon_waiter.is_none()
                        && (flow.conn_purged || (!count_dequeued && flow.time_next_packet_ns == 0));
                    (flow.ns_slot, become_idle, last_inflight, immediate_reclaim)
                }
                _ => return,
            };
        if last_inflight {
            list_unlink(
                self.slots.as_mut_slice(),
                &mut self.inflight_flows,
                slot_idx,
                LinkDim::InFlight,
            );
            self.reconcile_horizon_waiter_after_debt_drop(slot_idx);
        }
        self.total_in_flight = self.total_in_flight.saturating_sub(1);
        if let Some(ns) = ns_slot_mut(self.ns_slots.as_mut_slice(), ns_slot) {
            ns.packets = ns.packets.saturating_sub(1);
        }
        if net_ns_id != 0 {
            self.non_root_packets = self.non_root_packets.saturating_sub(1);
        }
        self.total_packets = self.total_packets.saturating_sub(1);
        if count_dequeued {
            self.stats.dequeued += 1;
        }
        if become_idle {
            self.in_flight_empty_flows = self.in_flight_empty_flows.saturating_sub(1);
            self.link_idle(slot_idx, ns_slot, net_ns_id);
            if immediate_reclaim {
                let _ = self.remove_idle_slot(slot_idx);
            }
        }
    }

    /// Roll back a previously dequeued in-flight packet after retryable TX ring
    /// backpressure (`TxError::QueueFull`). Guaranteed allocation-free and
    /// quota-safe because the in-flight reservation held both the flow bucket
    /// and its packet slot. Restores exact pre-dequeue DRR credit (canceling any
    /// speculative refill) and defers the flow by `defer_ns` so independent
    /// healthy devices/flows keep making progress without starvation.
    pub(crate) fn rollback_inflight(
        &mut self,
        tok: FqInflightItem<T>,
        now_ns: u64,
        defer_ns: u64,
    ) -> bool {
        let slot_idx = tok.slot_idx;
        let net_ns_id = tok.net_ns_id;
        let deferred_edt = if defer_ns == 0 {
            tok.item.edt_ns
        } else {
            tok.item
                .edt_ns
                .max(now_ns.saturating_add(defer_ns))
                .min(u64::MAX - 1)
        };
        let (old_state, ns_slot, was_new, pushed, last_inflight, newly_bp_deferred, conn_purged) =
            match slot_mut(self.slots.as_mut_slice(), slot_idx) {
                Some(flow) if flow.in_flight > 0 => {
                    let purged = flow.conn_purged;
                    let pushed = if purged {
                        false
                    } else {
                        let pkt = FqPacket {
                            edt_ns: deferred_edt,
                            next_pkt_time_ns: tok.next_pkt_time_ns.max(deferred_edt),
                            pkt_len: tok.item.pkt_len,
                            payload: tok.item.payload,
                        };
                        flow.queue.push_front_reserved(pkt).is_ok()
                    };
                    flow.in_flight -= 1;
                    let last_inflight = flow.in_flight == 0;
                    if last_inflight {
                        flow.inflight_time_next_packet_ns = 0;
                        if purged {
                            flow.committed_time_next_packet_ns = 0;
                            flow.time_next_packet_ns = 0;
                            if flow.list_state == FlowListState::InFlight {
                                flow.queue.reclaim_empty_capacity();
                            }
                        } else {
                            // Reconcile pacing debt when releasing the last in-flight
                            // reservation so any previously discarded stale in-flight
                            // sibling token cannot leave phantom pacing debt behind.
                            let tail_next = flow.queue.back().map_or(0, |p| p.next_pkt_time_ns);
                            flow.time_next_packet_ns =
                                tail_next.max(flow.committed_time_next_packet_ns);
                        }
                    }
                    let mut newly_bp_deferred = false;
                    if pushed {
                        // Cancel BOTH this token's own refill delta AND any
                        // subsequent speculative refill applied to `flow` while
                        // `tok` was in flight (e.g. during another flow's selection).
                        let extra_refill = core::mem::take(&mut flow.pending_refill_credit);
                        flow.credit = flow
                            .credit
                            .saturating_sub(tok.credit_delta)
                            .saturating_sub(extra_refill);
                        if defer_ns > 0 && !flow.backpressure_deferred {
                            flow.backpressure_deferred = true;
                            newly_bp_deferred = true;
                        }
                    }
                    (
                        flow.list_state,
                        flow.ns_slot,
                        flow.is_new_flow,
                        pushed,
                        last_inflight,
                        newly_bp_deferred,
                        purged,
                    )
                }
                _ => {
                    self.stats.drops_dispatch += 1;
                    return false;
                }
            };
        if newly_bp_deferred {
            self.backpressure_deferred_flows = self.backpressure_deferred_flows.saturating_add(1);
        }
        if last_inflight {
            list_unlink(
                self.slots.as_mut_slice(),
                &mut self.inflight_flows,
                slot_idx,
                LinkDim::InFlight,
            );
            self.reconcile_horizon_waiter_after_debt_drop(slot_idx);
        }
        self.total_in_flight = self.total_in_flight.saturating_sub(1);
        if !pushed {
            if let Some(ns) = ns_slot_mut(self.ns_slots.as_mut_slice(), ns_slot) {
                ns.packets = ns.packets.saturating_sub(1);
            }
            if net_ns_id != 0 {
                self.non_root_packets = self.non_root_packets.saturating_sub(1);
            }
            self.total_packets = self.total_packets.saturating_sub(1);
            if old_state == FlowListState::InFlight
                && slot_ref(self.slots.as_slice(), slot_idx).is_some_and(|f| f.in_flight == 0)
            {
                self.in_flight_empty_flows = self.in_flight_empty_flows.saturating_sub(1);
                self.link_idle(slot_idx, ns_slot, net_ns_id);
                if conn_purged {
                    let _ = self.remove_idle_slot(slot_idx);
                }
            }
            if conn_purged {
                self.stats.drops_purged = self.stats.drops_purged.saturating_add(1);
            } else {
                self.stats.drops_dispatch += 1;
            }
            return false;
        }

        match old_state {
            FlowListState::InFlight => {
                self.in_flight_empty_flows = self.in_flight_empty_flows.saturating_sub(1);
                if deferred_edt > now_ns {
                    if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_idx) {
                        f.is_new_flow = was_new;
                        f.list_state = FlowListState::Throttled;
                    }
                    let _ = self.heap_insert_reserved(HeapKind::Throttled, slot_idx, deferred_edt);
                } else {
                    if defer_ns == 0 {
                        // Preserve exact head scheduling position for speculative
                        // zero-delay sibling rollback so healthy flows cannot starve.
                        self.link_active_front(slot_idx, was_new);
                    } else {
                        self.link_active(slot_idx, was_new);
                    }
                    let _ = self.heap_insert_reserved(HeapKind::Ready, slot_idx, deferred_edt);
                }
            }
            FlowListState::NewActive | FlowListState::OldActive => {
                if deferred_edt > now_ns {
                    self.move_ready_to_throttled(slot_idx, old_state, deferred_edt);
                } else {
                    if defer_ns == 0 {
                        // Even if a concurrent enqueue reactivated this flow at
                        // the active-list tail while in flight, restore head
                        // scheduling position on zero-delay speculative rollback.
                        self.unlink_active(slot_idx, old_state);
                        self.link_active_front(slot_idx, was_new);
                    }
                    self.heap_update(HeapKind::Ready, slot_idx, deferred_edt);
                }
            }
            FlowListState::Throttled => {
                if deferred_edt <= now_ns {
                    self.heap_remove_retaining_capacity(HeapKind::Throttled, slot_idx);
                    if defer_ns == 0 {
                        self.link_active_front(slot_idx, was_new);
                    } else {
                        self.link_active(slot_idx, was_new);
                    }
                    let _ = self.heap_insert_reserved(HeapKind::Ready, slot_idx, deferred_edt);
                } else {
                    self.heap_update(HeapKind::Throttled, slot_idx, deferred_edt);
                }
            }
            FlowListState::Idle => {}
        }
        if defer_ns == 0 {
            self.new_flow_streak = tok.prev_new_flow_streak;
        }
        true
    }

    /// Commit all remaining in-flight reservations by traversing `inflight_flows`
    /// in O(k) (O(k + f log N) total settlement including idle heap insertions
    /// for emptied flows; used by `fq_drain_ready_tcp_v4_scoped` strictly AFTER
    /// `on_event(None)` completes so per-flow ordering/GC protection holds
    /// through final flush).
    pub(crate) fn commit_all_inflight(&mut self) -> usize {
        if self.total_in_flight == 0 {
            return 0;
        }
        let mut committed = 0usize;
        while self.inflight_flows.head != LIST_NONE {
            let slot_idx = self.inflight_flows.head;
            let (cnt, net_ns_id, inflight_next_ns) = match slot_ref(self.slots.as_slice(), slot_idx)
            {
                Some(f) if f.in_flight > 0 => {
                    (f.in_flight, f.net_ns_id, f.inflight_time_next_packet_ns)
                }
                _ => {
                    list_unlink(
                        self.slots.as_mut_slice(),
                        &mut self.inflight_flows,
                        slot_idx,
                        LinkDim::InFlight,
                    );
                    continue;
                }
            };
            for _ in 0..cnt {
                self.commit_inflight(slot_idx, net_ns_id, true, inflight_next_ns);
                committed += 1;
            }
        }
        committed
    }

    /// Release all remaining in-flight reservations on panic unwind by traversing
    /// `inflight_flows` in O(k) (O(k + f log N) total settlement including idle
    /// heap maintenance) so qdisc invariants and packet quotas remain coherent.
    pub(crate) fn release_all_inflight_on_unwind(&mut self) {
        if self.total_in_flight == 0 {
            return;
        }
        while self.inflight_flows.head != LIST_NONE {
            let slot_idx = self.inflight_flows.head;
            let (cnt, net_ns_id) = match slot_ref(self.slots.as_slice(), slot_idx) {
                Some(f) if f.in_flight > 0 => (f.in_flight, f.net_ns_id),
                _ => {
                    list_unlink(
                        self.slots.as_mut_slice(),
                        &mut self.inflight_flows,
                        slot_idx,
                        LinkDim::InFlight,
                    );
                    continue;
                }
            };
            for _ in 0..cnt {
                self.commit_inflight(slot_idx, net_ns_id, false, 0);
                self.stats.drops_dispatch = self.stats.drops_dispatch.saturating_add(1);
            }
        }
    }

    /// Record `count` terminal device-dispatch failures during paced TX drain.
    #[inline]
    pub fn record_dispatch_drops(&mut self, count: u64) {
        self.stats.drops_dispatch = self.stats.drops_dispatch.saturating_add(count);
    }

    /// Record `count` packets discarded due to stale device ownership generation.
    #[inline]
    pub fn record_purged_drops(&mut self, count: u64) {
        self.stats.drops_purged = self.stats.drops_purged.saturating_add(count);
    }

    /// Remove all queued packets matching `pred` across all live flows (e.g. on
    /// device detach or namespace move), reconciling heaps, lists, counters,
    /// `drops_purged`, and immediately reclaiming any flows emptied by the purge
    /// (unless protected by an active in-flight dispatch).
    pub fn purge_matching<P>(&mut self, pred: P) -> usize
    where
        P: FnMut(&T) -> bool,
    {
        let mut dummy = [0u64; 0];
        let mut dummy_cnt = 0usize;
        self.purge_matching_inner(pred, |_| None, &mut dummy, &mut dummy_cnt, false)
            .0
    }

    /// Bounded allocation-free purge that collects per-segment notification
    /// records into `wake_buf[..*wake_count]`, pausing before overflowing
    /// `wake_buf` so callers can reconcile per-segment pending state and
    /// deduplicate writer wakeups outside `FQ_TX_QDISC.lock()`, then continue.
    pub(crate) fn purge_matching_budgeted_wakes<P, E, W: Copy>(
        &mut self,
        pred: P,
        extract_wake: E,
        wake_buf: &mut [W],
        wake_count: &mut usize,
    ) -> (usize, bool)
    where
        P: FnMut(&T) -> bool,
        E: Fn(&T) -> Option<W>,
    {
        *wake_count = 0;
        self.purge_matching_inner(pred, extract_wake, wake_buf, wake_count, true)
    }

    fn purge_matching_inner<P, E, W: Copy>(
        &mut self,
        mut pred: P,
        extract_wake: E,
        wake_buf: &mut [W],
        wake_count: &mut usize,
        bound_wakes: bool,
    ) -> (usize, bool)
    where
        P: FnMut(&T) -> bool,
        E: Fn(&T) -> Option<W>,
    {
        let mut total_removed = 0usize;
        let mut has_more = false;
        let slot_count = self.slots.len();
        for idx in 0..slot_count {
            let slot_idx = idx as u32;
            let (
                removed,
                new_head_edt,
                old_state,
                ns_slot,
                net_ns_id,
                has_inflight,
                remaining_next_ns,
                cleared_bp_deferred,
                slot_hit_wake_cap,
            ) = match slot_mut(self.slots.as_mut_slice(), slot_idx) {
                Some(flow) if !flow.queue.is_empty() => {
                    let before = flow.queue.len();
                    let mut kept = 0usize;
                    let mut head_purged = false;
                    let mut hit_wake_cap = false;
                    for i in 0..before {
                        if let Some(pkt) = flow.queue.pop_front_retaining_capacity() {
                            if hit_wake_cap || !pred(&pkt.payload) {
                                let _ = flow.queue.push_back_reserved(pkt);
                                kept += 1;
                            } else {
                                if bound_wakes {
                                    if let Some(wake) = extract_wake(&pkt.payload) {
                                        if *wake_count >= wake_buf.len() {
                                            // Leave this matching packet queued for the next pass.
                                            let _ = flow.queue.push_back_reserved(pkt);
                                            kept += 1;
                                            hit_wake_cap = true;
                                            continue;
                                        }
                                        wake_buf[*wake_count] = wake;
                                        *wake_count += 1;
                                    }
                                }
                                if i == 0 {
                                    head_purged = true;
                                }
                            }
                        }
                    }
                    let removed = before.saturating_sub(kept);
                    let mut cleared_bp_deferred = false;
                    if removed > 0 {
                        let tail_next = flow.queue.back().map_or(0, |p| p.next_pkt_time_ns);
                        flow.time_next_packet_ns = tail_next
                            .max(flow.inflight_time_next_packet_ns)
                            .max(flow.committed_time_next_packet_ns);
                        if head_purged && flow.backpressure_deferred {
                            flow.backpressure_deferred = false;
                            cleared_bp_deferred = true;
                        }
                        if flow.queue.is_empty() && flow.in_flight == 0 {
                            flow.queue.reclaim_empty_capacity();
                        }
                    }
                    let new_head_edt = flow.queue.front().map(|p| p.edt_ns);
                    (
                        removed,
                        new_head_edt,
                        flow.list_state,
                        flow.ns_slot,
                        flow.net_ns_id,
                        flow.in_flight > 0,
                        flow.time_next_packet_ns,
                        cleared_bp_deferred,
                        hit_wake_cap,
                    )
                }
                _ => continue,
            };
            if slot_hit_wake_cap {
                has_more = true;
            }
            if removed == 0 {
                if slot_hit_wake_cap {
                    break;
                }
                continue;
            }
            if cleared_bp_deferred {
                self.backpressure_deferred_flows =
                    self.backpressure_deferred_flows.saturating_sub(1);
            }
            self.reconcile_horizon_waiter_after_debt_drop(slot_idx);
            total_removed += removed;
            if let Some(ns) = ns_slot_mut(self.ns_slots.as_mut_slice(), ns_slot) {
                ns.packets = ns.packets.saturating_sub(removed);
            }
            if net_ns_id != 0 {
                self.non_root_packets = self.non_root_packets.saturating_sub(removed);
            }
            self.total_packets = self.total_packets.saturating_sub(removed);

            match new_head_edt {
                Some(head_edt) => match old_state {
                    FlowListState::NewActive | FlowListState::OldActive => {
                        self.heap_update(HeapKind::Ready, slot_idx, head_edt);
                    }
                    FlowListState::Throttled => {
                        self.heap_update(HeapKind::Throttled, slot_idx, head_edt);
                    }
                    FlowListState::InFlight | FlowListState::Idle => {}
                },
                None => {
                    match old_state {
                        FlowListState::NewActive | FlowListState::OldActive => {
                            self.unlink_active(slot_idx, old_state);
                            self.heap_remove_retaining_capacity(HeapKind::Ready, slot_idx);
                        }
                        FlowListState::Throttled => {
                            self.heap_remove_retaining_capacity(HeapKind::Throttled, slot_idx);
                        }
                        FlowListState::InFlight | FlowListState::Idle => {}
                    }
                    if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_idx) {
                        if has_inflight {
                            f.list_state = FlowListState::InFlight;
                        }
                    }
                    if has_inflight {
                        self.in_flight_empty_flows = self.in_flight_empty_flows.saturating_add(1);
                    } else {
                        let has_waiter = slot_ref(self.slots.as_slice(), slot_idx)
                            .is_some_and(|f| f.horizon_waiter.is_some());
                        self.link_idle(slot_idx, ns_slot, net_ns_id);
                        if remaining_next_ns == 0 && !has_waiter {
                            let _ = self.remove_idle_slot_retaining_backing(slot_idx);
                        }
                    }
                }
            }
            if slot_hit_wake_cap {
                break;
            }
        }
        if total_removed > 0 {
            self.stats.drops_purged = self.stats.drops_purged.saturating_add(total_removed as u64);
            self.reclaim_backing_if_empty();
        }
        (total_removed, has_more)
    }

    /// Return the earliest `edt_ns` among all queued packets in O(1) time
    /// across both disjoint packet EDT min-heaps.
    #[inline]
    fn next_packet_wakeup_ns(&self) -> Option<u64> {
        #[cfg(test)]
        self.record_visit();
        let ready = self.ready_heap.as_slice().first().map(|&(edt, _)| edt);
        let delayed = self.throttled_heap.as_slice().first().map(|&(edt, _)| edt);
        match (ready, delayed) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// Return the earliest pending departure or horizon-waiter wakeup timestamp
    /// across all flows in O(1) time (used to arm the next TX pacing wakeup timer).
    #[inline]
    pub fn next_wakeup_ns(&self) -> Option<u64> {
        let pkt = self.next_packet_wakeup_ns();
        let horizon = self.horizon_heap.as_slice().first().map(|&(wake, _)| wake);
        match (pkt, horizon) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// Collect up to `out.len()` due horizon-admission waiter socket IDs
    /// (`wake_at_ns <= now_ns`) in strict `O(k log N)` time, clearing each
    /// collected waiter while leaving overflow waiters armed so subsequent
    /// passes wake them. Callers deduplicate outside the qdisc lock if desired.
    pub fn collect_due_horizon_waiters(&mut self, now_ns: u64, out: &mut [u64]) -> (usize, bool) {
        let mut count = 0usize;
        let mut has_more = false;
        while let Some(&(wake_at_ns, slot_idx)) = self.horizon_heap.as_slice().first() {
            if wake_at_ns > now_ns {
                break;
            }
            let Some((sid, is_idle, ns_slot, net_ns_id, expiry_ns)) =
                slot_ref(self.slots.as_slice(), slot_idx).and_then(|f| {
                    f.horizon_waiter.map(|(sid, _)| {
                        (
                            sid,
                            f.list_state == FlowListState::Idle,
                            f.ns_slot,
                            f.net_ns_id,
                            f.time_next_packet_ns,
                        )
                    })
                })
            else {
                self.heap_remove_retaining_capacity(HeapKind::Horizon, slot_idx);
                continue;
            };
            if count < out.len() {
                out[count] = sid;
                count += 1;
                if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_idx) {
                    f.horizon_waiter = None;
                }
                self.heap_remove_retaining_capacity(HeapKind::Horizon, slot_idx);
                if is_idle {
                    self.update_idle_heap_keys(slot_idx, ns_slot, net_ns_id, expiry_ns);
                }
            } else {
                has_more = true;
                break;
            }
        }
        (count, has_more)
    }

    /// Purge all queued packets and pacing history belonging to an aborted /
    /// terminally closed TCP connection generation (`conn_gen != 0`) in
    /// expected `O(1)` time via `conn_buckets`.
    pub fn purge_connection(&mut self, net_ns_id: u64, conn_gen: u64) -> usize {
        if conn_gen == 0 {
            return 0;
        }
        let mut purged = 0usize;
        let bucket = hash_conn_bucket(net_ns_id, conn_gen);
        let mut cur = decode_hash_idx(self.conn_buckets[bucket]);
        while let Some(slot_idx) = cur {
            #[cfg(test)]
            self.record_visit();
            let next = slot_ref(self.slots.as_slice(), slot_idx)
                .and_then(|f| decode_hash_idx(f.conn_hash_next));
            let (qlen, old_state, ns_slot, flow_hash, has_inflight, had_waiter, was_bp_deferred) =
                match slot_mut(self.slots.as_mut_slice(), slot_idx) {
                    Some(flow)
                        if flow.net_ns_id == net_ns_id
                            && flow.conn_gen == conn_gen
                            && !flow.conn_purged =>
                    {
                        let qlen = flow.queue.len();
                        while flow.queue.pop_front_retaining_capacity().is_some() {}
                        let had_waiter = flow.horizon_waiter.take().is_some();
                        let was_bp_deferred = core::mem::take(&mut flow.backpressure_deferred);
                        flow.committed_time_next_packet_ns = 0;
                        flow.time_next_packet_ns = 0;
                        flow.inflight_time_next_packet_ns = 0;
                        flow.conn_purged = true;
                        let has_inflight = flow.in_flight > 0;
                        if !has_inflight {
                            flow.queue.reclaim_empty_capacity();
                        }
                        (
                            qlen,
                            flow.list_state,
                            flow.ns_slot,
                            flow.flow_hash,
                            has_inflight,
                            had_waiter,
                            was_bp_deferred,
                        )
                    }
                    _ => {
                        cur = next;
                        continue;
                    }
                };

            if had_waiter {
                self.heap_remove_retaining_capacity(HeapKind::Horizon, slot_idx);
            }
            if was_bp_deferred {
                self.backpressure_deferred_flows =
                    self.backpressure_deferred_flows.saturating_sub(1);
            }
            if qlen > 0 {
                purged = purged.saturating_add(qlen);
                if let Some(ns) = ns_slot_mut(self.ns_slots.as_mut_slice(), ns_slot) {
                    ns.packets = ns.packets.saturating_sub(qlen);
                }
                if net_ns_id != 0 {
                    self.non_root_packets = self.non_root_packets.saturating_sub(qlen);
                }
                self.total_packets = self.total_packets.saturating_sub(qlen);
            }

            if has_inflight {
                match old_state {
                    FlowListState::NewActive | FlowListState::OldActive => {
                        self.unlink_active(slot_idx, old_state);
                        self.heap_remove_retaining_capacity(HeapKind::Ready, slot_idx);
                        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_idx) {
                            f.list_state = FlowListState::InFlight;
                        }
                        self.in_flight_empty_flows = self.in_flight_empty_flows.saturating_add(1);
                    }
                    FlowListState::Throttled => {
                        self.heap_remove_retaining_capacity(HeapKind::Throttled, slot_idx);
                        if let Some(f) = slot_mut(self.slots.as_mut_slice(), slot_idx) {
                            f.list_state = FlowListState::InFlight;
                        }
                        self.in_flight_empty_flows = self.in_flight_empty_flows.saturating_add(1);
                    }
                    FlowListState::InFlight | FlowListState::Idle => {}
                }
            } else {
                match old_state {
                    FlowListState::NewActive | FlowListState::OldActive => {
                        self.unlink_active(slot_idx, old_state);
                        self.heap_remove_retaining_capacity(HeapKind::Ready, slot_idx);
                    }
                    FlowListState::Throttled => {
                        self.heap_remove_retaining_capacity(HeapKind::Throttled, slot_idx);
                    }
                    FlowListState::Idle => {
                        self.unlink_idle(slot_idx, ns_slot, net_ns_id);
                    }
                    FlowListState::InFlight => {}
                }
                self.flow_hash_unlink(slot_idx, net_ns_id, flow_hash, conn_gen);
                self.conn_hash_unlink(slot_idx, net_ns_id, conn_gen);
                let remove_ns = if let Some(ns) = ns_slot_mut(self.ns_slots.as_mut_slice(), ns_slot)
                {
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
            }
            cur = next;
        }
        if purged > 0 {
            self.stats.drops_purged = self.stats.drops_purged.saturating_add(purged as u64);
        }
        self.reclaim_backing_if_empty();
        purged
    }

    /// Return a snapshot of qdisc counters in O(1) time.
    pub fn stats(&self) -> FqStats {
        FqStats {
            active_flows: self.active_flow_count(),
            queued_packets: self.len(),
            ..self.stats
        }
    }

    /// Best-effort exact compaction of an oversized per-namespace `idle_heap`
    /// invoked strictly from budgeted periodic GC maintenance (`gc_idle_flows_budgeted`)
    /// so transaction-critical replacement paths stay allocation-free and O(log N),
    /// while accounting copied entries against the caller's GC work budget.
    fn compact_ns_idle_heap_budgeted(&mut self, ns_slot: u32, max_copy: usize) -> usize {
        let Some(ns) = ns_slot_mut(self.ns_slots.as_mut_slice(), ns_slot) else {
            return 0;
        };
        let len = ns.idle_heap.len();
        if ns.flows == 0
            || ns.idle_heap.capacity() < 16
            || ns.idle_heap.capacity() < ns.flows.saturating_mul(4)
            || len > max_copy
        {
            return 0;
        }
        let mut compact: mm::AdmittedVec<(u64, u32)> =
            mm::AdmittedVec::new(mm::HeapClass::SocketPayload);
        if compact.try_reserve_exact_unowned(ns.flows).is_ok() {
            for &entry in ns.idle_heap.as_slice() {
                let _ = compact.push_reserved(entry);
            }
            ns.idle_heap = compact;
            return len.max(1);
        }
        0
    }

    /// Purge up to `budget` work units of idle flow buckets whose queues are empty
    /// and whose pacing EDT is at or before `now_ns`, popping directly from
    /// `idle_heap` in O(budget log N) without scanning still-cooling flows and
    /// performing budgeted best-effort compaction of oversized per-namespace heaps.
    pub fn gc_idle_flows_budgeted(&mut self, now_ns: u64, budget: usize) -> usize {
        if budget == 0 || self.idle_heap.is_empty() {
            return 0;
        }
        let mut reclaimed = 0usize;
        let mut work = 0usize;
        while work < budget {
            let Some(&(expiry_ns, slot_idx)) = self.idle_heap.as_slice().first() else {
                break;
            };
            #[cfg(test)]
            self.record_visit();
            if expiry_ns == u64::MAX || expiry_ns > now_ns {
                break;
            }
            let ns_slot = slot_ref(self.slots.as_slice(), slot_idx).map(|f| f.ns_slot);
            if self.remove_idle_slot(slot_idx) {
                reclaimed += 1;
                work += 1;
                if let Some(ns_s) = ns_slot {
                    let remaining = budget.saturating_sub(work);
                    if remaining > 0 {
                        work = work
                            .saturating_add(self.compact_ns_idle_heap_budgeted(ns_s, remaining));
                    }
                }
            } else {
                break;
            }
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
    pub sock_id: Option<u64>,
    pub conn_gen: u64,
    pub src_ip: Option<Ipv4Addr>,
    pub dst_ip: Ipv4Addr,
    pub net_ns_id: u64,
    pub ttl: u8,
    /// Effective TCP MSS requested by the sender (`0` = clamp to interface MTU).
    pub mss: u16,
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

    #[inline]
    fn publish_backpressure(&self, now_ns: Option<u64>) -> bool {
        let still_due = match (self.qdisc.next_packet_wakeup_ns(), now_ns) {
            (Some(wake), Some(now)) => wake <= now,
            _ => false,
        };
        let active_backpressure =
            self.qdisc.has_backpressure_deferred() && !still_due && !self.qdisc.is_empty();
        FQ_TX_BACKPRESSURED.store(active_backpressure, core::sync::atomic::Ordering::Release);
        still_due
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

/// Set when the last paced TX drain halted due to retryable device TX ring
/// backpressure (`TxError::QueueFull`), suppressing immediate tight-loop
/// `SoftirqVec::NetTx` re-raises until the next tick or completion pass.
static FQ_TX_BACKPRESSURED: core::sync::atomic::AtomicBool =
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

/// Returns `true` if the most recent paced TX drain halted due to retryable
/// NIC TX ring backpressure (`TxError::QueueFull`).
#[inline]
pub fn fq_tx_backpressured() -> bool {
    FQ_TX_BACKPRESSURED.load(core::sync::atomic::Ordering::Acquire)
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

/// Returns `true` if `seg`'s optional TX device pin still matches the current
/// stable `(net_ns_id, ownership_gen)` of that device (no move in progress or
/// completed).
#[inline]
fn is_device_pin_current(seg: &FqTxTcpSegment) -> bool {
    match seg.tx_device_pin {
        Some((dev_idx, gen)) => {
            crate::socket::netns_device_ownership_matches(dev_idx, seg.net_ns_id, gen)
        }
        None => true,
    }
}

/// Returns `true` if `(net_ns_id, flow_hash)` currently has queued, cooling,
/// or in-flight flushing state in `FQ_TX_QDISC` (forbidding out-of-order direct
/// TX bypass while leaving unrelated flows free to bypass or fall back).
pub(crate) fn fq_has_live_or_inflight_flow_v4(net_ns_id: u64, flow_hash: u64) -> bool {
    fq_has_live_or_inflight_flow_v4_gen(net_ns_id, flow_hash, 0)
}

/// Connection-generation-aware variant of [`fq_has_live_or_inflight_flow_v4`].
pub(crate) fn fq_has_live_or_inflight_flow_v4_gen(
    net_ns_id: u64,
    flow_hash: u64,
    conn_gen: u64,
) -> bool {
    if !fq_needs_zero_rate_check() {
        return false;
    }
    FQ_TX_QDISC
        .lock()
        .qdisc
        .has_live_flow_gen(net_ns_id, flow_hash, conn_gen)
}

/// Query how many `wire_len`-byte TCPv4 segments can be enqueued for this flow
/// into `FQ_TX_QDISC` right now without hitting `flow_plimit` or `horizon_ns`.
#[allow(clippy::too_many_arguments)]
pub fn fq_flow_available_slots_v4(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    wire_len: usize,
    pacing_rate_bps: u64,
    now_ns: u64,
) -> usize {
    fq_flow_available_slots_v4_for_socket(
        net_ns_id,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        0,
        None,
        wire_len,
        pacing_rate_bps,
        now_ns,
    )
}

/// Connection-generation-aware TSQ slot query that also arms a horizon wakeup
/// timer for `sock_id` whenever `horizon_ns` prevents immediate admission.
#[allow(clippy::too_many_arguments)]
pub fn fq_flow_available_slots_v4_for_socket(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    conn_gen: u64,
    sock_id: Option<u64>,
    wire_len: usize,
    pacing_rate_bps: u64,
    now_ns: u64,
) -> usize {
    let flow_hash = fq_flow_hash_v4(net_ns_id, src_ip, dst_ip, src_port, dst_port);
    let mut state = FQ_TX_QDISC.lock();
    let avail = state.qdisc.flow_available_slots_for_conn(
        net_ns_id,
        flow_hash,
        conn_gen,
        sock_id,
        wire_len,
        pacing_rate_bps,
        now_ns,
    );
    state.publish_mirrors();
    avail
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
    let conn_gen = item.conn_gen;
    let mut state = FQ_TX_QDISC.lock();
    if !is_device_pin_current(&item) {
        state.qdisc.record_purged_drops(1);
        return Err((FqEnqueueError::DeviceStale, item));
    }
    let res = state.qdisc.enqueue_for_ns_gen(
        net_ns_id,
        flow_hash,
        conn_gen,
        item,
        wire_len,
        pacing_rate_bps,
        now_ns,
    );
    state.publish_mirrors();
    res
}

/// Collect due horizon-admission waiters (`wake_at_ns <= now_ns`) from the
/// global FQ qdisc into `out` and refresh `FQ_TX_NEXT_WAKEUP_NS`.
pub fn fq_drain_due_horizon_waiters_v4(now_ns: u64, out: &mut [u64]) -> (usize, bool) {
    let mut state = FQ_TX_QDISC.lock();
    let res = state.qdisc.collect_due_horizon_waiters(now_ns, out);
    state.publish_mirrors();
    res
}

/// Purge queued paced packets and stale pacing debt for an aborted or
/// terminally closed TCP connection generation from `FQ_TX_QDISC`.
pub fn fq_purge_tcp_connection_v4(net_ns_id: u64, conn_gen: u64) -> usize {
    if conn_gen == 0 {
        return 0;
    }
    let mut state = FQ_TX_QDISC.lock();
    let purged = state.qdisc.purge_connection(net_ns_id, conn_gen);
    let now_opt = crate::socket::socket_wait_hooks_monotonic_ns();
    let _ = state.publish_backpressure(now_opt);
    let next_pkt_wake = state.qdisc.next_packet_wakeup_ns();
    if next_pkt_wake.is_none() {
        FQ_TX_RESCHED_PENDING.store(false, core::sync::atomic::Ordering::Release);
    } else if let (Some(wake), Some(now)) = (next_pkt_wake, now_opt) {
        if wake > now {
            FQ_TX_RESCHED_PENDING.store(false, core::sync::atomic::Ordering::Release);
        }
    }
    state.publish_mirrors();
    purged
}

struct FqDrainGuard {
    armed: bool,
    effective_now_ns: u64,
}

impl Drop for FqDrainGuard {
    fn drop(&mut self) {
        if self.armed {
            let mut state = FQ_TX_QDISC.lock();
            state.qdisc.release_all_inflight_on_unwind();
            state.drain_active = false;
            state.drain_pending = false;
            let mut now = self.effective_now_ns.max(state.drain_pending_now_ns);
            if let Some(mono) = crate::socket::socket_wait_hooks_monotonic_ns() {
                now = now.max(mono);
            }
            let _ = state.publish_backpressure(Some(now));
            FQ_TX_DRAIN_ACTIVE.store(false, core::sync::atomic::Ordering::Release);
            state.publish_mirrors();
        }
    }
}

/// Settled-packet socket notification token `(sock_id, conn_gen, tcp_seq)`.
pub(crate) type FqSettledWake = (u64, u64, Option<u32>);

#[inline]
pub(crate) fn fq_segment_wake_info(seg: &FqTxTcpSegment) -> Option<FqSettledWake> {
    let sid = seg.sock_id?;
    let bytes = seg.segment.as_slice();
    let seq =
        (bytes.len() >= 8).then(|| u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]));
    Some((sid, seg.conn_gen, seq))
}

/// Outcome returned by [`fq_drain_ready_tcp_v4_with_backpressure`] callbacks so
/// callers settle dispatched/dropped in-flight items with zero fallible
/// allocation and roll back retryable NIC ring backpressure (`TxError::QueueFull`).
pub(crate) struct FqDrainStepOutcome {
    pub backpressured: bool,
    /// Inline settled tokens: `(slot_idx, net_ns_id, ok_sent, next_pkt_time_ns, wake_info)`.
    pub settled: [(u32, u64, bool, u64, Option<FqSettledWake>); FQ_MAX_COALESCE_BATCH],
    pub settled_len: usize,
    /// Ordered front-to-back unsent batch items to roll back with deferral.
    pub requeue: mm::AdmittedVec<FqInflightItem<FqTxTcpSegment>>,
    /// Stack-inline single unsent item `(item, apply_backpressure_defer)` used
    /// when returning one item without heap allocation (e.g. OOM or key boundary).
    pub single_requeue: Option<(FqInflightItem<FqTxTcpSegment>, bool)>,
}

impl FqDrainStepOutcome {
    #[inline]
    pub(crate) fn ok() -> Self {
        Self {
            backpressured: false,
            settled: [(0, 0, false, 0, None); FQ_MAX_COALESCE_BATCH],
            settled_len: 0,
            requeue: mm::AdmittedVec::new(mm::HeapClass::SocketObject),
            single_requeue: None,
        }
    }

    #[inline]
    pub(crate) fn push_settled(
        &mut self,
        slot_idx: u32,
        net_ns_id: u64,
        ok_sent: bool,
        next_pkt_time_ns: u64,
        wake_info: Option<FqSettledWake>,
    ) {
        if self.settled_len < FQ_MAX_COALESCE_BATCH {
            self.settled[self.settled_len] =
                (slot_idx, net_ns_id, ok_sent, next_pkt_time_ns, wake_info);
            self.settled_len += 1;
        }
    }

    #[inline]
    pub(crate) fn settled_ok(tok: &FqInflightItem<FqTxTcpSegment>) -> Self {
        let mut out = Self::ok();
        out.push_settled(
            tok.slot_idx,
            tok.net_ns_id,
            true,
            tok.next_pkt_time_ns,
            fq_segment_wake_info(&tok.item.payload),
        );
        out
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn settled_drop(tok: &FqInflightItem<FqTxTcpSegment>) -> Self {
        let mut out = Self::ok();
        out.push_settled(
            tok.slot_idx,
            tok.net_ns_id,
            false,
            0,
            fq_segment_wake_info(&tok.item.payload),
        );
        out
    }

    #[inline]
    pub(crate) fn reset(&mut self) {
        self.backpressured = false;
        self.settled_len = 0;
        self.requeue.clear();
        self.single_requeue = None;
    }

    #[inline]
    fn has_work(&self) -> bool {
        self.settled_len > 0 || self.single_requeue.is_some() || !self.requeue.is_empty()
    }
}

#[inline]
fn record_settled_sock(
    wake_out: &mut Option<(&mut [FqSettledWake], &mut usize)>,
    wake_info: Option<FqSettledWake>,
) {
    if let (Some((buf, count)), Some(info)) = (wake_out.as_mut(), wake_info) {
        if **count < buf.len() {
            buf[**count] = info;
            **count += 1;
        }
    }
}

fn apply_drain_step(
    state: &mut FqTxState,
    step: &mut FqDrainStepOutcome,
    effective_now_ns: u64,
    wake_out: &mut Option<(&mut [FqSettledWake], &mut usize)>,
) -> (usize, bool) {
    let mut settled_count = 0usize;
    let mut non_deferred_requeue = false;
    for &(slot_idx, net_ns_id, ok_sent, next_pkt_time_ns, wake_info) in
        &step.settled[..step.settled_len]
    {
        state
            .qdisc
            .commit_inflight(slot_idx, net_ns_id, ok_sent, next_pkt_time_ns);
        if !ok_sent {
            state.qdisc.record_dispatch_drops(1);
        }
        record_settled_sock(wake_out, wake_info);
        settled_count += 1;
    }
    step.settled_len = 0;

    // Roll back `single_requeue` BEFORE `step.requeue` (which pops back-to-front)
    // so if `single_requeue` belongs to the same flow after `step.requeue`, exact
    // front-to-back FIFO order is preserved verbatim.
    if let Some((single, defer)) = step.single_requeue.take() {
        let wake_info = fq_segment_wake_info(&single.item.payload);
        if is_device_pin_current(&single.item.payload) {
            let defer_ns = if defer { FQ_BACKPRESSURE_DEFER_NS } else { 0 };
            let rolled_back = state
                .qdisc
                .rollback_inflight(single, effective_now_ns, defer_ns);
            if rolled_back {
                if !defer {
                    non_deferred_requeue = true;
                }
            } else {
                // Concurrently purged or invalid slot: item was discarded and
                // freed its flow slot rather than returning to the queue.
                record_settled_sock(wake_out, wake_info);
                settled_count += 1;
            }
        } else {
            state
                .qdisc
                .commit_inflight(single.slot_idx, single.net_ns_id, false, 0);
            state.qdisc.record_purged_drops(1);
            record_settled_sock(wake_out, wake_info);
            settled_count += 1;
        }
    }
    while let Some(rq) = step.requeue.pop() {
        let wake_info = fq_segment_wake_info(&rq.item.payload);
        if is_device_pin_current(&rq.item.payload) {
            let rolled_back =
                state
                    .qdisc
                    .rollback_inflight(rq, effective_now_ns, FQ_BACKPRESSURE_DEFER_NS);
            if !rolled_back {
                record_settled_sock(wake_out, wake_info);
                settled_count += 1;
            }
        } else {
            state
                .qdisc
                .commit_inflight(rq.slot_idx, rq.net_ns_id, false, 0);
            state.qdisc.record_purged_drops(1);
            record_settled_sock(wake_out, wake_info);
            settled_count += 1;
        }
    }
    (settled_count, non_deferred_requeue)
}

/// Drain up to `budget` ready (`edt_ns <= now_ns`) segments from the global FQ
/// pacing qdisc under a single-drainer claim with per-flow backpressure
/// deferral, exact in-flight quota/credit protection, and terminal-drop
/// propagation.
pub(crate) fn fq_drain_ready_tcp_v4_with_backpressure<F>(
    now_ns: u64,
    budget: usize,
    mut on_event: F,
) -> usize
where
    F: FnMut(Option<FqInflightItem<FqTxTcpSegment>>) -> FqDrainStepOutcome,
{
    fq_drain_ready_tcp_v4_impl(now_ns, budget, false, None, |ev, step| {
        *step = on_event(ev);
    })
}

/// Like [`fq_drain_ready_tcp_v4_with_backpressure`], resetting `*wake_count` to 0
/// on entry, capping the effective drain budget to `budget.min(wake_buf.len())`,
/// and recording `(sock_id, conn_gen, tcp_seq)` for every actually settled
/// (transmitted or terminally dropped) segment into `wake_buf[..*wake_count]`
/// in O(1) per settled packet. Because each settled segment permanently consumes
/// 1 unit of `effective_budget <= wake_buf.len()`, `wake_buf` can never overflow
/// and rolled-back items emit no wakeups.
#[cfg(test)]
pub(crate) fn fq_drain_ready_tcp_v4_with_backpressure_wakes<F>(
    now_ns: u64,
    budget: usize,
    wake_buf: &mut [FqSettledWake],
    wake_count: &mut usize,
    mut on_event: F,
) -> usize
where
    F: FnMut(Option<FqInflightItem<FqTxTcpSegment>>) -> FqDrainStepOutcome,
{
    fq_drain_ready_tcp_v4_with_backpressure_wakes_into(
        now_ns,
        budget,
        wake_buf,
        wake_count,
        |ev, step| {
            *step = on_event(ev);
        },
    )
}

/// Zero-copy out-parameter variant of [`fq_drain_ready_tcp_v4_with_backpressure_wakes`]
/// that reuses a single caller-invisible [`FqDrainStepOutcome`] buffer across every
/// packet and flush callback instead of returning `FqDrainStepOutcome` by value.
pub(crate) fn fq_drain_ready_tcp_v4_with_backpressure_wakes_into<F>(
    now_ns: u64,
    budget: usize,
    wake_buf: &mut [FqSettledWake],
    wake_count: &mut usize,
    on_event: F,
) -> usize
where
    F: FnMut(Option<FqInflightItem<FqTxTcpSegment>>, &mut FqDrainStepOutcome),
{
    *wake_count = 0;
    let effective_budget = budget.min(wake_buf.len());
    fq_drain_ready_tcp_v4_impl(
        now_ns,
        effective_budget,
        false,
        Some((wake_buf, wake_count)),
        on_event,
    )
}

fn fq_drain_ready_tcp_v4_impl<F>(
    now_ns: u64,
    budget: usize,
    commit_remaining_on_flush: bool,
    mut wake_out: Option<(&mut [FqSettledWake], &mut usize)>,
    mut on_event: F,
) -> usize
where
    F: FnMut(Option<FqInflightItem<FqTxTcpSegment>>, &mut FqDrainStepOutcome),
{
    if budget == 0 {
        return 0;
    }
    let mut effective_now_ns = now_ns;
    let mut guard = FqDrainGuard {
        armed: false,
        effective_now_ns,
    };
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
        FQ_TX_BACKPRESSURED.store(false, core::sync::atomic::Ordering::Release);
        FQ_TX_DRAIN_ACTIVE.store(true, core::sync::atomic::Ordering::Release);
        guard.armed = true;
        let item = state.qdisc.dequeue_inflight(effective_now_ns);
        state.publish_mirrors();
        item
    };
    let mut sent = 0usize;
    let mut attempted = usize::from(first_item.is_some());
    let mut max_steps = budget.saturating_mul(2).max(budget);
    let mut next_item = first_item;
    let mut step = FqDrainStepOutcome::ok();
    let need_kick;

    loop {
        while let Some(item) = next_item {
            step.reset();
            on_event(Some(item), &mut step);
            let want_next = attempted < budget && max_steps > 0;
            if step.has_work() || want_next {
                let mut state = FQ_TX_QDISC.lock();
                // Refresh clock BEFORE applying rollbacks so a slow device
                // callback (> 250us) still defers past current monotonic time.
                effective_now_ns = effective_now_ns.max(state.drain_pending_now_ns);
                if let Some(mono) = crate::socket::socket_wait_hooks_monotonic_ns() {
                    effective_now_ns = effective_now_ns.max(mono);
                }
                guard.effective_now_ns = effective_now_ns;
                if step.has_work() {
                    let (n, non_deferred) =
                        apply_drain_step(&mut state, &mut step, effective_now_ns, &mut wake_out);
                    sent += n;
                    if non_deferred {
                        attempted = attempted.saturating_sub(1);
                    }
                }
                next_item = if attempted < budget && max_steps > 0 {
                    max_steps -= 1;
                    let popped = state.qdisc.dequeue_inflight(effective_now_ns);
                    if popped.is_some() {
                        attempted += 1;
                    }
                    popped
                } else {
                    None
                };
                state.publish_mirrors();
            } else {
                next_item = None;
            }
        }

        // Flush any accumulated TX batch strictly before idle GC, follow-up
        // handoff, or releasing drainer ownership so packet ordering is preserved.
        step.reset();
        on_event(None, &mut step);

        let mut state = FQ_TX_QDISC.lock();
        effective_now_ns = effective_now_ns.max(state.drain_pending_now_ns);
        if let Some(mono) = crate::socket::socket_wait_hooks_monotonic_ns() {
            effective_now_ns = effective_now_ns.max(mono);
        }
        guard.effective_now_ns = effective_now_ns;
        if step.has_work() {
            let (n, _) = apply_drain_step(&mut state, &mut step, effective_now_ns, &mut wake_out);
            sent += n;
        }
        if commit_remaining_on_flush {
            sent += state.qdisc.commit_all_inflight();
        }

        if attempted < budget && max_steps > 0 && state.drain_pending {
            state.drain_pending = false;
            max_steps -= 1;
            next_item = state.qdisc.dequeue_inflight(effective_now_ns);
            if next_item.is_some() {
                attempted += 1;
                state.publish_mirrors();
                continue;
            }
        }
        // Backpressured flows were deferred to `now + FQ_BACKPRESSURE_DEFER_NS`,
        // so `still_due` is false when only backpressured flows remain (suppressing
        // immediate softirq spin), and true when independent healthy flows still
        // have matured work waiting after budget exhaustion. Checking live
        // `has_backpressure_deferred()` ensures neither concurrent stale-device
        // purges, stale-token discards, nor same-pass retries leave stale true.
        let still_due = state.publish_backpressure(Some(effective_now_ns));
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

/// Drain up to `budget` ready (`edt_ns <= now_ns`) segments from the global FQ
/// pacing qdisc under a single-drainer claim, invoking `on_event(Some(pkt))`
/// for each ready packet strictly outside the qdisc lock and `on_event(None)`
/// before releasing the drainer claim. Keeps per-flow in-flight reservations
/// pinned through completion of `on_event(None)` so buffered segments remain
/// protected from timer GC and zero-rate bypass until flush completes.
pub fn fq_drain_ready_tcp_v4_scoped<F>(now_ns: u64, budget: usize, mut on_event: F) -> usize
where
    F: FnMut(Option<FqTxTcpSegment>),
{
    fq_drain_ready_tcp_v4_impl(now_ns, budget, true, None, |ev, _step| {
        on_event(ev.map(|tok| tok.item.payload));
    })
}

/// Purge all queued paced TCPv4 segments pinned to `device_idx` whose
/// `(net_ns_id, generation)` no longer matches `current_owner` (called from
/// `quiesce_device_tx` during device move or teardown so stale packets do not
/// retain quotas, flow buckets, or admitted memory). Always acquires
/// `FQ_TX_QDISC.lock()` so a concurrent first-flow enqueue cannot race past
/// a lock-free empty check.
pub fn fq_purge_stale_device_tx(device_idx: u32, current_owner: Option<(u64, u64)>) -> usize {
    let mut total_purged = 0usize;
    loop {
        let mut wake_records: [FqSettledWake; 64] = [(0, 0, None); 64];
        let mut wake_count = 0usize;
        let (purged, has_more, now_ms) = {
            let mut state = FQ_TX_QDISC.lock();
            let (purged, has_more) = state.qdisc.purge_matching_budgeted_wakes(
                |seg| match seg.tx_device_pin {
                    Some((dev, gen)) if dev == device_idx => {
                        Some((seg.net_ns_id, gen)) != current_owner
                    }
                    _ => false,
                },
                fq_segment_wake_info,
                &mut wake_records,
                &mut wake_count,
            );
            let now_opt = crate::socket::socket_wait_hooks_monotonic_ns();
            if purged > 0 {
                let _ = state.publish_backpressure(now_opt);
                let next_wake = state.qdisc.next_packet_wakeup_ns();
                if next_wake.is_none() {
                    FQ_TX_RESCHED_PENDING.store(false, core::sync::atomic::Ordering::Release);
                } else if let (Some(wake), Some(now)) = (next_wake, now_opt) {
                    if wake > now {
                        FQ_TX_RESCHED_PENDING.store(false, core::sync::atomic::Ordering::Release);
                    }
                }
                state.publish_mirrors();
            }
            let now_ms = now_opt.map_or(0, |ns| ns / 1_000_000);
            (purged, has_more, now_ms)
        };
        total_purged = total_purged.saturating_add(purged);
        // Reconcile per-segment `paced_pending` state with generation + sequence
        // precision, then deduplicate writer wakeups strictly outside `FQ_TX_QDISC.lock()`.
        let sock_tbl = crate::socket::socket_table();
        for &(sid, conn_gen, seq) in &wake_records[..wake_count] {
            sock_tbl.mark_tcp_paced_dispatched_by_id(sid, conn_gen, seq, now_ms);
        }
        for i in 0..wake_count {
            let sid = wake_records[i].0;
            if !wake_records[..i].iter().any(|&(prev, _, _)| prev == sid) {
                sock_tbl.wake_tcp_writable_by_id(sid);
            }
        }
        if !has_more || purged == 0 {
            break;
        }
    }
    total_purged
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
    extern crate std;
    use super::*;

    /// Serialize tests that exercise the global `FQ_TX_QDISC` singleton or
    /// allocate large `SocketPayload` qdisc fixtures across the crate so
    /// default-parallel `cargo test` runs stay 100% deterministic.
    use crate::SOCKET_PAYLOAD_HEAVY_TEST_LOCK as GLOBAL_FQ_TEST_LOCK;

    /// Structural invariant verifier for randomized and regression tests.
    fn assert_qdisc_invariants<T>(q: &FqPacingQdisc<T>) {
        let mut occupied = 0usize;
        let mut vacant = 0usize;
        let mut active_scan = 0usize;
        let mut idle_scan = 0usize;
        let mut in_flight_empty_scan = 0usize;
        let mut total_in_flight_scan = 0usize;
        let mut flows_with_inflight_scan = 0usize;
        let mut bp_deferred_scan = 0usize;
        let mut non_root_idle_scan = 0usize;
        let mut total_pkts_scan = 0usize;
        let mut min_edt_scan: Option<u64> = None;
        let mut min_pkt_edt_scan: Option<u64> = None;
        let mut horizon_scan = 0usize;
        let mut conn_gen_nonzero_scan = 0usize;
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
                    assert_eq!(
                        q.flow_lookup_gen(f.net_ns_id, f.flow_hash, f.conn_gen),
                        Some(i as u32)
                    );
                    if f.conn_gen != 0 {
                        conn_gen_nonzero_scan += 1;
                    } else {
                        assert_eq!(f.conn_hash_prev, HASH_NONE);
                        assert_eq!(f.conn_hash_next, HASH_NONE);
                    }
                    if f.conn_purged {
                        assert!(
                            f.in_flight > 0,
                            "conn_purged slot must remain pinned by in_flight"
                        );
                        assert!(f.queue.is_empty(), "conn_purged slot must have empty queue");
                        assert_eq!(f.list_state, FlowListState::InFlight);
                        assert!(f.horizon_waiter.is_none());
                        assert_eq!(f.time_next_packet_ns, 0);
                        assert_eq!(f.committed_time_next_packet_ns, 0);
                        assert_eq!(f.inflight_time_next_packet_ns, 0);
                        assert!(!f.backpressure_deferred);
                    }
                    if let Some((_, wake_at_ns)) = f.horizon_waiter {
                        horizon_scan += 1;
                        min_edt_scan = Some(min_edt_scan.map_or(wake_at_ns, |m| m.min(wake_at_ns)));
                        let hhp = f.horizon_heap_pos as usize;
                        assert_eq!(q.horizon_heap.as_slice()[hhp], (wake_at_ns, i as u32));
                    } else {
                        assert_eq!(f.horizon_heap_pos, LIST_NONE);
                    }
                    let ns = ns_slot_ref(q.ns_slots.as_slice(), f.ns_slot).expect("valid ns_slot");
                    assert_eq!(ns.net_ns_id, f.net_ns_id);
                    let flow_total_pkts = f.queue.len() + f.in_flight as usize;
                    assert!(
                        f.queue.capacity() >= flow_total_pkts,
                        "flow queue must retain rollback capacity for all in-flight packets"
                    );
                    per_ns_flows[f.ns_slot as usize] += 1;
                    per_ns_pkts[f.ns_slot as usize] += flow_total_pkts;
                    total_pkts_scan += flow_total_pkts;
                    total_in_flight_scan += f.in_flight as usize;
                    if f.in_flight > 0 {
                        flows_with_inflight_scan += 1;
                    }
                    if f.backpressure_deferred {
                        bp_deferred_scan += 1;
                        assert!(
                            !f.queue.is_empty(),
                            "backpressure_deferred flow must have queued packets"
                        );
                    }
                    if f.net_ns_id != 0 {
                        non_root_flows_scan += 1;
                        non_root_pkts_scan += flow_total_pkts;
                    }
                    match f.list_state {
                        FlowListState::NewActive | FlowListState::OldActive => {
                            active_scan += 1;
                            let head = f.queue.front().expect("active flow must be non-empty");
                            min_edt_scan =
                                Some(min_edt_scan.map_or(head.edt_ns, |m| m.min(head.edt_ns)));
                            min_pkt_edt_scan =
                                Some(min_pkt_edt_scan.map_or(head.edt_ns, |m| m.min(head.edt_ns)));
                            let hp = f.heap_pos as usize;
                            assert_eq!(q.ready_heap.as_slice()[hp], (head.edt_ns, i as u32));
                            assert_eq!(f.non_root_idle_heap_pos, LIST_NONE);
                            assert_eq!(f.ns_idle_heap_pos, LIST_NONE);
                        }
                        FlowListState::Throttled => {
                            active_scan += 1;
                            let head = f.queue.front().expect("throttled flow must be non-empty");
                            min_edt_scan =
                                Some(min_edt_scan.map_or(head.edt_ns, |m| m.min(head.edt_ns)));
                            min_pkt_edt_scan =
                                Some(min_pkt_edt_scan.map_or(head.edt_ns, |m| m.min(head.edt_ns)));
                            let hp = f.heap_pos as usize;
                            assert_eq!(q.throttled_heap.as_slice()[hp], (head.edt_ns, i as u32));
                            assert_eq!(f.non_root_idle_heap_pos, LIST_NONE);
                            assert_eq!(f.ns_idle_heap_pos, LIST_NONE);
                        }
                        FlowListState::InFlight => {
                            in_flight_empty_scan += 1;
                            assert!(f.queue.is_empty());
                            assert!(f.in_flight > 0);
                            assert_eq!(f.heap_pos, LIST_NONE);
                            assert_eq!(f.non_root_idle_heap_pos, LIST_NONE);
                            assert_eq!(f.ns_idle_heap_pos, LIST_NONE);
                        }
                        FlowListState::Idle => {
                            idle_scan += 1;
                            per_ns_idle[f.ns_slot as usize] += 1;
                            assert_eq!(f.in_flight, 0);
                            let expected_idle_key = if f.horizon_waiter.is_some() {
                                u64::MAX
                            } else {
                                f.time_next_packet_ns
                            };
                            let hp = f.heap_pos as usize;
                            assert_eq!(q.idle_heap.as_slice()[hp], (expected_idle_key, i as u32));
                            if f.net_ns_id != 0 {
                                non_root_idle_scan += 1;
                                let nhp = f.non_root_idle_heap_pos as usize;
                                assert_eq!(
                                    q.non_root_idle_heap.as_slice()[nhp],
                                    (expected_idle_key, i as u32)
                                );
                            } else {
                                assert_eq!(f.non_root_idle_heap_pos, LIST_NONE);
                            }
                            let nshp = f.ns_idle_heap_pos as usize;
                            assert_eq!(
                                ns.idle_heap.as_slice()[nshp],
                                (expected_idle_key, i as u32)
                            );
                            assert!(f.queue.is_empty());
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
                assert_eq!(hash_flow_bucket(f.net_ns_id, f.flow_hash, f.conn_gen), b);
                assert_eq!(f.hash_prev, prev);
                prev = cur;
                cur = f.hash_next;
            }
        }
        assert_eq!(hash_count, occupied);

        // Verify bidirectional secondary connection hash chains cover all occupied
        // slots with `conn_gen != 0` uniquely.
        let mut conn_hash_seen = alloc::vec![false; q.slots.len()];
        let mut conn_hash_count = 0usize;
        for (b, &head) in q.conn_buckets.iter().enumerate() {
            let mut prev = HASH_NONE;
            let mut cur = head;
            while let Some(idx) = decode_hash_idx(cur) {
                assert!(
                    !conn_hash_seen[idx as usize],
                    "duplicate/cycle in conn hash"
                );
                conn_hash_seen[idx as usize] = true;
                conn_hash_count += 1;
                let f = slot_ref(q.slots.as_slice(), idx).expect("occupied conn hash entry");
                assert_ne!(f.conn_gen, 0);
                assert_eq!(hash_conn_bucket(f.net_ns_id, f.conn_gen), b);
                assert_eq!(f.conn_hash_prev, prev);
                prev = cur;
                cur = f.conn_hash_next;
            }
        }
        assert_eq!(conn_hash_count, conn_gen_nonzero_scan);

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
                    assert_eq!(ns.idle_heap.len(), per_ns_idle[i]);
                    assert!(
                        ns.idle_heap.capacity() >= ns.flows,
                        "per-ns idle_heap must retain capacity for all ns flows"
                    );
                    let ns_heap = ns.idle_heap.as_slice();
                    for idx in 1..ns_heap.len() {
                        let parent = (idx - 1) / 2;
                        assert!(
                            ns_heap[parent].0 <= ns_heap[idx].0,
                            "per-ns idle_heap min-heap order violated"
                        );
                    }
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
        assert_eq!(q.live_flows, active_scan + idle_scan + in_flight_empty_scan);
        assert_eq!(q.total_in_flight, total_in_flight_scan);
        assert_eq!(q.in_flight_empty_flows, in_flight_empty_scan);
        assert_eq!(q.backpressure_deferred_flows, bp_deferred_scan);
        {
            let mut count = 0usize;
            let mut prev = LIST_NONE;
            let mut cur = q.inflight_flows.head;
            while cur != LIST_NONE {
                let f = slot_ref(q.slots.as_slice(), cur).expect("inflight_flows node occupied");
                assert!(
                    f.in_flight > 0,
                    "inflight_flows node must have in_flight > 0"
                );
                assert_eq!(f.inflight_links.prev, prev);
                prev = cur;
                cur = f.inflight_links.next;
                count += 1;
                assert!(count <= q.slots.len(), "cycle in inflight_flows");
            }
            assert_eq!(count, q.inflight_flows.len);
            assert_eq!(count, flows_with_inflight_scan);
            assert_eq!(prev, q.inflight_flows.tail);
        }
        assert_eq!(active_scan, q.ready_heap.len() + q.throttled_heap.len());
        assert_eq!(q.ready_heap.len(), q.new_active.len + q.old_active.len);
        assert_eq!(idle_scan, q.global_idle.len);
        assert_eq!(idle_scan, q.idle_heap.len());
        assert_eq!(non_root_idle_scan, q.non_root_idle.len);
        assert_eq!(non_root_idle_scan, q.non_root_idle_heap.len());
        assert_eq!(horizon_scan, q.horizon_heap.len());
        assert_eq!(q.total_packets, total_pkts_scan);
        assert_eq!(q.non_root_flows, non_root_flows_scan);
        assert_eq!(q.non_root_packets, non_root_pkts_scan);
        assert_eq!(q.next_packet_wakeup_ns(), min_pkt_edt_scan);
        assert_eq!(q.next_wakeup_ns(), min_edt_scan);
        assert!(q.ready_heap.capacity() >= active_scan + in_flight_empty_scan);
        assert!(q.throttled_heap.capacity() >= active_scan + in_flight_empty_scan);
        assert!(q.idle_heap.capacity() >= occupied);
        assert!(q.non_root_idle_heap.capacity() >= non_root_flows_scan);
        assert!(q.horizon_heap.capacity() >= occupied);

        // Verify heap property for all five indexed min-heaps.
        for heap in [
            q.ready_heap.as_slice(),
            q.throttled_heap.as_slice(),
            q.idle_heap.as_slice(),
            q.non_root_idle_heap.as_slice(),
            q.horizon_heap.as_slice(),
        ] {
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
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let now = 1_000_000u64;
        {
            let mut q: FqPacingQdisc<()> = FqPacingQdisc::new(FqConfig::default());
            // 1. Per-namespace flow cap: tenant namespace 10 cannot exceed FQ_MAX_FLOWS_PER_NS.
            for f in 0..FQ_MAX_FLOWS_PER_NS {
                q.enqueue_for_ns(10, f as u64, (), 1000, 0, now)
                    .expect("ns=10 flow admission within per-ns cap");
            }
            assert_eq!(
                q.enqueue_for_ns(10, 999, (), 1000, 0, now).unwrap_err().0,
                FqEnqueueError::FlowTableFull
            );
            // 2. Aggregate non-root flow ceiling (FQ_MAX_FLOWS - FQ_ROOT_RESERVE_FLOWS = 768):
            //    fill namespaces 11 and 12 to 256 flows each (total 768 non-root flows).
            for ns in [11u64, 12u64] {
                for f in 0..FQ_MAX_FLOWS_PER_NS {
                    q.enqueue_for_ns(ns, f as u64, (), 1000, 0, now)
                        .expect("non-root flow admission up to aggregate ceiling");
                }
            }
            // A 4th non-root namespace (13) must now be rejected while root (0) still admits!
            assert_eq!(
                q.enqueue_for_ns(13, 1, (), 1000, 0, now).unwrap_err().0,
                FqEnqueueError::FlowTableFull
            );
            q.enqueue_for_ns(0, 1, (), 1000, 0, now)
                .expect("root namespace flow reserve must remain available");
            assert_qdisc_invariants(&q);
            // Release all `q` SocketPayload backing BEFORE constructing `qp` so
            // parallel net tests never compete against two simultaneously filled qdiscs.
        }

        // 3. Aggregate non-root packet ceiling (FQ_DEFAULT_PLIMIT - FQ_ROOT_RESERVE_PACKETS = 3072):
        //    fill 3 non-root namespaces to FQ_MAX_PACKETS_PER_NS (1024) each, then verify
        //    non-root namespace 4 is rejected with GlobalLimit while root still admits.
        let mut qp: FqPacingQdisc<()> = FqPacingQdisc::new(FqConfig::default());
        for ns in [1u64, 2u64, 3u64] {
            for f in 0..(FQ_MAX_PACKETS_PER_NS / FQ_DEFAULT_FLOW_PLIMIT) {
                for _p in 0..FQ_DEFAULT_FLOW_PLIMIT {
                    qp.enqueue_for_ns(ns, f as u64, (), 100, 0, now)
                        .expect("non-root pkt within per-ns and aggregate cap");
                }
            }
        }
        assert_eq!(
            qp.enqueue_for_ns(4, 1, (), 100, 0, now).unwrap_err().0,
            FqEnqueueError::GlobalLimit
        );
        qp.enqueue_for_ns(0, 1, (), 100, 0, now)
            .expect("root namespace packet reserve must remain available");
        assert_qdisc_invariants(&qp);
    }

    #[test]
    fn fq_gc_idle_flows_reclaims_1000_flows_and_ops_stay_constant_time() {
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        let t0 = 10_000_000u64;
        let rate_bps = 10_000_000u64; // 10 MB/s -> 1000B = 100us spacing

        // 1. Create 1,000 distinct paced flows and drain all of them.
        for f in 1..=1000u64 {
            q.enqueue(f, f as u32, 1000, rate_bps, t0)
                .expect("1000-flow setup admission");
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
        // O(log N) heap/index entries (never scanning the 1,000 idle buckets).
        q.reset_visits();
        let t_active = t0 + 1_000_000;
        assert!(q.enqueue(9999, 42, 1000, rate_bps, t_active).is_ok());
        assert_eq!(q.next_wakeup_ns(), Some(t_active));
        assert_eq!(q.dequeue(t_active).unwrap().payload, 42);
        let visits = q.visits();
        assert!(
            visits <= 32,
            "enqueue + dequeue with 1,000 idle flows must stay O(log N), got {}",
            visits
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
        assert_eq!(q.idle_heap.capacity(), 0);
        assert_eq!(q.non_root_idle_heap.capacity(), 0);
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_min_heap_tracks_earliest_edt_and_non_root_reclaims_idle_in_o1() {
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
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
        // Dequeue while all throttled visits only the min-heap root (O(1) fast reject).
        q.reset_visits();
        assert!(q.dequeue(t0 + 500_000).is_none());
        assert_eq!(q.visits(), 1);

        // Drain remaining in EDT order and verify next_wakeup_ns tracks each step.
        assert_eq!(q.dequeue(t0 + 1_000_000).unwrap().payload, 21);
        assert_eq!(q.next_wakeup_ns(), Some(t0 + 2_000_000));
        assert_eq!(q.dequeue(t0 + 2_000_000).unwrap().payload, 31);
        assert_eq!(q.next_wakeup_ns(), Some(t0 + 2_999_994));
        assert_eq!(q.dequeue(t0 + 3_000_000).unwrap().payload, 11);
        assert_eq!(q.next_wakeup_ns(), None);
        assert_qdisc_invariants(&q);

        // Non-root namespace hits FQ_MAX_FLOWS_PER_NS, drains them, and reclaims
        // its own idle buckets in O(log N) without scanning unrelated flows.
        let ns = 42u64;
        for f in 0..FQ_MAX_FLOWS_PER_NS {
            assert!(q
                .enqueue_for_ns(ns, f as u64, f as u32, 1000, 0, t0)
                .is_ok());
        }
        for _ in 0..FQ_MAX_FLOWS_PER_NS {
            assert!(q.dequeue(t0).is_some());
        }
        q.reset_visits();
        assert!(q
            .enqueue_for_ns(ns, 9999, 9999, 1000, 0, t0 + 1_000_000)
            .is_ok());
        let nr_visits = q.visits();
        assert!(
            nr_visits <= 32,
            "non-root idle reclamation must stay O(log N), got {}",
            nr_visits
        );
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_cooling_prefix_never_blocks_expired_idle_reclamation() {
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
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
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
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

        q.reset_visits();
        let item = q
            .dequeue(t_mid)
            .expect("ready flow must dequeue immediately");
        assert_eq!(item.payload, 777);
        let visits = q.visits();
        assert!(
            visits <= 24,
            "dequeuing ready flow must not scan 500 throttled flows, got {} visits",
            visits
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
                sock_id: None,
                conn_gen: 0,
                src_ip: Some(Ipv4Addr([10, 0, 0, 1])),
                dst_ip: Ipv4Addr([10, 0, 0, 2]),
                net_ns_id: 0,
                ttl: 64,
                mss: 0,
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
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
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

        // Strengthened randomized test (C-m4): track every accepted packet ID,
        // verify expected rejection reasons, verify exact-once delivery of every
        // accepted packet, and assert minimum successful operation counts.
        let mut accepted_ids = alloc::collections::BTreeSet::new();
        let mut delivered_ids = alloc::collections::BTreeSet::new();
        let mut ok_enqueues = 0usize;
        let mut ok_dequeues = 0usize;
        let mut ok_gcs = 0usize;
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
                    match q.enqueue_for_ns(ns, flow, step, pkt_len, rate, now_ns) {
                        Ok(_) => {
                            assert!(accepted_ids.insert(step));
                            ok_enqueues += 1;
                        }
                        Err((err, returned_payload)) => {
                            assert_eq!(returned_payload, step);
                            assert!(
                                matches!(
                                    err,
                                    FqEnqueueError::GlobalLimit
                                        | FqEnqueueError::FlowLimit
                                        | FqEnqueueError::FlowTableFull
                                        | FqEnqueueError::HorizonExceeded
                                ),
                                "unexpected rejection reason: {:?}",
                                err
                            );
                        }
                    }
                }
                5..=7 => {
                    // Occasionally probe with slightly older clock to stress stale-clock demotion.
                    let dq_now = if (r >> 8) % 9 == 0 {
                        now_ns.saturating_sub(250_000)
                    } else {
                        now_ns
                    };
                    if let Some(item) = q.dequeue(dq_now) {
                        assert!(item.edt_ns <= dq_now, "early transmission violated EDT");
                        assert!(
                            accepted_ids.contains(&item.payload),
                            "delivered unaccepted payload"
                        );
                        assert!(
                            delivered_ids.insert(item.payload),
                            "duplicate payload delivery"
                        );
                        ok_dequeues += 1;
                    }
                }
                8 => {
                    let budget = (((r >> 8) % 16) + 1) as usize;
                    let n = q.gc_idle_flows_budgeted(now_ns, budget);
                    assert!(n <= budget);
                    ok_gcs += n;
                }
                _ => {
                    now_ns = now_ns.saturating_add(((r >> 8) % 1_500_000) + 10_000);
                }
            }
            assert_qdisc_invariants(&q);
        }

        // Drain everything and GC to complete emptiness -> backing must release.
        now_ns = now_ns.saturating_add(100_000_000);
        while let Some(item) = q.dequeue(now_ns) {
            assert!(accepted_ids.contains(&item.payload));
            assert!(delivered_ids.insert(item.payload));
            ok_dequeues += 1;
            assert_qdisc_invariants(&q);
        }
        assert_eq!(
            delivered_ids, accepted_ids,
            "every accepted packet must be delivered exact-once"
        );
        assert!(
            ok_enqueues >= 200,
            "too few successful enqueues: {ok_enqueues}"
        );
        assert_eq!(ok_dequeues, ok_enqueues);
        ok_gcs += q.gc_idle_flows_budgeted(now_ns.saturating_add(100_000_000), usize::MAX);
        assert!(
            ok_gcs >= 1,
            "expected idle flow reclamation during/after stress"
        );
        assert_eq!(q.live_flow_count(), 0);
        assert_eq!(q.slots.capacity(), 0);
        assert_eq!(q.ns_slots.capacity(), 0);
        assert_eq!(q.ready_heap.capacity(), 0);
        assert_eq!(q.throttled_heap.capacity(), 0);
        assert_eq!(q.idle_heap.capacity(), 0);
        assert_eq!(q.non_root_idle_heap.capacity(), 0);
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
                sock_id: None,
                conn_gen: 0,
                src_ip: Some(Ipv4Addr([10, 0, 0, 1])),
                dst_ip: Ipv4Addr([10, 0, 0, 2]),
                net_ns_id: 0,
                ttl: 64,
                mss: 0,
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
            sock_id: None,
            conn_gen: 0,
            src_ip: Some(Ipv4Addr([10, 0, 0, 5])),
            dst_ip: Ipv4Addr([10, 0, 0, 6]),
            net_ns_id: 0,
            ttl: 64,
            mss: 0,
            tx_device_pin: None,
            segment: pkt,
        };
        assert!(fq_enqueue_tcp_v4(flow, seg, 0, t0).is_ok());
        assert!(fq_has_live_or_inflight_flow_v4(0, flow));

        let mut observed_during_batch = false;
        let mut observed_after_gc_during_flush = false;
        let mut unrelated_unblocked = false;
        let unrelated_flow = fq_flow_hash_v4(
            0,
            Ipv4Addr([10, 0, 0, 7]),
            Ipv4Addr([10, 0, 0, 8]),
            6666,
            443,
        );
        let drained = fq_drain_ready_tcp_v4_scoped(t0, 4, |ev| match ev {
            Some(_) => {
                // While the segment is in-flight, its flow bucket is pinned in
                // `FlowListState::InFlight` so periodic timer GC MUST NOT evict
                // it, zero-rate bypass stays blocked for THIS flow, and
                // unrelated flows remain unblocked.
                let reclaimed = fq_gc_idle_flows(t0 + 10_000_000, FQ_MAX_FLOWS);
                assert_eq!(reclaimed, 0);
                observed_during_batch =
                    fq_needs_zero_rate_check() && fq_has_live_or_inflight_flow_v4(0, flow);
                unrelated_unblocked = !fq_has_live_or_inflight_flow_v4(0, unrelated_flow)
                    && !fq_has_live_or_inflight_flow_v4(9, flow);
            }
            None => {
                // Scoped drain MUST retain per-flow in-flight protection through
                // completion of `on_event(None)` so timer GC cannot evict the
                // bucket before buffered segments finish flushing!
                let reclaimed = fq_gc_idle_flows(t0 + 10_000_000, FQ_MAX_FLOWS);
                assert_eq!(reclaimed, 0);
                observed_after_gc_during_flush =
                    fq_needs_zero_rate_check() && fq_has_live_or_inflight_flow_v4(0, flow);
            }
        });
        assert_eq!(drained, 1);
        assert!(observed_during_batch);
        assert!(observed_after_gc_during_flush);
        assert!(
            unrelated_unblocked,
            "unrelated flow must not be blocked by another flow's active drainer"
        );
        // Once `on_event(None)` completes, `fq_drain_ready_tcp_v4_scoped`
        // commits the in-flight reservation and its post-flush idle GC reclaims
        // the expired bucket cleanly, reopening the zero-rate fast-path bypass.
        assert!(!fq_needs_zero_rate_check());
        assert!(!fq_has_live_or_inflight_flow_v4(0, flow));
    }

    #[test]
    fn fq_shared_growth_excludes_caller_but_keeps_wire_packet_charge() {
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let _ = fq_drain_ready_tcp_v4(u64::MAX - 1, FQ_DEFAULT_PLIMIT, |_| {});
        let _ = fq_gc_idle_flows(u64::MAX - 1, FQ_MAX_FLOWS);
        let ns = 916_100;
        let owner = crate::TestHeapOwner::enter(ns as u32);
        let enqueue = |net_ns_id, flow, segment| {
            let item = FqTxTcpSegment {
                sock_id: None,
                conn_gen: flow,
                src_ip: None,
                dst_ip: Ipv4Addr([192, 0, 2, 9]),
                net_ns_id,
                ttl: 64,
                mss: 0,
                tx_device_pin: None,
                segment,
            };
            assert!(fq_enqueue_tcp_v4(flow, item, 0, 1_000).is_ok());
        };

        // Cross the first growth boundary for the flow and namespace slabs,
        // five global heaps, one namespace heap and an existing flow's queue.
        for i in 1..=9 {
            enqueue(ns, i, WirePacket::new());
            enqueue(ns + i, i, WirePacket::new());
            enqueue(ns, 1, WirePacket::new());
        }
        {
            let state = FQ_TX_QDISC.lock();
            let q = &state.qdisc;
            assert_eq!(q.live_flow_count(), 18);
            assert!(q.ns_slots.capacity() >= 10);
            assert!(q.ready_heap.capacity() >= 18);
            assert_qdisc_invariants(q);
        }
        owner.assert_bytes(0);

        let packet = WirePacket::try_copy_from_slice(&[7; 20]).unwrap();
        let payload_bytes = owner.0.class_used_bytes(mm::HeapClass::SocketPayload);
        assert!(payload_bytes >= 20);
        enqueue(ns, 10, packet);
        owner.assert_bytes(payload_bytes);
        assert_eq!(fq_purge_tcp_connection_v4(ns, 10), 1);
        owner.assert_bytes(0);
        for i in 1..=9 {
            fq_purge_tcp_connection_v4(ns, i);
            fq_purge_tcp_connection_v4(ns + i, i);
        }
        assert_eq!(FQ_TX_QDISC.lock().qdisc.slots.capacity(), 0);
    }

    #[test]
    fn fq_failed_admission_releases_all_backing_capacities_and_charges() {
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let owner = mm::heap_admission::HeapOwner::try_new().expect("isolated HeapOwner");
        struct OwnerGuard;
        impl Drop for OwnerGuard {
            fn drop(&mut self) {
                mm::heap_admission::set_current_owner(None);
            }
        }
        mm::heap_admission::set_current_owner(Some(alloc::sync::Arc::clone(&owner)));
        let _owner_guard = OwnerGuard;

        // 1. Empty qdisc failure across every detached prepare stage (0..=5,
        //    stage 7 for `fresh_ns_idle.try_reserve_unowned(1)`, and stage 9 for
        //    `horizon_heap`): zero retained capacities and exact zero owner byte charge.
        for stage in [0u8, 1, 2, 3, 4, 5, 7, 9] {
            let before_bytes = owner.snapshot().used_bytes;
            let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
            q.fail_prepare_at = Some(stage);
            let (err, returned) = q
                .enqueue_for_ns(5, 42, 99, 1000, 1_000_000, 1_000_000)
                .unwrap_err();
            assert_eq!(err, FqEnqueueError::NoMemory);
            assert_eq!(returned, 99);
            assert_eq!(q.live_flow_count(), 0);
            assert_eq!(q.slots.capacity(), 0, "stage {stage} leaked slots capacity");
            assert_eq!(q.ns_slots.capacity(), 0, "stage {stage} leaked ns_slots");
            assert_eq!(
                q.ready_heap.capacity(),
                0,
                "stage {stage} leaked ready_heap"
            );
            assert_eq!(
                q.throttled_heap.capacity(),
                0,
                "stage {stage} leaked throttled_heap"
            );
            assert_eq!(q.idle_heap.capacity(), 0, "stage {stage} leaked idle_heap");
            assert_eq!(
                q.non_root_idle_heap.capacity(),
                0,
                "stage {stage} leaked non_root_idle_heap"
            );
            assert_eq!(
                q.horizon_heap.capacity(),
                0,
                "stage {stage} leaked horizon_heap"
            );
            assert_eq!(
                owner.snapshot().used_bytes,
                before_bytes,
                "stage {stage} leaked owner heap charge"
            );
            assert_qdisc_invariants(&q);
        }

        // 2. Populated qdisc: idle reactivation, existing-flow push failure, and
        //    quota-driven victim replacement failure must preserve existing flows,
        //    victim pacing debt, wakeup, counters, and owner byte charges.
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        let t0 = 10_000_000u64;
        // Fill ns=7 to FQ_MAX_FLOWS_PER_NS and drain flow 0 so it becomes an expired idle victim.
        for f in 0..FQ_MAX_FLOWS_PER_NS {
            assert!(q
                .enqueue_for_ns(7, f as u64, f as u32, 1000, 1_000_000, t0)
                .is_ok());
        }
        assert_eq!(q.dequeue(t0).unwrap().payload, 0); // flow 0 is now idle, expires at t0 + 1ms.
                                                       // Enqueue a second future-paced packet on flow 1 so wakeup is active.
        let edt_f1 = q
            .enqueue_for_ns(7, 1, 1001, 1000, 1_000_000, t0)
            .expect("second pkt on flow 1");
        assert!(edt_f1 > t0);

        let t_expired = t0 + 5_000_000;
        let baseline_bytes = owner.snapshot().used_bytes;
        let baseline_stats = q.stats();
        let baseline_wake = q.next_wakeup_ns();

        // 2a. Idle reactivation OOM (stage 2) leaves flow 0 idle & intact.
        q.fail_prepare_at = Some(2);
        let (err, ret) = q
            .enqueue_for_ns(7, 0, 555, 1000, 1_000_000, t_expired)
            .unwrap_err();
        assert_eq!(err, FqEnqueueError::NoMemory);
        assert_eq!(ret, 555);
        assert_eq!(q.stats().drops_nomem, baseline_stats.drops_nomem + 1);
        assert_eq!(q.stats().enqueued, baseline_stats.enqueued);
        assert_eq!(q.next_wakeup_ns(), baseline_wake);
        assert_eq!(owner.snapshot().used_bytes, baseline_bytes);
        assert_qdisc_invariants(&q);

        // 2b. Existing-flow queue growth OOM (stage 6) leaves flow 1 untouched.
        q.fail_prepare_at = Some(6);
        let (err, ret) = q
            .enqueue_for_ns(7, 1, 666, 1000, 1_000_000, t_expired)
            .unwrap_err();
        assert_eq!(err, FqEnqueueError::NoMemory);
        assert_eq!(ret, 666);
        assert_eq!(q.stats().drops_nomem, baseline_stats.drops_nomem + 2);
        assert_eq!(owner.snapshot().used_bytes, baseline_bytes);
        assert_qdisc_invariants(&q);

        // 2c. Quota-driven replacement OOM after victim selection (stage 3) leaves
        //     victim (flow 0) indexed with its pacing debt intact and no byte leak.
        q.fail_prepare_at = Some(3);
        let (err, ret) = q
            .enqueue_for_ns(7, 99_999, 777, 1000, 1_000_000, t_expired)
            .unwrap_err();
        assert_eq!(err, FqEnqueueError::NoMemory);
        assert_eq!(ret, 777);
        assert!(q.has_live_flow(7, 0), "victim must remain indexed on OOM");
        assert_eq!(q.stats().drops_nomem, baseline_stats.drops_nomem + 3);
        assert_eq!(q.next_wakeup_ns(), baseline_wake);
        assert_eq!(owner.snapshot().used_bytes, baseline_bytes);
        assert_qdisc_invariants(&q);

        // Retry without fault injection succeeds cleanly by reclaiming flow 0.
        assert!(q
            .enqueue_for_ns(7, 99_999, 777, 1000, 1_000_000, t_expired)
            .is_ok());
        assert!(!q.has_live_flow(7, 0));

        // 2d. Existing-namespace `ns.idle_heap.prepare_capacity_unowned(need)` OOM (stage 8):
        //     fill `ns = 9` to its exact current `idle_heap` capacity so the next flow
        //     genuinely triggers heap growth, inject stage 8, verify rollback/charges,
        //     then retry and confirm `idle_heap.capacity()` grew cleanly (C-R7-m1).
        assert!(q
            .enqueue_for_ns(9, 1, 101, 1000, 1_000_000, t_expired)
            .is_ok());
        let ns9_slot = q.ns_lookup(9).expect("ns 9 slot");
        let ns9_initial_cap = ns_slot_ref(q.ns_slots.as_slice(), ns9_slot)
            .expect("ns 9")
            .idle_heap
            .capacity();
        assert!(ns9_initial_cap >= 1);
        for f in 2..=(ns9_initial_cap as u64) {
            assert!(q
                .enqueue_for_ns(9, f, 100 + f as u32, 1000, 1_000_000, t_expired)
                .is_ok());
        }
        let grow_flow = ns9_initial_cap as u64 + 1;
        let ns9_bytes = owner.snapshot().used_bytes;
        let ns9_drops = q.stats().drops_nomem;
        q.fail_prepare_at = Some(8);
        let (err, ret) = q
            .enqueue_for_ns(9, grow_flow, 202, 1000, 1_000_000, t_expired)
            .unwrap_err();
        assert_eq!(err, FqEnqueueError::NoMemory);
        assert_eq!(ret, 202);
        assert!(q.has_live_flow(9, 1));
        assert!(!q.has_live_flow(9, grow_flow));
        assert_eq!(q.stats().drops_nomem, ns9_drops + 1);
        assert_eq!(owner.snapshot().used_bytes, ns9_bytes);
        assert_qdisc_invariants(&q);
        assert!(q
            .enqueue_for_ns(9, grow_flow, 202, 1000, 1_000_000, t_expired)
            .is_ok());
        assert!(q.has_live_flow(9, grow_flow));
        assert!(
            ns_slot_ref(q.ns_slots.as_slice(), ns9_slot)
                .expect("ns 9 grown")
                .idle_heap
                .capacity()
                > ns9_initial_cap,
            "retry after stage-8 OOM must actually grow ns.idle_heap capacity"
        );
        assert_qdisc_invariants(&q);
        assert!(q.has_live_flow(7, 99_999));
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_saturated_cooling_table_rejects_in_o1_and_lookup_counts_collisions() {
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        let t0 = 10_000_000u64;
        // Fill all FQ_MAX_FLOWS (1,024) slots with cooling idle flows (rate=100 B/s -> 10s cooldown).
        for f in 0..(FQ_MAX_FLOWS as u64) {
            assert!(q.enqueue(f, f as u32, 1000, 100, t0).is_ok());
            assert!(q.dequeue(t0).is_some());
        }
        assert_eq!(q.idle_flow_count(), FQ_MAX_FLOWS);

        // Repeated saturated admissions while all 1,024 idle flows are cooling must
        // reject in O(1) via `idle_heap` root check (never scanning 1,024 buckets).
        for probe in 0..16u64 {
            q.reset_visits();
            assert_eq!(
                q.enqueue(100_000 + probe, probe as u32, 1000, 0, t0 + 1_000)
                    .unwrap_err()
                    .0,
                FqEnqueueError::FlowTableFull
            );
            let visits = q.visits();
            assert!(
                visits <= 8,
                "saturated cooling rejection must be O(1), got {visits} visits"
            );
        }

        // Verify `op_visits` genuinely counts hash-chain probes under deliberate
        // collisions (two keys mapping to the same bucket).
        let target_bucket = hash_flow_bucket(0, 1, 0);
        let mut collided = alloc::vec::Vec::new();
        for cand in 1..100_000u64 {
            if hash_flow_bucket(0, cand, 0) == target_bucket {
                collided.push(cand);
                if collided.len() == 6 {
                    break;
                }
            }
        }
        assert_eq!(collided.len(), 6);
        let mut qc: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        for &k in &collided {
            assert!(qc.enqueue(k, k as u32, 100, 0, t0).is_ok());
        }
        // `collided[0]` was inserted first, so it sits at the tail of the 6-entry bucket chain.
        qc.reset_visits();
        assert!(qc.flow_lookup(0, collided[0]).is_some());
        assert_eq!(
            qc.visits(),
            6,
            "flow_lookup must visit all 6 entries in a 6-way collision chain"
        );
        assert_qdisc_invariants(&q);
        assert_qdisc_invariants(&qc);
    }

    #[test]
    fn fq_victim_releasing_last_ns_slot_avoids_ns_slab_growth() {
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        let t0 = 1_000_000u64;
        // Fill FQ_MAX_FLOWS: 1 flow in ns=500 (expires at t0) + 1023 flows in root ns=0 (long cooldown).
        assert!(q.enqueue_for_ns(500, 1, 1, 1000, 0, t0).is_ok());
        assert!(q.dequeue(t0).is_some());
        for f in 0..(FQ_MAX_FLOWS as u64 - 1) {
            assert!(q.enqueue_for_ns(0, f + 10, f as u32, 1000, 100, t0).is_ok());
            assert!(q.dequeue(t0).is_some());
        }
        // Force `fail_prepare_at = Some(0)` (ns_slots growth failure): if `need_ns_push`
        // wrongly demanded a new ns_slots entry instead of reusing victim ns=500's freed slot,
        // stage 0 would reject with NoMemory.
        q.fail_prepare_at = Some(0);
        q.enqueue_for_ns(999, 777, 777, 1000, 0, t0 + 1_000)
            .expect("victim releasing its sole namespace slot must not require ns_slots growth");
        assert!(!q.has_live_flow(500, 1));
        assert!(q.has_live_flow(999, 777));
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_backpressure_requeues_in_order_suppresses_spin_and_counts_terminal_drops() {
        use core::sync::atomic::{AtomicUsize, Ordering};
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let _ = fq_drain_ready_tcp_v4(u64::MAX - 1, FQ_DEFAULT_PLIMIT, |_| {});
        let _ = fq_gc_idle_flows(u64::MAX - 1, FQ_MAX_FLOWS);

        static BP_KICKS: AtomicUsize = AtomicUsize::new(0);
        fn bp_kick() {
            BP_KICKS.fetch_add(1, Ordering::AcqRel);
        }
        BP_KICKS.store(0, Ordering::Release);
        *TEST_NET_TX_SOFTIRQ_HOOK.lock() = Some(bp_kick);
        struct ResetHook;
        impl Drop for ResetHook {
            fn drop(&mut self) {
                *TEST_NET_TX_SOFTIRQ_HOOK.lock() = None;
            }
        }
        let _reset_hook = ResetHook;

        let t0 = 80_000_000u64;
        let flow = fq_flow_hash_v4(
            0,
            Ipv4Addr([10, 0, 1, 1]),
            Ipv4Addr([10, 0, 1, 2]),
            7000,
            443,
        );
        let mk_seg = |tag: u8| FqTxTcpSegment {
            sock_id: None,
            conn_gen: 0,
            src_ip: Some(Ipv4Addr([10, 0, 1, 1])),
            dst_ip: Ipv4Addr([10, 0, 1, 2]),
            net_ns_id: 0,
            ttl: 64,
            mss: 536,
            tx_device_pin: None,
            segment: WirePacket::try_copy_from_slice(&[tag; 24]).unwrap(),
        };
        for tag in 1..=4u8 {
            assert!(fq_enqueue_tcp_v4(flow, mk_seg(tag), 0, t0).is_ok());
        }
        let stats_before = fq_tx_stats();

        // Accept tag 1, hit retryable QueueFull backpressure on tag 2 -> tag 2
        // must be rolled back at the front ahead of 3 and 4 with deferral
        // `FQ_BACKPRESSURE_DEFER_NS`, `fq_tx_backpressured()` becomes true, and
        // softirq spin kick is suppressed.
        let mut sent_tags = alloc::vec::Vec::new();
        let drained1 = fq_drain_ready_tcp_v4_with_backpressure(t0, 8, |ev| match ev {
            Some(tok) => {
                let tag = tok.item.payload.segment.as_slice()[0];
                if tag == 1 {
                    sent_tags.push(tag);
                    FqDrainStepOutcome::settled_ok(&tok)
                } else {
                    let mut out = FqDrainStepOutcome::ok();
                    out.backpressured = true;
                    out.single_requeue = Some((tok, true));
                    out
                }
            }
            None => FqDrainStepOutcome::ok(),
        });
        assert_eq!(drained1, 1);
        assert_eq!(sent_tags, alloc::vec![1]);
        assert!(fq_tx_backpressured());
        assert!(!fq_tx_resched_pending());
        assert_eq!(BP_KICKS.load(Ordering::Acquire), 0);
        assert_eq!(fq_tx_next_wakeup_ns(), Some(t0 + FQ_BACKPRESSURE_DEFER_NS));
        let stats_mid = fq_tx_stats();
        assert_eq!(stats_mid.dequeued, stats_before.dequeued + 1);
        assert_eq!(stats_mid.queued_packets, 3);

        // Next drain after deferral clears backpressure, delivers [2, 3] in exact
        // order, and records a terminal dispatch drop on tag 4.
        let drained2 = fq_drain_ready_tcp_v4_with_backpressure(
            t0 + FQ_BACKPRESSURE_DEFER_NS,
            8,
            |ev| match ev {
                Some(tok) => {
                    let tag = tok.item.payload.segment.as_slice()[0];
                    if tag == 4 {
                        FqDrainStepOutcome::settled_drop(&tok)
                    } else {
                        sent_tags.push(tag);
                        FqDrainStepOutcome::settled_ok(&tok)
                    }
                }
                None => FqDrainStepOutcome::ok(),
            },
        );
        assert_eq!(drained2, 3);
        assert_eq!(sent_tags, alloc::vec![1, 2, 3]);
        assert!(!fq_tx_backpressured());
        assert_eq!(
            fq_tx_stats().drops_dispatch,
            stats_before.drops_dispatch + 1
        );
        let _ = fq_gc_idle_flows(t0 + 10_000_000, FQ_MAX_FLOWS);
    }

    #[test]
    fn fq_simultaneous_maturation_bounds_promotions_per_dequeue() {
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        let t0 = 10_000_000u64;
        let rate = 1_000_000u64; // 1000B -> 1ms
        let n_flows = 200u64;
        for f in 1..=n_flows {
            assert!(q.enqueue(f, (f as u32) * 10, 1000, rate, t0).is_ok());
            assert!(q.enqueue(f, (f as u32) * 10 + 1, 1000, rate, t0).is_ok());
        }
        for _ in 0..n_flows {
            assert!(q.dequeue(t0).is_some());
        }
        assert_eq!(q.throttled_heap.len(), n_flows as usize);

        // All 200 flows mature simultaneously at `t_mature = t0 + 1ms`: a single
        // dequeue must promote at most `FQ_PROMOTE_BUDGET_PER_DEQUEUE` flows!
        let t_mature = t0 + 1_000_000;
        assert!(q.dequeue(t_mature).is_some());
        assert!(
            q.throttled_heap.len() >= (n_flows as usize) - FQ_PROMOTE_BUDGET_PER_DEQUEUE,
            "single dequeue must bound throttled promotions to {FQ_PROMOTE_BUDGET_PER_DEQUEUE}"
        );
        assert_eq!(q.next_wakeup_ns(), Some(t_mature));
        assert_qdisc_invariants(&q);

        // Draining the remaining 199 packets delivers all of them cleanly.
        let mut count = 1usize;
        while q.dequeue(t_mature).is_some() {
            count += 1;
        }
        assert_eq!(count, n_flows as usize);
        assert_eq!(q.next_wakeup_ns(), None);
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_purge_stale_device_tx_reclaims_obsolete_packets_and_quotas() {
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let _ = fq_drain_ready_tcp_v4(u64::MAX - 1, FQ_DEFAULT_PLIMIT, |_| {});
        let _ = fq_gc_idle_flows(u64::MAX - 1, FQ_MAX_FLOWS);

        let t0 = 90_000_000u64;
        let f_stale = fq_flow_hash_v4(
            0,
            Ipv4Addr([10, 0, 5, 1]),
            Ipv4Addr([10, 0, 5, 2]),
            1111,
            80,
        );
        let f_live = fq_flow_hash_v4(
            0,
            Ipv4Addr([10, 0, 6, 1]),
            Ipv4Addr([10, 0, 6, 2]),
            2222,
            80,
        );
        let mk_pin = |pin: (u32, u64), tag: u8| FqTxTcpSegment {
            sock_id: None,
            conn_gen: 0,
            src_ip: Some(Ipv4Addr([10, 0, 5, 1])),
            dst_ip: Ipv4Addr([10, 0, 5, 2]),
            net_ns_id: 0,
            ttl: 64,
            mss: 0,
            tx_device_pin: Some(pin),
            segment: WirePacket::try_copy_from_slice(&[tag; 20]).unwrap(),
        };
        // Devices 3 and 2 are initially owned by root (ns=0, gen=1).
        fq_enqueue_tcp_v4(f_stale, mk_pin((3, 1), 1), 100_000, t0)
            .map_err(|(e, _)| e)
            .expect("enqueue stale flow pkt 1");
        fq_enqueue_tcp_v4(f_stale, mk_pin((3, 1), 2), 100_000, t0)
            .map_err(|(e, _)| e)
            .expect("enqueue stale flow pkt 2");
        fq_enqueue_tcp_v4(f_live, mk_pin((2, 1), 9), 100_000, t0)
            .map_err(|(e, _)| e)
            .expect("enqueue live flow pkt");

        let purged_before = fq_tx_stats().drops_purged;
        // Device 3 moved to (ns=6, gen=2): purge stale (ns=0, gen=1) on device 3
        // immediately while preserving unrelated device 2's packet.
        let purged = fq_purge_stale_device_tx(3, Some((6, 2)));
        assert_eq!(purged, 2);
        assert_eq!(fq_tx_stats().drops_purged, purged_before + 2);
        assert!(!fq_has_live_or_inflight_flow_v4(0, f_stale));
        assert!(fq_has_live_or_inflight_flow_v4(0, f_live));

        let mut tags = alloc::vec::Vec::new();
        assert_eq!(
            fq_drain_ready_tcp_v4(t0 + 100_000_000, 8, |p| tags.push(p.segment.as_slice()[0])),
            1
        );
        assert_eq!(tags, alloc::vec![9]);
        let _ = fq_gc_idle_flows(t0 + 200_000_000, FQ_MAX_FLOWS);
    }

    #[test]
    fn fq_heap_non_root_removal_horizon_overflow_and_gc_boundaries() {
        mm::publish_heap_budgets();
        let cfg = FqConfig {
            horizon_ns: 5_000_000,
            ..FqConfig::default()
        };
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(cfg);
        let t0 = 10_000_000u64;

        // 1. Exact horizon acceptance (`edt - now == horizon_ns`) and exact +1ns rejection.
        //    1000B at 200_000 B/s -> 5_000_000 ns delay (exact horizon).
        assert_eq!(q.enqueue(1, 10, 1000, 200_000, t0).unwrap(), t0);
        assert_eq!(q.enqueue(1, 11, 1000, 200_000, t0).unwrap(), t0 + 5_000_000);
        // Exact +1ns excess: horizon_ns = 999_999 with 1_000_000ns delay (1ns past horizon).
        let mut q_plus1: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig {
            horizon_ns: 999_999,
            ..FqConfig::default()
        });
        assert_eq!(q_plus1.enqueue(1, 1, 1000, 1_000_000, t0).unwrap(), t0);
        assert_eq!(
            q_plus1.enqueue(1, 2, 1000, 1_000_000, t0).unwrap_err().0,
            FqEnqueueError::HorizonExceeded
        );
        // Computed `next_pkt_time == u64::MAX` (exact boundary) AND overflow past `u64::MAX`.
        assert_eq!(
            q.enqueue(2, 20, 1000, 1_000_000, u64::MAX - 1_000_000)
                .unwrap_err()
                .0,
            FqEnqueueError::HorizonExceeded
        );
        assert_eq!(
            q.enqueue(2, 21, 1000, 1_000_000, u64::MAX - 500)
                .unwrap_err()
                .0,
            FqEnqueueError::HorizonExceeded
        );
        // Drain flow 1 cleanly.
        assert_eq!(q.dequeue(t0).unwrap().payload, 10);
        assert_eq!(q.dequeue(t0 + 5_000_000).unwrap().payload, 11);

        // 2. Non-root heap removal explicitly exercising BOTH `sift_up` and `sift_down`:
        //    Build a 7-node `idle_heap` with expiries [100k, 500k, 200k, 900k, 800k, 300k, 250k]:
        //    Pos 0=100k, 1=500k, 2=200k, 3=900k, 4=800k (flow 104), 5=300k, 6=250k (flow 106, tail).
        //    Removing pos 4 (800k) replaces it with tail pos 6 (250k) beneath parent pos 1 (500k)
        //    -> 250k < 500k MUST sift UP to pos 1!
        let mut hq: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        let base_t = 50_000_000u64;
        let rates = [
            10_000_000u64, // flow 100: 100k ns (pos 0)
            2_000_000,     // flow 101: 500k ns (pos 1)
            5_000_000,     // flow 102: 200k ns (pos 2)
            1_111_112,     // flow 103: ~900k ns (pos 3)
            1_250_000,     // flow 104: 800k ns (pos 4)
            3_333_334,     // flow 105: ~300k ns (pos 5)
            4_000_000,     // flow 106: 250k ns (pos 6, tail)
        ];
        for (i, &rate) in rates.iter().enumerate() {
            let f = 100 + i as u64;
            hq.enqueue(f, i as u32, 1000, rate, base_t)
                .expect("heap fixture enqueue");
            hq.dequeue(base_t).expect("heap fixture dequeue");
        }
        assert_qdisc_invariants(&hq);
        let slot_104 = hq.flow_lookup(0, 104).expect("slot 104");
        let slot_106 = hq.flow_lookup(0, 106).expect("slot 106");
        assert_eq!(hq.idle_heap.as_slice()[4].1, slot_104);
        assert_eq!(hq.idle_heap.as_slice()[6].1, slot_106);

        // Reactivating flow 104 removes pos 4 and swaps in tail flow 106 (250k < parent 500k),
        // explicitly forcing `sift_up` so flow 106 ascends to heap index 1!
        hq.enqueue(104, 104, 100, 0, base_t + 1)
            .expect("reactivate 800k triggers sift_up");
        assert_eq!(
            hq.idle_heap.as_slice()[1].1,
            slot_106,
            "tail 250k node must sift_up above 500k parent to heap index 1"
        );
        assert_qdisc_invariants(&hq);

        // Now add a large 2ms tail (flow 201) and reactivate interior pos 2 (200k, flow 102):
        // 2ms tail replaces pos 2 (> child 300k at pos 5) -> explicitly forces `sift_down`!
        hq.enqueue(201, 201, 1000, 500_000, base_t)
            .expect("large tail 2ms");
        hq.dequeue(base_t).expect("large tail idle");
        let slot_201 = hq.flow_lookup(0, 201).expect("slot 201");
        let slot_105 = hq.flow_lookup(0, 105).expect("slot 105");
        assert_eq!(hq.idle_heap.as_slice().last().unwrap().1, slot_201);
        hq.enqueue(102, 102, 100, 0, base_t + 1)
            .expect("reactivate 200k triggers sift_down");
        assert_eq!(
            hq.idle_heap.as_slice()[2].1,
            slot_105,
            "child 300k must rise to index 2 as 2ms tail sifts down"
        );
        assert_eq!(
            hq.idle_heap.as_slice()[5].1,
            slot_201,
            "2ms tail must sift_down to leaf index 5"
        );
        assert_qdisc_invariants(&hq);

        // 3. GC budget bound, exact cooldown boundary, and active/throttled preservation.
        //    Keep flow 104 throttled and flow 109 ready while GCing idle flows.
        let mut gq: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        let gt0 = 1_000_000u64;
        // 10 idle flows expiring at gt0 + 1_000_000 (rate=1_000_000, len=1000).
        for f in 1..=10u64 {
            assert!(gq.enqueue(f, f as u32, 1000, 1_000_000, gt0).is_ok());
            assert!(gq.dequeue(gt0).is_some());
        }
        // 1 ready flow + 1 throttled flow that MUST survive GC.
        assert!(gq.enqueue(50, 50, 1000, 0, gt0).is_ok());
        assert!(gq.enqueue(51, 51, 1000, 1_000_000, gt0).is_ok());
        assert!(gq.enqueue(51, 52, 1000, 1_000_000, gt0).is_ok());
        assert_eq!(gq.dequeue(gt0).unwrap().payload, 50); // re-enqueue 50 so it stays ready
        assert!(gq.enqueue(50, 500, 1000, 0, gt0).is_ok());
        assert_eq!(gq.dequeue(gt0).unwrap().payload, 51); // 51 now throttled at gt0 + 1_000_000

        // At 1ns BEFORE expiry -> 0 reclaimed.
        assert_eq!(gq.gc_idle_flows_budgeted(gt0 + 999_999, 100), 0);
        // At exact expiry with budget = 4 -> exactly 4 reclaimed, active & throttled preserved.
        assert_eq!(gq.gc_idle_flows_budgeted(gt0 + 1_000_000, 4), 4);
        assert_eq!(gq.idle_flow_count(), 6);
        assert!(gq.has_live_flow(0, 50));
        assert!(gq.has_live_flow(0, 51));
        assert_qdisc_invariants(&gq);

        // Drain everything, fully reclaim, and verify qdisc reuse works cleanly.
        assert_eq!(gq.dequeue(gt0 + 1_000_000).unwrap().payload, 500);
        assert_eq!(gq.dequeue(gt0 + 1_000_000).unwrap().payload, 52);
        gq.gc_idle_flows(gt0 + 10_000_000);
        assert_eq!(gq.live_flow_count(), 0);
        assert!(gq.enqueue(999, 999, 100, 0, gt0 + 20_000_000).is_ok());
        assert_eq!(gq.dequeue(gt0 + 20_000_000).unwrap().payload, 999);
        assert_qdisc_invariants(&gq);
    }

    #[test]
    fn fq_concurrent_two_thread_drain_and_enqueue_handoff() {
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let _ = fq_drain_ready_tcp_v4(u64::MAX - 1, FQ_DEFAULT_PLIMIT, |_| {});
        let _ = fq_gc_idle_flows(u64::MAX - 1, FQ_MAX_FLOWS);

        let t0 = 120_000_000u64;
        let flow = fq_flow_hash_v4(
            0,
            Ipv4Addr([10, 0, 9, 1]),
            Ipv4Addr([10, 0, 9, 2]),
            9000,
            443,
        );
        let mk_seg = |tag: u8| FqTxTcpSegment {
            sock_id: None,
            conn_gen: 0,
            src_ip: Some(Ipv4Addr([10, 0, 9, 1])),
            dst_ip: Ipv4Addr([10, 0, 9, 2]),
            net_ns_id: 0,
            ttl: 64,
            mss: 0,
            tx_device_pin: None,
            segment: WirePacket::try_copy_from_slice(&[tag; 20]).unwrap(),
        };
        assert!(fq_enqueue_tcp_v4(flow, mk_seg(1), 0, t0).is_ok());

        let entered_tx = alloc::sync::Arc::new(core::sync::atomic::AtomicBool::new(false));
        let handoff_done = alloc::sync::Arc::new(core::sync::atomic::AtomicBool::new(false));
        let cancelled = alloc::sync::Arc::new(core::sync::atomic::AtomicBool::new(false));
        let b_in = alloc::sync::Arc::clone(&entered_tx);
        let b_out = alloc::sync::Arc::clone(&handoff_done);
        let b_cancel = alloc::sync::Arc::clone(&cancelled);

        struct DoneFlag(alloc::sync::Arc<core::sync::atomic::AtomicBool>);
        impl Drop for DoneFlag {
            fn drop(&mut self) {
                self.0.store(true, core::sync::atomic::Ordering::Release);
            }
        }

        let worker = std::thread::spawn(move || {
            let _done = DoneFlag(b_out);
            while !b_in.load(core::sync::atomic::Ordering::Acquire) {
                if b_cancel.load(core::sync::atomic::Ordering::Acquire) {
                    return;
                }
                std::thread::yield_now();
            }
            fq_enqueue_tcp_v4(flow, mk_seg(2), 0, t0)
                .map_err(|(e, _)| e)
                .expect("worker enqueue");
            let r = fq_drain_ready_tcp_v4_scoped(t0, 8, |_| {
                panic!("competing thread must hand off to active drainer");
            });
            assert_eq!(r, 0);
        });
        let _parent_cancel = DoneFlag(alloc::sync::Arc::clone(&cancelled));

        let mut tags = alloc::vec::Vec::new();
        let mut synced = false;
        let drained = fq_drain_ready_tcp_v4_scoped(t0, 8, |ev| {
            if let Some(pkt) = ev {
                tags.push(pkt.segment.as_slice()[0]);
                if !synced {
                    synced = true;
                    entered_tx.store(true, core::sync::atomic::Ordering::Release);
                    while !handoff_done.load(core::sync::atomic::Ordering::Acquire) {
                        std::thread::yield_now();
                    }
                }
            }
        });
        cancelled.store(true, core::sync::atomic::Ordering::Release);
        worker.join().expect("worker thread completed cleanly");
        assert_eq!(drained, 2);
        assert_eq!(tags, alloc::vec![1, 2]);
        assert!(!fq_needs_zero_rate_check());
        let _ = fq_gc_idle_flows(t0 + 10_000_000, FQ_MAX_FLOWS);
    }

    #[test]
    fn fq_inflight_rollback_preserves_credit_quota_and_cross_flow_progress() {
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let cfg = FqConfig {
            plimit: 4,
            flow_plimit: 2,
            quantum: 1000,
            initial_quantum: 1000,
            ..FqConfig::default()
        };
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(cfg);
        let t0 = 10_000_000u64;

        // 1. Multi-quantum DRR credit conservation across repeated backpressure rollbacks:
        //    Flow 1 consumes its initial_quantum=1000 with pkt1, then pkt2 triggers a
        //    +1000 refill before serving. Rolling back pkt2 must restore exact pre-dequeue
        //    credit (0, not +1000) so repeated QueueFull retries can NEVER inflate credit!
        q.enqueue(1, 10, 1000, 0, t0).expect("f1 pkt1");
        q.enqueue(1, 11, 1000, 0, t0).expect("f1 pkt2");
        let tok1 = q.dequeue_inflight(t0).expect("dequeue f1 pkt1");
        q.commit_inflight(tok1.slot_idx, tok1.net_ns_id, true, tok1.next_pkt_time_ns);
        let credit_before = match &q.slots.as_slice()[tok1.slot_idx as usize] {
            FqSlot::Occupied(f) => f.credit,
            _ => panic!("expected occupied flow"),
        };
        assert_eq!(credit_before, 0);

        let tok2 = q.dequeue_inflight(t0).expect("dequeue f1 pkt2");
        // While tok2 is in-flight: flow 1 holds 1 in-flight packet -> flow_plimit=2
        // allows at most 1 queued packet, and a 2nd concurrent enqueue MUST fail with
        // FlowLimit (cannot steal rollback slot), AND idle GC MUST NOT evict flow 1!
        q.enqueue(1, 12, 1000, 0, t0)
            .expect("1 concurrent pkt fits within flow_plimit=2");
        assert_eq!(
            q.enqueue(1, 13, 1000, 0, t0).unwrap_err().0,
            FqEnqueueError::FlowLimit
        );
        assert_eq!(q.gc_idle_flows_budgeted(t0 + 10_000_000, 64), 0);
        assert_qdisc_invariants(&q);

        // Roll back tok2 with deferral -> exact credit restored (0), exact FIFO [11, 12].
        assert!(q.rollback_inflight(tok2, t0, FQ_BACKPRESSURE_DEFER_NS));
        let credit_after = match &q.slots.as_slice()[tok1.slot_idx as usize] {
            FqSlot::Occupied(f) => f.credit,
            _ => panic!("expected occupied flow"),
        };
        assert_eq!(
            credit_after, credit_before,
            "rollback must cancel speculative DRR refill credit"
        );
        assert_qdisc_invariants(&q);

        // 2. Cross-flow non-starvation: while Flow 1 is deferred until `t0 + 250us`,
        //    independent Flow 2 MUST dequeue immediately at `t0`!
        q.enqueue(2, 20, 500, 0, t0).expect("f2 pkt");
        let tok_f2 = q
            .dequeue_inflight(t0)
            .expect("healthy flow 2 must not starve behind deferred flow 1");
        assert_eq!(tok_f2.item.payload, 20);
        q.commit_inflight(
            tok_f2.slot_idx,
            tok_f2.net_ns_id,
            true,
            tok_f2.next_pkt_time_ns,
        );

        // Once deferral expires, Flow 1 delivers [11, 12] in exact FIFO order.
        let t_retry = t0 + FQ_BACKPRESSURE_DEFER_NS;
        assert_eq!(q.dequeue(t_retry).expect("f1 pkt2 retry").payload, 11);
        assert_eq!(q.dequeue(t_retry).expect("f1 pkt3").payload, 12);
        assert_qdisc_invariants(&q);

        // 3. Cross-flow speculative refill conservation (A-R3-MAJOR 1 / B3-m1):
        //    Flow A (quantum=1000, initial=1000) has [A1, A2]; Flow B has [B1].
        //    Dequeue A1 (A.credit 1000 -> 0); next dequeue visits A, refills A (+1000)
        //    and rotates A to `old_active` before serving B1. Rolling back B1 and A1
        //    must restore A to EXACTLY 1000 bytes (not 2000) with pending_refill == 0!
        let mut qx: FqPacingQdisc<u32> = FqPacingQdisc::new(cfg);
        qx.enqueue(10, 100, 1000, 0, t0).expect("A1");
        qx.enqueue(10, 101, 1000, 0, t0).expect("A2");
        qx.enqueue(20, 200, 1000, 0, t0).expect("B1");
        let tok_a1 = qx.dequeue_inflight(t0).expect("dequeue A1");
        assert_eq!(tok_a1.item.payload, 100);
        let tok_b1 = qx.dequeue_inflight(t0).expect("dequeue B1 (refills A)");
        assert_eq!(tok_b1.item.payload, 200);
        assert!(qx.rollback_inflight(tok_b1, t0, FQ_BACKPRESSURE_DEFER_NS));
        assert!(qx.rollback_inflight(tok_a1, t0, FQ_BACKPRESSURE_DEFER_NS));
        let slot_a = qx.flow_lookup(0, 10).expect("slot A");
        match &qx.slots.as_slice()[slot_a as usize] {
            FqSlot::Occupied(f) => {
                assert_eq!(
                    f.credit, 1000,
                    "cross-flow speculative refill must be cancelled on rollback"
                );
                assert_eq!(f.pending_refill_credit, 0);
            }
            _ => panic!("expected occupied slot A"),
        }
        assert_qdisc_invariants(&qx);

        // 4. Two-drain committed scheduling refill preservation (A-R4-MAJOR 1):
        //    Drain 1: A1 consumes initial 1000B credit; selecting B1 refills A (+1000)
        //    and rotates A; BOTH A1 and B1 commit cleanly. Drain 2: A2 hits QueueFull
        //    and rolls back -> A MUST retain its previously earned 1000B credit!
        let mut q2: FqPacingQdisc<u32> = FqPacingQdisc::new(cfg);
        q2.enqueue(10, 100, 1000, 0, t0).expect("A1");
        q2.enqueue(10, 101, 1000, 0, t0).expect("A2");
        q2.enqueue(20, 200, 1000, 0, t0).expect("B1");
        let t_a1 = q2.dequeue_inflight(t0).expect("drain1 A1");
        let t_b1 = q2.dequeue_inflight(t0).expect("drain1 B1 refills A");
        q2.commit_inflight(t_a1.slot_idx, t_a1.net_ns_id, true, t_a1.next_pkt_time_ns);
        q2.commit_inflight(t_b1.slot_idx, t_b1.net_ns_id, true, t_b1.next_pkt_time_ns);
        let t_a2 = q2.dequeue_inflight(t0).expect("drain2 A2");
        assert!(q2.rollback_inflight(t_a2, t0, FQ_BACKPRESSURE_DEFER_NS));
        let slot_a2 = q2.flow_lookup(0, 10).expect("slot A");
        match &q2.slots.as_slice()[slot_a2 as usize] {
            FqSlot::Occupied(f) => {
                assert_eq!(
                    f.credit, 1000,
                    "committed scheduling refill from drain 1 must survive drain 2 rollback"
                );
                assert_eq!(f.pending_refill_credit, 0);
            }
            _ => panic!("expected occupied slot A"),
        }
        assert_qdisc_invariants(&q2);

        // 5. Partial purge preserves surviving in-flight pacing debt AND discards
        //    excess pacing debt from purged queued tails (A-R3-MAJOR 4 & A-R4-MAJOR 3):
        let mut qp: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        qp.enqueue(30, 1, 1000, 1_000_000, t0).expect("healthy pkt"); // 1ms debt -> t0 + 1ms
        qp.enqueue(30, 99, 1000, 1_000_000, t0)
            .expect("revoked successor");
        let tok_h = qp.dequeue_inflight(t0).expect("healthy pkt in flight");
        assert_eq!(qp.purge_matching(|&tag| tag == 99), 1);
        let edt_next = qp
            .enqueue(30, 2, 1000, 0, t0 + 100_000)
            .expect("concurrent enqueue after partial purge");
        assert_eq!(
            edt_next,
            t0 + 1_000_000,
            "partial purge must preserve surviving in-flight pacing debt"
        );
        qp.commit_inflight(
            tok_h.slot_idx,
            tok_h.net_ns_id,
            true,
            tok_h.next_pkt_time_ns,
        );
        assert_eq!(qp.dequeue(t0 + 1_000_000).expect("pkt 2").payload, 2);

        // Surviving queued head (1ms delay) + slow purged queued tail (1s delay):
        // purging the slow tail must shrink `time_next_packet_ns` back to t1 + 1ms!
        let t1 = t0 + 20_000_000;
        qp.enqueue(31, 10, 1000, 1_000_000, t1)
            .expect("healthy queued head"); // next_pkt_time = t1 + 1ms
        qp.enqueue(31, 99, 1000, 1_000, t1)
            .expect("slow revoked queued tail"); // +1s debt
        assert_eq!(qp.purge_matching(|&tag| tag == 99), 1);
        let edt_after_tail_purge = qp
            .enqueue(31, 11, 1000, 1_000_000, t1)
            .expect("new pkt after purging slow queued tail");
        assert_eq!(
            edt_after_tail_purge,
            t1 + 1_000_000,
            "purging slow queued tail must release its excess pacing debt"
        );
        assert_qdisc_invariants(&qp);
    }

    #[test]
    fn fq_stale_device_pin_rejected_on_enqueue_rollback_and_purge_clears_resched() {
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let _ = fq_drain_ready_tcp_v4(u64::MAX - 1, FQ_DEFAULT_PLIMIT, |_| {});
        let _ = fq_gc_idle_flows(u64::MAX - 1, FQ_MAX_FLOWS);

        let t0 = 150_000_000u64;
        // 1. Stale device pin on enqueue (device 999 has no owner -> mismatches pin (999, 1))
        //    is rejected immediately with `DeviceStale` and increments `drops_purged`.
        let stats_before = fq_tx_stats();
        let stale_seg = FqTxTcpSegment {
            sock_id: None,
            conn_gen: 0,
            src_ip: Some(Ipv4Addr([10, 0, 8, 1])),
            dst_ip: Ipv4Addr([10, 0, 8, 2]),
            net_ns_id: 4,
            ttl: 64,
            mss: 0,
            tx_device_pin: Some((999, 1)),
            segment: WirePacket::try_copy_from_slice(&[7u8; 20]).unwrap(),
        };
        let (err, _) = fq_enqueue_tcp_v4(0x1234, stale_seg, 1_000_000, t0).unwrap_err();
        assert_eq!(err, FqEnqueueError::DeviceStale);
        assert_eq!(fq_tx_stats().drops_purged, stats_before.drops_purged + 1);

        // 2. Same-flow multi-packet batch rollback through `fq_drain_ready_tcp_v4_with_backpressure`
        //    + `apply_drain_step` preserves exact FIFO order `[2, 3, 4]`, AND stale-pin tokens
        //    in BOTH `single_requeue` and multi-item `requeue` are discarded into `drops_purged`.
        let flow = fq_flow_hash_v4(
            0,
            Ipv4Addr([10, 0, 8, 3]),
            Ipv4Addr([10, 0, 8, 4]),
            8080,
            80,
        );
        let flow_healthy = fq_flow_hash_v4(
            0,
            Ipv4Addr([10, 0, 8, 5]),
            Ipv4Addr([10, 0, 8, 6]),
            8081,
            80,
        );
        let mk_seg = |pin: Option<(u32, u64)>, tag: u8| FqTxTcpSegment {
            sock_id: None,
            conn_gen: 0,
            src_ip: Some(Ipv4Addr([10, 0, 8, 3])),
            dst_ip: Ipv4Addr([10, 0, 8, 4]),
            net_ns_id: 0,
            ttl: 64,
            mss: 0,
            tx_device_pin: pin,
            segment: WirePacket::try_copy_from_slice(&[tag; 20]).unwrap(),
        };
        for tag in [1u8, 2, 3, 4] {
            fq_enqueue_tcp_v4(flow, mk_seg(None, tag), 0, t0)
                .map_err(|(e, _)| e)
                .expect("enqueue batch rollback pkt");
        }
        // Buffer [2, 3, 4] and return them in `step.requeue` on `None` flush after settling 1:
        let mut buffered: mm::AdmittedVec<FqInflightItem<FqTxTcpSegment>> =
            mm::AdmittedVec::new(mm::HeapClass::SocketObject);
        let mut delivered = alloc::vec::Vec::new();
        let drained_bp = fq_drain_ready_tcp_v4_with_backpressure(t0, 8, |ev| match ev {
            Some(tok) => {
                if tok.item.payload.segment.as_slice()[0] == 1 {
                    delivered.push(1u8);
                    FqDrainStepOutcome::settled_ok(&tok)
                } else {
                    buffered
                        .try_push(tok)
                        .map_err(|(e, _)| e)
                        .expect("buffer rollback tok");
                    FqDrainStepOutcome::ok()
                }
            }
            None => {
                let mut out = FqDrainStepOutcome::ok();
                out.backpressured = true;
                core::mem::swap(&mut out.requeue, &mut buffered);
                out
            }
        });
        assert_eq!(drained_bp, 1);
        assert!(fq_tx_backpressured());
        assert_eq!(fq_tx_stats().queued_packets, 3);
        let drained_retry = fq_drain_ready_tcp_v4(t0 + FQ_BACKPRESSURE_DEFER_NS, 8, |p| {
            delivered.push(p.segment.as_slice()[0])
        });
        assert_eq!(drained_retry, 3);
        assert_eq!(
            delivered,
            alloc::vec![1, 2, 3, 4],
            "multi-packet batch rollback must preserve exact front-to-back FIFO order"
        );
        assert!(!fq_tx_backpressured());

        // 3. Stale in-flight tokens in BOTH `single_requeue` and `requeue` are purged cleanly
        //    (releasing quotas and incrementing `drops_purged` rather than reinserting).
        let purged_mid = fq_tx_stats().drops_purged;
        fq_enqueue_tcp_v4(flow, mk_seg(Some((0, 1)), 10), 0, t0 + 1_000_000)
            .map_err(|(e, _)| e)
            .expect("pkt 10");
        fq_enqueue_tcp_v4(flow, mk_seg(Some((0, 1)), 11), 0, t0 + 1_000_000)
            .map_err(|(e, _)| e)
            .expect("pkt 11");
        fq_enqueue_tcp_v4(flow, mk_seg(Some((0, 1)), 12), 0, t0 + 1_000_000)
            .map_err(|(e, _)| e)
            .expect("pkt 12");
        let mut stale_buf: mm::AdmittedVec<FqInflightItem<FqTxTcpSegment>> =
            mm::AdmittedVec::new(mm::HeapClass::SocketObject);
        let mut stale_single: Option<FqInflightItem<FqTxTcpSegment>> = None;
        let drained_stale =
            fq_drain_ready_tcp_v4_with_backpressure(t0 + 1_000_000, 8, |ev| match ev {
                Some(mut tok) => {
                    // Simulate device move invalidating the token's generation before rollback.
                    tok.item.payload.tx_device_pin = Some((999, 77));
                    if stale_buf.len() < 2 {
                        stale_buf
                            .try_push(tok)
                            .map_err(|(e, _)| e)
                            .expect("push stale batch tok");
                    } else {
                        stale_single = Some(tok);
                    }
                    FqDrainStepOutcome::ok()
                }
                None => {
                    let mut out = FqDrainStepOutcome::ok();
                    out.backpressured = true;
                    core::mem::swap(&mut out.requeue, &mut stale_buf);
                    out.single_requeue = stale_single.take().map(|t| (t, true));
                    out
                }
            });
        assert_eq!(drained_stale, 3);
        assert_eq!(fq_tx_stats().drops_purged, purged_mid + 3);
        assert_eq!(fq_tx_stats().queued_packets, 0);
        assert!(
            !fq_tx_backpressured(),
            "discarding all stale rollback tokens must not leave FQ_TX_BACKPRESSURED set"
        );

        // 4. Purging a backpressured flow while a healthy future-dated flow survives
        //    must transition `fq_tx_backpressured()` from `true` -> `false` and clear
        //    `FQ_TX_RESCHED_PENDING` while keeping the surviving future wakeup intact!
        let t_bp = t0 + 2_000_000;
        fq_enqueue_tcp_v4(flow, mk_seg(Some((0, 1)), 20), 0, t_bp)
            .map_err(|(e, _)| e)
            .expect("backpressured flow pkt");
        fq_enqueue_tcp_v4(flow_healthy, mk_seg(Some((1, 1)), 30), 100_000, t_bp)
            .map_err(|(e, _)| e)
            .expect("healthy flow pkt 1");
        let future_edt = fq_enqueue_tcp_v4(flow_healthy, mk_seg(Some((1, 1)), 31), 100_000, t_bp)
            .map_err(|(e, _)| e)
            .expect("healthy flow future pkt 2");
        assert!(future_edt > t_bp);
        // Backpressure `flow` (dev 0) while settling `flow_healthy`'s pkt 1 (dev 1):
        let _ = fq_drain_ready_tcp_v4_with_backpressure(t_bp, 8, |ev| match ev {
            Some(tok) => {
                if tok.item.payload.segment.as_slice()[0] == 20 {
                    let mut out = FqDrainStepOutcome::ok();
                    out.backpressured = true;
                    out.single_requeue = Some((tok, true));
                    out
                } else {
                    FqDrainStepOutcome::settled_ok(&tok)
                }
            }
            None => FqDrainStepOutcome::ok(),
        });
        assert!(
            fq_tx_backpressured(),
            "backpressure flag must be true before stale-device purge"
        );
        // Purge dev 0 (moved to ns=99, gen=2) while dev 1's future-dated pkt survives:
        assert_eq!(fq_purge_stale_device_tx(0, Some((99, 2))), 1);
        assert!(
            !fq_tx_backpressured(),
            "purging backpressured flow must clear FQ_TX_BACKPRESSURED even with surviving future flow"
        );
        assert!(!fq_tx_resched_pending());
        assert_eq!(fq_tx_next_wakeup_ns(), Some(future_edt));

        // 4b. Budget-exhaustion resched flag (`true` -> `false`) cleared by purge (C-R4-m1):
        let _ = fq_drain_ready_tcp_v4(u64::MAX - 1, FQ_DEFAULT_PLIMIT, |_| {});
        let _ = fq_gc_idle_flows(u64::MAX - 1, FQ_MAX_FLOWS);
        let t_rs = t0 + 5_000_000;
        fq_enqueue_tcp_v4(flow, mk_seg(Some((0, 1)), 50), 0, t_rs)
            .map_err(|(e, _)| e)
            .expect("due pkt 1");
        fq_enqueue_tcp_v4(flow, mk_seg(Some((0, 1)), 51), 0, t_rs)
            .map_err(|(e, _)| e)
            .expect("due pkt 2");
        assert_eq!(fq_drain_ready_tcp_v4(t_rs, 1, |_| {}), 1);
        assert!(
            fq_tx_resched_pending(),
            "budget exhaustion with due work must arm FQ_TX_RESCHED_PENDING"
        );
        assert_eq!(fq_purge_stale_device_tx(0, Some((99, 3))), 1);
        assert!(
            !fq_tx_resched_pending(),
            "purging the last due packet must clear FQ_TX_RESCHED_PENDING"
        );
        assert_eq!(fq_tx_next_wakeup_ns(), None);

        // 5. Same-device non-starvation (`single_requeue` with `defer = false`):
        //    when Flow A backpressures on a key change triggered by Flow B on the
        //    same device, Flow B rolls back with `defer = false` and is immediately
        //    dispatched in the VERY SAME drain pass!
        let _ = fq_drain_ready_tcp_v4(u64::MAX - 1, FQ_DEFAULT_PLIMIT, |_| {});
        let _ = fq_gc_idle_flows(u64::MAX - 1, FQ_MAX_FLOWS);
        let t_ns = t0 + 10_000_000;
        fq_enqueue_tcp_v4(flow, mk_seg(Some((0, 1)), 40), 0, t_ns)
            .map_err(|(e, _)| e)
            .expect("flow A pkt");
        fq_enqueue_tcp_v4(flow_healthy, mk_seg(Some((0, 1)), 41), 0, t_ns)
            .map_err(|(e, _)| e)
            .expect("flow B pkt on same dev 0");
        let mut held_a: Option<FqInflightItem<FqTxTcpSegment>> = None;
        let mut sent_b = false;
        let drained_ns = fq_drain_ready_tcp_v4_with_backpressure(t_ns, 8, |ev| match ev {
            Some(tok) => {
                let tag = tok.item.payload.segment.as_slice()[0];
                if tag == 40 {
                    held_a = Some(tok);
                    FqDrainStepOutcome::ok()
                } else if let Some(a_tok) = held_a.take() {
                    // Key change triggered flush of A -> A hits QueueFull; B rolls back with defer=false!
                    let mut out = FqDrainStepOutcome::ok();
                    out.backpressured = true;
                    out.requeue
                        .try_push(a_tok)
                        .map_err(|(e, _)| e)
                        .expect("push A");
                    out.single_requeue = Some((tok, false));
                    out
                } else {
                    sent_b = true;
                    FqDrainStepOutcome::settled_ok(&tok)
                }
            }
            None => FqDrainStepOutcome::ok(),
        });
        assert!(
            sent_b,
            "sibling flow B on same device must not starve behind flow A"
        );
        assert_eq!(drained_ns, 1);
        let _ = fq_drain_ready_tcp_v4(u64::MAX - 1, FQ_DEFAULT_PLIMIT, |_| {});
        let _ = fq_gc_idle_flows(u64::MAX - 1, FQ_MAX_FLOWS);
    }

    #[test]
    fn fq_per_ns_min_idle_slot_reclaims_tail_expired_behind_255_cooling_in_o1() {
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        let t0 = 1_000_000u64;
        let ns = 88u64;

        // First 255 flows have 10s cooldown; the 256th (tail of `ns.idle`) expires at t0.
        for f in 0..(FQ_MAX_FLOWS_PER_NS as u64 - 1) {
            q.enqueue_for_ns(ns, f, f as u32, 1000, 100, t0)
                .expect("cooling flow");
            q.dequeue(t0).expect("drain cooling flow");
        }
        let mut prev_tail = FQ_MAX_FLOWS_PER_NS as u64 - 1;
        q.enqueue_for_ns(ns, prev_tail, prev_tail as u32, 1000, 0, t0)
            .expect("tail expired flow");
        q.dequeue(t0).expect("drain tail expired flow");
        assert_qdisc_invariants(&q);

        // Repeatedly replace the sole expired tail flow behind 255 cooling flows
        // 10 consecutive times: EVERY replacement must use `ns.idle_heap` for O(1)
        // minimum lookup + O(log N) maintenance without scanning the 255 cooling flows!
        for rep in 1..=10u64 {
            let new_flow = 50_000 + rep;
            let now = t0 + rep * 1_000;
            q.reset_visits();
            q.enqueue_for_ns(ns, new_flow, new_flow as u32, 1000, 0, now)
                .expect("indexed per-ns expired victim reclamation");
            let visits = q.visits();
            assert!(
                visits <= 24,
                "repeated replacement #{rep} must stay O(log N), got {visits} visits"
            );
            assert!(!q.has_live_flow(ns, prev_tail));
            assert!(q.has_live_flow(ns, new_flow));
            assert_eq!(
                q.dequeue(now).expect("drain replacement").payload,
                new_flow as u32
            );
            assert_qdisc_invariants(&q);
            prev_tail = new_flow;
        }

        // Verify per-namespace `idle_heap` compacts excess peak capacity once most
        // flows are reclaimed while one flow remains resident (A-R6-MINOR 1):
        let ns_slot = q.ns_lookup(ns).expect("ns slot");
        assert!(
            ns_slot_ref(q.ns_slots.as_slice(), ns_slot)
                .expect("ns")
                .idle_heap
                .capacity()
                >= FQ_MAX_FLOWS_PER_NS
        );
        // Keep one flow far in the future so 255 flows expire while 1 survives.
        q.enqueue_for_ns(ns, 0, 0, 1000, 1, t0 + 100_000)
            .expect("long-cooling survivor");
        let _ = q.dequeue(t0 + 100_000);
        let reclaimed = q.gc_idle_flows_budgeted(t0 + 20_000_000_000, FQ_MAX_FLOWS);
        assert_eq!(reclaimed, FQ_MAX_FLOWS_PER_NS - 1);
        let ns_slot_after = q.ns_lookup(ns).expect("surviving ns slot");
        let compact_cap = ns_slot_ref(q.ns_slots.as_slice(), ns_slot_after)
            .expect("surviving ns")
            .idle_heap
            .capacity();
        assert!(
            compact_cap <= 16,
            "per-ns idle_heap must compact peak 256-flow capacity down after GC, got {compact_cap}"
        );
        assert_qdisc_invariants(&q);
        drop(q);

        // Verify saturated aggregate non-root quota same-namespace victim replacement
        // crossing the compaction threshold (5 -> 4 -> 5 with cap >= 16) NEVER shrinks
        // `ns.idle_heap` below `ns.flows` (A-R7-MAJOR 1 / B7-m1 / C-R7-M1):
        let mut qr: FqPacingQdisc<()> = FqPacingQdisc::new(FqConfig::default());
        let target_ns = 90u64;
        // Grow `target_ns` to 16 flows (idle_heap cap >= 16), keep 5 (1 expired + 4 cooling).
        for f in 0..16u64 {
            let rate = if f < 4 { 100 } else { 0 };
            qr.enqueue_for_ns(target_ns, f, (), 1000, rate, t0)
                .expect("grow target_ns");
            qr.dequeue(t0).expect("drain target_ns");
        }
        // Reclaim 11 expired flows (leaving 4 cooling + 1 expired = 5 flows, cap >= 16).
        // First keep flow 4 expired at t0 + 1_000 while flows 5..16 expired at t0.
        qr.enqueue_for_ns(target_ns, 4, (), 1000, 0, t0 + 1_000)
            .expect("keep flow 4");
        qr.dequeue(t0 + 1_000).expect("drain flow 4");
        assert_eq!(qr.gc_idle_flows_budgeted(t0, 64), 11);
        let t_ns_slot = qr.ns_lookup(target_ns).expect("target_ns slot");
        assert_eq!(
            ns_slot_ref(qr.ns_slots.as_slice(), t_ns_slot)
                .unwrap()
                .flows,
            5
        );
        assert!(
            ns_slot_ref(qr.ns_slots.as_slice(), t_ns_slot)
                .unwrap()
                .idle_heap
                .capacity()
                >= 16
        );
        // Saturate aggregate non-root quota (768 flows) with cooling flows in other namespaces.
        let non_root_cap = FQ_MAX_FLOWS - FQ_ROOT_RESERVE_FLOWS;
        let mut filler_ns = 91u64;
        let mut filler_flow = 0u64;
        while qr.non_root_flows < non_root_cap {
            qr.enqueue_for_ns(filler_ns, filler_flow, (), 1000, 100, t0)
                .expect("filler non-root flow");
            qr.dequeue(t0).expect("drain filler");
            filler_flow += 1;
            if filler_flow == FQ_MAX_FLOWS_PER_NS as u64 {
                filler_flow = 0;
                filler_ns += 1;
            }
        }
        // Replace flow 4 in `target_ns` (aggregate non-root quota selects flow 4 as sole expired victim):
        qr.enqueue_for_ns(target_ns, 999_999, (), 1000, 0, t0 + 2_000)
            .expect("saturated-quota same-ns replacement crossing compaction threshold");
        assert!(!qr.has_live_flow(target_ns, 4));
        assert!(qr.has_live_flow(target_ns, 999_999));
        assert!(qr.dequeue(t0 + 2_000).is_some());
        assert_qdisc_invariants(&qr);
        drop(qr);

        // Verify GC compaction budget boundary (C-R8-m1): on a 5-expired-flow ns
        // with capacity >= 16 (5 -> 4 crosses 4x threshold), `budget = 2` skips
        // compaction (len 4 > remaining 1) and reclaims 2 flows without shrinking,
        // while `budget = 5` reclaims 1 flow and spends the remaining 4 units
        // compacting `ns.idle_heap` down cleanly.
        for &(budget, expect_reclaimed, expect_compacted) in
            &[(2usize, 2usize, false), (5, 1, true)]
        {
            let mut qb: FqPacingQdisc<()> = FqPacingQdisc::new(FqConfig::default());
            let bns = 95u64;
            for f in 0..16u64 {
                let ts = if f < 5 { t0 + 2_000 } else { t0 };
                qb.enqueue_for_ns(bns, f, (), 1000, 0, ts)
                    .expect("seed budget fixture");
                qb.dequeue(ts).expect("drain budget fixture");
            }
            // Reclaim the 11 earliest flows (`t0`), leaving 5 idle flows with cap >= 16.
            assert_eq!(qb.gc_idle_flows_budgeted(t0, 64), 11);
            let slot = qb.ns_lookup(bns).expect("bns slot");
            let cap_before = ns_slot_ref(qb.ns_slots.as_slice(), slot)
                .expect("bns")
                .idle_heap
                .capacity();
            assert_eq!(ns_slot_ref(qb.ns_slots.as_slice(), slot).unwrap().flows, 5);
            assert!(cap_before >= 16);

            let got = qb.gc_idle_flows_budgeted(t0 + 2_000, budget);
            assert_eq!(
                got, expect_reclaimed,
                "gc budget={budget} reclaimed mismatch"
            );
            let cap_after = ns_slot_ref(qb.ns_slots.as_slice(), slot)
                .expect("bns after")
                .idle_heap
                .capacity();
            if expect_compacted {
                assert!(
                    cap_after < cap_before && cap_after <= 8,
                    "budget={budget} must compact ns.idle_heap ({cap_before} -> {cap_after})"
                );
            } else {
                assert_eq!(
                    cap_after, cap_before,
                    "budget={budget} must skip compaction when remaining budget < idle_heap.len()"
                );
            }
            assert_qdisc_invariants(&qb);
        }

        // Also exercise 254 cooling flows + 2 expired flows with staggered
        // timestamps (`t0 + 1us` and `t0 + 2us`) replaced back-to-back before
        // draining either replacement, repeated 10x (A-R4-MINOR 2 / A-R5-MINOR 1):
        let mut q2: FqPacingQdisc<()> = FqPacingQdisc::new(FqConfig::default());
        let ns2 = 89u64;
        for f in 0..(FQ_MAX_FLOWS_PER_NS as u64 - 2) {
            q2.enqueue_for_ns(ns2, f, (), 1000, 100, t0)
                .expect("cooling flow");
            q2.dequeue(t0).expect("drain cooling flow");
        }
        let mut exp_a = FQ_MAX_FLOWS_PER_NS as u64 - 2;
        let mut exp_b = FQ_MAX_FLOWS_PER_NS as u64 - 1;
        q2.enqueue_for_ns(ns2, exp_a, (), 1000, 0, t0 + 1_000)
            .expect("exp_a");
        q2.dequeue(t0 + 1_000).expect("drain exp_a");
        q2.enqueue_for_ns(ns2, exp_b, (), 1000, 0, t0 + 2_000)
            .expect("exp_b");
        q2.dequeue(t0 + 2_000).expect("drain exp_b");
        for rep in 1..=10u64 {
            let new_a = 60_000 + rep * 2;
            let new_b = 60_001 + rep * 2;
            let now_a = t0 + rep * 10_000 + 1_000;
            let now_b = t0 + rep * 10_000 + 2_000;
            q2.reset_visits();
            q2.enqueue_for_ns(ns2, new_a, (), 1000, 0, now_a)
                .expect("replace exp 1");
            let v1 = q2.visits();
            q2.reset_visits();
            q2.enqueue_for_ns(ns2, new_b, (), 1000, 0, now_b)
                .expect("replace exp 2");
            let v2 = q2.visits();
            assert!(
                v1 <= 36 && v2 <= 36,
                "staggered multi-tail repeated replacement #{rep} must stay O(log N), got ({v1}, {v2}) visits"
            );
            assert!(q2.dequeue(now_a).is_some());
            assert!(q2.dequeue(now_b).is_some());
            assert!(!q2.has_live_flow(ns2, exp_a) && !q2.has_live_flow(ns2, exp_b));
            assert_qdisc_invariants(&q2);
            exp_a = new_a;
            exp_b = new_b;
        }
    }

    #[test]
    fn fq_purge_preserves_committed_pacing_debt_and_stale_discard_strips_phantom_debt() {
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let t0 = 5_000_000u64;

        // 1. A-R5-MAJOR 1: Enqueue healthy A (1000B @ 1 MB/s -> 1ms debt) + revoked B
        //    on the same flow; dequeue & commit A at t0; purge B at t0 + 100us.
        //    Flow must stay cooling in Idle with committed debt `t0 + 1ms` so healthy C
        //    enqueued at `t0 + 100us` gets `edt == t0 + 1ms` (not `t0 + 100us`)!
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        assert_eq!(q.enqueue(77, 1, 1000, 1_000_000, t0).expect("pkt A"), t0);
        assert_eq!(
            q.enqueue(77, 99, 1000, 1_000_000, t0).expect("pkt B"),
            t0 + 1_000_000
        );
        let tok_a = q.dequeue_inflight(t0).expect("dequeue A");
        q.commit_inflight(
            tok_a.slot_idx,
            tok_a.net_ns_id,
            true,
            tok_a.next_pkt_time_ns,
        );
        assert_eq!(q.purge_matching(|&tag| tag == 99), 1);
        assert_eq!(q.len(), 0);
        assert_eq!(
            q.idle_flow_count(),
            1,
            "committed pacing debt must keep flow cooling in Idle across successor purge"
        );
        assert_qdisc_invariants(&q);

        let edt_c = q
            .enqueue(77, 2, 1000, 1_000_000, t0 + 100_000)
            .expect("pkt C");
        assert_eq!(
            edt_c,
            t0 + 1_000_000,
            "purging queued successor must not erase committed pacing debt"
        );
        assert_eq!(q.dequeue(t0 + 1_000_000).expect("drain C").payload, 2);
        q.gc_idle_flows(t0 + 5_000_000);
        assert_eq!(q.live_flow_count(), 0);
        assert_qdisc_invariants(&q);

        // 2. A-R5-MAJOR 2: Stale in-flight discard (`count_dequeued == false`) of a
        //    slowly-paced packet (1000B @ 10 B/s -> 100s debt) must strip its phantom
        //    pacing debt and immediately reclaim the idle bucket so a subsequent healthy
        //    packet enqueues cleanly without `HorizonExceeded` or 100s cooling stall.
        let mut qd: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        assert_eq!(
            qd.enqueue(88, 10, 1000, 10, t0).expect("slow stale pkt"),
            t0
        );
        let tok_stale = qd.dequeue_inflight(t0).expect("dequeue stale");
        qd.commit_inflight(tok_stale.slot_idx, tok_stale.net_ns_id, false, 0);
        assert_eq!(
            qd.live_flow_count(),
            0,
            "uncommitted stale discard with zero committed debt must reclaim bucket immediately"
        );
        let edt_healthy = qd
            .enqueue(88, 11, 1000, 1_000_000, t0 + 1_000)
            .expect("healthy packet after stale discard must not hit HorizonExceeded");
        assert_eq!(edt_healthy, t0 + 1_000);
        assert_qdisc_invariants(&qd);

        // 3. A-R6-MAJOR 1: Mixed settlement (same-flow A with 1ms debt + B with 100s
        //    debt both in flight; B discarded as stale first while A remains in flight,
        //    then A rolled back on QueueFull releasing the final in-flight reservation).
        //    Rollback must reconcile `time_next_packet_ns` back to A's deadline so a
        //    subsequent healthy enqueue does NOT hit `HorizonExceeded` from B's 100s debt!
        let mut qm: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        assert_eq!(qm.enqueue(99, 1, 1000, 1_000_000, t0).expect("A 1ms"), t0);
        assert_eq!(
            qm.enqueue(99, 2, 1000, 10, t0).expect("B 100s"),
            t0 + 1_000_000
        );
        let t_both = t0 + 1_000_000;
        let tok_a = qm.dequeue_inflight(t_both).expect("dequeue A");
        let tok_b = qm.dequeue_inflight(t_both).expect("dequeue B");
        // Discard B first (in_flight 2 -> 1), then roll back A (in_flight 1 -> 0).
        qm.commit_inflight(tok_b.slot_idx, tok_b.net_ns_id, false, 0);
        assert!(qm.rollback_inflight(tok_a, t_both, FQ_BACKPRESSURE_DEFER_NS));
        let edt_after_mixed = qm.enqueue(99, 3, 1000, 1_000_000, t_both + 1_000).expect(
            "healthy enqueue after mixed stale discard + rollback must not inherit 100s debt",
        );
        assert_eq!(
            edt_after_mixed,
            t_both + FQ_BACKPRESSURE_DEFER_NS,
            "mixed rollback must strip discarded B's 100s debt while preserving A's retry deadline"
        );
        assert_qdisc_invariants(&qm);
    }

    #[test]
    fn fq_zero_delay_sibling_rollback_preserves_head_position_no_starvation() {
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let _ = fq_drain_ready_tcp_v4(u64::MAX - 1, FQ_DEFAULT_PLIMIT, |_| {});
        let _ = fq_gc_idle_flows(u64::MAX - 1, FQ_MAX_FLOWS);

        // Reproduce B5-M1: 64 ready single-packet new flows where 63 hit persistent
        // `QueueFull` and flow #1 (2nd position) is healthy, plus a second check with
        // the healthy flow at position #63 (tail) across budget=32 passes where
        // deferred flows mature before each pass.
        for &(healthy_idx, max_passes) in &[(1usize, 1usize), (63usize, 2usize)] {
            let t0 = 80_000_000u64 + (healthy_idx as u64) * 10_000_000;
            for i in 0..64usize {
                let seg = WirePacket::try_copy_from_slice(&[i as u8; 40]).expect("seg");
                fq_enqueue_tcp_v4(
                    0x5100 + i as u64,
                    FqTxTcpSegment {
                        sock_id: None,
                        conn_gen: 0,
                        src_ip: Some(Ipv4Addr([10, 0, 0, 1])),
                        dst_ip: Ipv4Addr([10, 0, 0, 2]),
                        net_ns_id: 0,
                        ttl: 64,
                        mss: 1460,
                        tx_device_pin: None,
                        segment: seg,
                    },
                    0,
                    t0,
                )
                .map_err(|(e, _)| e)
                .expect("enqueue flow");
            }

            let mut healthy_sent_on_pass: Option<usize> = None;
            for pass in 1..=max_passes {
                // Advance time past `FQ_BACKPRESSURE_DEFER_NS` on every pass so all
                // deferred failing flows mature before the next pass (worst case).
                let pass_now = t0 + (pass as u64 - 1) * (FQ_BACKPRESSURE_DEFER_NS + 1_000);
                let mut buffered: Option<FqInflightItem<FqTxTcpSegment>> = None;
                let _ = fq_drain_ready_tcp_v4_with_backpressure(pass_now, 32, |ev| match ev {
                    Some(tok) => {
                        if let Some(prev) = buffered.take() {
                            let prev_tag = prev.item.payload.segment.as_slice()[0] as usize;
                            if prev_tag == healthy_idx {
                                healthy_sent_on_pass = Some(pass);
                                buffered = Some(tok);
                                FqDrainStepOutcome::settled_ok(&prev)
                            } else {
                                let mut out = FqDrainStepOutcome::ok();
                                out.backpressured = true;
                                out.requeue
                                    .try_push(prev)
                                    .map_err(|(e, _)| e)
                                    .expect("requeue failing prev");
                                out.single_requeue = Some((tok, false));
                                out
                            }
                        } else {
                            buffered = Some(tok);
                            FqDrainStepOutcome::ok()
                        }
                    }
                    None => {
                        if let Some(prev) = buffered.take() {
                            let prev_tag = prev.item.payload.segment.as_slice()[0] as usize;
                            if prev_tag == healthy_idx {
                                healthy_sent_on_pass = Some(pass);
                                FqDrainStepOutcome::settled_ok(&prev)
                            } else {
                                let mut out = FqDrainStepOutcome::ok();
                                out.backpressured = true;
                                out.requeue
                                    .try_push(prev)
                                    .map_err(|(e, _)| e)
                                    .expect("requeue failing tail");
                                out
                            }
                        } else {
                            FqDrainStepOutcome::ok()
                        }
                    }
                });
                if healthy_sent_on_pass.is_some() {
                    break;
                }
            }
            assert_eq!(
                healthy_sent_on_pass,
                Some(max_passes),
                "healthy flow at index {healthy_idx} must transmit without starvation"
            );
            let _ = fq_drain_ready_tcp_v4(u64::MAX - 1, FQ_DEFAULT_PLIMIT, |_| {});
            let _ = fq_gc_idle_flows(u64::MAX - 1, FQ_MAX_FLOWS);
        }

        // B6-m1: Concurrent enqueue reactivating flow B at the active-list tail
        // behind flow C while B is speculatively in flight must STILL restore B
        // to the active-list head on zero-delay rollback (`defer_ns == 0`).
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        let t1 = 120_000_000u64;
        q.enqueue(1, 10, 1000, 0, t1).expect("A");
        q.enqueue(2, 20, 1000, 0, t1).expect("B1");
        q.enqueue(3, 30, 1000, 0, t1).expect("C");
        let tok_a = q.dequeue_inflight(t1).expect("pop A");
        let tok_b1 = q.dequeue_inflight(t1).expect("pop B1");
        assert_eq!(tok_a.item.payload, 10);
        assert_eq!(tok_b1.item.payload, 20);
        // Concurrent CPU enqueues B2 while B1 is in flight -> B reactivates at tail behind C!
        q.enqueue(2, 21, 1000, 0, t1).expect("concurrent B2");
        // A hits QueueFull (deferred); B1 gets zero-delay speculative rollback:
        assert!(q.rollback_inflight(tok_b1, t1, 0));
        assert!(q.rollback_inflight(tok_a, t1, FQ_BACKPRESSURE_DEFER_NS));
        assert_qdisc_invariants(&q);
        // B1 MUST be served BEFORE C (head position restored despite concurrent reactivation)!
        assert_eq!(q.dequeue(t1).expect("B1 first").payload, 20);
        assert_eq!(q.dequeue(t1).expect("B2 second").payload, 21);
        assert_eq!(q.dequeue(t1).expect("C third").payload, 30);
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_backpressure_flag_clears_on_concurrent_purge_during_drain_and_same_pass_retry() {
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let _ = fq_drain_ready_tcp_v4(u64::MAX - 1, FQ_DEFAULT_PLIMIT, |_| {});
        let _ = fq_gc_idle_flows(u64::MAX - 1, FQ_MAX_FLOWS);

        // 1. C-R5-m1: Concurrent stale-device purge during the active drainer's
        //    unlocked final flush callback (after deferred rollback, before final
        //    flag publication) with a future-dated healthy packet surviving must
        //    NOT leave `FQ_TX_BACKPRESSURED == true`.
        let dev_idx = 0u32;
        let ns_id = 0u64;
        let gen0 = (0u64..16)
            .find(|&g| crate::socket::netns_device_ownership_matches(dev_idx, ns_id, g))
            .unwrap_or(0);
        let pin_a = if crate::socket::netns_device_ownership_matches(dev_idx, ns_id, gen0) {
            Some((dev_idx, gen0))
        } else {
            None
        };
        let t0 = 90_000_000u64;
        let mk_seg = |tag: u8, pin: Option<(u32, u64)>| FqTxTcpSegment {
            sock_id: None,
            conn_gen: 0,
            src_ip: Some(Ipv4Addr([10, 0, 0, 1])),
            dst_ip: Ipv4Addr([10, 0, 0, 2]),
            net_ns_id: ns_id,
            ttl: 64,
            mss: 1460,
            tx_device_pin: pin,
            segment: WirePacket::try_copy_from_slice(&[tag; 40]).expect("seg"),
        };
        fq_enqueue_tcp_v4(0x6101, mk_seg(1, pin_a), 0, t0)
            .map_err(|(e, _)| e)
            .expect("backpressured A");
        // Future-dated healthy flow B (`edt = t0 + 10_000_000`) survives the purge.
        fq_enqueue_tcp_v4(0x6102, mk_seg(2, None), 0, t0 + 10_000_000)
            .map_err(|(e, _)| e)
            .expect("future B");

        let mut purged_in_flush = 0usize;
        let _ = fq_drain_ready_tcp_v4_with_backpressure(t0, 8, |ev| match ev {
            Some(tok) => {
                let mut out = FqDrainStepOutcome::ok();
                out.backpressured = true;
                out.requeue
                    .try_push(tok)
                    .map_err(|(e, _)| e)
                    .expect("defer A");
                out
            }
            None => {
                // Active drainer is unlocked right before final flag publication:
                // purge A via concurrent device-ownership change while B survives!
                purged_in_flush = if pin_a.is_some() {
                    fq_purge_stale_device_tx(dev_idx, Some((ns_id, gen0.wrapping_add(1))))
                } else {
                    FQ_TX_QDISC
                        .lock()
                        .qdisc
                        .purge_matching(|seg| seg.segment.as_slice()[0] == 1)
                };
                FqDrainStepOutcome::ok()
            }
        });
        assert_eq!(purged_in_flush, 1);
        assert!(
            !fq_tx_backpressured(),
            "concurrent purge during active drain must not republish stale FQ_TX_BACKPRESSURED"
        );
        assert_eq!(
            fq_drain_ready_tcp_v4(t0 + 10_000_000, 8, |_| {}),
            1,
            "surviving future-dated healthy flow B must remain queued"
        );
        let _ = fq_gc_idle_flows(u64::MAX - 1, FQ_MAX_FLOWS);

        // 2. B5-m1: Flow A is deferred by QueueFull, then a concurrent handoff advances
        //    `effective_now_ns` past `t1 + FQ_BACKPRESSURE_DEFER_NS` during flow C's
        //    unlocked callback so A matures and succeeds in the SAME drain while an
        //    unrelated future-dated flow B remains queued -> `FQ_TX_BACKPRESSURED == false`!
        let t1 = 100_000_000u64;
        fq_enqueue_tcp_v4(0x6201, mk_seg(11, None), 0, t1)
            .map_err(|(e, _)| e)
            .expect("A");
        fq_enqueue_tcp_v4(0x6202, mk_seg(12, None), 0, t1)
            .map_err(|(e, _)| e)
            .expect("C");
        fq_enqueue_tcp_v4(0x6203, mk_seg(13, None), 0, t1 + 10_000_000)
            .map_err(|(e, _)| e)
            .expect("future B");

        let mut a_attempts = 0usize;
        let mut a_succeeded = false;
        let drained = fq_drain_ready_tcp_v4_with_backpressure(t1, 8, |ev| match ev {
            Some(tok) => {
                let tag = tok.item.payload.segment.as_slice()[0];
                if tag == 11 {
                    a_attempts += 1;
                    if a_attempts == 1 {
                        let mut out = FqDrainStepOutcome::ok();
                        out.backpressured = true;
                        out.requeue
                            .try_push(tok)
                            .map_err(|(e, _)| e)
                            .expect("defer A once");
                        out
                    } else {
                        a_succeeded = true;
                        FqDrainStepOutcome::settled_ok(&tok)
                    }
                } else {
                    // Concurrent drain call during C's unlocked dispatch advances
                    // `drain_pending_now_ns` past A's deferral window so A retries
                    // and settles inside this same drain pass.
                    let _ = fq_drain_ready_tcp_v4(t1 + FQ_BACKPRESSURE_DEFER_NS + 1_000, 4, |_| {});
                    FqDrainStepOutcome::settled_ok(&tok)
                }
            }
            None => FqDrainStepOutcome::ok(),
        });
        assert_eq!(drained, 2);
        assert!(a_succeeded, "flow A must succeed on same-pass retry");
        assert!(
            !fq_tx_backpressured(),
            "same-pass settlement of deferred flow must not leave FQ_TX_BACKPRESSURED set"
        );
        let _ = fq_drain_ready_tcp_v4(u64::MAX - 1, FQ_DEFAULT_PLIMIT, |_| {});
        let _ = fq_gc_idle_flows(u64::MAX - 1, FQ_MAX_FLOWS);
    }

    #[test]
    fn fq_flow_available_slots_matches_flow_plimit_and_horizon_exactly() {
        mm::publish_heap_budgets();
        // Low pacing rate where horizon_ns (10s) caps burst before flow_plimit (64):
        // 1500 B at 1_000 B/s => 1.5s delay per packet => 7 packets fit within 10s horizon.
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        let now = 1_000_000_000u64;
        let avail = q.flow_available_slots(0, 42, 1500, 1_000, now);
        assert_eq!(avail, 7);
        for i in 0..avail {
            assert!(
                q.enqueue_for_ns(0, 42, i as u32, 1500, 1_000, now).is_ok(),
                "slot {} of {} must enqueue cleanly",
                i,
                avail
            );
        }
        assert_eq!(q.flow_available_slots(0, 42, 1500, 1_000, now), 0);
        assert_eq!(q.stats().drops_flow_limit, 0);
        assert_eq!(q.stats().drops_horizon, 0);
        assert_qdisc_invariants(&q);

        // Higher pacing rate where flow_plimit (64) is the binding cap.
        let mut q2: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        let avail2 = q2.flow_available_slots(0, 99, 1500, 1_000_000, now);
        assert_eq!(avail2, FQ_DEFAULT_FLOW_PLIMIT);
        for i in 0..avail2 {
            assert!(q2
                .enqueue_for_ns(0, 99, i as u32, 1500, 1_000_000, now)
                .is_ok());
        }
        assert_eq!(q2.flow_available_slots(0, 99, 1500, 1_000_000, now), 0);
        assert_eq!(q2.stats().drops_flow_limit, 0);
        assert_eq!(q2.stats().drops_horizon, 0);
        assert_qdisc_invariants(&q2);
    }

    #[test]
    fn fq_horizon_waiter_wakes_empty_flow_and_blocks_idle_reclaim() {
        mm::publish_heap_budgets();
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        let t0 = 1_000_000_000u64;
        // 1514 B at 100 B/s => 15.14 s pacing debt (> 10 s default horizon).
        assert_eq!(q.enqueue_for_ns_gen(0, 77, 11, 1, 1514, 100, t0), Ok(t0));
        // Dequeue immediately: queue is now EMPTY, yet time_next_packet_ns = t0 + 15.14s.
        assert_eq!(q.dequeue(t0).unwrap().payload, 1);
        assert!(q.is_empty());
        assert_eq!(q.next_wakeup_ns(), None);

        // Admission check sees 0 slots due to horizon and arms waiter at t0 + 5.14s.
        let avail = q.flow_available_slots_for_conn(0, 77, 11, Some(501), 1514, 100, t0);
        assert_eq!(avail, 0);
        let expected_wake = t0 + 5_140_000_000;
        assert_eq!(q.next_wakeup_ns(), Some(expected_wake));
        assert_qdisc_invariants(&q);

        // Idle GC must NOT reclaim the empty flow while a horizon waiter is armed
        // (even if time reaches time_next_packet_ns before the waiter is collected).
        q.gc_idle_flows(t0 + 20_000_000_000);
        assert_eq!(q.next_wakeup_ns(), Some(expected_wake));
        assert_qdisc_invariants(&q);

        // Before deadline: no due waiters.
        let mut out = [0u64; 4];
        assert_eq!(
            q.collect_due_horizon_waiters(expected_wake - 1, &mut out),
            (0, false)
        );
        // At deadline: waiter is collected, next_wakeup clears, and slot opens.
        assert_eq!(
            q.collect_due_horizon_waiters(expected_wake, &mut out),
            (1, false)
        );
        assert_eq!(out[0], 501);
        assert_eq!(q.next_wakeup_ns(), None);
        assert_qdisc_invariants(&q);
        assert!(
            q.flow_available_slots_for_conn(0, 77, 11, Some(501), 1514, 100, expected_wake) >= 1
        );

        // Competing small enqueue after horizon maturity must NOT erase an armed waiter.
        let mut q_comp: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        assert_eq!(
            q_comp.enqueue_for_ns_gen(0, 88, 21, 1, 1514, 100, t0),
            Ok(t0)
        );
        assert_eq!(q_comp.dequeue(t0).unwrap().payload, 1);
        assert_eq!(
            q_comp.flow_available_slots_for_conn(0, 88, 21, Some(701), 1514, 100, t0),
            0
        );
        // At t0 + 6.00s, a 55-byte packet fits within 10s horizon (debt 9.69s <= 10s).
        let t_comp = t0 + 6_000_000_000;
        assert!(q_comp
            .enqueue_for_ns_gen(0, 88, 21, 2, 55, 100, t_comp)
            .is_ok());
        // Armed waiter (deadline t0 + 5.14s) must remain intact and wake on collection.
        assert_eq!(q_comp.next_wakeup_ns(), Some(expected_wake));
        assert_qdisc_invariants(&q_comp);
        let mut comp_out = [0u64; 2];
        assert_eq!(
            q_comp.collect_due_horizon_waiters(t_comp, &mut comp_out),
            (1, false)
        );
        assert_eq!(comp_out[0], 701);
        assert_qdisc_invariants(&q_comp);

        // Overflow test: 2 due waiters with a 1-slot output buffer leaves the 2nd armed.
        assert_eq!(q.enqueue_for_ns_gen(0, 78, 12, 1, 1514, 100, t0), Ok(t0));
        assert_eq!(q.enqueue_for_ns_gen(0, 79, 13, 2, 1514, 100, t0), Ok(t0));
        let _ = q.dequeue(t0);
        let _ = q.dequeue(t0);
        assert_eq!(
            q.flow_available_slots_for_conn(0, 78, 12, Some(601), 1514, 100, t0),
            0
        );
        assert_eq!(
            q.flow_available_slots_for_conn(0, 79, 13, Some(602), 1514, 100, t0),
            0
        );
        assert_qdisc_invariants(&q);
        let mut one = [0u64; 1];
        assert_eq!(
            q.collect_due_horizon_waiters(expected_wake, &mut one),
            (1, true)
        );
        assert_eq!(q.next_wakeup_ns(), Some(expected_wake));
        assert_qdisc_invariants(&q);
        let mut two = [0u64; 1];
        assert_eq!(
            q.collect_due_horizon_waiters(expected_wake, &mut two),
            (1, false)
        );
        assert_ne!(one[0], two[0]);
        assert_eq!(q.next_wakeup_ns(), None);
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_purge_connection_isolates_generation_and_clears_debt() {
        mm::publish_heap_budgets();
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        let t0 = 1_000_000_000u64;
        // Fill flow for generation 101 completely (64 packets).
        for i in 0..FQ_DEFAULT_FLOW_PLIMIT {
            assert!(q
                .enqueue_for_ns_gen(7, 42, 101, i as u32, 1500, 1_000_000, t0)
                .is_ok());
        }
        assert_eq!(
            q.flow_available_slots_for_conn(7, 42, 101, Some(1), 1500, 1_000_000, t0),
            0
        );
        // Same 4-tuple hash on replacement generation 102 is completely unblocked.
        assert_eq!(
            q.flow_available_slots_for_conn(7, 42, 102, Some(2), 1500, 1_000_000, t0),
            FQ_DEFAULT_FLOW_PLIMIT
        );
        assert!(q
            .enqueue_for_ns_gen(7, 42, 102, 999, 1500, 1_000_000, t0)
            .is_ok());
        assert_eq!(q.len(), FQ_DEFAULT_FLOW_PLIMIT + 1);
        assert_qdisc_invariants(&q);

        // Purging generation 101 removes all 64 of its packets without touching generation 102.
        assert_eq!(q.purge_connection(7, 101), FQ_DEFAULT_FLOW_PLIMIT);
        assert_eq!(q.stats().drops_purged, FQ_DEFAULT_FLOW_PLIMIT as u64);
        assert_eq!(q.len(), 1);
        assert_qdisc_invariants(&q);
        assert_eq!(q.dequeue(t0).unwrap().payload, 999);
        assert!(q.is_empty());
        assert_qdisc_invariants(&q);
    }

    #[test]
    fn fq_purged_inflight_debt_drop_edge_cases_and_o1_conn_purge() {
        let _guard = GLOBAL_FQ_TEST_LOCK.lock();
        #[cfg(feature = "conntrack")]
        let _ct_serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // 1. A-B1 & A-m2: Purging a connection with an in-flight token prevents
        //    resurrection by enqueue_for_ns_gen and flow_available_slots_for_conn,
        //    accounts drops_purged, and reclaims on commit/rollback/unwind.
        let mut q: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        let t0 = 1_000_000_000u64;
        assert!(q
            .enqueue_for_ns_gen(3, 50, 77, 1, 1500, 1_000_000, t0)
            .is_ok());
        assert!(q
            .enqueue_for_ns_gen(3, 50, 77, 2, 1500, 1_000_000, t0)
            .is_ok());
        let tok = q.dequeue_inflight(t0).expect("inflight tok");
        assert_eq!(q.purge_connection(3, 77), 1);
        assert_eq!(q.stats().drops_purged, 1);
        assert_qdisc_invariants(&q);
        // Must NOT report slots available or arm a horizon waiter on a purged flow.
        assert_eq!(
            q.flow_available_slots_for_conn(3, 50, 77, Some(901), 1500, 1_000_000, t0),
            0
        );
        assert_eq!(q.next_wakeup_ns(), None);
        // Must reject enqueue resurrection with ConnectionPurged (same hash AND cross-hash!).
        assert_eq!(
            q.enqueue_for_ns_gen(3, 50, 77, 3, 1500, 1_000_000, t0),
            Err((FqEnqueueError::ConnectionPurged, 3))
        );
        assert_eq!(
            q.flow_available_slots_for_conn(3, 9999, 77, Some(902), 1500, 1_000_000, t0),
            0
        );
        assert_eq!(q.next_wakeup_ns(), None);
        assert_eq!(
            q.enqueue_for_ns_gen(3, 9999, 77, 4, 1500, 1_000_000, t0),
            Err((FqEnqueueError::ConnectionPurged, 4))
        );
        assert_eq!(q.stats().drops_purged, 3);
        assert_qdisc_invariants(&q);
        // Rollback on purged token returns false, increments drops_purged, and reclaims slot.
        assert!(!q.rollback_inflight(tok, t0, 0));
        assert_eq!(q.stats().drops_purged, 4);
        assert_eq!(q.live_flow_count(), 0);
        assert_eq!(q.horizon_heap.capacity(), 0);
        assert_qdisc_invariants(&q);

        // Also verify unwind reclamation of a purged in-flight slot.
        assert!(q.enqueue_for_ns_gen(3, 51, 78, 10, 1500, 100, t0).is_ok());
        let _tok2 = q.dequeue_inflight(t0).expect("inflight tok2");
        assert_eq!(q.purge_connection(3, 78), 0);
        q.release_all_inflight_on_unwind();
        assert_eq!(q.live_flow_count(), 0);
        assert_qdisc_invariants(&q);

        // 2. A-M1: Stripping uncommitted pacing debt on commit_inflight(false) or
        //    purge_matching must immediately advance an already-armed horizon waiter.
        let mut q2: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        assert!(q2.enqueue_for_ns_gen(0, 60, 81, 1, 1514, 100, t0).is_ok());
        let tok_d = q2.dequeue_inflight(t0).expect("inflight debt");
        // Flow is in-flight with 15.14s uncommitted debt; arm horizon waiter at t0 + 5.14s.
        assert_eq!(
            q2.flow_available_slots_for_conn(0, 60, 81, Some(801), 1514, 100, t0),
            0
        );
        assert_eq!(q2.next_wakeup_ns(), Some(t0 + 5_140_000_000));
        // Terminal dispatch drop strips uncommitted pacing debt to 0 -> waiter deadline drops to 0.
        q2.commit_inflight(tok_d.slot_idx, tok_d.net_ns_id, false, 0);
        assert_eq!(q2.next_wakeup_ns(), Some(0));
        assert_qdisc_invariants(&q2);
        let mut woke = [0u64; 2];
        assert_eq!(q2.collect_due_horizon_waiters(t0, &mut woke), (1, false));
        assert_eq!(woke[0], 801);
        assert_eq!(q2.next_wakeup_ns(), None);
        q2.gc_idle_flows(t0);
        assert_eq!(q2.live_flow_count(), 0);
        assert_qdisc_invariants(&q2);

        // Same reconciliation when purge_matching drops queued tail debt.
        assert!(q2.enqueue_for_ns_gen(0, 61, 82, 1, 1514, 100, t0).is_ok());
        assert_eq!(
            q2.flow_available_slots_for_conn(0, 61, 82, Some(802), 1514, 100, t0),
            0
        );
        assert_eq!(q2.next_wakeup_ns(), Some(t0));
        assert_eq!(q2.purge_matching(|&p| p == 1), 1);
        assert_eq!(q2.next_wakeup_ns(), Some(0));
        assert_eq!(q2.collect_due_horizon_waiters(t0, &mut woke), (1, false));
        assert_eq!(woke[0], 802);
        q2.gc_idle_flows(t0);
        assert_eq!(q2.live_flow_count(), 0);
        assert_qdisc_invariants(&q2);

        // 3. A-m1 / A-R2-m2: Exact agreement between flow_available_slots and
        //    enqueue_for_ns_gen on zero-length packets (with enabled restrictive
        //    horizon!), >u32::MAX lengths on 64-bit, and near-u64::MAX timestamps.
        let mut q3_h: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig {
            horizon_ns: 1_000, // 1 us restrictive horizon
            ..FqConfig::default()
        });
        assert_eq!(
            q3_h.flow_available_slots(0, 10, 0, 1, t0),
            FQ_DEFAULT_FLOW_PLIMIT
        );
        for i in 0..FQ_DEFAULT_FLOW_PLIMIT {
            assert!(q3_h.enqueue_for_ns(0, 10, i as u32, 0, 1, t0).is_ok());
        }
        #[cfg(target_pointer_width = "64")]
        {
            // A-R3-m1: With `horizon_ns == u32::MAX` at 1e9 B/s (1 ns/byte), a
            // clamped `u32::MAX`-byte packet has delay == horizon_ns => permits
            // exactly 2 slots (edt=t0 and edt=t0+horizon_ns), whereas an
            // unclamped `u32::MAX + 12345` length would permit only 1 slot.
            let mut q3_clamp: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig {
                horizon_ns: u32::MAX as u64,
                ..FqConfig::default()
            });
            let huge_len = (u32::MAX as usize) + 12345;
            let clamped_avail =
                q3_clamp.flow_available_slots(0, 11, u32::MAX as usize, 1_000_000_000, t0);
            let huge_avail = q3_clamp.flow_available_slots(0, 11, huge_len, 1_000_000_000, t0);
            assert_eq!(clamped_avail, 2);
            assert_eq!(huge_avail, 2);
            for i in 0..huge_avail {
                assert!(q3_clamp
                    .enqueue_for_ns(0, 11, i as u32, huge_len, 1_000_000_000, t0)
                    .is_ok());
            }
            assert!(q3_clamp
                .enqueue_for_ns(0, 11, 999, huge_len, 1_000_000_000, t0)
                .is_err());
            assert_qdisc_invariants(&q3_clamp);
        }
        assert_qdisc_invariants(&q3_h);

        let mut q3: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig {
            horizon_ns: 0,
            ..FqConfig::default()
        });
        assert_eq!(
            q3.flow_available_slots(0, 1, 0, 100, t0),
            FQ_DEFAULT_FLOW_PLIMIT
        );
        for i in 0..FQ_DEFAULT_FLOW_PLIMIT {
            assert!(q3.enqueue_for_ns(0, 1, i as u32, 0, 100, t0).is_ok());
        }
        let near_max = u64::MAX - 2_500;
        // 1 B at 1_000_000 B/s => 1_000 ns delay; u64::MAX - 1 - near_max = 2_499 => 2 slots fit.
        let rep_avail = q3.flow_available_slots(0, 2, 1, 1_000_000, near_max);
        assert_eq!(rep_avail, 2);
        for i in 0..rep_avail {
            assert!(q3
                .enqueue_for_ns(0, 2, i as u32, 1, 1_000_000, near_max)
                .is_ok());
        }
        assert_eq!(
            q3.enqueue_for_ns(0, 2, 99, 1, 1_000_000, near_max),
            Err((FqEnqueueError::HorizonExceeded, 99))
        );
        assert_qdisc_invariants(&q3);

        // 4. A-m4: O(1) expected purge_connection via conn_buckets (no slab scan).
        let mut q4: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        for g in 1u64..=512 {
            assert!(q4
                .enqueue_for_ns_gen(0, g, g, g as u32, 1000, 0, t0)
                .is_ok());
        }
        q4.reset_visits();
        assert_eq!(q4.purge_connection(0, 256), 1);
        assert!(
            q4.visits() <= 16,
            "purge_connection must be O(1) via conn_buckets, visited {}",
            q4.visits()
        );
        assert_qdisc_invariants(&q4);

        // 5. Non-root horizon waiter eviction protection under per-ns quota pressure.
        let mut q5: FqPacingQdisc<u32> = FqPacingQdisc::new(FqConfig::default());
        for f in 0..(FQ_MAX_FLOWS_PER_NS as u64) {
            assert!(q5
                .enqueue_for_ns_gen(42, f, f + 1, f as u32, 1514, 100, t0)
                .is_ok());
        }
        // Drain flow 0 to empty idle with 15.14s debt and arm a horizon waiter on it.
        assert_eq!(q5.dequeue(t0).unwrap().payload, 0);
        assert_eq!(
            q5.flow_available_slots_for_conn(42, 0, 1, Some(999), 1514, 100, t0),
            0
        );
        // Even well past its debt expiry, non-root quota eviction must NOT evict flow 0.
        let t_late = t0 + 30_000_000_000;
        assert_eq!(
            q5.enqueue_for_ns_gen(42, 9999, 9999, 1, 1000, 0, t_late),
            Err((FqEnqueueError::FlowTableFull, 1))
        );
        assert_qdisc_invariants(&q5);
        // Once the horizon waiter is collected, flow 0 becomes reclaimable and eviction succeeds.
        assert_eq!(
            q5.collect_due_horizon_waiters(t_late, &mut woke),
            (1, false)
        );
        assert_eq!(woke[0], 999);
        assert!(q5
            .enqueue_for_ns_gen(42, 9999, 9999, 1, 1000, 0, t_late)
            .is_ok());
        assert_qdisc_invariants(&q5);

        // 6. A-M3: Concurrent purge of a speculative zero-delay single_requeue token
        //    must increment drained count and must NOT refund `attempted` budget.
        let _ = fq_drain_ready_tcp_v4(u64::MAX - 1, FQ_DEFAULT_PLIMIT, |_| {});
        let _ = fq_gc_idle_flows(u64::MAX - 1, FQ_MAX_FLOWS);
        let mk_seg = |gen: u64, sid: u64| FqTxTcpSegment {
            sock_id: Some(sid),
            conn_gen: gen,
            src_ip: Some(Ipv4Addr([10, 0, 0, 1])),
            dst_ip: Ipv4Addr([10, 0, 0, 2]),
            net_ns_id: 77,
            ttl: 64,
            mss: 1460,
            tx_device_pin: None,
            segment: WirePacket::try_copy_from_slice(&[1u8; 40]).expect("seg"),
        };
        fq_enqueue_tcp_v4(0x7001, mk_seg(501, 1001), 0, t0)
            .map_err(|(e, _)| e)
            .expect("A");
        fq_enqueue_tcp_v4(0x7002, mk_seg(502, 1002), 0, t0)
            .map_err(|(e, _)| e)
            .expect("B");
        fq_enqueue_tcp_v4(0x7003, mk_seg(503, 1003), 0, t0)
            .map_err(|(e, _)| e)
            .expect("C");
        let mut held_a: Option<FqInflightItem<FqTxTcpSegment>> = None;
        let mut wakes = [(0u64, 0u64, None); 4];
        let mut wake_n = 3usize; // A-R2-m1: pre-populated non-zero count must reset on entry.
                                 // Budget = 2: A hits QueueFull (deferred), B is single_requeue(defer=false)
                                 // AND concurrently purged before apply_drain_step runs -> B counts as settled
                                 // (drained == 1) and budget is exhausted so C is NOT dequeued in this pass!
        let drained =
            fq_drain_ready_tcp_v4_with_backpressure_wakes(t0, 2, &mut wakes, &mut wake_n, |ev| {
                match ev {
                    Some(tok) => {
                        if held_a.is_none() {
                            held_a = Some(tok);
                            FqDrainStepOutcome::ok()
                        } else {
                            let a = held_a.take().unwrap();
                            let _ = fq_purge_tcp_connection_v4(77, 502);
                            let mut out = FqDrainStepOutcome::ok();
                            out.backpressured = true;
                            out.requeue.try_push(a).map_err(|(e, _)| e).expect("rq A");
                            out.single_requeue = Some((tok, false));
                            out
                        }
                    }
                    None => FqDrainStepOutcome::ok(),
                }
            });
        assert_eq!(
            drained, 1,
            "purged speculative single_requeue must count as settled"
        );
        assert_eq!(wake_n, 1);
        assert_eq!(wakes[0].0, 1002);
        // C must still remain queued because B did NOT refund `attempted`!
        assert_eq!(fq_drain_ready_tcp_v4(t0, 8, |_| {}), 1);
        let _ = fq_drain_ready_tcp_v4(u64::MAX - 1, FQ_DEFAULT_PLIMIT, |_| {});
        let _ = fq_gc_idle_flows(u64::MAX - 1, FQ_MAX_FLOWS);

        // 7. A-R2-M2: Stale-device purge of a full 64-packet flow (0 in-flight) must
        //    release flow_plimit capacity AND wake the blocked socket outside the lock.
        let global_table = crate::socket::socket_table();
        let ctx = lsm::ProcessCtx::new(1, 1, 0, 0, 0, 0);
        let sock = global_table
            .create_tcp_socket_in_domain(
                crate::SocketDomain::Inet4,
                crate::SocketLabel {
                    creator: ctx,
                    secmark: 0,
                },
                cap::NamespaceId(0),
            )
            .expect("create socket for device purge wake test");
        struct ScopedClose(u64);
        impl Drop for ScopedClose {
            fn drop(&mut self) {
                crate::socket::socket_table().close(self.0);
            }
        }
        let _sock_guard = ScopedClose(sock.id);
        let mut tcb = crate::tcp::TcpControlBlock::new_server(
            Ipv4Addr([10, 0, 0, 1]),
            49_100,
            Ipv4Addr([198, 51, 100, 77]),
            80,
            100,
            200,
        );
        tcb.state = crate::tcp::TcpState::Established;
        tcb.snd_mss = crate::tcp::TCP_ETHERNET_MSS;
        tcb.cwnd = 256 * 1024;
        tcb.snd_wnd = 256 * 1024;
        tcb.srtt_us = 200_000;
        sock.setup_active_tcp_for_test(
            Ipv4Addr([10, 0, 0, 1]),
            49_100,
            Ipv4Addr([198, 51, 100, 77]),
            80,
            tcb,
        )
        .expect("attach tcp");
        assert!(
            sock.poll_readiness().writable,
            "fresh established socket must be writable before filling FQ"
        );
        let sgen = sock.active_tcp_conn_gen();
        let dev_idx = 0u32;
        let gen0 = (0u64..16)
            .find(|&g| crate::socket::netns_device_ownership_matches(dev_idx, 0, g))
            .expect("root ns device 0 must have a valid ownership generation");
        let fh = fq_flow_hash_v4(
            0,
            Ipv4Addr([10, 0, 0, 1]),
            Ipv4Addr([198, 51, 100, 77]),
            49_100,
            80,
        );
        for _ in 0..FQ_DEFAULT_FLOW_PLIMIT {
            let item = FqTxTcpSegment {
                sock_id: Some(sock.id),
                conn_gen: sgen,
                src_ip: Some(Ipv4Addr([10, 0, 0, 1])),
                dst_ip: Ipv4Addr([198, 51, 100, 77]),
                net_ns_id: 0,
                ttl: 64,
                mss: 1460,
                tx_device_pin: Some((dev_idx, gen0)),
                segment: WirePacket::try_copy_from_slice(&[0u8; 20]).expect("seg"),
            };
            fq_enqueue_tcp_v4(fh, item, 1_000_000, t0)
                .map_err(|(e, _)| e)
                .expect("fill 64");
        }
        assert!(!sock.poll_readiness().writable);
        let snap_before = sock.tcp_writable_wait_snapshot();
        let purged = fq_purge_stale_device_tx(dev_idx, Some((0, gen0.wrapping_add(1))));
        assert_eq!(purged, FQ_DEFAULT_FLOW_PLIMIT);
        assert_eq!(
            sock.wait_tcp_writable_since(snap_before, Some(1)),
            Ok(()),
            "stale-device purge releasing flow_plimit must wake blocked writer"
        );
        assert!(sock.poll_readiness().writable);

        // 8. A-R3-M1 / R3-B1-2: Selective stale-device purge on a socket that has
        //    both a revoked-device segment (seq 1001) and a surviving-device segment
        //    (seq 2001) must clear `paced_pending` ONLY on seq 1001, keeping seq 2001
        //    `paced_pending` intact; and a stale generation record must never disturb
        //    a replacement connection on the same socket.
        let mut tcb_sel = crate::tcp::TcpControlBlock::new_server(
            Ipv4Addr([10, 0, 0, 1]),
            49_101,
            Ipv4Addr([198, 51, 100, 77]),
            80,
            1000,
            2000,
        );
        tcb_sel.state = crate::tcp::TcpState::Established;
        tcb_sel.snd_mss = crate::tcp::TCP_ETHERNET_MSS;
        tcb_sel.cwnd = 256 * 1024;
        tcb_sel.snd_wnd = 256 * 1024;
        tcb_sel.srtt_us = 200_000;
        let p1 = crate::admitted::AdmittedVec::try_copy_from_slice(
            mm::HeapClass::SocketPayload,
            &[0x11u8; 100],
        )
        .expect("p1");
        let p2 = crate::admitted::AdmittedVec::try_copy_from_slice(
            mm::HeapClass::SocketPayload,
            &[0x22u8; 100],
        )
        .expect("p2");
        tcb_sel.send_buffer.ensure_capacity_for(2).expect("cap 2");
        tcb_sel
            .send_buffer
            .push_reserved(crate::tcp::TcpSegment::new_paced(1001, p1, 1_000))
            .expect("push 1001");
        tcb_sel
            .send_buffer
            .push_reserved(crate::tcp::TcpSegment::new_paced(2001, p2, 2_000))
            .expect("push 2001");
        sock.setup_active_tcp_for_test(
            Ipv4Addr([10, 0, 0, 1]),
            49_101,
            Ipv4Addr([198, 51, 100, 77]),
            80,
            tcb_sel,
        )
        .expect("attach selective tcp");
        let sel_gen = sock.active_tcp_conn_gen();
        let fh_sel = fq_flow_hash_v4(
            0,
            Ipv4Addr([10, 0, 0, 1]),
            Ipv4Addr([198, 51, 100, 77]),
            49_101,
            80,
        );
        let mk_tcp_hdr_seg = |seq: u32, pin: Option<(u32, u64)>| {
            let mut raw = [0u8; 20];
            raw[4..8].copy_from_slice(&seq.to_be_bytes());
            FqTxTcpSegment {
                sock_id: Some(sock.id),
                conn_gen: sel_gen,
                src_ip: Some(Ipv4Addr([10, 0, 0, 1])),
                dst_ip: Ipv4Addr([198, 51, 100, 77]),
                net_ns_id: 0,
                ttl: 64,
                mss: 1460,
                tx_device_pin: pin,
                segment: WirePacket::try_copy_from_slice(&raw).expect("hdr seg"),
            }
        };
        // Enqueue seq 1001 pinned to device 0 (revoked), and seq 2001 unpinned /
        // surviving (untouched by device 0 purge).
        fq_enqueue_tcp_v4(
            fh_sel,
            mk_tcp_hdr_seg(1001, Some((dev_idx, gen0))),
            1_000_000,
            t0 + 5_000_000,
        )
        .map_err(|(e, _)| e)
        .expect("enqueue revoked seg 1001");
        fq_enqueue_tcp_v4(
            fh_sel,
            mk_tcp_hdr_seg(2001, None),
            1_000_000,
            t0 + 5_000_000,
        )
        .map_err(|(e, _)| e)
        .expect("enqueue surviving seg 2001");
        let sel_purged = fq_purge_stale_device_tx(dev_idx, Some((0, gen0.wrapping_add(1))));
        assert_eq!(sel_purged, 1, "only revoked-device segment must be purged");
        assert!(
            !sock.tcp_segment_paced_pending_for_test(1001),
            "purged seq 1001 must have paced_pending cleared"
        );
        assert!(
            sock.tcp_segment_paced_pending_for_test(2001),
            "surviving seq 2001 on same socket must remain paced_pending"
        );
        // Simulate reconnect (new conn_gen) with a fresh paced_pending segment at seq 2001:
        // a delayed settlement from `sel_gen` must NOT clear the replacement connection.
        let mut tcb_new = crate::tcp::TcpControlBlock::new_server(
            Ipv4Addr([10, 0, 0, 1]),
            49_101,
            Ipv4Addr([198, 51, 100, 77]),
            80,
            2000,
            3000,
        );
        tcb_new.state = crate::tcp::TcpState::Established;
        let p_new = crate::admitted::AdmittedVec::try_copy_from_slice(
            mm::HeapClass::SocketPayload,
            &[0x33u8; 100],
        )
        .expect("p_new");
        tcb_new.send_buffer.ensure_capacity_for(1).expect("cap new");
        tcb_new
            .send_buffer
            .push_reserved(crate::tcp::TcpSegment::new_paced(2001, p_new, 3_000))
            .expect("push new 2001");
        sock.setup_active_tcp_for_test(
            Ipv4Addr([10, 0, 0, 1]),
            49_101,
            Ipv4Addr([198, 51, 100, 77]),
            80,
            tcb_new,
        )
        .expect("attach replacement tcp");
        assert_ne!(sock.active_tcp_conn_gen(), sel_gen);
        global_table.mark_tcp_paced_dispatched_by_id(sock.id, sel_gen, Some(2001), 4_000);
        assert!(
            sock.tcp_segment_paced_pending_for_test(2001),
            "stale generation record must not clear replacement connection's paced_pending"
        );
        drop(_sock_guard);
        let _ = fq_drain_ready_tcp_v4(u64::MAX - 1, FQ_DEFAULT_PLIMIT, |_| {});
        let _ = fq_gc_idle_flows(u64::MAX - 1, FQ_MAX_FLOWS);
    }
}
