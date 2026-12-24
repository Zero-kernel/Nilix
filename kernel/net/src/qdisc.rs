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

struct FqFlow<T> {
    net_ns_id: u64,
    flow_hash: u64,
    pacing_rate_bps: u64,
    time_next_packet_ns: u64,
    credit: i32,
    is_new_flow: bool,
    queue: mm::AdmittedDeque<FqPacket<T>>,
}

/// Linux `sch_fq`-style Fair Queueing + EDT pacing qdisc.
pub struct FqPacingQdisc<T> {
    cfg: FqConfig,
    flows: mm::AdmittedVec<FqFlow<T>>,
    rr_new_cursor: usize,
    rr_old_cursor: usize,
    total_packets: usize,
    stats: FqStats,
}

impl<T> FqPacingQdisc<T> {
    /// Create a new FQ pacing qdisc with the given [`FqConfig`].
    pub const fn new(cfg: FqConfig) -> Self {
        Self {
            cfg,
            flows: mm::AdmittedVec::new(mm::HeapClass::SocketPayload),
            rr_new_cursor: 0,
            rr_old_cursor: 0,
            total_packets: 0,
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
            let mut ns_pkts = 0usize;
            let mut non_root_pkts = 0usize;
            for f in self.flows.as_slice() {
                let qlen = f.queue.len();
                if f.net_ns_id != 0 {
                    non_root_pkts = non_root_pkts.saturating_add(qlen);
                    if f.net_ns_id == net_ns_id {
                        ns_pkts = ns_pkts.saturating_add(qlen);
                    }
                }
            }
            let per_ns_pkt_cap = (self.cfg.plimit / 4).max(1).min(FQ_MAX_PACKETS_PER_NS);
            if ns_pkts >= per_ns_pkt_cap || non_root_pkts >= non_root_cap {
                self.stats.drops_limit += 1;
                return Err((FqEnqueueError::GlobalLimit, payload));
            }
        }

        let eff_rate = self.effective_rate_bps(pacing_rate_bps);
        let delay_ns = Self::pacing_delay_ns(pkt_len, eff_rate);
        let len_u32 = pkt_len.min(u32::MAX as usize) as u32;

        // Locate existing flow bucket or create a new one.
        let flow_idx = match self
            .flows
            .as_slice()
            .iter()
            .position(|f| f.flow_hash == flow_hash && f.net_ns_id == net_ns_id)
        {
            Some(idx) => idx,
            None => {
                if net_ns_id != 0 {
                    // Reclaim idle flows first before checking non-root quotas.
                    let mut ns_flows = 0usize;
                    let mut non_root_flows = 0usize;
                    let mut idle_same_ns = None;
                    let mut idle_any_non_root = None;
                    for (i, f) in self.flows.as_slice().iter().enumerate() {
                        if f.net_ns_id != 0 {
                            non_root_flows += 1;
                            if f.net_ns_id == net_ns_id {
                                ns_flows += 1;
                            }
                            if f.queue.is_empty() && f.time_next_packet_ns <= now_ns {
                                if f.net_ns_id == net_ns_id && idle_same_ns.is_none() {
                                    idle_same_ns = Some(i);
                                }
                                if idle_any_non_root.is_none() {
                                    idle_any_non_root = Some(i);
                                }
                            }
                        }
                    }
                    if ns_flows >= FQ_MAX_FLOWS_PER_NS {
                        if let Some(pos) = idle_same_ns {
                            let _ = self.flows.remove(pos);
                        } else {
                            self.stats.drops_limit += 1;
                            return Err((FqEnqueueError::FlowTableFull, payload));
                        }
                    } else if non_root_flows >= FQ_MAX_FLOWS.saturating_sub(FQ_ROOT_RESERVE_FLOWS) {
                        if let Some(pos) = idle_any_non_root {
                            let _ = self.flows.remove(pos);
                        } else {
                            self.stats.drops_limit += 1;
                            return Err((FqEnqueueError::FlowTableFull, payload));
                        }
                    }
                }
                // Reclaim an idle empty flow slot if at `FQ_MAX_FLOWS`.
                if self.flows.len() >= FQ_MAX_FLOWS {
                    if let Some(idle_pos) = self
                        .flows
                        .as_slice()
                        .iter()
                        .position(|f| f.queue.is_empty() && f.time_next_packet_ns <= now_ns)
                    {
                        let _ = self.flows.remove(idle_pos);
                    } else {
                        self.stats.drops_limit += 1;
                        return Err((FqEnqueueError::FlowTableFull, payload));
                    }
                }
                let flow = FqFlow {
                    net_ns_id,
                    flow_hash,
                    pacing_rate_bps: eff_rate,
                    time_next_packet_ns: now_ns,
                    credit: self.cfg.initial_quantum as i32,
                    is_new_flow: true,
                    queue: mm::AdmittedDeque::new(mm::HeapClass::SocketPayload),
                };
                if self.flows.try_push(flow).is_err() {
                    self.stats.drops_nomem += 1;
                    return Err((FqEnqueueError::NoMemory, payload));
                }
                self.flows.len() - 1
            }
        };

        let flow = &mut self.flows.as_mut_slice()[flow_idx];
        if flow.queue.len() >= self.cfg.flow_plimit {
            self.stats.drops_flow_limit += 1;
            return Err((FqEnqueueError::FlowLimit, payload));
        }
        flow.pacing_rate_bps = eff_rate;

        let edt_ns = if eff_rate == 0 {
            now_ns
        } else {
            flow.time_next_packet_ns.max(now_ns)
        };
        if self.cfg.horizon_ns > 0 && edt_ns.saturating_sub(now_ns) > self.cfg.horizon_ns {
            self.stats.drops_horizon += 1;
            return Err((FqEnqueueError::HorizonExceeded, payload));
        }

        let was_empty = flow.queue.is_empty();
        let pkt = FqPacket {
            edt_ns,
            pkt_len: len_u32,
            payload,
        };
        if let Err((_, rejected)) = flow.queue.try_push_back(pkt) {
            self.stats.drops_nomem += 1;
            return Err((FqEnqueueError::NoMemory, rejected.payload));
        }
        if was_empty && flow.time_next_packet_ns <= now_ns {
            // Re-entering active state after idle: restore new-flow priority.
            flow.is_new_flow = true;
            flow.credit = self.cfg.initial_quantum as i32;
        }
        flow.time_next_packet_ns = edt_ns.saturating_add(delay_ns);
        self.total_packets += 1;
        self.stats.enqueued += 1;
        Ok(edt_ns)
    }

    /// Compute the exact number of `wire_len`-byte segments that can be enqueued
    /// for `(net_ns_id, flow_hash)` at `now_ns` without hitting `flow_plimit` or
    /// `horizon_ns` (TCP Small Queues / TSQ pacing backpressure).
    pub fn flow_available_slots(
        &self,
        net_ns_id: u64,
        flow_hash: u64,
        wire_len: usize,
        pacing_rate_bps: u64,
        now_ns: u64,
    ) -> usize {
        let eff_rate = match (pacing_rate_bps, self.cfg.max_rate_bps) {
            (0, 0) => 0,
            (0, m) => m,
            (r, 0) => r,
            (r, m) => r.min(m),
        };
        let (flow_len, flow_next_ns) = self
            .flows
            .as_slice()
            .iter()
            .find(|f| f.net_ns_id == net_ns_id && f.flow_hash == flow_hash)
            .map_or((0usize, now_ns), |f| (f.queue.len(), f.time_next_packet_ns));
        let plimit_avail = self.cfg.flow_plimit.saturating_sub(flow_len);
        if plimit_avail == 0 {
            return 0;
        }
        let first_edt = if eff_rate == 0 {
            now_ns
        } else {
            flow_next_ns.max(now_ns)
        };
        if self.cfg.horizon_ns > 0 {
            let lead_ns = first_edt.saturating_sub(now_ns);
            if lead_ns > self.cfg.horizon_ns {
                return 0;
            }
            if eff_rate > 0 {
                let len_u32 = wire_len.clamp(1, u32::MAX as usize) as u32;
                let delay_ns =
                    ((len_u32 as u128).saturating_mul(1_000_000_000u128) / eff_rate as u128) as u64;
                if delay_ns > 0 {
                    let rem_horizon = self.cfg.horizon_ns.saturating_sub(lead_ns);
                    let horizon_avail = 1usize.saturating_add((rem_horizon / delay_ns) as usize);
                    return plimit_avail.min(horizon_avail);
                }
            }
        }
        plimit_avail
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
        // Pass 1: try ready `new_flows` first (Linux `sch_fq` low-latency priority).
        if let Some(item) = self.dequeue_from_class(true, now_ns) {
            return Some(item);
        }
        // Pass 2: try ready `old_flows`.
        if let Some(item) = self.dequeue_from_class(false, now_ns) {
            return Some(item);
        }
        // Packets are queued but every head packet is paced in the future.
        self.stats.throttled += 1;
        None
    }

    fn dequeue_from_class(&mut self, want_new: bool, now_ns: u64) -> Option<FqDequeueItem<T>> {
        let n = self.flows.len();
        if n == 0 {
            return None;
        }
        let cursor = if want_new {
            self.rr_new_cursor % n
        } else {
            self.rr_old_cursor % n
        };
        let quantum = self.cfg.quantum as i32;

        // Up to 2 passes: first looks for a flow with positive credit, refilling
        // exhausted flows so DRR always makes progress when a ready flow exists.
        for _round in 0..2 {
            for step in 0..n {
                let idx = (cursor + step) % n;
                let flow = &mut self.flows.as_mut_slice()[idx];
                if flow.is_new_flow != want_new {
                    continue;
                }
                let Some(head) = flow.queue.front() else {
                    continue;
                };
                if head.edt_ns > now_ns {
                    continue;
                }
                if flow.credit <= 0 {
                    flow.credit = flow.credit.saturating_add(quantum);
                    // Exhausting initial quantum demotes a new flow to old_flows.
                    if flow.is_new_flow {
                        flow.is_new_flow = false;
                        continue;
                    }
                }
                if flow.credit <= 0 {
                    continue;
                }
                let pkt = flow.queue.pop_front_retaining_capacity()?;
                flow.credit = flow.credit.saturating_sub(pkt.pkt_len as i32);
                if flow.credit <= 0 && flow.is_new_flow {
                    flow.is_new_flow = false;
                }
                let flow_hash = flow.flow_hash;
                let next_cursor = if flow.credit <= 0 || flow.queue.is_empty() {
                    (idx + 1) % n
                } else {
                    idx
                };
                if want_new {
                    self.rr_new_cursor = next_cursor;
                } else {
                    self.rr_old_cursor = next_cursor;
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

    /// Return the earliest `edt_ns` among all queued packets (used to arm the
    /// next TX pacing wakeup timer).
    pub fn next_wakeup_ns(&self) -> Option<u64> {
        let mut earliest: Option<u64> = None;
        for flow in self.flows.as_slice() {
            if let Some(head) = flow.queue.front() {
                earliest = Some(match earliest {
                    Some(cur) => cur.min(head.edt_ns),
                    None => head.edt_ns,
                });
            }
        }
        earliest
    }

    /// Return a snapshot of qdisc counters.
    pub fn stats(&self) -> FqStats {
        let active_flows = self
            .flows
            .as_slice()
            .iter()
            .filter(|f| !f.queue.is_empty())
            .count();
        FqStats {
            active_flows,
            queued_packets: self.total_packets,
            ..self.stats
        }
    }

    /// Purge idle flow buckets whose queues are empty and whose EDT is in the past.
    pub fn gc_idle_flows(&mut self, now_ns: u64) {
        let mut idx = 0usize;
        while idx < self.flows.len() {
            let idle = {
                let f = &self.flows.as_slice()[idx];
                f.queue.is_empty() && f.time_next_packet_ns <= now_ns
            };
            if idle {
                let _ = self.flows.remove(idx);
            } else {
                idx += 1;
            }
        }
    }
}

/// Paced outbound TCPv4 segment stored inside the global [`FQ_TX_QDISC`].
pub struct FqTxTcpSegment {
    pub sock_id: Option<u64>,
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
    let flow_hash = fq_flow_hash_v4(net_ns_id, src_ip, dst_ip, src_port, dst_port);
    FQ_TX_QDISC
        .lock()
        .flow_available_slots(net_ns_id, flow_hash, wire_len, pacing_rate_bps, now_ns)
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
            item
        };
        let Some(item) = next else {
            break;
        };
        on_event(Some(item.payload));
        sent += 1;
    }
    on_event(None);
    sent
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
    }
}
