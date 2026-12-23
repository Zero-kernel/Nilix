//! Connection Tracking (Conntrack) for Zero-OS
//!
//! This module provides stateful connection tracking for the network stack,
//! independent of the socket layer. It tracks TCP, UDP, and ICMP flows for:
//!
//! - Stateful firewall decisions
//! - NAT support (future)
//! - Connection statistics
//!
//! # Design
//!
//! - Independent from socket.rs TCP state machine
//! - Tracks packet-level state transitions
//! - Per-protocol timeout management
//! - Memory-bounded with LRU eviction
//!
//! # Security
//!
//! - Validates state transitions to detect invalid packets
//! - Rate limits new connection creation
//! - Bounded memory usage with configurable limits

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use mm::HeapClass;
use spin::{Mutex, Once, RwLock};

use crate::admitted::{
    AdmittedAllocError, AdmittedMap, AdmittedVec, CapacityPlan, PreparedAdmittedMapCapacity,
    RetiredAdmittedMapCapacity,
};
use crate::ipv4::Ipv4Addr;

static NEXT_EGRESS_TOKEN: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TcpLocalHandshake {
    None,
    SynQueued,
    SynAckQueued,
    Complete,
}

/// Exact conntrack incarnation whose graceful close a socket may confirm.
/// The generation comes from its first successfully queued handshake packet;
/// a delayed final ACK must never retire a reused tuple or another namespace.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TcpCloseToken(core::num::NonZeroU64);

#[derive(Debug, Clone, Copy)]
struct PendingEgress {
    token: u64,
    /// `true` iff this transaction is creating a brand-new (or replacing an
    /// expired) flow that has no committed state yet; `false` when modifying
    /// an existing committed flow.
    creating: bool,
    /// Committed state observed when the reservation was created.
    base_state: CtProtoState,
    new_state: CtProtoState,
    decision: CtDecision,
    state_dir: ConntrackDir,
    proto: u8,
    l4: L4Meta,
    payload_len: usize,
    now_ms: u64,
    tcp_handshake: TcpLocalHandshake,
    /// Set by `commit_tcp_close` / `commit_tcp_ingress_reset` while pending so
    /// finalize never resurrects a closed connection.
    forced_close_override: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EgressVictimKind {
    Expired,
    Evicted,
}

struct DetachedEgressVictim {
    key: FlowKey,
    entry: Mutex<ConntrackEntry>,
    kind: EgressVictimKind,
}

struct EgressReservation {
    key: FlowKey,
    dir: ConntrackDir,
    token: u64,
    created_entry: bool,
    victim: Option<DetachedEgressVictim>,
}

/// Serializes conntrack creation through publication and egress settlement.
/// The owner performs heap preparation and queue callbacks without metadata
/// locks; ordinary lookup/update, removal, and existing-flow egress never wait
/// on this flag. Competing creators fail closed instead of waiting.
struct ConntrackCapacityPermit<'a> {
    flag: &'a AtomicBool,
}

impl Drop for ConntrackCapacityPermit<'_> {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

const CT_CAPACITY_PREPARE_RETRIES: usize = 16;

// ============================================================================
// Constants
// ============================================================================

/// conntrack hard floor is the arbiter slot
/// [`mm::HeapBudgetId::Conntrack`] (HEAP/4 = 256 KiB), not an independent
/// HEAP/2 fraction. Charge covers flow + namespace metadata + map slack.
const CT_FLOW_CHARGE_BYTES: usize = 1024;
const CT_HEAP_BUDGET_BYTES: usize = mm::hard_floor_bytes(mm::HeapBudgetId::Conntrack);

/// Maximum entries in the conntrack table at the 1 MiB compile-time boot floor,
/// derived from the heap-budget arbiter.
pub const CT_MAX_ENTRIES: usize = CT_HEAP_BUDGET_BYTES / CT_FLOW_CHARGE_BYTES;

/// Upper cap on runtime-scaled conntrack capacity for larger VMs (Linux
/// `nf_conntrack_max` = 65,536). On 1x small-RAM guests `runtime_ct_max_entries()`
/// remains strictly at `CT_MAX_ENTRIES` (256).
pub const CT_MAX_SCALED_ENTRIES: usize = 65_536;

/// Effective runtime conntrack table capacity.
///
/// Scales `CT_MAX_ENTRIES` (256) by `mm::heap_admission::admission_scale()` up to
/// `CT_MAX_SCALED_ENTRIES` (1024) on larger VMs, while staying strictly at `256`
/// when `admission_scale() == 1` (1 MiB boot floor and hosted unit tests).
#[inline]
pub fn ct_effective_max_entries() -> usize {
    CT_MAX_ENTRIES
        .saturating_mul(mm::heap_admission::admission_scale())
        .min(CT_MAX_SCALED_ENTRIES)
}

/// Effective per-tenant-namespace conntrack fair share (1/4 of global cap).
#[inline]
pub fn ct_effective_max_entries_per_ns() -> usize {
    ct_effective_max_entries() / 4
}

/// Maximum entries per network namespace.
/// Prevents a single namespace from monopolizing the global conntrack table.
/// Set to 1/4 of global limit as a fair-share heuristic.
const CT_MAX_ENTRIES_PER_NS: usize = CT_MAX_ENTRIES / 4;
/// The root (host) namespace.
const CT_ROOT_NS: u64 = 0;
/// Slots tenants together must leave to the root namespace. Root is
/// not held to the per-namespace share (only the global cap), tenants are, and
/// together they may hold at most `CT_MAX_ENTRIES - CT_ROOT_RESERVE` flows.
const CT_ROOT_RESERVE: usize = CT_MAX_ENTRIES_PER_NS;
const _: () = assert!(CT_ROOT_RESERVE < CT_MAX_ENTRIES);

// 256 KiB / 1024 B = 256 entries (was 512 under the old HEAP/2 claim).
const _: () = assert!(CT_MAX_ENTRIES == 256);
const _: () = assert!(CT_HEAP_BUDGET_BYTES == mm::CONNTRACK_HARD_BYTES);

/// TCP timeout values (milliseconds)
pub const CT_TCP_TIMEOUT_SYN_SENT_MS: u64 = 60_000;
pub const CT_TCP_TIMEOUT_SYN_RECV_MS: u64 = 60_000;
// Aligned with Linux `nf_conntrack_tcp_timeout_established` (5 days = 432_000s)
// so valid long-idle TCP keepalive configurations (up to TCP_KEEPIDLE = 32_767s)
// do not expire in conntrack before the first keepalive probe is emitted.
pub const CT_TCP_TIMEOUT_ESTABLISHED_MS: u64 = 432_000_000; // 5 days
                                                            // Aligned with socket-layer FIN_WAIT_2 timeout (60s).
                                                            // Previously 120s, causing conntrack to persist 60s after socket layer
                                                            // killed the connection, classifying stale packets as Established.
pub const CT_TCP_TIMEOUT_FIN_WAIT_MS: u64 = 60_000; // 1 minute
pub const CT_TCP_TIMEOUT_CLOSE_WAIT_MS: u64 = 60_000;
pub const CT_TCP_TIMEOUT_LAST_ACK_MS: u64 = 30_000;
pub const CT_TCP_TIMEOUT_TIME_WAIT_MS: u64 = 120_000; // 2*MSL
pub const CT_TCP_TIMEOUT_CLOSE_MS: u64 = 10_000;

/// UDP timeout values (milliseconds)
pub const CT_UDP_TIMEOUT_UNREPLIED_MS: u64 = 30_000;
pub const CT_UDP_TIMEOUT_REPLIED_MS: u64 = 180_000; // 3 minutes
/// A replied UDP flow is a stream (protected from replacement) once it
/// has carried traffic for this long, as Linux marks UDP assured.
const CT_UDP_STREAM_MS: u64 = 2_000;

/// ICMP timeout values (milliseconds)
pub const CT_ICMP_TIMEOUT_MS: u64 = 30_000;

/// Sweep budget per timer tick
pub const CT_SWEEP_BUDGET: usize = 256;

// ============================================================================
// Protocol Numbers
// ============================================================================

pub const IPPROTO_ICMP: u8 = 1;
pub const IPPROTO_TCP: u8 = 6;
pub const IPPROTO_UDP: u8 = 17;

// ============================================================================
// Flow Key
// ============================================================================

/// Normalized flow key for bidirectional matching.
///
/// The key is normalized so that (A->B) and (B->A) map to the same entry.
/// Direction is tracked separately in the entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FlowKey {
    /// Network namespace ID for cross-namespace isolation.
    /// Uses raw u64 to avoid cap crate dependency in the conntrack module.
    pub net_ns_id: u64,
    /// Protocol number (TCP=6, UDP=17, ICMP=1)
    pub proto: u8,
    /// Lower IP address (for normalization)
    pub ip_lo: [u8; 4],
    /// Higher IP address (for normalization)
    pub ip_hi: [u8; 4],
    /// Lower port (for normalization)
    pub port_lo: u16,
    /// Higher port (for normalization)
    pub port_hi: u16,
}

impl FlowKey {
    /// Lowest possible `FlowKey` belonging to `net_ns_id` for O(log N) range seeks.
    #[inline]
    fn ns_min(net_ns_id: u64) -> Self {
        Self {
            net_ns_id,
            proto: 0,
            ip_lo: [0; 4],
            ip_hi: [0; 4],
            port_lo: 0,
            port_hi: 0,
        }
    }

    /// Highest possible `FlowKey` belonging to `net_ns_id` for O(log N) range seeks.
    #[inline]
    fn ns_max(net_ns_id: u64) -> Self {
        Self {
            net_ns_id,
            proto: u8::MAX,
            ip_lo: [u8::MAX; 4],
            ip_hi: [u8::MAX; 4],
            port_lo: u16::MAX,
            port_hi: u16::MAX,
        }
    }

    /// Create a normalized flow key from packet fields.
    ///
    /// Returns the key and the direction (Original if src < dst, Reply otherwise).
    /// Includes network namespace ID for cross-namespace isolation.
    pub fn from_packet(
        net_ns_id: u64,
        proto: u8,
        src_ip: Ipv4Addr,
        dst_ip: Ipv4Addr,
        src_port: u16,
        dst_port: u16,
    ) -> (Self, ConntrackDir) {
        let src_tuple = (src_ip.0, src_port);
        let dst_tuple = (dst_ip.0, dst_port);

        if src_tuple <= dst_tuple {
            (
                Self {
                    net_ns_id,
                    proto,
                    ip_lo: src_ip.0,
                    ip_hi: dst_ip.0,
                    port_lo: src_port,
                    port_hi: dst_port,
                },
                ConntrackDir::Original,
            )
        } else {
            (
                Self {
                    net_ns_id,
                    proto,
                    ip_lo: dst_ip.0,
                    ip_hi: src_ip.0,
                    port_lo: dst_port,
                    port_hi: src_port,
                },
                ConntrackDir::Reply,
            )
        }
    }

    /// Create a flow key for ICMP (using type/code/id as port fields).
    /// Includes network namespace ID for cross-namespace isolation.
    pub fn from_icmp(
        net_ns_id: u64,
        src_ip: Ipv4Addr,
        dst_ip: Ipv4Addr,
        icmp_type: u8,
        icmp_code: u8,
        icmp_id: u16,
    ) -> (Self, ConntrackDir) {
        // Pack type/code into port_lo, id into port_hi
        let pseudo_port = ((icmp_type as u16) << 8) | (icmp_code as u16);
        Self::from_packet(
            net_ns_id,
            IPPROTO_ICMP,
            src_ip,
            dst_ip,
            pseudo_port,
            icmp_id,
        )
    }
}

// ============================================================================
// Direction
// ============================================================================

/// Direction of a packet relative to the connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConntrackDir {
    /// Original direction (initiator -> responder)
    Original,
    /// Reply direction (responder -> initiator)
    Reply,
}

// ============================================================================
// Protocol States
// ============================================================================

/// TCP connection tracking state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TcpCtState {
    /// No connection
    None,
    /// SYN sent, waiting for SYN-ACK
    SynSent,
    /// SYN-ACK received, waiting for ACK
    SynRecv,
    /// Connection established
    Established,
    /// FIN sent, waiting for ACK
    FinWait,
    /// FIN acknowledged, waiting for peer FIN (half-close).
    /// RFC 793 FIN_WAIT_2 — peer may still send data before closing.
    FinWait2,
    /// FIN received, waiting for close
    CloseWait,
    /// Final ACK sent
    LastAck,
    /// Waiting for 2*MSL timeout
    TimeWait,
    /// Connection closed
    Close,
}

impl TcpCtState {
    /// Get the timeout for this state in milliseconds.
    pub fn timeout_ms(&self) -> u64 {
        match self {
            TcpCtState::None => CT_TCP_TIMEOUT_CLOSE_MS,
            TcpCtState::SynSent => CT_TCP_TIMEOUT_SYN_SENT_MS,
            TcpCtState::SynRecv => CT_TCP_TIMEOUT_SYN_RECV_MS,
            TcpCtState::Established => CT_TCP_TIMEOUT_ESTABLISHED_MS,
            TcpCtState::FinWait => CT_TCP_TIMEOUT_FIN_WAIT_MS,
            TcpCtState::FinWait2 => CT_TCP_TIMEOUT_FIN_WAIT_MS,
            TcpCtState::CloseWait => CT_TCP_TIMEOUT_CLOSE_WAIT_MS,
            TcpCtState::LastAck => CT_TCP_TIMEOUT_LAST_ACK_MS,
            TcpCtState::TimeWait => CT_TCP_TIMEOUT_TIME_WAIT_MS,
            TcpCtState::Close => CT_TCP_TIMEOUT_CLOSE_MS,
        }
    }
}

/// UDP connection tracking state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UdpCtState {
    /// Single packet seen (unreplied)
    Unreplied,
    /// Bidirectional traffic seen
    Replied,
}

impl UdpCtState {
    /// Get the timeout for this state in milliseconds.
    pub fn timeout_ms(&self) -> u64 {
        match self {
            UdpCtState::Unreplied => CT_UDP_TIMEOUT_UNREPLIED_MS,
            UdpCtState::Replied => CT_UDP_TIMEOUT_REPLIED_MS,
        }
    }
}

/// ICMP connection tracking state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IcmpCtState {
    /// Echo request sent
    EchoRequest,
    /// Echo reply received
    EchoReply,
}

/// Protocol-specific state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CtProtoState {
    Tcp(TcpCtState),
    Udp(UdpCtState),
    Icmp(IcmpCtState),
    Other,
}

impl CtProtoState {
    /// Get the timeout for this state in milliseconds.
    pub fn timeout_ms(&self) -> u64 {
        match self {
            CtProtoState::Tcp(s) => s.timeout_ms(),
            CtProtoState::Udp(s) => s.timeout_ms(),
            CtProtoState::Icmp(_) => CT_ICMP_TIMEOUT_MS,
            CtProtoState::Other => CT_UDP_TIMEOUT_UNREPLIED_MS,
        }
    }
}

// ============================================================================
// Conntrack Entry
// ============================================================================

/// A connection tracking entry.
#[derive(Debug, Clone)]
pub struct ConntrackEntry {
    /// Normalized flow key
    pub key: FlowKey,
    /// Protocol-specific state
    pub state: CtProtoState,
    /// Last packet timestamp (ms)
    pub last_seen_ms: u64,
    /// Bytes transferred (original direction)
    pub bytes_orig: u64,
    /// Bytes transferred (reply direction)
    pub bytes_reply: u64,
    /// Packets transferred (original direction)
    pub packets_orig: u64,
    /// Packets transferred (reply direction)
    pub packets_reply: u64,
    /// Creation timestamp (ms)
    pub created_ms: u64,
    /// Whether reply has been seen
    pub seen_reply: bool,
    /// True initiator direction for this flow.
    ///
    /// FlowKey normalization uses lexicographic ordering which may not match
    /// the actual connection initiator. This field records the direction of
    /// the first packet (the true initiator) so the state machine can correctly
    /// distinguish Original (initiator→responder) from Reply (responder→initiator).
    pub initiator_dir: ConntrackDir,
    /// Locally queued handshake evidence. Ingress alone cannot manufacture an
    /// Established flow; the required SYN/SYN-ACK/final-ACK must have crossed
    /// the device acceptance boundary.
    tcp_local_handshake: TcpLocalHandshake,
    tcp_generation: u64,
    /// Provisional egress transition. Ingress encountering this token fails
    /// closed until the lock-free device callback resolves it.
    pending_egress: Option<PendingEgress>,
    /// Created by this host's egress (an outbound SYN, a DNS
    /// query), not by a remote peer. Victim selection takes these last.
    local_origin: bool,
}

impl ConntrackEntry {
    /// Create a new entry.
    ///
    /// # Arguments
    ///
    /// * `key` - Normalized flow key
    /// * `state` - Initial protocol state
    /// * `now_ms` - Current timestamp in milliseconds
    /// * `initiator_dir` - Direction of the first packet (true initiator)
    pub fn new(
        key: FlowKey,
        state: CtProtoState,
        now_ms: u64,
        initiator_dir: ConntrackDir,
    ) -> Self {
        Self {
            key,
            state,
            last_seen_ms: now_ms,
            bytes_orig: 0,
            bytes_reply: 0,
            packets_orig: 0,
            packets_reply: 0,
            created_ms: now_ms,
            seen_reply: false,
            initiator_dir,
            tcp_local_handshake: TcpLocalHandshake::None,
            tcp_generation: 0,
            pending_egress: None,
            local_origin: false,
        }
    }

    /// Check if the entry has expired.
    pub fn is_expired(&self, now_ms: u64) -> bool {
        let timeout = self.state.timeout_ms();
        now_ms.saturating_sub(self.last_seen_ms) > timeout
    }

    /// Preferred eviction tier: unassured UDP, pre/post-session TCP and
    /// connectionless protocols. TCP from Established through graceful close
    /// is protected. UDP streams are considered only as a fallback by
    /// admission, since request/reply traffic cannot own the whole table.
    fn replaceable(&self) -> bool {
        match self.state {
            CtProtoState::Tcp(state) => !matches!(
                state,
                TcpCtState::Established
                    | TcpCtState::FinWait
                    | TcpCtState::FinWait2
                    | TcpCtState::CloseWait
                    | TcpCtState::LastAck
            ),
            CtProtoState::Udp(UdpCtState::Unreplied) => true,
            CtProtoState::Udp(UdpCtState::Replied) => {
                self.last_seen_ms.saturating_sub(self.created_ms) < CT_UDP_STREAM_MS
            }
            CtProtoState::Icmp(_) | CtProtoState::Other => true,
        }
    }

    /// Update statistics for a packet.
    pub fn update_stats(&mut self, dir: ConntrackDir, bytes: usize, now_ms: u64) {
        self.last_seen_ms = now_ms;
        match dir {
            ConntrackDir::Original => {
                self.bytes_orig = self.bytes_orig.saturating_add(bytes as u64);
                self.packets_orig = self.packets_orig.saturating_add(1);
            }
            ConntrackDir::Reply => {
                self.bytes_reply = self.bytes_reply.saturating_add(bytes as u64);
                self.packets_reply = self.packets_reply.saturating_add(1);
                self.seen_reply = true;
            }
        }
    }
}

// ============================================================================
// Decision
// ============================================================================

/// Decision from conntrack processing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CtDecision {
    /// Packet matches existing tracked connection
    Established,
    /// New connection created
    New,
    /// Related to existing connection (e.g., ICMP error)
    Related,
    /// Invalid state transition - should be dropped
    Invalid,
}

/// Where a new flow takes its slot from (`admission_locked`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Admission {
    /// Below every limit: a new slot.
    Free,
    /// Replace this replaceable flow.
    Replace(FlowKey),
    /// No replaceable flow in scope: reject.
    Full,
}

/// Result of conntrack update.
#[derive(Debug, Clone, Copy)]
pub struct CtUpdateResult {
    /// Decision for this packet
    pub decision: CtDecision,
    /// Current protocol state
    pub state: CtProtoState,
    /// Packet direction
    pub dir: ConntrackDir,
    /// Metadata admission failed and ingress must hard-drop.
    pub resource_exhausted: bool,
}

/// Result of an egress transaction whose device-queue operation is serialized
/// with conntrack publication.
///
/// REVIEW FIX: an outbound packet must be neither visible to
/// conntrack before the device accepts it nor irreversibly queued before a
/// potentially-fallible conntrack insertion. `Rejected` means conntrack
/// preflight failed and the queue closure was not invoked. `QueueFailed` means
/// all metadata admission succeeded, but the device rejected the packet and no
/// logical conntrack state changed.
#[derive(Debug)]
pub enum CtEgressResult<E> {
    Committed(CtUpdateResult),
    Rejected(CtUpdateResult),
    /// Another CPU currently holds a pending state-changing or creating egress
    /// reservation on the same flow. Callers should retry or surface EAGAIN
    /// rather than reporting Invalid / EINVAL.
    Contended,
    QueueFailed(E),
    /// The device accepted the packet and conntrack committed the exact wire
    /// transition, but the identity-bound socket operation could no longer be
    /// published (for example, close linearized during the device callback).
    /// The packet owner is consumed and must never be returned as retryable.
    QueuedOwnerStale(CtUpdateResult),
    /// A provisional token disappeared or changed despite removal/eviction
    /// exclusion. `queued` distinguishes a pre-device rollback failure from an
    /// already-emitted packet; either case is an internal fail-closed fault.
    StateLost {
        queued: bool,
    },
}

// ============================================================================
// L4 Metadata
// ============================================================================

/// Layer 4 metadata for state machine transitions.
#[derive(Debug, Clone, Copy)]
pub struct L4Meta {
    /// TCP flags (SYN, ACK, FIN, RST)
    pub tcp_flags: u8,
    /// Packet payload length
    pub payload_len: usize,
}

impl L4Meta {
    pub fn new(tcp_flags: u8, payload_len: usize) -> Self {
        Self {
            tcp_flags,
            payload_len,
        }
    }

    /// Check if SYN flag is set.
    pub fn is_syn(&self) -> bool {
        self.tcp_flags & 0x02 != 0
    }

    /// Check if ACK flag is set.
    pub fn is_ack(&self) -> bool {
        self.tcp_flags & 0x10 != 0
    }

    /// Check if FIN flag is set.
    pub fn is_fin(&self) -> bool {
        self.tcp_flags & 0x01 != 0
    }

    /// Check if RST flag is set.
    pub fn is_rst(&self) -> bool {
        self.tcp_flags & 0x04 != 0
    }
}

// ============================================================================
// Statistics
// ============================================================================

/// Conntrack statistics.
#[derive(Debug, Default)]
pub struct ConntrackStats {
    /// Total entries created
    pub entries_created: AtomicU64,
    /// Total entries deleted
    pub entries_deleted: AtomicU64,
    /// Entries deleted due to timeout
    pub timeout_deletes: AtomicU64,
    /// New connections rejected (table full)
    pub insert_failed: AtomicU64,
    /// Invalid state transitions
    pub invalid_transitions: AtomicU64,
    /// Entries evicted via LRU when table is full
    pub evictions: AtomicU64,
    /// Current entry count
    pub current_entries: AtomicU32,
}

impl ConntrackStats {
    pub const fn new() -> Self {
        Self {
            entries_created: AtomicU64::new(0),
            entries_deleted: AtomicU64::new(0),
            timeout_deletes: AtomicU64::new(0),
            insert_failed: AtomicU64::new(0),
            invalid_transitions: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            current_entries: AtomicU32::new(0),
        }
    }
}

// ============================================================================
// Conntrack Table
// ============================================================================

/// Keep the original one-word row payload. Namespace teardown can leave
/// provisional flows alive, so the charge must stay with the row.
#[derive(Clone, Copy)]
struct NamespaceFlows {
    uid: u32,
    flows: u32,
}
const _: () = assert!(CT_MAX_SCALED_ENTRIES <= u32::MAX as usize);

impl NamespaceFlows {
    /// Take one owner snapshot for both admission and publication. An
    /// existing charge wins even after the namespace registry has drained.
    fn first(counts: &AdmittedMap<u64, Self>, ns: u64) -> Self {
        let uid = counts.get(&ns).map_or_else(
            || crate::socket::quota_owner(ns).unwrap_or(0),
            |row| row.uid,
        );
        Self { uid, flows: 1 }
    }

    fn count(&self) -> usize {
        self.flows as usize
    }
}

/// The connection tracking table.
pub struct ConntrackTable {
    /// Fallible, bounded entry storage with stable ordered iteration.
    entries: RwLock<AdmittedMap<FlowKey, Mutex<ConntrackEntry>>>,
    /// Per-namespace entry counts for fair quota enforcement.
    ns_entry_counts: Mutex<AdmittedMap<u64, NamespaceFlows>>,
    /// Persistent leaf cursor for `sweep()` (mirrors Linux `nf_conntrack`
    /// `gc_worker` rotating cursor so consecutive timer sweeps resume past
    /// already-checked live prefixes instead of re-locking from key 0).
    /// Strictly leaf-locked: never held while `entries` or `ns_entry_counts` is locked.
    sweep_cursor: Mutex<Option<FlowKey>>,
    /// At most one absent/expired-flow creator snapshots and prepares detached
    /// entry/count backing at a time. This is an atomic ownership token, not a
    /// spin lock held across allocation.
    capacity_preparing: AtomicBool,
    /// Deterministic hosted-test fault injection for the second half of an
    /// egress replacement transaction. It fires only at namespace-row
    /// publication, after the new flow has been inserted and a victim may
    /// already be detached, so rollback tests exercise the real atomicity
    /// boundary rather than an earlier capacity preflight.
    #[cfg(test)]
    fail_next_ns_publication: AtomicBool,
    /// Statistics
    stats: ConntrackStats,
}

impl ConntrackTable {
    /// Create a new conntrack table.
    pub fn new() -> Self {
        #[cfg(test)]
        mm::publish_heap_budgets();
        Self {
            entries: RwLock::new(AdmittedMap::new(HeapClass::SocketObject)),
            ns_entry_counts: Mutex::new(AdmittedMap::new(HeapClass::SocketObject)),
            sweep_cursor: Mutex::new(None),
            capacity_preparing: AtomicBool::new(false),
            #[cfg(test)]
            fail_next_ns_publication: AtomicBool::new(false),
            stats: ConntrackStats::new(),
        }
    }

    #[cfg(test)]
    fn flow_count_for_test(&self, ns: u64) -> Option<usize> {
        self.ns_entry_counts
            .lock()
            .get(&ns)
            .map(NamespaceFlows::count)
    }

    #[cfg(test)]
    fn fail_next_ns_publication_for_test(&self) {
        self.fail_next_ns_publication.store(true, Ordering::Release);
    }

    fn insert_ns_count_reserved(
        &self,
        counts: &mut AdmittedMap<u64, NamespaceFlows>,
        ns_id: u64,
        first: NamespaceFlows,
    ) -> bool {
        #[cfg(test)]
        if self
            .fail_next_ns_publication
            .compare_exchange(true, false, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return false;
        }
        counts.insert_unique_reserved(ns_id, first).is_ok()
    }

    fn try_capacity_permit(&self) -> Option<ConntrackCapacityPermit<'_>> {
        self.capacity_preparing
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| ConntrackCapacityPermit {
                flag: &self.capacity_preparing,
            })
    }

    /// Bounded spin acquisition for SMP callers: concurrent `connect()` / flow
    /// creators wait briefly for an in-flight conntrack creation transaction
    /// instead of spuriously failing with `EINVAL`, while still failing closed
    /// without deadlocking if a caller holds the permit indefinitely.
    fn acquire_capacity_permit_bounded(&self) -> Option<ConntrackCapacityPermit<'_>> {
        #[cfg(test)]
        const MAX_SPINS: usize = 64;
        #[cfg(not(test))]
        const MAX_SPINS: usize = 200_000;
        for _ in 0..MAX_SPINS {
            if let Some(permit) = self.try_capacity_permit() {
                return Some(permit);
            }
            core::hint::spin_loop();
        }
        None
    }

    fn resource_rejection(dir: ConntrackDir) -> CtUpdateResult {
        CtUpdateResult {
            decision: CtDecision::Invalid,
            state: CtProtoState::Other,
            dir,
            resource_exhausted: true,
        }
    }

    /// Look up an entry by flow key.
    ///
    /// Flows whose creating egress packet has not yet settled (`creating == true`)
    /// have no committed state and remain hidden; existing flows with a pending
    /// state-changing egress still expose their committed state so firewall policy
    /// continues seeing `ESTABLISHED`.
    pub fn lookup(&self, key: &FlowKey) -> Option<ConntrackEntry> {
        let entries = self.entries.read();
        entries.get(key).and_then(|entry_lock| {
            let entry = entry_lock.lock();
            (!entry.pending_egress.is_some_and(|p| p.creating)).then(|| entry.clone())
        })
    }

    /// Whether a flow is tracked, including an unresolved egress transaction.
    /// Unlike `lookup`, this does not expose or require committed state.
    pub fn contains_flow(&self, key: &FlowKey) -> bool {
        self.entries.read().contains_key(key)
    }

    /// Whether a committed, non-expired flow exists for `key` at `now_ms`.
    pub fn has_live_flow(&self, key: &FlowKey, now_ms: u64) -> bool {
        let entries = self.entries.read();
        entries.get(key).is_some_and(|entry_lock| {
            let entry = entry_lock.lock();
            !entry.pending_egress.is_some_and(|p| p.creating) && !entry.is_expired(now_ms)
        })
    }

    /// Update conntrack state on packet arrival.
    ///
    /// This is the main entry point for packet processing.
    /// Namespace-isolated conntrack lookup and creation.
    pub fn update_on_packet(
        &self,
        net_ns_id: u64,
        proto: u8,
        src_ip: Ipv4Addr,
        dst_ip: Ipv4Addr,
        src_port: u16,
        dst_port: u16,
        l4: &L4Meta,
        now_ms: u64,
    ) -> CtUpdateResult {
        let (key, dir) = FlowKey::from_packet(net_ns_id, proto, src_ip, dst_ip, src_port, dst_port);

        // Fast path: check existing entry with read lock
        {
            let entries = self.entries.read();
            if let Some(entry_lock) = entries.get(&key) {
                let mut entry = entry_lock.lock();

                if entry.pending_egress.is_some_and(|p| p.creating) {
                    return CtUpdateResult {
                        decision: CtDecision::Invalid,
                        state: entry.state,
                        dir,
                        resource_exhausted: false,
                    };
                }

                // Treat expired entries as absent so late packets
                // don't revive stale flows. Fall through to create_entry() which
                // will remove the expired entry under write lock and create fresh state.
                if entry.is_expired(now_ms) {
                    drop(entry);
                    drop(entries);
                    return self.create_entry(key, dir, proto, l4, now_ms);
                }
                // Compute state machine direction based on true initiator.
                // FlowKey normalization uses lexicographic ordering, but the state machine
                // needs to know if this packet is from the initiator (Original) or responder (Reply).
                let state_dir = if dir == entry.initiator_dir {
                    ConntrackDir::Original
                } else {
                    ConntrackDir::Reply
                };

                let (new_state, decision) = self.transition_state(&entry, state_dir, proto, l4);

                if decision == CtDecision::Invalid {
                    self.stats
                        .invalid_transitions
                        .fetch_add(1, Ordering::Relaxed);
                    return CtUpdateResult {
                        decision,
                        state: entry.state,
                        dir,
                        resource_exhausted: false,
                    };
                }

                entry.state = new_state;
                entry.update_stats(state_dir, l4.payload_len, now_ms);

                // Propagate actual decision from state machine
                // instead of hardcoded Established. This prevents firewall
                // bypass via SYN retransmission seeding a conntrack entry.
                return CtUpdateResult {
                    decision,
                    state: new_state,
                    dir,
                    resource_exhausted: false,
                };
            }
        }

        // Slow path: create new entry with write lock
        self.create_entry(key, dir, proto, l4, now_ms)
    }

    /// Queue an outbound packet and publish its conntrack transition as one
    /// externally atomic transaction.
    ///
    /// This compatibility entry point has no socket-side commit. Stateful TCP
    /// reply paths use [`Self::update_on_egress_transaction_with_commit`].
    pub fn update_on_egress_transaction<E, F>(
        &self,
        net_ns_id: u64,
        proto: u8,
        src_ip: Ipv4Addr,
        dst_ip: Ipv4Addr,
        src_port: u16,
        dst_port: u16,
        l4: &L4Meta,
        now_ms: u64,
        queue: F,
    ) -> CtEgressResult<E>
    where
        F: FnOnce() -> Result<(), E>,
    {
        self.update_on_egress_transaction_with_commit(
            net_ns_id,
            proto,
            src_ip,
            dst_ip,
            src_port,
            dst_port,
            l4,
            now_ms,
            queue,
            || true,
        )
    }

    /// REVIEW FIX: reserve a token under conntrack locks, release all
    /// locks before the device callback, then commit the identity-bound socket
    /// operation while the token remains provisional and finally publish the
    /// conntrack transition. Ingress, sweep, drain, and eviction all fail closed
    /// around a live token. No device or socket callback executes under a
    /// conntrack spin lock.
    pub(crate) fn update_on_egress_transaction_with_commit<E, F, C>(
        &self,
        net_ns_id: u64,
        proto: u8,
        src_ip: Ipv4Addr,
        dst_ip: Ipv4Addr,
        src_port: u16,
        dst_port: u16,
        l4: &L4Meta,
        now_ms: u64,
        queue: F,
        commit_owner: C,
    ) -> CtEgressResult<E>
    where
        F: FnOnce() -> Result<(), E>,
        C: FnOnce() -> bool,
    {
        let token =
            match NEXT_EGRESS_TOKEN.fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                current.checked_add(1)
            }) {
                Ok(token) if token != 0 => token,
                _ => {
                    return CtEgressResult::Rejected(CtUpdateResult {
                        decision: CtDecision::Invalid,
                        state: CtProtoState::Other,
                        dir: ConntrackDir::Original,
                        resource_exhausted: true,
                    });
                }
            };

        let (key, dir) = FlowKey::from_packet(net_ns_id, proto, src_ip, dst_ip, src_port, dst_port);

        // Steady-state existing-flow fast path: when the flow already has a
        // committed state (`!creating`), is not expired, and this egress packet
        // causes NO protocol-state or TCP-handshake transition, avoid setting
        // `pending_egress` or taking the global write lock so concurrent SMP
        // egress and reply ingress on the same flow never collide as `Invalid`.
        let steady_state = {
            let entries = self.entries.read();
            if let Some(entry_lock) = entries.get(&key) {
                let entry = entry_lock.lock();
                if entry.pending_egress.is_some_and(|p| p.creating) {
                    return CtEgressResult::Contended;
                }
                if !entry.is_expired(now_ms) {
                    let state_dir = if dir == entry.initiator_dir {
                        ConntrackDir::Original
                    } else {
                        ConntrackDir::Reply
                    };
                    let tcp_handshake = self.egress_tcp_handshake(&entry, state_dir, proto, l4);
                    let (mut new_state, decision) = self.transition_state_with_handshake(
                        &entry,
                        state_dir,
                        proto,
                        l4,
                        tcp_handshake,
                    );
                    if proto == IPPROTO_TCP && l4.is_rst() {
                        new_state = CtProtoState::Tcp(TcpCtState::Close);
                    }
                    if decision == CtDecision::Invalid {
                        self.stats
                            .invalid_transitions
                            .fetch_add(1, Ordering::Relaxed);
                        return CtEgressResult::Rejected(CtUpdateResult {
                            decision,
                            state: entry.state,
                            dir,
                            resource_exhausted: false,
                        });
                    }
                    if new_state == entry.state && tcp_handshake == entry.tcp_local_handshake {
                        Some((state_dir, decision, new_state))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some((state_dir, decision, expected_state)) = steady_state {
            if let Err(error) = queue() {
                return CtEgressResult::QueueFailed(error);
            }
            let owner_committed = commit_owner();
            let final_state = {
                let entries = self.entries.read();
                if let Some(entry_lock) = entries.get(&key) {
                    let mut entry = entry_lock.lock();
                    entry.update_stats(state_dir, l4.payload_len, now_ms);
                    entry.state
                } else {
                    expected_state
                }
            };
            let result = CtUpdateResult {
                decision,
                state: final_state,
                dir,
                resource_exhausted: false,
            };
            return if owner_committed {
                CtEgressResult::Committed(result)
            } else {
                CtEgressResult::QueuedOwnerStale(result)
            };
        }

        // Existing flows need no collection growth and stay fully concurrent.
        // An absent/expired flow, however, owns the preparation token from its
        // first capacity snapshot through queue settlement so neither detached
        // backing nor a rollback victim can be claimed by another creator.
        let needs_capacity_transaction = {
            let entries = self.entries.read();
            entries
                .get(&key)
                .map(|entry_lock| entry_lock.lock().is_expired(now_ms))
                .unwrap_or(true)
        };
        let capacity_permit = if needs_capacity_transaction {
            match self.acquire_capacity_permit_bounded() {
                Some(permit) => Some(permit),
                None => {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return CtEgressResult::Rejected(Self::resource_rejection(dir));
                }
            }
        } else {
            None
        };

        let mut prepared_entries: Option<
            PreparedAdmittedMapCapacity<FlowKey, Mutex<ConntrackEntry>>,
        > = None;
        let mut prepared_ns: Option<PreparedAdmittedMapCapacity<u64, NamespaceFlows>> = None;

        if capacity_permit.is_some() {
            let mut prepared = false;
            for _ in 0..CT_CAPACITY_PREPARE_RETRIES {
                let plans: Result<
                    (Option<CapacityPlan>, Option<CapacityPlan>),
                    AdmittedAllocError,
                > = (|| {
                    let mut entries = self.entries.write();
                    let replacing_expired = entries
                        .get(&key)
                        .map(|entry_lock| {
                            let entry = entry_lock.lock();
                            entry.pending_egress.is_none() && entry.is_expired(now_ms)
                        })
                        .unwrap_or(false);
                    let existing_live = entries
                        .get(&key)
                        .map(|entry_lock| {
                            let entry = entry_lock.lock();
                            entry.pending_egress.is_some() || !entry.is_expired(now_ms)
                        })
                        .unwrap_or(false);
                    if existing_live {
                        Ok((None, None))
                    } else {
                        let mut ns_counts = self.ns_entry_counts.lock();
                        let ns_count = ns_counts
                            .get(&key.net_ns_id)
                            .map_or(0, NamespaceFlows::count);
                        let first = NamespaceFlows::first(&ns_counts, key.net_ns_id);
                        // See `admission_locked`.
                        let admission = if replacing_expired {
                            Admission::Replace(key)
                        } else {
                            Self::admission_locked(&entries, &ns_counts, key.net_ns_id, first.uid)
                        };
                        let victim_plan = match admission {
                            Admission::Replace(victim) => Some(victim),
                            Admission::Free | Admission::Full => None,
                        };
                        if admission == Admission::Full {
                            Ok((None, None))
                        } else {
                            let victim_in_requester_ns =
                                victim_plan.is_some_and(|victim| victim.net_ns_id == key.net_ns_id);
                            if key.net_ns_id != CT_ROOT_NS
                                && ns_count.saturating_sub(usize::from(victim_in_requester_ns))
                                    >= ct_effective_max_entries_per_ns()
                            {
                                Ok((None, None))
                            } else {
                                let victim_frees_ns_row = victim_plan
                                    .and_then(|victim| {
                                        ns_counts
                                            .get(&victim.net_ns_id)
                                            .map(|count| count.flows == 1)
                                    })
                                    .unwrap_or(false);
                                let entry_plan = if victim_plan.is_none() {
                                    entries.capacity_plan_for(1)?
                                } else {
                                    None
                                };
                                let ns_plan = if !ns_counts.contains_key(&key.net_ns_id)
                                    && !victim_frees_ns_row
                                {
                                    ns_counts.capacity_plan_for(1)?
                                } else {
                                    None
                                };
                                Ok((entry_plan, ns_plan))
                            }
                        }
                    }
                })();

                let (entry_plan, ns_plan) = match plans {
                    Ok(plans) => plans,
                    Err(_) => {
                        self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                        return CtEgressResult::Rejected(Self::resource_rejection(dir));
                    }
                };
                let need_entries = entry_plan.filter(|plan| {
                    prepared_entries
                        .as_ref()
                        .map(|candidate| candidate.capacity() < plan.required())
                        .unwrap_or(true)
                });
                let need_ns = ns_plan.filter(|plan| {
                    prepared_ns
                        .as_ref()
                        .map(|candidate| candidate.capacity() < plan.required())
                        .unwrap_or(true)
                });
                if need_entries.is_none() && need_ns.is_none() {
                    prepared = true;
                    break;
                }
                if let Some(plan) = need_entries {
                    drop(prepared_entries.take());
                    prepared_entries = match PreparedAdmittedMapCapacity::try_from_plan(plan) {
                        Ok(candidate) => Some(candidate),
                        Err(_) => {
                            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                            return CtEgressResult::Rejected(Self::resource_rejection(dir));
                        }
                    };
                }
                if let Some(plan) = need_ns {
                    drop(prepared_ns.take());
                    prepared_ns = match PreparedAdmittedMapCapacity::try_from_plan(plan) {
                        Ok(candidate) => Some(candidate),
                        Err(_) => {
                            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                            return CtEgressResult::Rejected(Self::resource_rejection(dir));
                        }
                    };
                }
            }
            if !prepared {
                self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                return CtEgressResult::Rejected(Self::resource_rejection(dir));
            }
        }

        let mut retired_entries: Option<
            RetiredAdmittedMapCapacity<FlowKey, Mutex<ConntrackEntry>>,
        > = None;
        let mut retired_ns: Option<RetiredAdmittedMapCapacity<u64, NamespaceFlows>> = None;
        let mut reservation = {
            let mut entries = self.entries.write();

            let mut existing_reservation = None;
            let replacing_expired = if let Some(entry_lock) = entries.get(&key) {
                let mut entry = entry_lock.lock();
                if entry.pending_egress.is_some() {
                    return CtEgressResult::Contended;
                }
                if !entry.is_expired(now_ms) {
                    let state_dir = if dir == entry.initiator_dir {
                        ConntrackDir::Original
                    } else {
                        ConntrackDir::Reply
                    };
                    let tcp_handshake = self.egress_tcp_handshake(&entry, state_dir, proto, l4);
                    let (mut new_state, decision) = self.transition_state_with_handshake(
                        &entry,
                        state_dir,
                        proto,
                        l4,
                        tcp_handshake,
                    );
                    // An RST this host sends ends the
                    // connection. R145-4 ignores RST because ingress cannot
                    // validate it; our own is authoritative. Close makes the
                    // flow replaceable and short-lived instead of pinning a
                    // slot for the established timeout.
                    if proto == IPPROTO_TCP && l4.is_rst() {
                        new_state = CtProtoState::Tcp(TcpCtState::Close);
                    }
                    if decision == CtDecision::Invalid {
                        self.stats
                            .invalid_transitions
                            .fetch_add(1, Ordering::Relaxed);
                        return CtEgressResult::Rejected(CtUpdateResult {
                            decision,
                            state: entry.state,
                            dir,
                            resource_exhausted: false,
                        });
                    }
                    let base_state = entry.state;
                    entry.pending_egress = Some(PendingEgress {
                        token,
                        creating: false,
                        base_state,
                        new_state,
                        decision,
                        state_dir,
                        proto,
                        l4: *l4,
                        payload_len: l4.payload_len,
                        now_ms,
                        tcp_handshake,
                        forced_close_override: false,
                    });
                    drop(entry);
                    existing_reservation = Some(EgressReservation {
                        key,
                        dir,
                        token,
                        created_entry: false,
                        victim: None,
                    });
                    false
                } else {
                    true
                }
            } else {
                false
            };

            if let Some(existing_reservation) = existing_reservation {
                drop(entries);
                existing_reservation
            } else {
                let initial_state = match proto {
                    IPPROTO_TCP if l4.is_syn() && !l4.is_ack() && !l4.is_fin() => {
                        CtProtoState::Tcp(TcpCtState::SynSent)
                    }
                    IPPROTO_TCP => {
                        self.stats
                            .invalid_transitions
                            .fetch_add(1, Ordering::Relaxed);
                        return CtEgressResult::Rejected(CtUpdateResult {
                            decision: CtDecision::Invalid,
                            state: CtProtoState::Tcp(TcpCtState::None),
                            dir,
                            resource_exhausted: false,
                        });
                    }
                    IPPROTO_UDP => CtProtoState::Udp(UdpCtState::Unreplied),
                    IPPROTO_ICMP => CtProtoState::Icmp(IcmpCtState::EchoRequest),
                    _ => CtProtoState::Other,
                };
                let tcp_handshake = if proto == IPPROTO_TCP {
                    TcpLocalHandshake::SynQueued
                } else {
                    TcpLocalHandshake::None
                };

                let mut ns_counts = self.ns_entry_counts.lock();
                let ns_count = ns_counts
                    .get(&key.net_ns_id)
                    .map_or(0, NamespaceFlows::count);
                let first = NamespaceFlows::first(&ns_counts, key.net_ns_id);
                // See `admission_locked`;
                // with no replaceable flow in its scope the flow is rejected
                // before the device queue.
                let admission = if replacing_expired {
                    Admission::Free
                } else {
                    Self::admission_locked(&entries, &ns_counts, key.net_ns_id, first.uid)
                };
                let victim_plan = match admission {
                    Admission::Free if replacing_expired => Some((key, EgressVictimKind::Expired)),
                    Admission::Free => None,
                    Admission::Replace(victim_key) => Some((victim_key, EgressVictimKind::Evicted)),
                    Admission::Full => {
                        self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                        return CtEgressResult::Rejected(CtUpdateResult {
                            decision: CtDecision::Invalid,
                            state: CtProtoState::Other,
                            dir,
                            resource_exhausted: true,
                        });
                    }
                };

                let victim_in_requester_ns = victim_plan
                    .map(|(victim_key, _)| victim_key.net_ns_id == key.net_ns_id)
                    .unwrap_or(false);
                let effective_ns_count =
                    ns_count.saturating_sub(usize::from(victim_in_requester_ns));
                if key.net_ns_id != CT_ROOT_NS
                    && effective_ns_count >= ct_effective_max_entries_per_ns()
                {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return CtEgressResult::Rejected(CtUpdateResult {
                        decision: CtDecision::Invalid,
                        state: CtProtoState::Other,
                        dir,
                        resource_exhausted: true,
                    });
                }

                if capacity_permit.is_none() {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return CtEgressResult::Rejected(Self::resource_rejection(dir));
                }

                if victim_plan.is_none() {
                    let plan = match entries.capacity_plan_for(1) {
                        Ok(plan) => plan,
                        Err(_) => {
                            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                            return CtEgressResult::Rejected(Self::resource_rejection(dir));
                        }
                    };
                    if let Some(plan) = plan {
                        let Some(candidate) = prepared_entries.take() else {
                            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                            return CtEgressResult::Rejected(Self::resource_rejection(dir));
                        };
                        if candidate.capacity() < plan.required() {
                            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                            return CtEgressResult::Rejected(Self::resource_rejection(dir));
                        }
                        retired_entries =
                            Some(match entries.install_prepared_deferred(candidate) {
                                Ok(retired) => retired,
                                Err(_) => {
                                    // Prepared capacity is an optimization, not a
                                    // correctness assertion.  A stale/rejected
                                    // candidate must become a normal resource
                                    // rejection instead of halting the kernel.
                                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                                    return CtEgressResult::Rejected(Self::resource_rejection(dir));
                                }
                            });
                    }
                }

                let victim_frees_ns_row = victim_plan
                    .and_then(|(victim_key, _)| {
                        ns_counts
                            .get(&victim_key.net_ns_id)
                            .map(|count| count.flows == 1)
                    })
                    .unwrap_or(false);
                if !ns_counts.contains_key(&key.net_ns_id) && !victim_frees_ns_row {
                    let plan = match ns_counts.capacity_plan_for(1) {
                        Ok(plan) => plan,
                        Err(_) => {
                            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                            return CtEgressResult::Rejected(Self::resource_rejection(dir));
                        }
                    };
                    if let Some(plan) = plan {
                        let Some(candidate) = prepared_ns.take() else {
                            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                            return CtEgressResult::Rejected(Self::resource_rejection(dir));
                        };
                        if candidate.capacity() < plan.required() {
                            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                            return CtEgressResult::Rejected(Self::resource_rejection(dir));
                        }
                        retired_ns = Some(match ns_counts.install_prepared_deferred(candidate) {
                            Ok(retired) => retired,
                            Err(_) => {
                                self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                                return CtEgressResult::Rejected(Self::resource_rejection(dir));
                            }
                        });
                    }
                }

                let victim = match victim_plan {
                    Some((victim_key, kind)) => {
                        let Some(entry) = entries.remove(&victim_key) else {
                            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                            return CtEgressResult::Rejected(Self::resource_rejection(dir));
                        };
                        Some(DetachedEgressVictim {
                            key: victim_key,
                            entry,
                            kind,
                        })
                    }
                    None => None,
                };

                let mut entry = ConntrackEntry::new(key, initial_state, now_ms, dir);
                entry.local_origin = true;
                entry.pending_egress = Some(PendingEgress {
                    token,
                    creating: true,
                    base_state: initial_state,
                    new_state: initial_state,
                    decision: CtDecision::New,
                    state_dir: ConntrackDir::Original,
                    proto,
                    l4: *l4,
                    payload_len: l4.payload_len,
                    now_ms,
                    tcp_handshake,
                    forced_close_override: false,
                });
                if entries
                    .insert_unique_reserved(key, Mutex::new(entry))
                    .is_err()
                {
                    // The victim's namespace charge has deliberately not been
                    // changed yet.  Restore the detached entry and leave both
                    // ledgers byte-for-byte as they were before this
                    // replacement attempt.
                    if let Some(victim) = victim {
                        if entries
                            .insert_unique_reserved(victim.key, victim.entry)
                            .is_err()
                        {
                            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                            return CtEgressResult::StateLost { queued: false };
                        }
                    }
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return CtEgressResult::Rejected(Self::resource_rejection(dir));
                }

                // Publish namespace accounting as the second half of the
                // replacement transaction.  The old implementation detached
                // the victim and decremented its row first; if the new row
                // publication then failed, removing the new entry leaked the
                // victim and/or its charge.  Keep the victim charge intact
                // until the new entry is present, and only use operations that
                // have an explicit inverse on failure.
                let requester_ns = key.net_ns_id;
                let victim_ns = victim.as_ref().map(|item| item.key.net_ns_id);
                let requester_before = ns_counts.get(&requester_ns).copied();
                let victim_before = victim_ns.and_then(|ns| ns_counts.get(&ns).copied());
                let same_namespace = victim_ns == Some(requester_ns);

                let publication_ok = if same_namespace {
                    // A same-namespace replacement preserves the count.  A
                    // missing/zero row is an accounting corruption, not a
                    // reason to publish an uncharged flow.
                    requester_before.is_some_and(|count| count.flows > 0)
                } else if let Some(victim_ns) = victim_ns {
                    if let Some(victim_count) = victim_before.filter(|count| count.flows > 0) {
                        if requester_before.is_none() && victim_count.flows == 1 {
                            // The preflight intentionally skipped an allocation
                            // because removing the victim row frees the map slot.
                            ns_counts.remove(&victim_ns);
                            if self.insert_ns_count_reserved(&mut ns_counts, requester_ns, first) {
                                true
                            } else {
                                false
                            }
                        } else {
                            let requester_ok = if let Some(count) = ns_counts.get_mut(&requester_ns)
                            {
                                count
                                    .flows
                                    .checked_add(1)
                                    .map(|next| count.flows = next)
                                    .is_some()
                            } else if self.insert_ns_count_reserved(
                                &mut ns_counts,
                                requester_ns,
                                first,
                            ) {
                                true
                            } else {
                                false
                            };
                            if !requester_ok {
                                false
                            } else if victim_count.flows == 1 {
                                ns_counts.remove(&victim_ns);
                                true
                            } else if let Some(count) = ns_counts.get_mut(&victim_ns) {
                                count.flows -= 1;
                                true
                            } else {
                                false
                            }
                        }
                    } else {
                        false
                    }
                } else if let Some(count) = ns_counts.get_mut(&requester_ns) {
                    count
                        .flows
                        .checked_add(1)
                        .map(|next| count.flows = next)
                        .is_some()
                } else if self.insert_ns_count_reserved(&mut ns_counts, requester_ns, first) {
                    true
                } else {
                    false
                };

                if !publication_ok {
                    // Undo any namespace mutations first.  Every restoration
                    // is checked; losing either row is an internal state-loss
                    // event and must never be reported as a normal rejection.
                    let requester_restore_ok = match requester_before {
                        Some(before) => {
                            if let Some(current) = ns_counts.get_mut(&requester_ns) {
                                *current = before;
                                true
                            } else {
                                ns_counts
                                    .insert_unique_reserved(requester_ns, before)
                                    .is_ok()
                            }
                        }
                        None => {
                            ns_counts.remove(&requester_ns);
                            true
                        }
                    };
                    let victim_restore_ok = if let Some(victim_ns) = victim_ns {
                        match victim_before {
                            Some(before) => {
                                if let Some(current) = ns_counts.get_mut(&victim_ns) {
                                    *current = before;
                                    true
                                } else {
                                    ns_counts.insert_unique_reserved(victim_ns, before).is_ok()
                                }
                            }
                            None => {
                                ns_counts.remove(&victim_ns);
                                true
                            }
                        }
                    } else {
                        true
                    };
                    let entry_restore_ok = entries.remove(&key).is_some();
                    let victim_entry_restore_ok = if let Some(victim) = victim {
                        entries
                            .insert_unique_reserved(victim.key, victim.entry)
                            .is_ok()
                    } else {
                        true
                    };
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    if requester_restore_ok
                        && victim_restore_ok
                        && entry_restore_ok
                        && victim_entry_restore_ok
                    {
                        return CtEgressResult::Rejected(Self::resource_rejection(dir));
                    }
                    return CtEgressResult::StateLost { queued: false };
                }
                drop(ns_counts);
                drop(entries);
                EgressReservation {
                    key,
                    dir,
                    token,
                    created_entry: true,
                    victim,
                }
            }
        };

        // Physical frees are after both conntrack locks leave publication.
        // Retain the creation permit through queue settlement.
        // Otherwise another creator can reuse the detached victim's key (or
        // namespace-row slot), making a failed send's rollback lose its owner.
        // The permit never holds a metadata lock or waits for another creator;
        // RAII releases it on every failure return below.
        drop(retired_ns.take());
        drop(retired_entries.take());
        drop(prepared_ns.take());
        drop(prepared_entries.take());

        if let Err(error) = queue() {
            if !self.rollback_egress_reservation(&mut reservation) {
                return CtEgressResult::StateLost { queued: false };
            }
            return CtEgressResult::QueueFailed(error);
        }

        let owner_committed = commit_owner();
        let Some(result) = self.finalize_egress_reservation(&mut reservation) else {
            return CtEgressResult::StateLost { queued: true };
        };
        drop(capacity_permit);
        if owner_committed {
            CtEgressResult::Committed(result)
        } else {
            CtEgressResult::QueuedOwnerStale(result)
        }
    }

    fn rollback_egress_reservation(&self, reservation: &mut EgressReservation) -> bool {
        let mut entries = self.entries.write();
        if !reservation.created_entry {
            let Some(entry_lock) = entries.get(&reservation.key) else {
                return false;
            };
            let mut entry = entry_lock.lock();
            if entry.pending_egress.map(|pending| pending.token) != Some(reservation.token) {
                return false;
            }
            entry.pending_egress = None;
            return true;
        }

        let mut ns_counts = self.ns_entry_counts.lock();
        let token_matches = entries
            .get(&reservation.key)
            .map(|entry_lock| {
                entry_lock
                    .lock()
                    .pending_egress
                    .map(|pending| pending.token)
                    == Some(reservation.token)
            })
            .unwrap_or(false);
        if !token_matches {
            return false;
        }
        let removed = entries.remove(&reservation.key);
        if removed.is_none() {
            return false;
        }
        // Same-namespace publication never changed the charge. Keep it
        // intact when restoring the last flow of a draining namespace.
        let same_ns = reservation
            .victim
            .as_ref()
            .is_some_and(|v| v.key.net_ns_id == reservation.key.net_ns_id);
        if !same_ns {
            Self::dec_ns_entry_count_locked(&mut ns_counts, reservation.key.net_ns_id);
        }

        if let Some(victim) = reservation.victim.take() {
            let victim_ns = victim.key.net_ns_id;
            let (victim_key, victim_entry) = (victim.key, victim.entry);
            if let Err((_key, entry)) = entries.insert_unique_reserved(victim_key, victim_entry) {
                // Keep the detached owner attached to the reservation so a
                // caller can retry cleanup; never panic while unwinding a
                // user-triggered queue failure.
                if same_ns {
                    Self::dec_ns_entry_count_locked(&mut ns_counts, reservation.key.net_ns_id);
                }
                reservation.victim = Some(DetachedEgressVictim {
                    key: victim_key,
                    entry,
                    kind: victim.kind,
                });
                return false;
            }
            if same_ns {
                return true;
            }
            // Only a root surplus victim can cross namespace boundaries.
            debug_assert_eq!(victim_ns, CT_ROOT_NS);
            if let Some(count) = ns_counts.get_mut(&victim_ns) {
                let Some(next) = count.flows.checked_add(1) else {
                    return false;
                };
                count.flows = next;
            } else if ns_counts
                .insert_unique_reserved(victim_ns, NamespaceFlows { uid: 0, flows: 1 })
                .is_err()
            {
                return false;
            }
        }
        true
    }

    fn finalize_egress_reservation(
        &self,
        reservation: &mut EgressReservation,
    ) -> Option<CtUpdateResult> {
        let entries = self.entries.write();
        let entry_lock = entries.get(&reservation.key)?;
        let mut entry = entry_lock.lock();
        let pending = entry.pending_egress?;
        if pending.token != reservation.token {
            return None;
        }
        let final_state = if pending.forced_close_override || reservation.created_entry {
            pending.new_state
        } else if entry.state != pending.base_state {
            // A concurrent ingress packet advanced `entry.state` while this
            // state-changing egress was queued: recompute the transition
            // against the current state (never resurrecting Close/TimeWait).
            if matches!(
                entry.state,
                CtProtoState::Tcp(TcpCtState::Close | TcpCtState::TimeWait)
            ) {
                entry.state
            } else {
                let recomputed_hs = self.egress_tcp_handshake(
                    &entry,
                    pending.state_dir,
                    pending.proto,
                    &pending.l4,
                );
                let (mut next_state, next_decision) = self.transition_state_with_handshake(
                    &entry,
                    pending.state_dir,
                    pending.proto,
                    &pending.l4,
                    recomputed_hs,
                );
                if pending.proto == IPPROTO_TCP && pending.l4.is_rst() {
                    next_state = CtProtoState::Tcp(TcpCtState::Close);
                }
                if next_decision == CtDecision::Invalid {
                    entry.state
                } else {
                    next_state
                }
            }
        } else {
            pending.new_state
        };
        entry.state = final_state;
        entry.tcp_local_handshake = pending.tcp_handshake;
        if entry.tcp_generation == 0 && pending.tcp_handshake != TcpLocalHandshake::None {
            entry.tcp_generation = pending.token;
        }
        entry.update_stats(pending.state_dir, pending.payload_len, pending.now_ms);
        entry.pending_egress = None;
        let result = CtUpdateResult {
            decision: pending.decision,
            state: final_state,
            dir: reservation.dir,
            resource_exhausted: false,
        };
        drop(entry);
        drop(entries);

        if reservation.created_entry {
            self.stats.entries_created.fetch_add(1, Ordering::Relaxed);
            match reservation.victim.as_ref().map(|victim| victim.kind) {
                Some(EgressVictimKind::Expired) => {
                    self.stats.timeout_deletes.fetch_add(1, Ordering::Relaxed);
                    self.stats.entries_deleted.fetch_add(1, Ordering::Relaxed);
                }
                Some(EgressVictimKind::Evicted) => {
                    self.stats.entries_deleted.fetch_add(1, Ordering::Relaxed);
                    self.stats.evictions.fetch_add(1, Ordering::Relaxed);
                }
                None => {
                    self.stats.current_entries.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        // The detached victim may own nested heap allocations. Retire it only
        // after every conntrack/count lock has been released.
        drop(reservation.victim.take());
        Some(result)
    }

    /// Create a new conntrack entry.
    fn create_entry(
        &self,
        key: FlowKey,
        dir: ConntrackDir,
        proto: u8,
        l4: &L4Meta,
        now_ms: u64,
    ) -> CtUpdateResult {
        // Determine initial state first (before acquiring lock)
        let initial_state = match proto {
            IPPROTO_TCP => {
                if l4.is_syn() && !l4.is_ack() && !l4.is_fin() {
                    CtProtoState::Tcp(TcpCtState::SynSent)
                } else {
                    // Non-SYN packet without existing entry - invalid
                    self.stats
                        .invalid_transitions
                        .fetch_add(1, Ordering::Relaxed);
                    return CtUpdateResult {
                        decision: CtDecision::Invalid,
                        state: CtProtoState::Tcp(TcpCtState::None),
                        dir,
                        resource_exhausted: false,
                    };
                }
            }
            IPPROTO_UDP => CtProtoState::Udp(UdpCtState::Unreplied),
            IPPROTO_ICMP => CtProtoState::Icmp(IcmpCtState::EchoRequest),
            _ => CtProtoState::Other,
        };

        let capacity_permit = match self.acquire_capacity_permit_bounded() {
            Some(permit) => permit,
            None => {
                self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                return Self::resource_rejection(dir);
            }
        };

        // Detached prepare: snapshot only fixed metadata under the locks, then
        // allocate and reserve with no conntrack lock held. Every new-flow
        // publication owns `capacity_permit`, so no competitor can invalidate
        // the required length between this snapshot and the write recheck.
        let plans: Result<(Option<CapacityPlan>, Option<CapacityPlan>), AdmittedAllocError> =
            (|| {
                let mut entries = self.entries.write();
                let existing_live = entries
                    .get(&key)
                    .map(|entry_lock| {
                        let entry = entry_lock.lock();
                        entry.pending_egress.is_some() || !entry.is_expired(now_ms)
                    })
                    .unwrap_or(false);
                if existing_live {
                    return Ok((None, None));
                }
                let replacing_expired = entries.get(&key).is_some();
                let table_full = entries.len() >= ct_effective_max_entries();
                let entry_plan = if replacing_expired || table_full {
                    None
                } else {
                    entries.capacity_plan_for(1)?
                };
                let mut ns_counts = self.ns_entry_counts.lock();
                // Preparing a missing row even when an eviction might free one is
                // conservative and closes the victim-changing-to-pending race.
                let ns_plan = if ns_counts.contains_key(&key.net_ns_id) {
                    None
                } else {
                    ns_counts.capacity_plan_for(1)?
                };
                Ok((entry_plan, ns_plan))
            })();
        let (entry_plan, ns_plan) = match plans {
            Ok(plans) => plans,
            Err(_) => {
                self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                return Self::resource_rejection(dir);
            }
        };
        let mut prepared_entries: Option<
            PreparedAdmittedMapCapacity<FlowKey, Mutex<ConntrackEntry>>,
        > = match entry_plan {
            Some(plan) => match PreparedAdmittedMapCapacity::try_from_plan(plan) {
                Ok(candidate) => Some(candidate),
                Err(_) => {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return Self::resource_rejection(dir);
                }
            },
            None => None,
        };
        let mut prepared_ns: Option<PreparedAdmittedMapCapacity<u64, NamespaceFlows>> =
            match ns_plan {
                Some(plan) => match PreparedAdmittedMapCapacity::try_from_plan(plan) {
                    Ok(candidate) => Some(candidate),
                    Err(_) => {
                        self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                        return Self::resource_rejection(dir);
                    }
                },
                None => None,
            };
        let mut retired_entries: Option<
            RetiredAdmittedMapCapacity<FlowKey, Mutex<ConntrackEntry>>,
        > = None;
        let mut retired_ns: Option<RetiredAdmittedMapCapacity<u64, NamespaceFlows>> = None;

        // Insert entry
        let mut entries = self.entries.write();

        // Double-check after acquiring write lock
        // Entry was inserted concurrently. Reuse the packet's real
        // direction (`dir`) instead of calling update_on_packet with normalized
        // (ip_lo, ip_hi) which would re-normalize and lose direction information.
        if let Some(entry_lock) = entries.get(&key) {
            let mut entry = entry_lock.lock();

            if entry.pending_egress.is_some_and(|p| p.creating) {
                return CtUpdateResult {
                    decision: CtDecision::Invalid,
                    state: entry.state,
                    dir,
                    resource_exhausted: false,
                };
            }

            // If the existing entry is expired, remove it and fall
            // through to create a fresh entry below.
            if entry.is_expired(now_ms) {
                drop(entry);
                if entries.remove(&key).is_some() {
                    self.dec_ns_entry_count(key.net_ns_id);
                    self.stats.timeout_deletes.fetch_add(1, Ordering::Relaxed);
                    self.stats.entries_deleted.fetch_add(1, Ordering::Relaxed);
                    self.stats.current_entries.fetch_sub(1, Ordering::Relaxed);
                }
                // Fall through to create new entry below
            } else {
                // Calculate state direction relative to initiator
                let state_dir = if dir == entry.initiator_dir {
                    ConntrackDir::Original
                } else {
                    ConntrackDir::Reply
                };

                let (new_state, decision) = self.transition_state(&entry, state_dir, proto, l4);

                if decision == CtDecision::Invalid {
                    self.stats
                        .invalid_transitions
                        .fetch_add(1, Ordering::Relaxed);
                    return CtUpdateResult {
                        decision,
                        state: entry.state,
                        dir,
                        resource_exhausted: false,
                    };
                }

                entry.state = new_state;
                entry.update_stats(state_dir, l4.payload_len, now_ms);

                // Propagate actual decision from state machine
                // (double-check path after write-lock acquisition).
                return CtUpdateResult {
                    decision,
                    state: new_state,
                    dir,
                    resource_exhausted: false,
                };
            } // else (non-expired)
        }

        // Reserve every potentially-growing metadata
        // store before eviction or publication. Requester quota is deliberately
        // checked first so a saturated namespace cannot evict another tenant.
        let mut ns_counts = self.ns_entry_counts.lock();
        // See `admission_locked`. The victim
        // is removed only after the namespace row is in place, so a metadata
        // failure rejects the new flow without having evicted one.
        let first = NamespaceFlows::first(&ns_counts, key.net_ns_id);
        let victim = match Self::admission_locked(&entries, &ns_counts, key.net_ns_id, first.uid) {
            Admission::Free => None,
            Admission::Replace(victim) => Some(victim),
            Admission::Full => {
                self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                return CtUpdateResult {
                    decision: CtDecision::Invalid,
                    state: CtProtoState::Other,
                    dir,
                    resource_exhausted: true,
                };
            }
        };
        let ns_row_exists = ns_counts.get(&key.net_ns_id).is_some();

        if !ns_row_exists {
            let plan = match ns_counts.capacity_plan_for(1) {
                Ok(plan) => plan,
                Err(_) => {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return Self::resource_rejection(dir);
                }
            };
            if let Some(plan) = plan {
                let Some(candidate) = prepared_ns.take() else {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return Self::resource_rejection(dir);
                };
                if candidate.capacity() < plan.required() {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return Self::resource_rejection(dir);
                }
                retired_ns = Some(match ns_counts.install_prepared_deferred(candidate) {
                    Ok(retired) => retired,
                    Err(_) => {
                        self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                        return Self::resource_rejection(dir);
                    }
                });
            }
        }

        if victim.is_some() && !self.evict_victim_locked(&mut entries, &mut ns_counts, victim) {
            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
            return Self::resource_rejection(dir);
        }

        let table_full = entries.len() >= ct_effective_max_entries();
        if !table_full {
            let plan = match entries.capacity_plan_for(1) {
                Ok(plan) => plan,
                Err(_) => {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return Self::resource_rejection(dir);
                }
            };
            if let Some(plan) = plan {
                let Some(candidate) = prepared_entries.take() else {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return Self::resource_rejection(dir);
                };
                if candidate.capacity() < plan.required() {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return Self::resource_rejection(dir);
                }
                retired_entries = Some(match entries.install_prepared_deferred(candidate) {
                    Ok(retired) => retired,
                    Err(_) => {
                        self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                        return Self::resource_rejection(dir);
                    }
                });
            }
        }

        // At the hard cap admission has already replaced a flow (removal
        // retains the ordered map's backing capacity, so the insert is
        // allocation-free) or rejected; a full table here would be a ledger
        // inconsistency, so fail closed.
        if table_full {
            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
            return CtUpdateResult {
                decision: CtDecision::Invalid,
                state: CtProtoState::Other,
                dir,
                resource_exhausted: true,
            };
        }

        // Pass initiator_dir to track the true connection initiator.
        // The first packet's direction (dir) is the initiator direction.
        let mut entry = ConntrackEntry::new(key, initial_state, now_ms, dir);
        // Use Original for stats since this is the first packet from initiator
        entry.update_stats(ConntrackDir::Original, l4.payload_len, now_ms);

        // Both backing stores have capacity now. Keep defensive error handling
        // so a future map implementation change cannot make admission fail open.
        if entries
            .insert_unique_reserved(key, Mutex::new(entry))
            .is_err()
        {
            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
            return Self::resource_rejection(dir);
        }

        if let Some(count) = ns_counts.get_mut(&key.net_ns_id) {
            count.flows += 1;
        } else if ns_counts
            .insert_unique_reserved(key.net_ns_id, first)
            .is_err()
        {
            // Transactional rollback: no flow may remain published without its
            // namespace charge.
            entries.remove(&key);
            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
            return CtUpdateResult {
                decision: CtDecision::Invalid,
                state: CtProtoState::Other,
                dir,
                resource_exhausted: true,
            };
        }

        self.stats.entries_created.fetch_add(1, Ordering::Relaxed);
        self.stats.current_entries.fetch_add(1, Ordering::Relaxed);

        drop(ns_counts);
        drop(entries);
        drop(retired_ns.take());
        drop(retired_entries.take());
        drop(prepared_ns.take());
        drop(prepared_entries.take());
        drop(capacity_permit);

        CtUpdateResult {
            decision: CtDecision::New,
            state: initial_state,
            dir,
            resource_exhausted: false,
        }
    }

    /// Compute state transition for untrusted ingress.
    fn transition_state(
        &self,
        entry: &ConntrackEntry,
        dir: ConntrackDir,
        proto: u8,
        l4: &L4Meta,
    ) -> (CtProtoState, CtDecision) {
        // Reject illegal SYN+FIN packets BEFORE stripping ingress FIN.
        if proto == IPPROTO_TCP && l4.is_syn() && l4.is_fin() {
            return (entry.state, CtDecision::Invalid);
        }
        // Conntrack has no TCP sequence/window evidence. Ignore ingress FIN
        // here; only the socket may accept it. Local FIN transitions still go
        // through the egress transaction and are published after queue success.
        let ingress = L4Meta::new(l4.tcp_flags & !0x01, l4.payload_len);
        self.transition_state_with_handshake(entry, dir, proto, &ingress, entry.tcp_local_handshake)
    }

    fn transition_state_with_handshake(
        &self,
        entry: &ConntrackEntry,
        dir: ConntrackDir,
        proto: u8,
        l4: &L4Meta,
        tcp_handshake: TcpLocalHandshake,
    ) -> (CtProtoState, CtDecision) {
        match (proto, &entry.state) {
            (IPPROTO_TCP, CtProtoState::Tcp(tcp_state)) => {
                self.tcp_transition(*tcp_state, tcp_handshake, dir, l4)
            }
            (IPPROTO_UDP, CtProtoState::Udp(udp_state)) => self.udp_transition(*udp_state, dir),
            (IPPROTO_ICMP, CtProtoState::Icmp(icmp_state)) => {
                self.icmp_transition(*icmp_state, dir)
            }
            // Fail-closed instead of fail-open. Protocol/state mismatch
            // (e.g., TCP proto with UDP state) indicates internal corruption or bug.
            // Return Invalid to prevent accidental firewall bypass.
            _ => (entry.state, CtDecision::Invalid),
        }
    }

    fn egress_tcp_handshake(
        &self,
        entry: &ConntrackEntry,
        dir: ConntrackDir,
        proto: u8,
        l4: &L4Meta,
    ) -> TcpLocalHandshake {
        if proto != IPPROTO_TCP {
            return entry.tcp_local_handshake;
        }
        if l4.is_syn() && !l4.is_ack() {
            return match entry.tcp_local_handshake {
                TcpLocalHandshake::None => TcpLocalHandshake::SynQueued,
                committed => committed,
            };
        }
        if l4.is_syn() && l4.is_ack() {
            return TcpLocalHandshake::SynAckQueued;
        }
        if l4.is_ack()
            && !l4.is_syn()
            && matches!(entry.state, CtProtoState::Tcp(TcpCtState::SynRecv))
            && dir == ConntrackDir::Original
            && entry.tcp_local_handshake == TcpLocalHandshake::SynQueued
        {
            return TcpLocalHandshake::Complete;
        }
        entry.tcp_local_handshake
    }

    /// TCP state machine transition.
    fn tcp_transition(
        &self,
        state: TcpCtState,
        local_handshake: TcpLocalHandshake,
        dir: ConntrackDir,
        l4: &L4Meta,
    ) -> (CtProtoState, CtDecision) {
        // Do NOT transition conntrack state on RST.  The
        // conntrack layer lacks sequence numbers to validate RST legitimacy.
        // Preserve the current state and let the socket layer (RFC 5961)
        // perform proper RST validation.  The conntrack entry expires
        // naturally via its idle timeout.
        // Return Related instead of Established for RST.
        // Established lets spoofed RSTs pass the default firewall ACCEPT
        // rule, amplifying CPU load via socket-layer lock contention.
        // Related allows the firewall to distinguish RST from normal data.
        // Reject illegal SYN+FIN combinations (RFC 793 / Linux nf_conntrack).
        if l4.is_syn() && l4.is_fin() {
            return (CtProtoState::Tcp(state), CtDecision::Invalid);
        }

        if l4.is_rst() {
            return (CtProtoState::Tcp(state), CtDecision::Related);
        }

        let new_state = match (state, dir) {
            // SYN sent, waiting for SYN-ACK (normal 3-way handshake)
            (TcpCtState::SynSent, ConntrackDir::Reply)
                if matches!(
                    local_handshake,
                    TcpLocalHandshake::SynQueued | TcpLocalHandshake::SynAckQueued
                ) && l4.is_syn()
                    && l4.is_ack() =>
            {
                TcpCtState::SynRecv
            }
            // SYN sent, peer also sent bare SYN (simultaneous open).
            // Both endpoints independently initiated; transition to SynRecv so the
            // completing ACK (from either direction) moves to Established.
            (TcpCtState::SynSent, ConntrackDir::Reply)
                if local_handshake == TcpLocalHandshake::SynQueued
                    && l4.is_syn()
                    && !l4.is_ack() =>
            {
                TcpCtState::SynRecv
            }
            // SYN-ACK received, waiting for ACK (normal handshake completion)
            (TcpCtState::SynRecv, ConntrackDir::Original)
                if local_handshake == TcpLocalHandshake::Complete
                    && l4.is_ack()
                    && !l4.is_syn() =>
            {
                TcpCtState::Established
            }
            // Established - handle FIN
            (TcpCtState::Established, _) if l4.is_fin() => match dir {
                ConntrackDir::Original => TcpCtState::FinWait,
                ConntrackDir::Reply => TcpCtState::CloseWait,
            },
            // FIN wait - handle reply FIN or ACK
            // FinWait→FinWait2 on ACK (half-close; peer may
            // still send data), FinWait→LastAck on simultaneous FIN.
            // FIN+ACK (common piggybacked close) skips directly
            // to TimeWait. Without this, the LastAck 30s timeout expires
            // prematurely vs TimeWait 120s if the initiator's ACK is lost.
            (TcpCtState::FinWait, ConntrackDir::Reply) if l4.is_fin() && l4.is_ack() => {
                TcpCtState::TimeWait
            }
            (TcpCtState::FinWait, ConntrackDir::Reply) if l4.is_fin() => TcpCtState::LastAck,
            (TcpCtState::FinWait, ConntrackDir::Reply) if l4.is_ack() => TcpCtState::FinWait2,
            // FinWait2 → TimeWait when peer sends FIN (normal half-close close)
            (TcpCtState::FinWait2, ConntrackDir::Reply) if l4.is_fin() => TcpCtState::TimeWait,
            // Close wait - handle FIN
            (TcpCtState::CloseWait, ConntrackDir::Original) if l4.is_fin() => TcpCtState::LastAck,
            // Last ACK - handle final ACK
            (TcpCtState::LastAck, _) if l4.is_ack() => TcpCtState::TimeWait,
            // Stay in current state for other packets
            _ => state,
        };

        // Compute decision based on post-transition state.
        // - SynSent means the connection has not been acknowledged by the peer,
        //   so the packet is still "New" (firewall should evaluate it against
        //   NEW rules, not pass it as ESTABLISHED).
        // - Close/TimeWait and other teardown states are where the connection
        //   is ending. A SYN during these states indicates tuple reuse, but
        //   we must NOT classify it as Established or attackers can bypass the
        //   firewall via RST→Close→SYN. Treat such packets as Invalid.
        // - None is explicitly invalid.
        // - All other valid states indicate an active tracked connection.
        let is_pure_syn = l4.is_syn() && !l4.is_ack();
        let is_expected_synack_reply = new_state == TcpCtState::SynRecv
            && dir == ConntrackDir::Reply
            && local_handshake == TcpLocalHandshake::SynQueued
            && l4.is_syn()
            && l4.is_ack()
            && !l4.is_fin()
            && l4.payload_len == 0;
        let decision = match (new_state, state) {
            _ if is_expected_synack_reply => CtDecision::Related,
            (TcpCtState::SynSent | TcpCtState::SynRecv, _) => CtDecision::New,
            (TcpCtState::None, _) => CtDecision::Invalid,
            // HARDENING: If we stayed in ANY teardown state and a pure SYN
            // arrived, reject it. This prevents:
            // - RST→Close→SYN bypass
            // - TimeWait tuple reuse bypass
            // - FinWait/CloseWait/LastAck tuple reuse bypass
            // A legitimate client should wait for the entry to expire or use
            // a different ephemeral port.
            (TcpCtState::Close, TcpCtState::Close)
            | (TcpCtState::TimeWait, TcpCtState::TimeWait)
            | (TcpCtState::FinWait, TcpCtState::FinWait)
            | (TcpCtState::FinWait2, TcpCtState::FinWait2)
            | (TcpCtState::CloseWait, TcpCtState::CloseWait)
            | (TcpCtState::LastAck, TcpCtState::LastAck)
                if is_pure_syn =>
            {
                CtDecision::Invalid
            }
            // Non-SYN packets (ACK, data) remaining in Close/TimeWait
            // are also invalid.  The R95-2 fix blocked SYN tuple reuse but non-SYN
            // packets in teardown states still fell through to Established, allowing
            // post-RST traffic to bypass firewall DROP rules via the ESTABLISHED
            // accept rule.
            (TcpCtState::Close, TcpCtState::Close)
            | (TcpCtState::TimeWait, TcpCtState::TimeWait) => CtDecision::Invalid,
            _ => CtDecision::Established,
        };
        (CtProtoState::Tcp(new_state), decision)
    }

    /// UDP state machine transition.
    fn udp_transition(&self, state: UdpCtState, dir: ConntrackDir) -> (CtProtoState, CtDecision) {
        let new_state = match (state, dir) {
            (UdpCtState::Unreplied, ConntrackDir::Reply) => UdpCtState::Replied,
            _ => state,
        };
        // Unreplied UDP flows are still New (one-way traffic only).
        let decision = match new_state {
            UdpCtState::Unreplied => CtDecision::New,
            UdpCtState::Replied => CtDecision::Established,
        };
        (CtProtoState::Udp(new_state), decision)
    }

    /// ICMP state machine transition.
    fn icmp_transition(&self, state: IcmpCtState, dir: ConntrackDir) -> (CtProtoState, CtDecision) {
        let new_state = match (state, dir) {
            (IcmpCtState::EchoRequest, ConntrackDir::Reply) => IcmpCtState::EchoReply,
            _ => state,
        };
        // Unreplied ICMP echo is still New.
        let decision = match new_state {
            IcmpCtState::EchoRequest => CtDecision::New,
            IcmpCtState::EchoReply => CtDecision::Established,
        };
        (CtProtoState::Icmp(new_state), decision)
    }

    /// Publish a peer final-ACK transition only after the exact socket child
    /// has completed its accept/payload transaction. `update_on_packet` already
    /// accounted the packet while leaving SYN-RECV classified as NEW.
    pub fn commit_tcp_ingress_handshake(
        &self,
        net_ns_id: u64,
        src_ip: Ipv4Addr,
        dst_ip: Ipv4Addr,
        src_port: u16,
        dst_port: u16,
    ) -> bool {
        let (key, _) =
            FlowKey::from_packet(net_ns_id, IPPROTO_TCP, src_ip, dst_ip, src_port, dst_port);
        let entries = self.entries.read();
        let Some(entry_lock) = entries.get(&key) else {
            return false;
        };
        let mut entry = entry_lock.lock();
        if entry.pending_egress.is_some()
            || entry.state != CtProtoState::Tcp(TcpCtState::SynRecv)
            || entry.tcp_local_handshake != TcpLocalHandshake::SynAckQueued
        {
            return false;
        }
        entry.state = CtProtoState::Tcp(TcpCtState::Established);
        entry.tcp_local_handshake = TcpLocalHandshake::Complete;
        true
    }

    pub(crate) fn tcp_close_token(&self, key: &FlowKey) -> Option<TcpCloseToken> {
        let entries = self.entries.read();
        let entry = entries.get(key)?.lock();
        if entry.tcp_generation == 0
            || entry.tcp_local_handshake != TcpLocalHandshake::Complete
            || !matches!(entry.state, CtProtoState::Tcp(_))
        {
            return None;
        }
        Some(TcpCloseToken(core::num::NonZeroU64::new(
            entry.tcp_generation,
        )?))
    }

    /// Only the socket can validate peer FIN sequence numbers and the ACK of
    /// our FIN. A reply carrying this confirmation must first cross the device
    /// acceptance boundary, so a rejected final ACK can still be retried.
    pub(crate) fn commit_tcp_close(&self, key: &FlowKey, token: TcpCloseToken) -> bool {
        let entries = self.entries.read();
        let Some(entry_lock) = entries.get(key) else {
            return false;
        };
        let mut entry = entry_lock.lock();
        if entry.tcp_generation != token.0.get()
            || entry.state == CtProtoState::Tcp(TcpCtState::Close)
        {
            return false;
        }
        let closed = CtProtoState::Tcp(TcpCtState::TimeWait);
        if let Some(pending) = entry.pending_egress.as_mut() {
            pending.new_state = closed;
            pending.forced_close_override = true;
        }
        entry.state = closed;
        true
    }

    /// The socket layer accepted an RST for this
    /// connection (RFC 5961: exact sequence match), so the flow is over. Mark
    /// it Close: short-lived and replaceable. Conntrack itself still ignores
    /// RST, since it cannot validate the sequence number.
    pub fn commit_tcp_ingress_reset(
        &self,
        net_ns_id: u64,
        src_ip: Ipv4Addr,
        dst_ip: Ipv4Addr,
        src_port: u16,
        dst_port: u16,
    ) -> bool {
        let (key, _) =
            FlowKey::from_packet(net_ns_id, IPPROTO_TCP, src_ip, dst_ip, src_port, dst_port);
        let entries = self.entries.read();
        let Some(entry_lock) = entries.get(&key) else {
            return false;
        };
        let mut entry = entry_lock.lock();
        if !matches!(entry.state, CtProtoState::Tcp(_)) {
            return false;
        }
        let close = CtProtoState::Tcp(TcpCtState::Close);
        // A segment of ours may be queued (`pending_egress`): its commit must
        // not bring the connection back; a rollback leaves `state` as set here.
        if let Some(pending) = entry.pending_egress.as_mut() {
            pending.new_state = close;
            pending.forced_close_override = true;
        }
        entry.state = close;
        true
    }

    /// Remove an entry by key.
    pub fn remove(&self, key: &FlowKey) -> bool {
        let mut entries = self.entries.write();
        if entries
            .get(key)
            .is_some_and(|entry_lock| entry_lock.lock().pending_egress.is_some())
        {
            return false;
        }
        if entries.remove(key).is_some() {
            self.stats.entries_deleted.fetch_add(1, Ordering::Relaxed);
            self.stats.current_entries.fetch_sub(1, Ordering::Relaxed);
            // Decrement per-namespace entry count.
            self.dec_ns_entry_count(key.net_ns_id);
            true
        } else {
            false
        }
    }

    /// Evict the least-recently-seen entry (LRU) while holding the write lock.
    ///
    /// This prevents table exhaustion attacks where an attacker fills the table
    /// with long-lived UDP or half-open TCP connections to block legitimate traffic.
    ///
    /// # Returns
    ///
    /// Decrement the per-namespace entry count for a removed entry.
    fn dec_ns_entry_count(&self, ns_id: u64) {
        let mut counts = self.ns_entry_counts.lock();
        Self::dec_ns_entry_count_locked(&mut counts, ns_id);
    }

    /// Decrement a namespace charge when the caller already holds the count lock.
    fn dec_ns_entry_count_locked(counts: &mut AdmittedMap<u64, NamespaceFlows>, ns_id: u64) {
        if let Some(c) = counts.get_mut(&ns_id) {
            c.flows = c.flows.saturating_sub(1);
            if c.flows == 0 {
                counts.remove(&ns_id);
            }
        }
    }

    fn evict_victim_locked(
        &self,
        entries: &mut AdmittedMap<FlowKey, Mutex<ConntrackEntry>>,
        counts: &mut AdmittedMap<u64, NamespaceFlows>,
        victim: Option<FlowKey>,
    ) -> bool {
        let Some(victim_key) = victim else {
            return false;
        };
        if entries.remove(&victim_key).is_none() {
            return false;
        }

        Self::dec_ns_entry_count_locked(counts, victim_key.net_ns_id);
        self.stats.entries_deleted.fetch_add(1, Ordering::Relaxed);
        self.stats.evictions.fetch_add(1, Ordering::Relaxed);
        self.stats.current_entries.fetch_sub(1, Ordering::Relaxed);
        true
    }

    /// Where a new flow of namespace `ns`
    /// takes its slot from. RF178-7/R63-3: the scans are allocation-free and
    /// bounded by the heap-derived `CT_MAX_ENTRIES` cap.
    ///
    /// The per-namespace share was checked before an eviction that ran only at
    /// the global cap, so a namespace at its share (64 flows a peer keeps
    /// refreshed) rejected every new flow while the table had room, and the
    /// root namespace's ingress hard-dropped. Now:
    /// - a tenant at its share, or with the tenants together at
    ///   `CT_MAX_ENTRIES - CT_ROOT_RESERVE`, replaces its own oldest
    ///   replaceable flow, so it can neither evict another namespace nor take
    ///   root's reserve;
    /// - root has no share of its own, only the global cap;
    /// - at the global cap, root replaces its own oldest replaceable flow, and
    ///   a tenant below its limits takes root's oldest replaceable flow (root
    ///   then holds more than its reserve), never another tenant's.
    ///
    /// Ordinary replaceable flows are preferred. UDP streams are a last-resort
    /// victim; established TCP sessions and pending egress are never evicted.
    fn admission_locked(
        entries: &AdmittedMap<FlowKey, Mutex<ConntrackEntry>>,
        ns_counts: &AdmittedMap<u64, NamespaceFlows>,
        ns: u64,
        uid: u32,
    ) -> Admission {
        let table_len = entries.len();
        let root_count = ns_counts.get(&CT_ROOT_NS).map_or(0, NamespaceFlows::count);
        let tenant_total = table_len.saturating_sub(root_count);
        let max_entries = ct_effective_max_entries();
        let max_per_ns = ct_effective_max_entries_per_ns();
        let root_reserve = max_per_ns;
        // Count namespace rows, never individual flows. Skip the scan while
        // all tenants combined hold less than a single share. The caller can
        // replace only its own flows, even when a sibling spent the share.
        let uid_full = || {
            ns_counts
                .iter()
                .filter(|(id, row)| **id != CT_ROOT_NS && row.uid == uid)
                .map(|(_, row)| row.count())
                .sum::<usize>()
                >= max_per_ns
        };
        let scope = if ns != CT_ROOT_NS
            && (tenant_total >= max_entries - root_reserve
                || (tenant_total >= max_per_ns && uid_full()))
        {
            ns
        } else if table_len >= max_entries {
            CT_ROOT_NS
        } else {
            return Admission::Free;
        };
        match Self::lru_victim_in_ns_locked(entries, scope) {
            Some(victim) => Admission::Replace(victim),
            None => Admission::Full,
        }
    }

    /// Select ordinary victims before UDP streams, remote-origin before local
    /// within each tier, then oldest first with a stable key tie-break.
    /// Established TCP and pending egress are never victims. Namespace scope
    /// is chosen by admission before this bounded, allocation-free scan.
    fn lru_victim_in_ns_locked(
        entries: &AdmittedMap<FlowKey, Mutex<ConntrackEntry>>,
        ns: u64,
    ) -> Option<FlowKey> {
        // Assured UDP has no durable connection ownership. Prefer ordinary
        // victims, then the oldest UDP stream, so it cannot pin an entire share.
        // Established TCP and unresolved egress transactions remain protected.
        // `FlowKey` orders by `net_ns_id` first, so `range()` restricts the scan
        // to `ns` in O(log N + N_ns) instead of locking flows in other namespaces.
        let mut best: Option<(bool, bool, u64, FlowKey)> = None;
        for (flow_key, entry_lock) in entries.range(FlowKey::ns_min(ns)..=FlowKey::ns_max(ns)) {
            let entry = entry_lock.lock();
            let udp_stream = matches!(entry.state, CtProtoState::Udp(_)) && !entry.replaceable();
            if entry.pending_egress.is_some() || (!entry.replaceable() && !udp_stream) {
                continue;
            }
            let candidate = (
                udp_stream,
                entry.local_origin,
                entry.last_seen_ms,
                *flow_key,
            );
            if best.is_none_or(|old| candidate < old) {
                best = Some(candidate);
            }
        }
        best.map(|(_, _, _, key)| key)
    }

    /// Sweep expired entries.
    ///
    /// Should be called periodically from timer context.
    /// Returns the number of entries removed.
    pub fn sweep(&self, now_ms: u64, budget: usize) -> usize {
        let effective_budget = budget.min(CT_SWEEP_BUDGET);
        if effective_budget == 0 {
            return 0;
        }
        // Fallible allocation for timer-context sweep.
        let mut to_remove = AdmittedVec::new(HeapClass::SocketObject);
        if to_remove.ensure_capacity_for(effective_budget).is_err() {
            return 0;
        }

        let start_after = *self.sweep_cursor.lock();
        let mut next_cursor: Option<FlowKey> = None;

        // Collect expired keys with read lock, resuming from `start_after`
        // (O(log N) seek) and wrapping once if needed so live prefixes are not
        // re-locked from key 0 across consecutive budgeted sweeps.
        {
            let entries = self.entries.read();
            let mut last_seen: Option<FlowKey> = None;
            let mut hit_budget = false;

            let tail_range = match start_after {
                Some(prev) => (
                    core::ops::Bound::Excluded(prev),
                    core::ops::Bound::Unbounded,
                ),
                None => (core::ops::Bound::Unbounded, core::ops::Bound::Unbounded),
            };
            for (key, entry_lock) in entries.range(tail_range) {
                last_seen = Some(*key);
                let entry = entry_lock.lock();
                if entry.pending_egress.is_none() && entry.is_expired(now_ms) {
                    if to_remove.push_reserved(*key).is_err() {
                        hit_budget = true;
                        break;
                    }
                    if to_remove.len() >= effective_budget {
                        hit_budget = true;
                        break;
                    }
                }
            }

            if !hit_budget {
                if let Some(prev) = start_after {
                    for (key, entry_lock) in entries.range((
                        core::ops::Bound::Unbounded,
                        core::ops::Bound::Included(prev),
                    )) {
                        last_seen = Some(*key);
                        let entry = entry_lock.lock();
                        if entry.pending_egress.is_none() && entry.is_expired(now_ms) {
                            if to_remove.push_reserved(*key).is_err() {
                                hit_budget = true;
                                break;
                            }
                            if to_remove.len() >= effective_budget {
                                hit_budget = true;
                                break;
                            }
                        }
                    }
                }
            }

            if hit_budget {
                next_cursor = last_seen;
            }
        }
        *self.sweep_cursor.lock() = next_cursor;

        // Remove with write lock
        // Only decrement current_entries for entries actually removed.
        // The previous code unconditionally decremented by to_remove.len(), but
        // concurrent operations might have already removed some entries.
        // Now we check remove() return value and only count successful removals.
        if !to_remove.is_empty() {
            let mut entries = self.entries.write();
            let mut actually_removed: u64 = 0;
            for key in &to_remove {
                // Re-verify expiry and pending_egress under the write lock to prevent
                // deleting a newly created/refreshed active flow (TOCTOU).
                let removable = entries.get(key).is_some_and(|entry_lock| {
                    let entry = entry_lock.lock();
                    entry.pending_egress.is_none() && entry.is_expired(now_ms)
                });
                if removable && entries.remove(key).is_some() {
                    actually_removed += 1;
                    // Decrement per-namespace entry count.
                    self.dec_ns_entry_count(key.net_ns_id);
                }
            }
            if actually_removed > 0 {
                self.stats
                    .timeout_deletes
                    .fetch_add(actually_removed, Ordering::Relaxed);
                self.stats
                    .entries_deleted
                    .fetch_add(actually_removed, Ordering::Relaxed);
                // Only subtract actually removed count to prevent underflow
                self.stats
                    .current_entries
                    .fetch_sub(actually_removed as u32, Ordering::Relaxed);
            }
            actually_removed as usize
        } else {
            0
        }
    }

    /// Remove ALL conntrack flows belonging to a destroyed network
    /// namespace and drop its per-ns counter row. Namespace teardown must reclaim
    /// the ns's `CT_MAX_ENTRIES_PER_NS` budget + the global table slots immediately
    /// (ns ids are never reused) rather than waiting for each flow to time out via
    /// the periodic `sweep`. This is the conntrack analogue of the socket-table
    /// `drain_ns_counters` teardown backstop — the 6th per-ns map that
    /// backstop missed. Returns the number of flows removed.
    pub fn drain_ns(&self, ns_id: u64) -> usize {
        // Single-pass in-place `retain` deletes EVERY non-provisional flow for
        // this namespace in O(N) with zero intermediate allocation (replacing
        // the prior O(N^2) repeated `iter().find()` + `remove()` loop).
        // (NOTE: a packet on a socket that outlives the namespace and still
        // carries this raw ns id could re-create a flow AFTER this drain; that
        // straggler is bounded and reclaimed by the periodic `ct_sweep`,
        // matching the accepted self-healing residual of the socket-table
        // teardown backstop, R170-7.)
        let mut removed: u64 = 0;
        let mut provisional_remains = false;
        let mut entries = self.entries.write();
        // Keep the namespace-count ledger under the same entries -> counts
        // lock order used by every other removal path.
        let mut ns_counts = self.ns_entry_counts.lock();
        entries.retain(|key, entry_lock| {
            if key.net_ns_id != ns_id {
                return true;
            }
            if entry_lock.lock().pending_egress.is_some() {
                provisional_remains = true;
                return true;
            }
            removed += 1;
            Self::dec_ns_entry_count_locked(&mut ns_counts, key.net_ns_id);
            false
        });

        // Preserve the row while an unresolved provisional transaction still
        // owns a flow. Its finalizer/rollback will settle the exact charge; a
        // later teardown drain removes the row once no protected entry remains.
        if !provisional_remains {
            ns_counts.remove(&ns_id);
        }
        drop(ns_counts);
        drop(entries);

        if removed > 0 {
            self.stats
                .entries_deleted
                .fetch_add(removed, Ordering::Relaxed);
            self.stats
                .current_entries
                .fetch_sub(removed as u32, Ordering::Relaxed);
        }
        removed as usize
    }

    /// Get current statistics.
    pub fn stats(&self) -> &ConntrackStats {
        &self.stats
    }

    /// Get current entry count.
    pub fn len(&self) -> usize {
        self.stats.current_entries.load(Ordering::Relaxed) as usize
    }

    /// Check if table is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// ============================================================================
// Global Instance
// ============================================================================

static CONNTRACK_TABLE: Once<ConntrackTable> = Once::new();

// Hosted tests that mutate the global singleton or saturate the process-wide
// `HeapClass::Conntrack` admission ledger take this guard. The singleton's
// production concurrency remains fully exercised and production code must
// never acquire a test-serialization lock.
#[cfg(all(test, feature = "conntrack"))]
pub(crate) static GLOBAL_CONNTRACK_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Get the global conntrack table.
pub fn conntrack_table() -> &'static ConntrackTable {
    CONNTRACK_TABLE.call_once(ConntrackTable::new)
}

// ============================================================================
// Helper Functions
// ============================================================================

/// Process a TCP packet through conntrack.
/// Namespace-isolated conntrack processing.
pub fn ct_process_tcp(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    tcp_flags: u8,
    payload_len: usize,
    now_ms: u64,
) -> CtUpdateResult {
    let l4 = L4Meta::new(tcp_flags, payload_len);
    conntrack_table().update_on_packet(
        net_ns_id,
        IPPROTO_TCP,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        &l4,
        now_ms,
    )
}

/// Transactional outbound TCP conntrack update paired with the final device
/// queue operation. See [`ConntrackTable::update_on_egress_transaction`].
pub fn ct_egress_tcp<E, F>(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    tcp_flags: u8,
    payload_len: usize,
    now_ms: u64,
    queue: F,
) -> CtEgressResult<E>
where
    F: FnOnce() -> Result<(), E>,
{
    let l4 = L4Meta::new(tcp_flags, payload_len);
    conntrack_table().update_on_egress_transaction(
        net_ns_id,
        IPPROTO_TCP,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        &l4,
        now_ms,
        queue,
    )
}

/// Stateful TCP egress transaction with an identity-bound socket commit that
/// runs only after device acceptance and before conntrack finalization.
pub(crate) fn ct_egress_tcp_with_commit<E, F, C>(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    tcp_flags: u8,
    payload_len: usize,
    now_ms: u64,
    queue: F,
    commit_owner: C,
) -> CtEgressResult<E>
where
    F: FnOnce() -> Result<(), E>,
    C: FnOnce() -> bool,
{
    let l4 = L4Meta::new(tcp_flags, payload_len);
    conntrack_table().update_on_egress_transaction_with_commit(
        net_ns_id,
        IPPROTO_TCP,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        &l4,
        now_ms,
        queue,
        commit_owner,
    )
}

/// Complete a socket-accepted peer final ACK without re-accounting the packet.
pub fn ct_commit_tcp_ingress_handshake(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
) -> bool {
    conntrack_table().commit_tcp_ingress_handshake(net_ns_id, src_ip, dst_ip, src_port, dst_port)
}

/// Report an RST the socket layer accepted (RFC 5961).
pub fn ct_commit_tcp_ingress_reset(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
) -> bool {
    conntrack_table().commit_tcp_ingress_reset(net_ns_id, src_ip, dst_ip, src_port, dst_port)
}

/// Process a UDP packet through conntrack.
/// Namespace-isolated conntrack processing.
pub fn ct_process_udp(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    payload_len: usize,
    now_ms: u64,
) -> CtUpdateResult {
    let l4 = L4Meta::new(0, payload_len);
    conntrack_table().update_on_packet(
        net_ns_id,
        IPPROTO_UDP,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        &l4,
        now_ms,
    )
}

/// Transactional outbound UDP conntrack update paired with the final device
/// queue operation. See [`ConntrackTable::update_on_egress_transaction`].
pub fn ct_egress_udp<E, F>(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    payload_len: usize,
    now_ms: u64,
    queue: F,
) -> CtEgressResult<E>
where
    F: FnOnce() -> Result<(), E>,
{
    let l4 = L4Meta::new(0, payload_len);
    conntrack_table().update_on_egress_transaction(
        net_ns_id,
        IPPROTO_UDP,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        &l4,
        now_ms,
        queue,
    )
}

/// Process an ICMP packet through connection tracking.
///
/// ICMP tracking is simpler than TCP/UDP:
/// - Echo request/reply pairs can be tracked
/// - ICMP error messages (Type 3, 11, etc.) are RELATED to existing connections
/// - Other ICMP messages are treated as NEW
///
/// Namespace-isolated conntrack processing.
///
/// # Arguments
/// * `net_ns_id` - Network namespace ID
/// * `src_ip` - Source IP address
/// * `dst_ip` - Destination IP address
/// * `icmp_type` - ICMP message type
/// * `icmp_code` - ICMP message code
/// * `icmp_id` - Echo identifier (zero for non-echo messages)
/// * `payload_len` - Length of payload
/// Verify that an ICMPv4 error message (types 3, 11, 12) quotes an embedded
/// IPv4+L4 header matching a live, non-expired tracked flow in `net_ns_id`.
fn icmp_error_matches_live_flow(
    net_ns_id: u64,
    outer_dst_ip: Ipv4Addr,
    embedded: &[u8],
    now_ms: u64,
) -> bool {
    if embedded.len() < 20 {
        return false;
    }
    let version = embedded[0] >> 4;
    let ihl = (embedded[0] & 0x0f) as usize;
    if version != 4 || ihl < 5 {
        return false;
    }
    let ihl_bytes = ihl * 4;
    if embedded.len() < ihl_bytes + 8 {
        return false;
    }
    let orig_proto = embedded[9];
    let orig_src = Ipv4Addr([embedded[12], embedded[13], embedded[14], embedded[15]]);
    let orig_dst = Ipv4Addr([embedded[16], embedded[17], embedded[18], embedded[19]]);
    // An ICMP error must be addressed to the sender of the offending packet.
    if orig_src != outer_dst_ip {
        return false;
    }
    let l4 = &embedded[ihl_bytes..ihl_bytes + 8];
    let (orig_src_port, orig_dst_port) = match orig_proto {
        IPPROTO_TCP | IPPROTO_UDP => (
            u16::from_be_bytes([l4[0], l4[1]]),
            u16::from_be_bytes([l4[2], l4[3]]),
        ),
        IPPROTO_ICMP => {
            let emb_type = l4[0];
            let emb_code = l4[1];
            if emb_type != 8 && emb_type != 0 {
                return false;
            }
            let emb_id = u16::from_be_bytes([l4[4], l4[5]]);
            (emb_id, ((emb_type as u16) << 8) | (emb_code as u16))
        }
        _ => return false,
    };
    let (embedded_key, _) = FlowKey::from_packet(
        net_ns_id,
        orig_proto,
        orig_src,
        orig_dst,
        orig_src_port,
        orig_dst_port,
    );
    conntrack_table().has_live_flow(&embedded_key, now_ms)
}

/// Process an ICMP packet with optional embedded payload for ICMP error validation.
pub fn ct_process_icmp_with_payload(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    icmp_type: u8,
    icmp_code: u8,
    icmp_id: u16,
    icmp_payload: &[u8],
    payload_len: usize,
    now_ms: u64,
) -> CtUpdateResult {
    // ICMP error messages (Destination Unreachable, Time Exceeded, Parameter Problem)
    // are RELATED only when their embedded IPv4+L4 header matches a live tracked flow.
    let is_error_type = icmp_type == 3 || icmp_type == 11 || icmp_type == 12;

    if is_error_type {
        let decision = if icmp_error_matches_live_flow(net_ns_id, dst_ip, icmp_payload, now_ms) {
            CtDecision::Related
        } else {
            CtDecision::Invalid
        };
        return CtUpdateResult {
            decision,
            state: CtProtoState::Icmp(IcmpCtState::EchoRequest),
            dir: ConntrackDir::Original,
            resource_exhausted: false,
        };
    }

    // Use type/code as pseudo-ports for flow tracking
    // This allows tracking echo request/reply pairs
    // Include the echo identifier in the flow key.  Type/code alone aliases
    // every ping stream in a namespace and makes unrelated request/reply
    // pairs collide under concurrent traffic.
    let pseudo_src_port = icmp_id;
    let pseudo_dst_port = ((icmp_type as u16) << 8) | (icmp_code as u16);

    let l4 = L4Meta::new(0, payload_len);

    conntrack_table().update_on_packet(
        net_ns_id,
        IPPROTO_ICMP,
        src_ip,
        dst_ip,
        pseudo_src_port,
        pseudo_dst_port,
        &l4,
        now_ms,
    )
}

/// * `now_ms` - Current time in milliseconds
pub fn ct_process_icmp(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    icmp_type: u8,
    icmp_code: u8,
    icmp_id: u16,
    payload_len: usize,
    now_ms: u64,
) -> CtUpdateResult {
    ct_process_icmp_with_payload(
        net_ns_id,
        src_ip,
        dst_ip,
        icmp_type,
        icmp_code,
        icmp_id,
        &[],
        payload_len,
        now_ms,
    )
}

/// Run conntrack sweep (call from timer).
pub fn ct_sweep(now_ms: u64) -> usize {
    conntrack_table().sweep(now_ms, CT_SWEEP_BUDGET)
}

/// Drain all conntrack flows for a destroyed network namespace.
/// Called from `NetNamespace::Drop` so a torn-down namespace reclaims its
/// conntrack budget + global table slots immediately. Returns flows removed.
pub fn ct_drain_ns(ns_id: u64) -> usize {
    conntrack_table().drain_ns(ns_id)
}

/// R171-G4-1/G4-2 in-kernel self-test (boot suite). Verifies (1) the periodic
/// timer sweep reclaims an expired flow (`ct_sweep`, now wired into
/// `net::handle_timer_tick`), and (2) namespace-teardown drain (`ct_drain_ns`)
/// removes ALL of a namespace's flows and drops its per-ns counter row, and (3)
/// a namespace at its share replaces its own oldest flow. Panics on failure
/// → caught by `make test`. Uses high, otherwise-unused test namespace ids so it
/// never perturbs real traffic.
pub fn run_conntrack_reclaim_self_test() {
    let table = conntrack_table();
    let ns_sweep: u64 = 0x7E57_0001;
    let ns_drain: u64 = 0x7E57_0002;
    let ip_a = Ipv4Addr::new(10, 0, 0, 1);
    let ip_b = Ipv4Addr::new(10, 0, 0, 2);
    let t0: u64 = 1_000;
    const SYN: u8 = 0x02;

    // (1) the periodic sweep reclaims an expired flow.
    let before = table.len();
    let _ = ct_process_tcp(ns_sweep, ip_a, ip_b, 12345, 80, SYN, 0, t0);
    assert!(
        table.len() > before,
        "conntrack: tracking a flow must grow the table"
    );
    let far_future = t0 + 24 * 3600 * 1000; // +24h: past any conntrack timeout
    let swept = ct_sweep(far_future);
    assert!(
        swept >= 1,
        "conntrack: ct_sweep must reclaim the expired flow"
    );

    // (2) namespace-teardown drain removes all of a ns's flows + drops its row.
    for p in 0..4u16 {
        let _ = ct_process_tcp(ns_drain, ip_a, ip_b, 20000 + p, 80, SYN, 0, far_future);
    }
    let drained = ct_drain_ns(ns_drain);
    assert!(
        drained >= 1,
        "conntrack: ct_drain_ns must remove the ns's flows"
    );
    // Idempotent: nothing left, the counter row is already gone.
    assert_eq!(
        ct_drain_ns(ns_drain),
        0,
        "conntrack: ns drain must be idempotent"
    );

    // (3) R192-4: a namespace at its share replaces its own least-recently-seen
    // replaceable flow (here SYN-only TCP) instead of hard-dropping every new
    // one while the table has room.
    let ns_quota: u64 = 0x7E57_0003;
    let per_ns_quota = ct_effective_max_entries_per_ns();
    for p in 0..per_ns_quota as u16 {
        // The first flow is the oldest, so it is the deterministic victim.
        let seen = if p == 0 { far_future - 1 } else { far_future };
        let result = ct_process_tcp(ns_quota, ip_a, ip_b, 30000 + p, 443, SYN, 0, seen);
        assert!(
            !result.resource_exhausted,
            "conntrack: entries within the namespace quota must be admitted"
        );
    }
    let before_replace = table.len();
    let replaced = ct_process_tcp(
        ns_quota,
        ip_a,
        ip_b,
        30000 + per_ns_quota as u16,
        443,
        SYN,
        0,
        far_future,
    );
    assert!(
        !replaced.resource_exhausted,
        "conntrack: a namespace at its share must replace its own LRU flow"
    );
    assert_eq!(
        table.len(),
        before_replace,
        "conntrack: a same-namespace replacement keeps the table size"
    );
    let oldest = FlowKey::from_packet(ns_quota, IPPROTO_TCP, ip_a, ip_b, 30000, 443).0;
    assert!(
        table.lookup(&oldest).is_none(),
        "conntrack: the namespace's oldest flow is the one replaced"
    );
    assert_eq!(
        ct_drain_ns(ns_quota),
        per_ns_quota,
        "conntrack: quota self-test cleanup must reclaim every flow"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::Cell;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum QueueFault {
        Full,
    }

    fn endpoints() -> (Ipv4Addr, Ipv4Addr) {
        (Ipv4Addr::new(192, 0, 2, 1), Ipv4Addr::new(192, 0, 2, 2))
    }

    #[test]
    fn new_flow_queue_failure_publishes_no_conntrack_state() {
        let table = ConntrackTable::new();
        let (local, remote) = endpoints();
        let queued = Cell::new(false);
        let outcome = table.update_on_egress_transaction(
            41,
            IPPROTO_TCP,
            local,
            remote,
            40_001,
            443,
            &L4Meta::new(0x02, 0),
            1_000,
            || {
                queued.set(true);
                Err(QueueFault::Full)
            },
        );

        assert!(matches!(
            outcome,
            CtEgressResult::QueueFailed(QueueFault::Full)
        ));
        assert!(queued.get(), "queue runs only after admission preflight");
        assert_eq!(table.len(), 0);
        assert_eq!(table.stats.current_entries.load(Ordering::Relaxed), 0);
        assert_eq!(table.stats.entries_created.load(Ordering::Relaxed), 0);
        assert!(table.ns_entry_counts.lock().is_empty());
    }

    #[test]
    fn existing_reply_queue_failure_preserves_transition_and_counters() {
        let table = ConntrackTable::new();
        let (local, remote) = endpoints();
        assert!(matches!(
            table.update_on_egress_transaction(
                42,
                IPPROTO_TCP,
                local,
                remote,
                40_002,
                443,
                &L4Meta::new(0x02, 0),
                2_000,
                || Ok::<(), QueueFault>(()),
            ),
            CtEgressResult::Committed(_)
        ));
        let (key, _) = FlowKey::from_packet(42, IPPROTO_TCP, local, remote, 40_002, 443);
        let before = table.lookup(&key).expect("seed transaction committed");

        assert!(matches!(
            table.update_on_egress_transaction(
                42,
                IPPROTO_TCP,
                remote,
                local,
                443,
                40_002,
                &L4Meta::new(0x12, 0),
                2_001,
                || Err(QueueFault::Full),
            ),
            CtEgressResult::QueueFailed(QueueFault::Full)
        ));

        let after = table.lookup(&key).expect("entry retained after QueueFull");
        assert_eq!(after.state, before.state);
        assert_eq!(after.last_seen_ms, before.last_seen_ms);
        assert_eq!(after.packets_orig, before.packets_orig);
        assert_eq!(after.packets_reply, before.packets_reply);
        assert_eq!(after.bytes_orig, before.bytes_orig);
        assert_eq!(after.bytes_reply, before.bytes_reply);
        assert_eq!(after.seen_reply, before.seen_reply);
        assert_eq!(table.stats.entries_created.load(Ordering::Relaxed), 1);
        assert_eq!(table.stats.current_entries.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn admission_rejection_never_invokes_device_queue() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let table = ConntrackTable::new();
        let (local, remote) = endpoints();
        for index in 0..CT_MAX_ENTRIES_PER_NS {
            let result = table.update_on_packet(
                43,
                IPPROTO_TCP,
                local,
                remote,
                20_000 + index as u16,
                443,
                &L4Meta::new(0x02, 0),
                3_000,
            );
            assert!(!result.resource_exhausted);
        }

        // A namespace at its share now replaces its own LRU flow, so
        // the admission rejection under test is a busy capacity permit (another
        // publication is preparing); it must still precede the device queue.
        let _permit = table.try_capacity_permit().expect("idle table");
        let queued = Cell::new(false);
        let outcome = table.update_on_egress_transaction(
            43,
            IPPROTO_TCP,
            local,
            remote,
            30_000,
            443,
            &L4Meta::new(0x02, 0),
            3_001,
            || {
                queued.set(true);
                Ok::<(), QueueFault>(())
            },
        );
        assert!(matches!(
            outcome,
            CtEgressResult::Rejected(CtUpdateResult {
                resource_exhausted: true,
                ..
            })
        ));
        assert!(!queued.get());
        assert_eq!(table.len(), CT_MAX_ENTRIES_PER_NS);
    }

    #[test]
    fn namespace_at_its_share_replaces_its_own_lru_flow() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let table = ConntrackTable::new();
        let (local, remote) = endpoints();
        let udp = L4Meta::new(0, 0);
        // Tenant 5 fills its share; its first flow is its oldest.
        for index in 0..CT_MAX_ENTRIES_PER_NS {
            let seen = if index == 0 { 2 } else { 3 };
            let port = 10_000 + index as u16;
            let result =
                table.update_on_packet(5, IPPROTO_UDP, local, remote, port, 53, &udp, seen);
            assert!(!result.resource_exhausted);
        }
        // Another tenant's flows are older still: a global LRU would pick them.
        for port in 20_000..20_008u16 {
            let result = table.update_on_packet(7, IPPROTO_UDP, local, remote, port, 53, &udp, 1);
            assert!(!result.resource_exhausted);
        }
        let total = table.len();
        assert!(total < CT_MAX_ENTRIES, "the global table still has room");
        let own_flow = |port| FlowKey::from_packet(5, IPPROTO_UDP, local, remote, port, 53).0;
        let other_untouched = || {
            (20_000..20_008u16).all(|port| {
                let key = FlowKey::from_packet(7, IPPROTO_UDP, local, remote, port, 53).0;
                table.lookup(&key).is_some()
            })
        };

        // Ingress: the new flow replaces the tenant's own oldest flow.
        let ingress = table.update_on_packet(5, IPPROTO_UDP, local, remote, 11_000, 53, &udp, 4);
        assert!(
            !ingress.resource_exhausted,
            "a namespace at its share was hard-dropped"
        );
        assert_eq!(table.len(), total);
        assert!(table.lookup(&own_flow(11_000)).is_some());
        assert!(table.lookup(&own_flow(10_000)).is_none());
        assert!(other_untouched());
        assert_eq!(table.flow_count_for_test(5), Some(CT_MAX_ENTRIES_PER_NS));
        assert_eq!(table.flow_count_for_test(7), Some(8));

        // Egress: the transactional path replaces an own flow the same way.
        let queued = Cell::new(false);
        let outcome = table.update_on_egress_transaction(
            5,
            IPPROTO_UDP,
            local,
            remote,
            12_000,
            53,
            &udp,
            5,
            || {
                queued.set(true);
                Ok::<(), QueueFault>(())
            },
        );
        assert!(matches!(outcome, CtEgressResult::Committed(_)));
        assert!(queued.get());
        assert_eq!(table.len(), total);
        assert!(table.lookup(&own_flow(12_000)).is_some());
        assert!(other_untouched());
        assert_eq!(table.flow_count_for_test(5), Some(CT_MAX_ENTRIES_PER_NS));
        assert_eq!(table.drain_ns(5), CT_MAX_ENTRIES_PER_NS);
        assert_eq!(table.drain_ns(7), 8);
    }

    /// Drive one UDP flow of `ns` (local `port` to remote port 53): its first
    /// packet at `t`, and with `stream` a reply at `t + 500` and one more packet
    /// at `t + CT_UDP_STREAM_MS`, which makes it a stream.
    fn udp_flow(table: &ConntrackTable, ns: u64, port: u16, t: u64, stream: bool) {
        let (local, remote) = endpoints();
        let udp = L4Meta::new(0, 0);
        let first = table.update_on_packet(ns, IPPROTO_UDP, local, remote, port, 53, &udp, t);
        assert!(!first.resource_exhausted);
        if stream {
            let reply =
                table.update_on_packet(ns, IPPROTO_UDP, remote, local, 53, port, &udp, t + 500);
            assert_eq!(reply.decision, CtDecision::Established);
            let next = t + CT_UDP_STREAM_MS;
            table.update_on_packet(ns, IPPROTO_UDP, local, remote, port, 53, &udp, next);
        }
    }

    #[test]
    fn udp_pressure_keeps_new_peer_admission_available() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let (_, remote) = endpoints();
        for (ns, limit) in [(5, CT_MAX_ENTRIES_PER_NS), (CT_ROOT_NS, CT_MAX_ENTRIES)] {
            let table = ConntrackTable::new();
            for index in 0..limit {
                udp_flow(&table, ns, 10000 + index as u16, 1000, true);
            }
            let other = Ipv4Addr::new(192, 0, 2, 77);
            let next = table.update_on_packet(
                ns,
                IPPROTO_TCP,
                other,
                remote,
                45000,
                443,
                &L4Meta::new(0x02, 0),
                5000,
            );
            assert!(!next.resource_exhausted);
            assert_eq!(next.decision, CtDecision::New);
            assert_eq!(table.len(), limit);
            table.drain_ns(ns);
            assert_eq!(table.len(), 0);
        }
    }

    fn establish_close_test_flow(table: &ConntrackTable, ns: u64, port: u16) -> FlowKey {
        let (local, remote) = endpoints();
        for (flags, now) in [(0x02, 1), (0x10, 3)] {
            assert!(matches!(
                table.update_on_egress_transaction(
                    ns,
                    IPPROTO_TCP,
                    local,
                    remote,
                    port,
                    443,
                    &L4Meta::new(flags, 0),
                    now,
                    || Ok::<(), QueueFault>(()),
                ),
                CtEgressResult::Committed(_)
            ));
            if flags == 0x02 {
                table.update_on_packet(
                    ns,
                    IPPROTO_TCP,
                    remote,
                    local,
                    443,
                    port,
                    &L4Meta::new(0x12, 0),
                    2,
                );
            }
        }
        let key = FlowKey::from_packet(ns, IPPROTO_TCP, local, remote, port, 443).0;
        assert_eq!(
            table.lookup(&key).unwrap().state,
            CtProtoState::Tcp(TcpCtState::Established)
        );
        key
    }

    #[test]
    fn graceful_close_releases_namespace_capacity_after_socket_confirmation() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let table = ConntrackTable::new();
        let (local, remote) = endpoints();
        for index in 0..CT_MAX_ENTRIES_PER_NS {
            let port = 20_000 + index as u16;
            let key = establish_close_test_flow(&table, 5, port);
            let token = table
                .tcp_close_token(&key)
                .expect("queued handshake identity");
            table.update_on_packet(
                5,
                IPPROTO_TCP,
                remote,
                local,
                443,
                port,
                &L4Meta::new(0x11, 0),
                4,
            );
            assert!(
                !table.lookup(&key).unwrap().replaceable(),
                "peer FIN alone is untrusted"
            );
            for (flags, now) in [(0x10, 5), (0x11, 6)] {
                assert!(matches!(
                    table.update_on_egress_transaction(
                        5,
                        IPPROTO_TCP,
                        local,
                        remote,
                        port,
                        443,
                        &L4Meta::new(flags, 0),
                        now,
                        || Ok::<(), QueueFault>(()),
                    ),
                    CtEgressResult::Committed(_)
                ));
            }
            table.update_on_packet(
                5,
                IPPROTO_TCP,
                remote,
                local,
                443,
                port,
                &L4Meta::new(0x10, 0),
                7,
            );
            assert!(
                !table.lookup(&key).unwrap().replaceable(),
                "half-close stays protected"
            );
            assert!(table.commit_tcp_close(&key, token));
            assert!(table.lookup(&key).unwrap().replaceable());
        }
        let next = table.update_on_packet(
            5,
            IPPROTO_TCP,
            remote,
            local,
            45_000,
            8080,
            &L4Meta::new(0x02, 0),
            8,
        );
        assert!(
            !next.resource_exhausted,
            "completed connections must release admission capacity"
        );
        assert_eq!(table.drain_ns(5), CT_MAX_ENTRIES_PER_NS);
    }

    #[test]
    fn graceful_close_token_rejects_tuple_reuse_and_survives_pending_rollback() {
        let table = ConntrackTable::new();
        let (local, remote) = endpoints();
        let key = establish_close_test_flow(&table, 5, 20_000);
        let stale = table.tcp_close_token(&key).unwrap();
        assert!(table.remove(&key));
        establish_close_test_flow(&table, 5, 20_000);
        let other = establish_close_test_flow(&table, 6, 20_000);
        assert!(!table.commit_tcp_close(&key, stale));
        assert!(!table.lookup(&key).unwrap().replaceable());
        assert!(!table.commit_tcp_close(&other, table.tcp_close_token(&key).unwrap()));
        let outcome = table.update_on_egress_transaction(
            5,
            IPPROTO_TCP,
            local,
            remote,
            20_000,
            443,
            &L4Meta::new(0x10, 0),
            4,
            || {
                // Egress can begin after ingress admission but before the
                // socket captures its close token. Its generation stays valid.
                let current = table.tcp_close_token(&key).unwrap();
                assert!(table.commit_tcp_close(&key, current));
                Err(QueueFault::Full)
            },
        );
        assert!(matches!(
            outcome,
            CtEgressResult::QueueFailed(QueueFault::Full)
        ));
        assert_eq!(
            table.lookup(&key).unwrap().state,
            CtProtoState::Tcp(TcpCtState::TimeWait)
        );
        assert!(!table.lookup(&other).unwrap().replaceable());
        assert_eq!(table.drain_ns(5), 1);
        assert_eq!(table.drain_ns(6), 1);
    }

    #[test]
    fn unvalidated_fin_preserves_established_timeout() {
        let table = ConntrackTable::new();
        let (local, remote) = endpoints();
        let key = FlowKey::from_packet(5, IPPROTO_TCP, local, remote, 1000, 80).0;
        table.update_on_packet(
            5,
            IPPROTO_TCP,
            local,
            remote,
            1000,
            80,
            &L4Meta::new(0x02, 0),
            1,
        );
        table.entries.read().get(&key).unwrap().lock().state =
            CtProtoState::Tcp(TcpCtState::Established);
        for (src, dst, sport, dport) in [(local, remote, 1000, 80), (remote, local, 80, 1000)] {
            let result = table.update_on_packet(
                5,
                IPPROTO_TCP,
                src,
                dst,
                sport,
                dport,
                &L4Meta::new(0x11, 0),
                10,
            );
            assert_eq!(result.state, CtProtoState::Tcp(TcpCtState::Established));
            assert_eq!(result.decision, CtDecision::Established);
        }
        // Past every closing timeout, normal traffic must still find the flow.
        let result = table.update_on_packet(
            5,
            IPPROTO_TCP,
            remote,
            local,
            80,
            1000,
            &L4Meta::new(0x10, 1),
            300_000,
        );
        assert_eq!(result.decision, CtDecision::Established);
        // Local teardown is transactional: queue failure must preserve it too.
        let fin = L4Meta::new(0x11, 0);
        let failed = table.update_on_egress_transaction(
            5,
            IPPROTO_TCP,
            local,
            remote,
            1000,
            80,
            &fin,
            300_001,
            || Err(QueueFault::Full),
        );
        assert!(matches!(
            failed,
            CtEgressResult::QueueFailed(QueueFault::Full)
        ));
        assert_eq!(
            table.lookup(&key).unwrap().state,
            CtProtoState::Tcp(TcpCtState::Established)
        );
        let sent = table.update_on_egress_transaction(
            5,
            IPPROTO_TCP,
            local,
            remote,
            1000,
            80,
            &fin,
            300_002,
            || Ok::<(), QueueFault>(()),
        );
        assert!(matches!(sent, CtEgressResult::Committed(_)));
        assert_eq!(
            table.lookup(&key).unwrap().state,
            CtProtoState::Tcp(TcpCtState::FinWait)
        );
        table.drain_ns(5);
    }

    #[test]
    fn udp_stream_replacement_rolls_back_on_queue_failure() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let table = ConntrackTable::new();
        let (local, remote) = endpoints();
        for index in 0..CT_MAX_ENTRIES_PER_NS {
            udp_flow(&table, 5, 10000 + index as u16, 1000, true);
        }
        let victim = FlowKey::from_packet(5, IPPROTO_UDP, local, remote, 10000, 53).0;
        let before = table.lookup(&victim).unwrap();
        let failed = table.update_on_egress_transaction(
            5,
            IPPROTO_UDP,
            local,
            remote,
            40000,
            53,
            &L4Meta::new(0, 0),
            5000,
            || Err(QueueFault::Full),
        );
        assert!(matches!(
            failed,
            CtEgressResult::QueueFailed(QueueFault::Full)
        ));
        let after = table.lookup(&victim).unwrap();
        assert_eq!(after.state, before.state);
        assert_eq!(after.last_seen_ms, before.last_seen_ms);
        assert_eq!(after.packets_orig, before.packets_orig);
        assert_eq!(table.len(), CT_MAX_ENTRIES_PER_NS);
        assert_eq!(table.flow_count_for_test(5), Some(CT_MAX_ENTRIES_PER_NS));
        table.drain_ns(5);
    }

    #[test]
    fn udp_fallback_never_evicts_established_tcp() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let table = ConntrackTable::new();
        let (local, remote) = endpoints();
        for index in 0..CT_MAX_ENTRIES_PER_NS {
            let port = 10000 + index as u16;
            let result = table.update_on_packet(
                5,
                IPPROTO_TCP,
                local,
                remote,
                port,
                80,
                &L4Meta::new(0x02, 0),
                1,
            );
            assert!(!result.resource_exhausted);
            let key = FlowKey::from_packet(5, IPPROTO_TCP, local, remote, port, 80).0;
            table.entries.read().get(&key).unwrap().lock().state =
                CtProtoState::Tcp(TcpCtState::Established);
        }
        let denied = table.update_on_packet(
            5,
            IPPROTO_UDP,
            remote,
            local,
            40000,
            53,
            &L4Meta::new(0, 0),
            5000,
        );
        assert!(denied.resource_exhausted);
        assert_eq!(table.drain_ns(5), CT_MAX_ENTRIES_PER_NS);
    }

    #[test]
    fn udp_streams_are_replaced_only_after_ordinary_flows() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let (local, remote) = endpoints();
        let udp = L4Meta::new(0, 0);
        let own_flow = |port| FlowKey::from_packet(5, IPPROTO_UDP, local, remote, port, 53).0;
        let entry = |state| ConntrackEntry::new(own_flow(1), state, 0, ConntrackDir::Original);
        for state in [
            TcpCtState::Established,
            TcpCtState::FinWait,
            TcpCtState::FinWait2,
            TcpCtState::CloseWait,
            TcpCtState::LastAck,
        ] {
            assert!(!entry(CtProtoState::Tcp(state)).replaceable());
        }
        for state in [
            TcpCtState::None,
            TcpCtState::SynSent,
            TcpCtState::SynRecv,
            TcpCtState::TimeWait,
            TcpCtState::Close,
        ] {
            assert!(entry(CtProtoState::Tcp(state)).replaceable());
        }
        assert!(entry(CtProtoState::Udp(UdpCtState::Unreplied)).replaceable());
        // A single request and answer stays replaceable; a stream does not.
        let mut answered = entry(CtProtoState::Udp(UdpCtState::Replied));
        answered.last_seen_ms = CT_UDP_STREAM_MS - 1;
        assert!(answered.replaceable());
        answered.last_seen_ms = CT_UDP_STREAM_MS;
        assert!(!answered.replaceable());
        assert!(entry(CtProtoState::Icmp(IcmpCtState::EchoReply)).replaceable());
        assert!(entry(CtProtoState::Other).replaceable());

        let table = ConntrackTable::new();
        let last = CT_MAX_ENTRIES_PER_NS - 1;
        // Tenant 5 fills its share with streams, then one answered request.
        for index in 0..last {
            udp_flow(&table, 5, 10_000 + index as u16, 1_000, true);
        }
        let answered = 10_000 + last as u16;
        udp_flow(&table, 5, answered, 3_100, false);
        let reply =
            table.update_on_packet(5, IPPROTO_UDP, remote, local, 53, answered, &udp, 3_200);
        assert_eq!(reply.decision, CtDecision::Established);
        let streams_untouched =
            || (0..last).all(|index| table.lookup(&own_flow(10_000 + index as u16)).is_some());

        // The answered request is replaced, although it is the newest flow.
        let ingress =
            table.update_on_packet(5, IPPROTO_UDP, local, remote, 11_000, 53, &udp, 3_300);
        assert!(!ingress.resource_exhausted);
        assert!(table.lookup(&own_flow(answered)).is_none());
        assert!(table.lookup(&own_flow(11_000)).is_some());
        assert!(streams_untouched());
        let reply = table.update_on_packet(5, IPPROTO_UDP, remote, local, 53, 11_000, &udp, 3_400);
        assert_eq!(reply.decision, CtDecision::Established);
        table.update_on_packet(5, IPPROTO_UDP, local, remote, 11_000, 53, &udp, 5_300);

        // With only UDP streams left, admission replaces the oldest stream.
        // The following egress transaction can replace the new ordinary flow.
        let ingress =
            table.update_on_packet(5, IPPROTO_UDP, local, remote, 11_001, 53, &udp, 5_400);
        assert!(!ingress.resource_exhausted);
        assert!(table.lookup(&own_flow(11_001)).is_some());
        assert!(table.lookup(&own_flow(10_000)).is_none());
        let queued = Cell::new(false);
        let outcome = table.update_on_egress_transaction(
            5,
            IPPROTO_UDP,
            local,
            remote,
            12_000,
            53,
            &udp,
            5_500,
            || {
                queued.set(true);
                Ok::<(), QueueFault>(())
            },
        );
        assert!(matches!(outcome, CtEgressResult::Committed(_)));
        assert!(queued.get());
        assert!((1..last).all(|index| table.lookup(&own_flow(10_000 + index as u16)).is_some()));
        assert!(table.lookup(&own_flow(11_000)).is_some());
        assert!(table.lookup(&own_flow(12_000)).is_some());
        assert_eq!(table.len(), CT_MAX_ENTRIES_PER_NS);
        assert_eq!(table.flow_count_for_test(5), Some(CT_MAX_ENTRIES_PER_NS));
        assert_eq!(table.drain_ns(5), CT_MAX_ENTRIES_PER_NS);
    }

    #[test]
    fn siblings_share_flow_capacity_and_return_it_on_drain() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let (local, remote) = endpoints();
        let udp = L4Meta::new(0, 0);
        // Model three sibling rows with a common host UID. A fourth
        // namespace of that owner is full while a different UID is admitted.
        let sibling = ConntrackTable::new();
        for i in 0..CT_MAX_ENTRIES_PER_NS {
            udp_flow(&sibling, 101 + (i % 3) as u64, 12_000 + i as u16, 1, false);
        }
        for (_, row) in sibling.ns_entry_counts.lock().iter_mut() {
            row.uid = 201;
        }
        let denied = sibling.update_on_packet(201, IPPROTO_UDP, local, remote, 12_300, 53, &udp, 2);
        assert!(denied.resource_exhausted);
        assert_eq!(sibling.len(), CT_MAX_ENTRIES_PER_NS);
        udp_flow(&sibling, 202, 12_301, 2, false);
        assert!(sibling.drain_ns(101) > 0);
        udp_flow(&sibling, 201, 12_302, 3, false);
    }

    #[test]
    fn res_4_root_keeps_its_reserve_and_tenants_borrow_only_its_surplus() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let table = ConntrackTable::new();
        let (local, remote) = endpoints();
        let udp = L4Meta::new(0, 0);
        let flow = |ns, port| FlowKey::from_packet(ns, IPPROTO_UDP, local, remote, port, 53).0;
        let count = |ns| table.flow_count_for_test(ns).unwrap_or(0);
        let tenant_room = CT_MAX_ENTRIES - CT_ROOT_RESERVE;
        // Tenants fill their combined limit with replaceable (unreplied) flows.
        let tenants = [61u64, 62, 63];
        assert_eq!(tenants.len() * CT_MAX_ENTRIES_PER_NS, tenant_room);
        let mut port = 20_000u16;
        for &ns in &tenants {
            for _ in 0..CT_MAX_ENTRIES_PER_NS {
                udp_flow(&table, ns, port, 1, false);
                port += 1;
            }
        }
        assert_eq!(table.len(), tenant_room);

        // A new tenant gets no slot from the tenants or from root's reserve.
        let refused = table.update_on_packet(70, IPPROTO_UDP, local, remote, 30_000, 53, &udp, 10);
        assert!(refused.resource_exhausted);
        assert_eq!(table.len(), tenant_room);
        assert_eq!(count(70), 0);
        // A tenant at its share still replaces its own oldest flow.
        let own = table.update_on_packet(61, IPPROTO_UDP, local, remote, 30_001, 53, &udp, 10);
        assert!(!own.resource_exhausted);
        assert!(table.lookup(&flow(61, 20_000)).is_none());
        assert_eq!(table.len(), tenant_room);

        // Root is not held to a per-namespace share: it fills the reserve.
        for index in 0..CT_ROOT_RESERVE {
            udp_flow(&table, CT_ROOT_NS, 40_000 + index as u16, 20, false);
        }
        assert_eq!(table.len(), CT_MAX_ENTRIES);
        assert_eq!(count(CT_ROOT_NS), CT_ROOT_RESERVE);
        // At the full table root replaces its own oldest flow, never a tenant's.
        let root =
            table.update_on_packet(CT_ROOT_NS, IPPROTO_UDP, local, remote, 41_000, 53, &udp, 30);
        assert!(!root.resource_exhausted);
        assert!(table.lookup(&flow(CT_ROOT_NS, 40_000)).is_none());
        assert_eq!(count(CT_ROOT_NS), CT_ROOT_RESERVE);
        for &ns in &tenants {
            assert_eq!(count(ns), CT_MAX_ENTRIES_PER_NS);
        }

        // With one tenant gone root grows past its reserve; that surplus is
        // what a tenant below its limits may borrow at the full table.
        let gone = tenants[tenants.len() - 1];
        assert_eq!(table.drain_ns(gone), CT_MAX_ENTRIES_PER_NS);
        for index in 0..CT_MAX_ENTRIES_PER_NS {
            udp_flow(&table, CT_ROOT_NS, 42_000 + index as u16, 40, false);
        }
        assert_eq!(table.len(), CT_MAX_ENTRIES);
        let root_before = count(CT_ROOT_NS);
        assert_eq!(root_before, CT_ROOT_RESERVE + CT_MAX_ENTRIES_PER_NS);
        let borrowed = table.update_on_packet(70, IPPROTO_UDP, local, remote, 30_002, 53, &udp, 50);
        assert!(!borrowed.resource_exhausted);
        assert_eq!(count(70), 1);
        assert_eq!(count(CT_ROOT_NS), root_before - 1);
        assert!(
            table.lookup(&flow(CT_ROOT_NS, 40_001)).is_none(),
            "root's oldest flow"
        );
        for &ns in &tenants[..tenants.len() - 1] {
            assert_eq!(count(ns), CT_MAX_ENTRIES_PER_NS);
        }

        for ns in tenants.into_iter().chain([70, CT_ROOT_NS]) {
            table.drain_ns(ns);
        }
        assert_eq!(table.len(), 0);
    }

    #[test]
    fn global_eviction_prefers_ordinary_flows_before_udp_streams() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let table = ConntrackTable::new();
        let (local, remote) = endpoints();
        let udp = L4Meta::new(0, 0);
        let flow = |ns, port| FlowKey::from_packet(ns, IPPROTO_UDP, local, remote, port, 53).0;
        // Two tenants fill their shares with streams; root fills the rest with
        // streams, except one unreplied flow, which is the newest in the table.
        let mut port = 20_000u16;
        for ns in [61u64, 62] {
            for _ in 0..CT_MAX_ENTRIES_PER_NS {
                udp_flow(&table, ns, port, 1_000, true);
                port += 1;
            }
        }
        let root_flows = CT_MAX_ENTRIES - 2 * CT_MAX_ENTRIES_PER_NS;
        let unreplied = port + 7;
        for _ in 0..root_flows {
            let stream = port != unreplied;
            udp_flow(
                &table,
                CT_ROOT_NS,
                port,
                if stream { 1_000 } else { 3_050 },
                stream,
            );
            port += 1;
        }
        assert_eq!(table.len(), CT_MAX_ENTRIES);
        let streams_untouched = || {
            (20_000..port).filter(|&p| p != unreplied).all(|p| {
                let ns = match (p - 20_000) / CT_MAX_ENTRIES_PER_NS as u16 {
                    0 => 61,
                    1 => 62,
                    _ => CT_ROOT_NS,
                };
                table.lookup(&flow(ns, p)).is_some()
            })
        };

        // A new tenant below its limits replaces the only replaceable flow of
        // root's surplus, not the older streams.
        let first = table.update_on_packet(70, IPPROTO_UDP, local, remote, 30_000, 53, &udp, 3_100);
        assert!(!first.resource_exhausted);
        assert!(table.lookup(&flow(CT_ROOT_NS, unreplied)).is_none());
        assert!(streams_untouched());
        assert_eq!(table.len(), CT_MAX_ENTRIES);
        assert_eq!(table.flow_count_for_test(CT_ROOT_NS), Some(root_flows - 1));

        // Once all flows are UDP streams, root's oldest stream is replaceable.
        // Other tenants still retain their own shares.
        let reply = table.update_on_packet(70, IPPROTO_UDP, remote, local, 53, 30_000, &udp, 3_200);
        assert_eq!(reply.decision, CtDecision::Established);
        table.update_on_packet(70, IPPROTO_UDP, local, remote, 30_000, 53, &udp, 5_100);
        let second =
            table.update_on_packet(71, IPPROTO_UDP, local, remote, 30_001, 53, &udp, 5_200);
        assert!(!second.resource_exhausted);
        let root = table.update_on_packet(
            CT_ROOT_NS,
            IPPROTO_UDP,
            local,
            remote,
            30_002,
            53,
            &udp,
            5_200,
        );
        assert!(!root.resource_exhausted);
        assert!(table.lookup(&flow(70, 30_000)).is_some());
        for ns in [61, 62] {
            assert_eq!(table.flow_count_for_test(ns), Some(CT_MAX_ENTRIES_PER_NS));
        }
        assert_eq!(table.len(), CT_MAX_ENTRIES);
        for ns in [61u64, 62, 70, 71, CT_ROOT_NS] {
            table.drain_ns(ns);
        }
        assert_eq!(table.len(), 0);
    }

    #[test]
    fn res_4_victims_prefer_flows_a_remote_peer_created() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let table = ConntrackTable::new();
        let (local, remote) = endpoints();
        let udp = L4Meta::new(0, 0);
        let flow = |ns, port| FlowKey::from_packet(ns, IPPROTO_UDP, local, remote, port, 53).0;
        let egress = |ns, port, t| {
            table.update_on_egress_transaction(
                ns,
                IPPROTO_UDP,
                local,
                remote,
                port,
                53,
                &udp,
                t,
                || Ok::<(), QueueFault>(()),
            )
        };
        // Tenant 5: two outbound queries (the oldest flows), then flows a
        // remote peer opened, up to the share.
        assert!(matches!(egress(5, 10_000, 1), CtEgressResult::Committed(_)));
        assert!(matches!(egress(5, 10_001, 1), CtEgressResult::Committed(_)));
        for index in 2..CT_MAX_ENTRIES_PER_NS {
            udp_flow(&table, 5, 10_000 + index as u16, 5, false);
        }
        assert!(table
            .lookup(&flow(5, 10_000))
            .is_some_and(|entry| entry.local_origin));
        assert!(table
            .lookup(&flow(5, 10_002))
            .is_some_and(|entry| !entry.local_origin));

        // A new remote flow replaces the oldest remote-created flow, although
        // the outbound queries are older.
        let first = table.update_on_packet(5, IPPROTO_UDP, local, remote, 11_000, 53, &udp, 6);
        assert!(!first.resource_exhausted);
        assert!(table.lookup(&flow(5, 10_002)).is_none());
        assert!(table.lookup(&flow(5, 10_000)).is_some());
        assert!(table.lookup(&flow(5, 10_001)).is_some());

        // Tenant 6 holds only its own outbound flows: they are replaced, oldest
        // first, rather than the namespace refusing every new flow.
        for index in 0..CT_MAX_ENTRIES_PER_NS {
            let t = if index == 0 { 1 } else { 2 };
            assert!(matches!(
                egress(6, 12_000 + index as u16, t),
                CtEgressResult::Committed(_)
            ));
        }
        let second = table.update_on_packet(6, IPPROTO_UDP, local, remote, 13_000, 53, &udp, 3);
        assert!(!second.resource_exhausted);
        assert!(table.lookup(&flow(6, 12_000)).is_none());
        assert_eq!(table.drain_ns(5), CT_MAX_ENTRIES_PER_NS);
        assert_eq!(table.drain_ns(6), CT_MAX_ENTRIES_PER_NS);
    }

    #[test]
    fn res_4_a_validated_or_local_reset_retires_an_established_flow() {
        let table = ConntrackTable::new();
        let (local, remote) = endpoints();
        let syn = L4Meta::new(0x02, 0);
        let tcp_flow = |port| FlowKey::from_packet(5, IPPROTO_TCP, local, remote, port, 443).0;
        let establish = |port| {
            let result = table.update_on_packet(5, IPPROTO_TCP, local, remote, port, 443, &syn, 1);
            assert!(!result.resource_exhausted);
            let entries = table.entries.read();
            entries.get(&tcp_flow(port)).expect("flow").lock().state =
                CtProtoState::Tcp(TcpCtState::Established);
        };
        let state = |port| table.lookup(&tcp_flow(port)).map(|entry| entry.state);
        let established = Some(CtProtoState::Tcp(TcpCtState::Established));
        let closed = Some(CtProtoState::Tcp(TcpCtState::Close));

        // An RST conntrack sees on ingress is not validated: ignored.
        establish(40_000);
        let rst = L4Meta::new(0x04, 0);
        table.update_on_packet(5, IPPROTO_TCP, remote, local, 443, 40_000, &rst, 2);
        assert_eq!(state(40_000), established);
        // The socket layer accepted it (RFC 5961): the flow closes.
        assert!(table.commit_tcp_ingress_reset(5, remote, local, 443, 40_000));
        assert_eq!(state(40_000), closed);
        assert!(table
            .lookup(&tcp_flow(40_000))
            .is_some_and(|entry| entry.replaceable()));
        // Unknown flows and other namespaces are untouched.
        assert!(!table.commit_tcp_ingress_reset(5, remote, local, 443, 40_009));
        establish(40_001);
        assert!(!table.commit_tcp_ingress_reset(6, remote, local, 443, 40_001));
        assert_eq!(state(40_001), established);

        // An RST this host sends closes the flow when it is queued.
        let outcome = table.update_on_egress_transaction(
            5,
            IPPROTO_TCP,
            local,
            remote,
            40_001,
            443,
            &rst,
            3,
            || Ok::<(), QueueFault>(()),
        );
        assert!(matches!(outcome, CtEgressResult::Committed(_)));
        assert_eq!(state(40_001), closed);
        // A failed queue leaves the established state in place.
        establish(40_002);
        let outcome = table.update_on_egress_transaction(
            5,
            IPPROTO_TCP,
            local,
            remote,
            40_002,
            443,
            &rst,
            4,
            || Err(QueueFault::Full),
        );
        assert!(matches!(
            outcome,
            CtEgressResult::QueueFailed(QueueFault::Full)
        ));
        assert_eq!(state(40_002), established);
        // A validated RST that lands while our own segment is queued wins over
        // that segment's commit.
        let ack = L4Meta::new(0x10, 0);
        let reset_in_flight = Cell::new(false);
        let outcome = table.update_on_egress_transaction(
            5,
            IPPROTO_TCP,
            local,
            remote,
            40_002,
            443,
            &ack,
            5,
            || {
                reset_in_flight.set(table.commit_tcp_ingress_reset(5, remote, local, 443, 40_002));
                Ok::<(), QueueFault>(())
            },
        );
        assert!(matches!(outcome, CtEgressResult::Committed(_)));
        assert!(reset_in_flight.get());
        assert_eq!(state(40_002), closed);
        // When the queued segment then fails, its rollback keeps the reset.
        establish(40_003);
        let outcome = table.update_on_egress_transaction(
            5,
            IPPROTO_TCP,
            local,
            remote,
            40_003,
            443,
            &ack,
            6,
            || {
                assert!(table.commit_tcp_ingress_reset(5, remote, local, 443, 40_003));
                Err(QueueFault::Full)
            },
        );
        assert!(matches!(
            outcome,
            CtEgressResult::QueueFailed(QueueFault::Full)
        ));
        assert_eq!(state(40_003), closed);
        assert_eq!(table.drain_ns(5), 4);
    }

    #[test]
    fn same_namespace_replacement_queue_failure_restores_the_victim() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let table = ConntrackTable::new();
        let (local, remote) = endpoints();
        let udp = L4Meta::new(0, 0);
        for index in 0..CT_MAX_ENTRIES_PER_NS {
            let seen = if index == 0 { 2 } else { 3 };
            let port = 10_000 + index as u16;
            let result =
                table.update_on_packet(5, IPPROTO_UDP, local, remote, port, 53, &udp, seen);
            assert!(!result.resource_exhausted);
        }
        let victim = FlowKey::from_packet(5, IPPROTO_UDP, local, remote, 10_000, 53).0;
        let requested = FlowKey::from_packet(5, IPPROTO_UDP, local, remote, 12_000, 53).0;
        let before = table.lookup(&victim).expect("victim present");

        let outcome = table.update_on_egress_transaction(
            5,
            IPPROTO_UDP,
            local,
            remote,
            12_000,
            53,
            &udp,
            4,
            || Err(QueueFault::Full),
        );
        assert!(matches!(
            outcome,
            CtEgressResult::QueueFailed(QueueFault::Full)
        ));
        let after = table
            .lookup(&victim)
            .expect("victim restored after QueueFull");
        assert_eq!(after.state, before.state);
        assert_eq!(after.last_seen_ms, before.last_seen_ms);
        assert_eq!(after.packets_orig, before.packets_orig);
        assert!(table.lookup(&requested).is_none());
        assert_eq!(table.len(), CT_MAX_ENTRIES_PER_NS);
        assert_eq!(table.flow_count_for_test(5), Some(CT_MAX_ENTRIES_PER_NS));
        // Model a registry that is no longer available after drain. The
        // cached UID differs from the synthetic namespace id on purpose.
        table.ns_entry_counts.lock().get_mut(&5).unwrap().uid = 45;
        let outcome = table.update_on_egress_transaction(
            5,
            IPPROTO_UDP,
            local,
            remote,
            12_001,
            53,
            &udp,
            5,
            || {
                assert_eq!(table.drain_ns(5), CT_MAX_ENTRIES_PER_NS - 1);
                Err(QueueFault::Full)
            },
        );
        assert!(matches!(
            outcome,
            CtEgressResult::QueueFailed(QueueFault::Full)
        ));
        let restored = table.ns_entry_counts.lock().get(&5).copied().unwrap();
        assert_eq!((restored.uid, restored.flows), (45, 1));
        assert!(table.lookup(&victim).is_some());
        assert_eq!(table.drain_ns(5), 1);
    }

    #[test]
    fn replacement_keeps_rollback_ownership_during_queue() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let table = ConntrackTable::new();
        let (local, remote) = endpoints();
        let udp = L4Meta::new(0, 0);
        for index in 0..CT_MAX_ENTRIES_PER_NS {
            let seen = if index == 0 { 2 } else { 3 };
            assert!(
                !table
                    .update_on_packet(
                        5,
                        IPPROTO_UDP,
                        local,
                        remote,
                        10_000 + index as u16,
                        53,
                        &udp,
                        seen
                    )
                    .resource_exhausted
            );
        }
        let victim = FlowKey::from_packet(5, IPPROTO_UDP, local, remote, 10_000, 53).0;
        let requested = FlowKey::from_packet(5, IPPROTO_UDP, local, remote, 12_000, 53).0;
        let before = table.lookup(&victim).expect("victim present");
        let competing_creation_rejected = Cell::new(false);
        let outcome = table.update_on_egress_transaction(
            5,
            IPPROTO_UDP,
            local,
            remote,
            12_000,
            53,
            &udp,
            4,
            || {
                // Model a packet on another CPU recreating the detached victim
                // while the new entry's send has not yet committed.
                competing_creation_rejected.set(
                    table
                        .update_on_packet(5, IPPROTO_UDP, local, remote, 10_000, 53, &udp, 5)
                        .resource_exhausted,
                );
                Err(QueueFault::Full)
            },
        );
        assert!(
            matches!(outcome, CtEgressResult::QueueFailed(QueueFault::Full)),
            "{outcome:?}"
        );
        assert!(competing_creation_rejected.get());
        let after = table.lookup(&victim).expect("original victim restored");
        assert_eq!(after.last_seen_ms, before.last_seen_ms);
        assert_eq!(after.packets_orig, before.packets_orig);
        assert!(table.lookup(&requested).is_none());
        assert_eq!(table.entries.read().len(), CT_MAX_ENTRIES_PER_NS);
        assert_eq!(table.len(), CT_MAX_ENTRIES_PER_NS);
        assert_eq!(table.flow_count_for_test(5), Some(CT_MAX_ENTRIES_PER_NS));
        assert!(!table.capacity_preparing.load(Ordering::Acquire));
        // The permit is released after settlement, so the next creator can
        // replace an entry normally instead of permanently losing admission.
        assert!(
            !table
                .update_on_packet(5, IPPROTO_UDP, local, remote, 13_000, 53, &udp, 6)
                .resource_exhausted
        );
        let committed = table.update_on_egress_transaction(
            5,
            IPPROTO_UDP,
            local,
            remote,
            14_000,
            53,
            &udp,
            7,
            || {
                // Keeping the creation permit must not serialize an existing
                // flow's independent egress, even when it re-enters this table.
                assert!(matches!(
                    table.update_on_egress_transaction(
                        5,
                        IPPROTO_UDP,
                        local,
                        remote,
                        13_000,
                        53,
                        &udp,
                        8,
                        || Ok::<(), QueueFault>(()),
                    ),
                    CtEgressResult::Committed(_)
                ));
                assert!(
                    table
                        .update_on_packet(5, IPPROTO_UDP, local, remote, 15_000, 53, &udp, 8,)
                        .resource_exhausted
                );
                Ok::<(), QueueFault>(())
            },
        );
        assert!(matches!(committed, CtEgressResult::Committed(_)));
        assert_eq!(table.entries.read().len(), CT_MAX_ENTRIES_PER_NS);
        assert_eq!(table.len(), CT_MAX_ENTRIES_PER_NS);
        assert_eq!(table.flow_count_for_test(5), Some(CT_MAX_ENTRIES_PER_NS));
        assert!(!table.capacity_preparing.load(Ordering::Acquire));
        assert_eq!(table.drain_ns(5), CT_MAX_ENTRIES_PER_NS);
    }

    #[test]
    fn replacement_publication_failure_restores_victim_and_namespace_charge() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let table = ConntrackTable::new();
        let (local, remote) = endpoints();

        // Fill the bounded global table: two tenants at their shares and root
        // with the rest, keeping root's first entry old enough to be the
        // deterministic victim (R192-RES-4: a tenant below its limits borrows
        // root's surplus).  The requester namespace is intentionally absent,
        // so publication needs both a victim replacement and a new
        // namespace-count row.
        let namespaces = [51u64, 52, CT_ROOT_NS];
        let root_flows = CT_MAX_ENTRIES - 2 * CT_MAX_ENTRIES_PER_NS;
        let mut port = 30_000u16;
        for ns_id in namespaces {
            let flows = if ns_id == CT_ROOT_NS {
                root_flows
            } else {
                CT_MAX_ENTRIES_PER_NS
            };
            for entry_index in 0..flows {
                let timestamp = if ns_id == CT_ROOT_NS && entry_index == 0 {
                    1
                } else {
                    2
                };
                let result = table.update_on_packet(
                    ns_id,
                    IPPROTO_UDP,
                    local,
                    remote,
                    port,
                    53,
                    &L4Meta::new(0, 0),
                    timestamp,
                );
                assert!(!result.resource_exhausted);
                port = port.wrapping_add(1);
            }
        }
        assert_eq!(table.len(), CT_MAX_ENTRIES);

        let victim_port = 30_000 + 2 * CT_MAX_ENTRIES_PER_NS as u16;
        let victim_key =
            FlowKey::from_packet(CT_ROOT_NS, IPPROTO_UDP, local, remote, victim_port, 53).0;
        assert!(table.lookup(&victim_key).is_some());
        table.fail_next_ns_publication_for_test();

        let outcome = table.update_on_egress_transaction(
            99,
            IPPROTO_UDP,
            local,
            remote,
            40_000,
            53,
            &L4Meta::new(0, 0),
            3,
            || Ok::<(), QueueFault>(()),
        );
        assert!(matches!(
            outcome,
            CtEgressResult::Rejected(CtUpdateResult {
                resource_exhausted: true,
                ..
            })
        ));

        let requester_key = FlowKey::from_packet(99, IPPROTO_UDP, local, remote, 40_000, 53).0;
        assert_eq!(table.len(), CT_MAX_ENTRIES);
        assert!(table.lookup(&requester_key).is_none());
        assert!(
            table.lookup(&victim_key).is_some(),
            "failed namespace publication must restore the detached LRU victim"
        );
        assert_eq!(
            table.flow_count_for_test(CT_ROOT_NS),
            Some(root_flows),
            "victim namespace charge must be restored exactly"
        );
        assert!(
            table.ns_entry_counts.lock().get(&99).is_none(),
            "requester namespace row must not survive a failed publication"
        );

        // The same replacement failing at the device queue restores the victim
        // and both namespace rows as well.
        let outcome = table.update_on_egress_transaction(
            99,
            IPPROTO_UDP,
            local,
            remote,
            40_000,
            53,
            &L4Meta::new(0, 0),
            4,
            || Err(QueueFault::Full),
        );
        assert!(matches!(
            outcome,
            CtEgressResult::QueueFailed(QueueFault::Full)
        ));
        assert_eq!(table.len(), CT_MAX_ENTRIES);
        assert!(table.lookup(&requester_key).is_none());
        assert!(table.lookup(&victim_key).is_some());
        assert_eq!(table.flow_count_for_test(CT_ROOT_NS), Some(root_flows));
        assert!(table.ns_entry_counts.lock().get(&99).is_none());

        assert_eq!(table.drain_ns(51), CT_MAX_ENTRIES_PER_NS);
        assert_eq!(table.drain_ns(52), CT_MAX_ENTRIES_PER_NS);
        assert_eq!(table.drain_ns(CT_ROOT_NS), root_flows);
    }

    #[test]
    fn icmp_error_requires_live_embedded_flow_and_unsolicited_is_invalid() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns_id = 91_880u64;
        let _ = ct_drain_ns(ns_id);

        let local = Ipv4Addr([10, 88, 0, 1]);
        let remote = Ipv4Addr([10, 88, 0, 2]);
        let router = Ipv4Addr([10, 88, 0, 254]);

        // Unsolicited ICMP Dest Unreachable with empty payload -> Invalid (not Related).
        let unsol = ct_process_icmp_with_payload(ns_id, router, local, 3, 4, 0, &[], 8, 1000);
        assert_eq!(unsol.decision, CtDecision::Invalid);

        // Build an embedded IPv4 + UDP header quoting local:50000 -> remote:443.
        let mut embedded = [0u8; 28];
        embedded[0] = 0x45;
        embedded[9] = IPPROTO_UDP;
        embedded[12..16].copy_from_slice(&local.0);
        embedded[16..20].copy_from_slice(&remote.0);
        embedded[20..22].copy_from_slice(&50_000u16.to_be_bytes());
        embedded[22..24].copy_from_slice(&443u16.to_be_bytes());

        // No live flow yet -> Invalid.
        let unmatched =
            ct_process_icmp_with_payload(ns_id, router, local, 3, 4, 0, &embedded, 36, 1000);
        assert_eq!(unmatched.decision, CtDecision::Invalid);

        // Seed live UDP flow in `ns_id` -> matching ICMPv4 error classifies Related.
        let res = conntrack_table().update_on_packet(
            ns_id,
            IPPROTO_UDP,
            local,
            remote,
            50_000,
            443,
            &L4Meta::new(0, 16),
            1000,
        );
        assert_eq!(res.decision, CtDecision::New);
        let matched =
            ct_process_icmp_with_payload(ns_id, router, local, 3, 4, 0, &embedded, 36, 1050);
        assert_eq!(matched.decision, CtDecision::Related);

        // Wrong outer destination (spoofed target) -> Invalid.
        let spoofed_dst = ct_process_icmp_with_payload(
            ns_id,
            router,
            Ipv4Addr([10, 88, 0, 99]),
            3,
            4,
            0,
            &embedded,
            36,
            1050,
        );
        assert_eq!(spoofed_dst.decision, CtDecision::Invalid);

        // Expired flow -> Invalid.
        let expired = ct_process_icmp_with_payload(
            ns_id,
            router,
            local,
            3,
            4,
            0,
            &embedded,
            36,
            1000 + CT_UDP_TIMEOUT_UNREPLIED_MS + 10,
        );
        assert_eq!(expired.decision, CtDecision::Invalid);

        let _ = ct_drain_ns(ns_id);
    }

    #[test]
    fn conntrack_sweep_rotates_cursor_and_drain_ns_single_pass_is_exact() {
        let table = ConntrackTable::new();
        let ns_live = 710_001u64;
        let ns_exp = 710_002u64;
        let dst = Ipv4Addr([10, 99, 0, 2]);
        let src = Ipv4Addr([10, 99, 0, 1]);

        // Populate live flows in ns_live (smaller FlowKey prefix) and expired
        // flows in ns_exp (larger FlowKey suffix).
        for port in 10_000..10_008u16 {
            let r = table.update_on_packet(
                ns_live,
                IPPROTO_UDP,
                src,
                dst,
                port,
                53,
                &L4Meta::new(0, 8),
                50_000,
            );
            assert_eq!(r.decision, CtDecision::New);
        }
        for port in 20_000..20_006u16 {
            let r = table.update_on_packet(
                ns_exp,
                IPPROTO_UDP,
                src,
                dst,
                port,
                53,
                &L4Meta::new(0, 8),
                1_000,
            );
            assert_eq!(r.decision, CtDecision::New);
        }
        assert_eq!(table.len(), 14);

        // Budgeted sweep at t=50_000 + 10 expires ns_exp flows in 3 bounded slices
        // of 2 while advancing `sweep_cursor` past the live prefix.
        let now = 1_000 + CT_UDP_TIMEOUT_UNREPLIED_MS + 100;
        assert_eq!(table.sweep(now, 2), 2);
        assert!(table.sweep_cursor.lock().is_some());
        assert_eq!(table.sweep(now, 2), 2);
        assert!(table.sweep_cursor.lock().is_some());
        assert_eq!(table.sweep(now, 2), 2);
        assert_eq!(table.sweep(now, 2), 0);
        assert!(table.sweep_cursor.lock().is_none());
        assert_eq!(table.len(), 8);

        // Single-pass `drain_ns` must remove all 8 ns_live flows and keep counts exact.
        assert_eq!(table.drain_ns(ns_live), 8);
        assert_eq!(table.len(), 0);
        assert!(table.ns_entry_counts.lock().get(&ns_live).is_none());
    }

    #[test]
    fn egress_established_flow_allows_concurrent_reply_ingress_and_second_egress() {
        let table = ConntrackTable::new();
        let ns = 0u64;
        let src = Ipv4Addr::new(10, 0, 2, 15);
        let dst = Ipv4Addr::new(10, 0, 2, 2);

        // 1. Establish a TCP flow (SYN -> SYN-ACK -> ACK).
        let syn = L4Meta::new(0x02, 0);
        let syn_ack = L4Meta::new(0x12, 0);
        let ack = L4Meta::new(0x10, 0);
        let data = L4Meta::new(0x10, 64);

        let r1 = table.update_on_egress_transaction_with_commit(
            ns,
            IPPROTO_TCP,
            src,
            dst,
            40000,
            443,
            &syn,
            1_000,
            || Ok::<(), ()>(()),
            || true,
        );
        assert!(matches!(r1, CtEgressResult::Committed(u) if u.decision == CtDecision::New));
        let r2 = table.update_on_packet(ns, IPPROTO_TCP, dst, src, 443, 40000, &syn_ack, 1_010);
        assert_eq!(r2.decision, CtDecision::Related);
        let r3 = table.update_on_egress_transaction_with_commit(
            ns,
            IPPROTO_TCP,
            src,
            dst,
            40000,
            443,
            &ack,
            1_020,
            || Ok::<(), ()>(()),
            || true,
        );
        assert!(
            matches!(r3, CtEgressResult::Committed(u) if u.decision == CtDecision::Established)
        );

        let (key, _) = FlowKey::from_packet(ns, IPPROTO_TCP, src, dst, 40000, 443);

        // Concurrent reply ingress + second egress + policy lookup during queue()
        // must all observe Established instead of spurious Invalid.
        let outer = table.update_on_egress_transaction_with_commit(
            ns,
            IPPROTO_TCP,
            src,
            dst,
            40000,
            443,
            &data,
            1_050,
            || {
                let looked = table
                    .lookup(&key)
                    .expect("policy lookup must see established flow");
                assert_eq!(looked.state, CtProtoState::Tcp(TcpCtState::Established));

                let reply =
                    table.update_on_packet(ns, IPPROTO_TCP, dst, src, 443, 40000, &data, 1_051);
                assert_eq!(reply.decision, CtDecision::Established);

                let nested_egress = table.update_on_egress_transaction_with_commit(
                    ns,
                    IPPROTO_TCP,
                    src,
                    dst,
                    40000,
                    443,
                    &data,
                    1_052,
                    || Ok::<(), ()>(()),
                    || true,
                );
                assert!(matches!(
                    nested_egress,
                    CtEgressResult::Committed(u) if u.decision == CtDecision::Established
                ));
                Ok::<(), ()>(())
            },
            || true,
        );
        assert!(matches!(
            outer,
            CtEgressResult::Committed(u) if u.decision == CtDecision::Established
        ));

        // 2. Establish a UDP flow and verify concurrent egress + reply ingress succeed.
        let udp_pkt = L4Meta::new(0, 32);
        let u1 = table.update_on_egress_transaction_with_commit(
            ns,
            IPPROTO_UDP,
            src,
            dst,
            50000,
            53,
            &udp_pkt,
            2_000,
            || Ok::<(), ()>(()),
            || true,
        );
        assert!(matches!(u1, CtEgressResult::Committed(u) if u.decision == CtDecision::New));
        let u2 = table.update_on_packet(ns, IPPROTO_UDP, dst, src, 53, 50000, &udp_pkt, 2_010);
        assert_eq!(u2.decision, CtDecision::Established);

        let udp_outer = table.update_on_egress_transaction_with_commit(
            ns,
            IPPROTO_UDP,
            src,
            dst,
            50000,
            53,
            &udp_pkt,
            2_020,
            || {
                let udp_inner = table.update_on_egress_transaction_with_commit(
                    ns,
                    IPPROTO_UDP,
                    src,
                    dst,
                    50000,
                    53,
                    &udp_pkt,
                    2_021,
                    || Ok::<(), ()>(()),
                    || true,
                );
                assert!(matches!(
                    udp_inner,
                    CtEgressResult::Committed(u) if u.decision == CtDecision::Established
                ));
                let udp_reply =
                    table.update_on_packet(ns, IPPROTO_UDP, dst, src, 53, 50000, &udp_pkt, 2_022);
                assert_eq!(udp_reply.decision, CtDecision::Established);
                Ok::<(), ()>(())
            },
            || true,
        );
        assert!(matches!(
            udp_outer,
            CtEgressResult::Committed(u) if u.decision == CtDecision::Established
        ));
    }

    #[test]
    fn egress_state_changing_flow_preserves_ingress_and_creating_flow_fails_closed() {
        let table = ConntrackTable::new();
        let ns = 0u64;
        let src = Ipv4Addr::new(10, 0, 2, 16);
        let dst = Ipv4Addr::new(10, 0, 2, 3);
        let syn = L4Meta::new(0x02, 0);
        let syn_ack = L4Meta::new(0x12, 0);
        let ack = L4Meta::new(0x10, 0);
        let fin_ack = L4Meta::new(0x11, 0);

        let (key, _) = FlowKey::from_packet(ns, IPPROTO_TCP, src, dst, 41000, 80);

        // 1. While the creating SYN is pending in queue(), lookup() and ingress
        // MUST still fail closed (no committed state exists yet), and a second
        // concurrent egress reports Contended rather than Invalid.
        let create_res = table.update_on_egress_transaction_with_commit(
            ns,
            IPPROTO_TCP,
            src,
            dst,
            41000,
            80,
            &syn,
            1_000,
            || {
                assert!(table.lookup(&key).is_none());
                let racing_in =
                    table.update_on_packet(ns, IPPROTO_TCP, dst, src, 80, 41000, &syn_ack, 1_001);
                assert_eq!(racing_in.decision, CtDecision::Invalid);
                let racing_out = table.update_on_egress_transaction_with_commit(
                    ns,
                    IPPROTO_TCP,
                    src,
                    dst,
                    41000,
                    80,
                    &syn,
                    1_002,
                    || Ok::<(), ()>(()),
                    || true,
                );
                assert!(matches!(racing_out, CtEgressResult::Contended));
                Ok::<(), ()>(())
            },
            || true,
        );
        assert!(
            matches!(create_res, CtEgressResult::Committed(u) if u.decision == CtDecision::New)
        );

        // Finish handshake to Established.
        assert_eq!(
            table
                .update_on_packet(ns, IPPROTO_TCP, dst, src, 80, 41000, &syn_ack, 1_010)
                .decision,
            CtDecision::Related
        );
        assert!(matches!(
            table.update_on_egress_transaction_with_commit(
                ns,
                IPPROTO_TCP,
                src,
                dst,
                41000,
                80,
                &ack,
                1_020,
                || Ok::<(), ()>(()),
                || true,
            ),
            CtEgressResult::Committed(u) if u.decision == CtDecision::Established
        ));

        // 2. Send a state-changing FIN (Established -> FinWait): while queued,
        // lookup() still exposes committed Established and concurrent reply
        // ingress succeeds instead of returning Invalid.
        let fin_res = table.update_on_egress_transaction_with_commit(
            ns,
            IPPROTO_TCP,
            src,
            dst,
            41000,
            80,
            &fin_ack,
            1_030,
            || {
                let looked = table
                    .lookup(&key)
                    .expect("existing flow with pending state change must stay visible");
                assert_eq!(looked.state, CtProtoState::Tcp(TcpCtState::Established));
                let reply_ack =
                    table.update_on_packet(ns, IPPROTO_TCP, dst, src, 80, 41000, &ack, 1_031);
                assert_eq!(reply_ack.decision, CtDecision::Established);
                let racing_fin = table.update_on_egress_transaction_with_commit(
                    ns,
                    IPPROTO_TCP,
                    src,
                    dst,
                    41000,
                    80,
                    &fin_ack,
                    1_032,
                    || Ok::<(), ()>(()),
                    || true,
                );
                assert!(matches!(racing_fin, CtEgressResult::Contended));
                Ok::<(), ()>(())
            },
            || true,
        );
        assert!(matches!(
            fin_res,
            CtEgressResult::Committed(u) if u.state == CtProtoState::Tcp(TcpCtState::FinWait)
        ));
    }
}
