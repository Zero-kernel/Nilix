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

use core::num::NonZeroU64;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use mm::HeapClass;
use spin::{Mutex, Once, RwLock};

use crate::admitted::{
    AdmittedAllocError, AdmittedMap, AdmittedVec, CapacityPlan, PreparedAdmittedMapCapacity,
    PreparedAdmittedVecCapacity, RetiredAdmittedMapCapacity, RetiredAdmittedVecCapacity,
};
use crate::ipv4::Ipv4Addr;

static NEXT_EGRESS_TOKEN: AtomicU64 = AtomicU64::new(1);
static NEXT_FLOW_INCARNATION: AtomicU64 = AtomicU64::new(1);

fn alloc_egress_token() -> Option<u64> {
    NEXT_EGRESS_TOKEN
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
            current.checked_add(1)
        })
        .ok()
        .filter(|&token| token != 0)
}

fn alloc_flow_incarnation() -> Option<NonZeroU64> {
    NEXT_FLOW_INCARNATION
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
            current.checked_add(1)
        })
        .ok()
        .and_then(NonZeroU64::new)
}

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
pub(crate) struct TcpCloseToken(NonZeroU64);

#[derive(Debug, Clone, Copy)]
struct PendingEgress {
    token: u64,
    /// `true` iff this transaction is creating a brand-new (or replacing an
    /// expired) flow that has no committed state yet; `false` when modifying
    /// an existing committed flow.
    creating: bool,
    /// Immutable proposed protocol state computed at reservation time.
    new_state: CtProtoState,
    decision: CtDecision,
    state_dir: ConntrackDir,
    l4: L4Meta,
    now_ms: u64,
    /// Immutable proposed handshake evidence computed at reservation time.
    tcp_handshake: TcpLocalHandshake,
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
    /// Detached victim key reserved against concurrent re-creation while
    /// `queue()` runs outside `capacity_permit` (`net-tcp-stack-9`).
    detached_victim_key: Option<FlowKey>,
    /// Victim namespace whose `ns_entry_counts` row is pinned (`rollback_pins`)
    /// across `queue()` so cross-namespace rollback cannot lose its row slot.
    pinned_victim_ns: Option<u64>,
}

/// Atomic observation captured during a single conntrack ingress lookup or
/// update so reply-policy construction never performs a second racy tuple
/// lookup (R5-A4 / B5-3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CtIngressObservation {
    /// Admitted against a committed flow incarnation.
    Committed(NonZeroU64),
    /// An entry occupied this 5-tuple during classification (either an
    /// unresolved creating reservation or a flow that rejected the packet as
    /// `Invalid`); exposes no committed handshake authority, while binding any
    /// generated firewall/socket RST strictly to this exact incarnation.
    ObservedNonAdmitted(NonZeroU64),
    /// No flow occupied this 5-tuple during classification.
    Absent,
}

impl CtIngressObservation {
    #[inline]
    pub(crate) fn committed_incarnation(self) -> Option<NonZeroU64> {
        match self {
            Self::Committed(incarnation) => Some(incarnation),
            Self::ObservedNonAdmitted(_) | Self::Absent => None,
        }
    }

    #[inline]
    pub(crate) fn reply_pin_incarnation(self) -> Option<NonZeroU64> {
        match self {
            Self::Committed(incarnation) | Self::ObservedNonAdmitted(incarnation) => {
                Some(incarnation)
            }
            Self::Absent => None,
        }
    }
}

/// Binding mode connecting TCP ingress classification to delayed socket
/// confirmations (handshake completion and validated RST).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CtIngressBinding {
    /// Production ingress path bound to the exact conntrack incarnation
    /// observed during packet classification. `None` means no committed flow
    /// was observed, so tracked confirmation must fail closed and never fall
    /// back to tuple-only mutation.
    Tracked(Option<NonZeroU64>),
    /// Direct socket-layer unit tests that exercise TCP state transitions
    /// without running the stack's conntrack ingress path.
    UnboundForTest,
}

/// RAII pin holding an entry's `pending_handshake_commit` reference across
/// lock-free passive socket publication (e.g. SYN-cookie child acceptance).
///
/// While live, structural removal, LRU eviction, sweep, drain, and expiry
/// replacement cannot discard this flow incarnation. Calling [`Self::commit`]
/// publishes `Established + Complete` and releases the pin atomically;
/// dropping without committing releases the pin cleanly.
pub(crate) struct TcpIngressHandshakePin<'a> {
    table: &'a ConntrackTable,
    key: FlowKey,
    incarnation: NonZeroU64,
    armed: bool,
}

impl TcpIngressHandshakePin<'_> {
    /// Atomically commit the passive handshake for this pinned incarnation and
    /// release the structural pin. Fails closed if a validated ingress reset
    /// or namespace teardown arrived while the pin was held, settling any
    /// deferred close/drain immediately after releasing locks.
    pub(crate) fn commit(mut self) -> bool {
        self.armed = false;
        let (committed, should_drain) = {
            let entries = self.table.entries.read();
            let Some(entry_lock) = entries.get(&self.key) else {
                return false;
            };
            let mut entry = entry_lock.lock();
            if entry.incarnation != self.incarnation {
                return false;
            }
            entry.pending_handshake_commit = false;
            let had_reset = core::mem::take(&mut entry.pending_ingress_reset);
            let drained = entry.pending_drain;
            if had_reset {
                entry.state = CtProtoState::Tcp(TcpCtState::Close);
                self.table.note_possible_demotion(&entry);
            }
            let should_drain = drained && !entry.is_eviction_pinned();
            if had_reset || drained {
                (false, should_drain)
            } else if ConntrackTable::entry_handshake_commit_eligible(
                &entry,
                Some(self.incarnation),
            ) {
                entry.state = CtProtoState::Tcp(TcpCtState::Established);
                entry.tcp_local_handshake = TcpLocalHandshake::Complete;
                (true, false)
            } else {
                self.table.note_possible_demotion(&entry);
                (false, should_drain)
            }
        };
        if should_drain {
            self.table
                .reclaim_deferred_drained_entry(&self.key, self.incarnation);
        }
        committed
    }
}

impl Drop for TcpIngressHandshakePin<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let should_drain = {
            let entries = self.table.entries.read();
            if let Some(entry_lock) = entries.get(&self.key) {
                let mut entry = entry_lock.lock();
                if entry.incarnation == self.incarnation {
                    entry.pending_handshake_commit = false;
                    if core::mem::take(&mut entry.pending_ingress_reset) {
                        entry.state = CtProtoState::Tcp(TcpCtState::Close);
                    }
                    self.table.note_possible_demotion(&entry);
                    entry.pending_drain && !entry.is_eviction_pinned()
                } else {
                    false
                }
            } else {
                false
            }
        };
        if should_drain {
            self.table
                .reclaim_deferred_drained_entry(&self.key, self.incarnation);
        }
    }
}

/// RAII pin holding `deferred_sim_open_pins` on a tracked simultaneous-open
/// conntrack entry while crossing SYN-ACK evidence is staged on `TcpSocketState`
/// or across the local SYN-ACK TX-finalization-to-socket-commit handoff
/// (`R6-A1` / `R7-A1` / `R7-A4` / `B7-2`).
///
/// Bound directly to its originating [`ConntrackTable`] (matching
/// [`TcpIngressHandshakePin`] and [`SteadyEgressPin`]). Prevents temporary
/// LRU/expiry victim detachment while still permitting explicit `remove()` and
/// deferred `drain_ns()` (reclaimed automatically when this pin drops).
pub(crate) struct DeferredSimOpenCtPin<'a> {
    table: &'a ConntrackTable,
    key: FlowKey,
    incarnation: NonZeroU64,
}

impl Drop for DeferredSimOpenCtPin<'_> {
    fn drop(&mut self) {
        let should_drain = {
            let entries = self.table.entries.read();
            if let Some(entry_lock) = entries.get(&self.key) {
                let mut entry = entry_lock.lock();
                if entry.incarnation == self.incarnation {
                    entry.deferred_sim_open_pins = entry.deferred_sim_open_pins.saturating_sub(1);
                    self.table.note_possible_demotion(&entry);
                    entry.pending_drain && !entry.is_eviction_pinned()
                } else {
                    false
                }
            } else {
                false
            }
        };
        if should_drain {
            self.table
                .reclaim_deferred_drained_entry(&self.key, self.incarnation);
        }
    }
}

/// RAII pin holding an entry's `in_flight_egress` count across the unlocked
/// steady-state `queue()` callback so competing creations cannot temporarily
/// detach the entry as a rollback victim and lose its accounting/timestamp.
struct SteadyEgressPin<'a> {
    table: &'a ConntrackTable,
    key: FlowKey,
    incarnation: NonZeroU64,
    armed: bool,
}

impl Drop for SteadyEgressPin<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let drain_target = {
            let entries = self.table.entries.read();
            if let Some(entry_lock) = entries.get(&self.key) {
                let mut entry = entry_lock.lock();
                if entry.incarnation == self.incarnation {
                    entry.in_flight_egress = entry.in_flight_egress.saturating_sub(1);
                    self.table.note_possible_demotion(&entry);
                    if entry.pending_drain && !entry.is_eviction_pinned() {
                        Some(entry.incarnation)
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
        if let Some(incarnation) = drain_target {
            self.table
                .reclaim_deferred_drained_entry(&self.key, incarnation);
        }
    }
}

struct SteadyEgress<'a> {
    pin: SteadyEgressPin<'a>,
    state_dir: ConntrackDir,
    decision: CtDecision,
    expected_state: CtProtoState,
}

enum ExistingEgressPlan<'a> {
    Steady(SteadyEgress<'a>),
    Reserved(EgressReservation),
    Contended,
    Rejected(CtUpdateResult),
    NeedsCapacity,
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
}

/// Eviction tier ordering for [`EvictKey`]: ordinary replaceable flows first,
/// assured UDP streams second, protected flows (e.g. established TCP) third,
/// and pinned/draining flows last so victim search skips pinned prefixes in
/// O(log N) after the first lazy promotion.
const EVICT_TIER_REPLACEABLE: u8 = 0;
const EVICT_TIER_UDP_STREAM: u8 = 1;
const EVICT_TIER_PROTECTED: u8 = 2;
const EVICT_TIER_PINNED: u8 = 3;

/// Sentinel index for empty links in [`EvictIndex`].
const EVICT_NONE: u32 = u32::MAX;

/// Number of lock-free per-namespace demotion slots before falling back to
/// overflow protected-tier resync.
const CT_DEMOTED_NS_SLOTS: usize = 32;

/// Bounded per-batch row limit for [`ConntrackTable::drain_ns`] so destroying a
/// namespace releases `entries.write()` and `ns_entry_counts` between batches
/// (#457 `net-filter-l2l3-1`).
const CT_DRAIN_BATCH_SIZE: usize = 256;

/// Ordered eviction index key providing O(log N) per-namespace victim
/// selection without scanning every flow in the namespace (#457 `net-filter-l2l3-1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct EvictKey {
    net_ns_id: u64,
    tier: u8,
    local_origin: bool,
    last_seen_ms: u64,
    key: FlowKey,
}

impl EvictKey {
    #[inline]
    fn from_entry(entry: &ConntrackEntry) -> Self {
        let tier = if entry.is_eviction_pinned() || entry.pending_drain {
            EVICT_TIER_PINNED
        } else if entry.replaceable() {
            EVICT_TIER_REPLACEABLE
        } else if matches!(entry.state, CtProtoState::Udp(_)) {
            EVICT_TIER_UDP_STREAM
        } else {
            EVICT_TIER_PROTECTED
        };
        Self {
            net_ns_id: entry.key.net_ns_id,
            tier,
            local_origin: entry.local_origin,
            last_seen_ms: entry.last_seen_ms,
            key: entry.key,
        }
    }

    #[inline]
    fn ns_min(net_ns_id: u64) -> Self {
        Self {
            net_ns_id,
            tier: 0,
            local_origin: false,
            last_seen_ms: 0,
            key: FlowKey::ns_min(net_ns_id),
        }
    }

    #[inline]
    fn ns_max_eligible(net_ns_id: u64) -> Self {
        Self {
            net_ns_id,
            tier: EVICT_TIER_UDP_STREAM,
            local_origin: true,
            last_seen_ms: u64::MAX,
            key: FlowKey::ns_max(net_ns_id),
        }
    }

    #[inline]
    fn ns_protected_min(net_ns_id: u64) -> Self {
        Self {
            net_ns_id,
            tier: EVICT_TIER_PROTECTED,
            local_origin: false,
            last_seen_ms: 0,
            key: FlowKey::ns_min(net_ns_id),
        }
    }

    #[inline]
    fn ns_max(net_ns_id: u64) -> Self {
        Self {
            net_ns_id,
            tier: u8::MAX,
            local_origin: true,
            last_seen_ms: u64::MAX,
            key: FlowKey::ns_max(net_ns_id),
        }
    }
}

/// Arena-allocated AVL tree node for [`EvictIndex`]. When `height == 0`, the
/// slot is on the intrusive free list and `left` stores the next free index.
#[derive(Clone, Copy)]
struct EvictNode {
    key: EvictKey,
    left: u32,
    right: u32,
    parent: u32,
    height: u8,
}

/// Allocation-fallible, O(log N) arena-backed AVL eviction index with O(1)
/// free-list slot reuse (zero `memmove` on insert, remove, re-key, or drain).
struct EvictIndex {
    nodes: AdmittedVec<EvictNode>,
    root: u32,
    free_head: u32,
    len: usize,
}

impl EvictIndex {
    const fn new() -> Self {
        Self {
            nodes: AdmittedVec::new(HeapClass::SocketObject),
            root: EVICT_NONE,
            free_head: EVICT_NONE,
            len: 0,
        }
    }

    #[inline]
    #[cfg(test)]
    fn len(&self) -> usize {
        self.len
    }

    fn capacity_plan_for_one(&mut self) -> Result<Option<CapacityPlan>, AdmittedAllocError> {
        if self.free_head != EVICT_NONE {
            return Ok(None);
        }
        self.nodes.capacity_plan_for(1)
    }

    fn install_prepared_deferred(
        &mut self,
        prepared: PreparedAdmittedVecCapacity<EvictNode>,
    ) -> Result<RetiredAdmittedVecCapacity<EvictNode>, AdmittedAllocError> {
        self.nodes.install_prepared_deferred(prepared)
    }

    #[inline]
    fn height(&self, idx: u32) -> i32 {
        if idx == EVICT_NONE {
            0
        } else {
            self.nodes[idx as usize].height as i32
        }
    }

    #[inline]
    fn update_height(&mut self, idx: u32) {
        let left = self.nodes[idx as usize].left;
        let right = self.nodes[idx as usize].right;
        let h = 1 + self.height(left).max(self.height(right));
        self.nodes[idx as usize].height = h as u8;
    }

    #[inline]
    fn balance_factor(&self, idx: u32) -> i32 {
        let left = self.nodes[idx as usize].left;
        let right = self.nodes[idx as usize].right;
        self.height(left) - self.height(right)
    }

    #[inline]
    fn replace_child(&mut self, parent: u32, old_child: u32, new_child: u32) {
        if parent == EVICT_NONE {
            self.root = new_child;
        } else if self.nodes[parent as usize].left == old_child {
            self.nodes[parent as usize].left = new_child;
        } else {
            self.nodes[parent as usize].right = new_child;
        }
        if new_child != EVICT_NONE {
            self.nodes[new_child as usize].parent = parent;
        }
    }

    fn rotate_left(&mut self, x: u32) -> u32 {
        let y = self.nodes[x as usize].right;
        let t2 = self.nodes[y as usize].left;
        let p = self.nodes[x as usize].parent;
        self.nodes[y as usize].left = x;
        self.nodes[x as usize].parent = y;
        self.nodes[x as usize].right = t2;
        if t2 != EVICT_NONE {
            self.nodes[t2 as usize].parent = x;
        }
        self.replace_child(p, x, y);
        self.update_height(x);
        self.update_height(y);
        y
    }

    fn rotate_right(&mut self, y: u32) -> u32 {
        let x = self.nodes[y as usize].left;
        let t2 = self.nodes[x as usize].right;
        let p = self.nodes[y as usize].parent;
        self.nodes[x as usize].right = y;
        self.nodes[y as usize].parent = x;
        self.nodes[y as usize].left = t2;
        if t2 != EVICT_NONE {
            self.nodes[t2 as usize].parent = y;
        }
        self.replace_child(p, y, x);
        self.update_height(y);
        self.update_height(x);
        x
    }

    fn rebalance_up(&mut self, mut cur: u32) {
        while cur != EVICT_NONE {
            self.update_height(cur);
            let bf = self.balance_factor(cur);
            if bf > 1 {
                let left = self.nodes[cur as usize].left;
                if self.balance_factor(left) < 0 {
                    self.rotate_left(left);
                }
                cur = self.rotate_right(cur);
            } else if bf < -1 {
                let right = self.nodes[cur as usize].right;
                if self.balance_factor(right) > 0 {
                    self.rotate_right(right);
                }
                cur = self.rotate_left(cur);
            }
            cur = self.nodes[cur as usize].parent;
        }
    }

    fn alloc_slot_reserved(&mut self, key: EvictKey) -> Result<u32, ()> {
        let node = EvictNode {
            key,
            left: EVICT_NONE,
            right: EVICT_NONE,
            parent: EVICT_NONE,
            height: 1,
        };
        if self.free_head != EVICT_NONE {
            let slot = self.free_head;
            self.free_head = self.nodes[slot as usize].left;
            self.nodes[slot as usize] = node;
            return Ok(slot);
        }
        if self.nodes.len() >= EVICT_NONE as usize {
            return Err(());
        }
        let slot = self.nodes.len() as u32;
        self.nodes.push_reserved(node).map_err(|_| ())?;
        Ok(slot)
    }

    #[inline]
    fn free_slot(&mut self, slot: u32) {
        let node = &mut self.nodes[slot as usize];
        node.left = self.free_head;
        node.right = EVICT_NONE;
        node.parent = EVICT_NONE;
        node.height = 0;
        self.free_head = slot;
    }

    fn insert_reserved(&mut self, key: EvictKey) -> Result<u32, ()> {
        let mut parent = EVICT_NONE;
        let mut cur = self.root;
        let mut go_left = false;
        while cur != EVICT_NONE {
            parent = cur;
            match key.cmp(&self.nodes[cur as usize].key) {
                core::cmp::Ordering::Less => {
                    go_left = true;
                    cur = self.nodes[cur as usize].left;
                }
                core::cmp::Ordering::Greater => {
                    go_left = false;
                    cur = self.nodes[cur as usize].right;
                }
                core::cmp::Ordering::Equal => return Err(()),
            }
        }
        let slot = self.alloc_slot_reserved(key)?;
        self.nodes[slot as usize].parent = parent;
        if parent == EVICT_NONE {
            self.root = slot;
        } else if go_left {
            self.nodes[parent as usize].left = slot;
        } else {
            self.nodes[parent as usize].right = slot;
        }
        self.len += 1;
        self.rebalance_up(parent);
        Ok(slot)
    }

    fn remove_slot(&mut self, z: u32) -> bool {
        if z == EVICT_NONE || (z as usize) >= self.nodes.len() || self.nodes[z as usize].height == 0
        {
            return false;
        }
        let z_left = self.nodes[z as usize].left;
        let z_right = self.nodes[z as usize].right;
        let z_parent = self.nodes[z as usize].parent;
        let rebal_start = if z_left == EVICT_NONE {
            self.replace_child(z_parent, z, z_right);
            z_parent
        } else if z_right == EVICT_NONE {
            self.replace_child(z_parent, z, z_left);
            z_parent
        } else {
            let mut y = z_right;
            while self.nodes[y as usize].left != EVICT_NONE {
                y = self.nodes[y as usize].left;
            }
            if self.nodes[y as usize].parent == z {
                self.replace_child(z_parent, z, y);
                self.nodes[y as usize].left = z_left;
                self.nodes[z_left as usize].parent = y;
                y
            } else {
                let y_parent = self.nodes[y as usize].parent;
                let y_right = self.nodes[y as usize].right;
                self.replace_child(y_parent, y, y_right);
                self.replace_child(z_parent, z, y);
                self.nodes[y as usize].left = z_left;
                self.nodes[z_left as usize].parent = y;
                self.nodes[y as usize].right = z_right;
                self.nodes[z_right as usize].parent = y;
                y_parent
            }
        };
        self.free_slot(z);
        self.len -= 1;
        self.rebalance_up(rebal_start);
        true
    }

    fn first_at_or_after(&self, target: &EvictKey) -> Option<(u32, EvictKey)> {
        let mut cur = self.root;
        let mut best = EVICT_NONE;
        while cur != EVICT_NONE {
            let node = &self.nodes[cur as usize];
            if node.key >= *target {
                best = cur;
                cur = node.left;
            } else {
                cur = node.right;
            }
        }
        if best != EVICT_NONE {
            Some((best, self.nodes[best as usize].key))
        } else {
            None
        }
    }

    fn first_strictly_after(&self, target: &EvictKey) -> Option<(u32, EvictKey)> {
        let mut cur = self.root;
        let mut best = EVICT_NONE;
        while cur != EVICT_NONE {
            let node = &self.nodes[cur as usize];
            if node.key > *target {
                best = cur;
                cur = node.left;
            } else {
                cur = node.right;
            }
        }
        if best != EVICT_NONE {
            Some((best, self.nodes[best as usize].key))
        } else {
            None
        }
    }

    #[cfg(test)]
    fn verify_avl_invariants(&self) {
        fn check(
            idx: &EvictIndex,
            node: u32,
            parent: u32,
            min_bound: Option<EvictKey>,
            max_bound: Option<EvictKey>,
            visited: &mut usize,
        ) -> i32 {
            if node == EVICT_NONE {
                return 0;
            }
            let n = &idx.nodes[node as usize];
            assert!(n.height >= 1, "live AVL node must have height >= 1");
            assert_eq!(n.parent, parent, "AVL parent pointer mismatch");
            if let Some(lo) = min_bound {
                assert!(n.key > lo, "AVL BST lower bound violated");
            }
            if let Some(hi) = max_bound {
                assert!(n.key < hi, "AVL BST upper bound violated");
            }
            *visited += 1;
            let lh = check(idx, n.left, node, min_bound, Some(n.key), visited);
            let rh = check(idx, n.right, node, Some(n.key), max_bound, visited);
            assert!(
                (lh - rh).abs() <= 1,
                "AVL balance factor exceeded: lh={lh}, rh={rh}"
            );
            let expected_h = 1 + lh.max(rh);
            assert_eq!(n.height as i32, expected_h, "AVL cached height mismatch");
            expected_h
        }
        let mut visited = 0usize;
        check(self, self.root, EVICT_NONE, None, None, &mut visited);
        assert_eq!(visited, self.len, "AVL reachable count != len");
    }
}

impl FlowKey {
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
    /// Immutable per-incarnation flow identity. Prevents delayed steady-state
    /// egress accounting or socket ingress confirmations from mutating a
    /// replacement flow that reused the same 5-tuple.
    incarnation: NonZeroU64,
    /// Number of in-flight steady-state egress completions currently executing
    /// their unlocked `queue()` callback on this incarnation. Prevents LRU
    /// victim selection from temporarily detaching this flow as a rollback
    /// victim and dropping its accounting/timestamp update.
    in_flight_egress: u32,
    /// Active crossing simultaneous-open evidence pins waiting for an in-flight
    /// local SYN-ACK to settle and promote `SynRecv -> Established` (R6-A1).
    /// Protects against temporary LRU/expiry victim detachment across the
    /// TX-settlement-to-socket-commit handoff.
    deferred_sim_open_pins: u32,
    /// Exclusive pin indicating an in-flight passive or simultaneous-open
    /// handshake publication (e.g. SYN-cookie or passive child acceptance) is
    /// underway for this incarnation. Prevents overlapping handshake commits,
    /// structural removal, eviction, sweep, drain, expiry replacement, and
    /// competing egress until the pin commits or cancels.
    pending_handshake_commit: bool,
    /// Deferred validated ingress RST recorded while `pending_handshake_commit`
    /// is armed so the handshake pin settles `Close` atomically on commit/drop.
    pending_ingress_reset: bool,
    /// Deferred namespace teardown recorded by `drain_ns()` while this entry
    /// was structurally pinned; reclaimed immediately when the last structural
    /// pin clears without requiring a second `drain_ns()` pass.
    pending_drain: bool,
    /// Provisional egress reservation.
    ///
    /// Three egress execution modes coexist:
    /// 1. Creating reservation (`creating == true`): no committed state exists
    ///    yet; `lookup()`, `has_live_flow()`, and ingress fail closed, while
    ///    structural removal/eviction/sweep/drain are blocked.
    /// 2. State-changing reservation on an existing flow (`creating == false`):
    ///    committed state remains visible to `lookup()` and live ingress,
    ///    concurrent steady-state egress proceeds lock-free, competing
    ///    state-changing egress returns `Contended`, and structural removal /
    ///    expiry replacement / eviction / sweep / drain remain blocked until
    ///    settlement.
    /// 3. Steady-state egress (`pending_egress == None`): unchanged state and
    ///    handshake evidence; queues without installing a reservation and
    ///    validates `incarnation` before updating stats.
    pending_egress: Option<PendingEgress>,
    /// Created by this host's egress (an outbound SYN, a DNS
    /// query), not by a remote peer. Victim selection takes these last.
    local_origin: bool,
    /// Exact key currently stored in `ConntrackTable::evict_index` for this
    /// entry, updated lazily during victim selection and removed on deletion.
    indexed_evict: Option<EvictKey>,
    /// Direct arena slot handle inside `ConntrackTable::evict_index` for O(log N)
    /// removal and re-keying without search or `memmove`.
    evict_slot: Option<u32>,
}

impl ConntrackEntry {
    /// Create a new entry with an explicit immutable incarnation identity.
    fn new_with_incarnation(
        key: FlowKey,
        state: CtProtoState,
        now_ms: u64,
        initiator_dir: ConntrackDir,
        incarnation: NonZeroU64,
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
            incarnation,
            in_flight_egress: 0,
            deferred_sim_open_pins: 0,
            pending_handshake_commit: false,
            pending_ingress_reset: false,
            pending_drain: false,
            pending_egress: None,
            local_origin: false,
            indexed_evict: None,
            evict_slot: None,
        }
    }

    /// Create a new entry with a fresh unique flow incarnation, failing closed
    /// (`None`) if the 64-bit incarnation counter is exhausted.
    pub fn try_new(
        key: FlowKey,
        state: CtProtoState,
        now_ms: u64,
        initiator_dir: ConntrackDir,
    ) -> Option<Self> {
        let incarnation = alloc_flow_incarnation()?;
        Some(Self::new_with_incarnation(
            key,
            state,
            now_ms,
            initiator_dir,
            incarnation,
        ))
    }

    /// Test-only infallible constructor wrapper over [`Self::try_new`].
    #[cfg(test)]
    pub fn new(
        key: FlowKey,
        state: CtProtoState,
        now_ms: u64,
        initiator_dir: ConntrackDir,
    ) -> Self {
        Self::try_new(key, state, now_ms, initiator_dir)
            .expect("flow incarnation allocator exhausted")
    }

    /// Immutable flow incarnation identifier.
    #[inline]
    pub(crate) fn incarnation(&self) -> NonZeroU64 {
        self.incarnation
    }

    /// Whether this entry has publicly committed protocol state (i.e. is not a
    /// provisional creating reservation awaiting device acceptance).
    #[inline]
    fn has_committed_state(&self) -> bool {
        !self.pending_egress.is_some_and(|p| p.creating)
    }

    /// Whether this entry is structurally pinned against removal, sweep, drain,
    /// eviction, or expiry replacement (active egress reservation or in-flight
    /// passive handshake publication).
    #[inline]
    fn is_structurally_pinned(&self) -> bool {
        self.pending_egress.is_some() || self.pending_handshake_commit
    }

    /// Whether this entry is pinned against LRU eviction / rollback victim
    /// detachment (includes active steady-state egress completions).
    #[inline]
    fn is_eviction_pinned(&self) -> bool {
        self.is_structurally_pinned()
            || self.in_flight_egress > 0
            || self.deferred_sim_open_pins > 0
    }

    /// Whether this entry is expired and has no structural or in-flight steady
    /// egress pin blocking expiry replacement or sweep reclamation.
    #[inline]
    fn can_replace_expired(&self, now_ms: u64) -> bool {
        !self.is_eviction_pinned() && self.is_expired(now_ms)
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
    ///
    /// `last_seen_ms` is updated monotonically (`max`) so out-of-order
    /// concurrent SMP completions can never move the flow timestamp backwards.
    pub fn update_stats(&mut self, dir: ConntrackDir, bytes: usize, now_ms: u64) {
        self.last_seen_ms = self.last_seen_ms.max(now_ms);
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

/// Per-namespace flow count, rollback row pins for in-flight cross-namespace
/// evictions (`net-tcp-stack-9`), and monotonic insertion generation
/// (allocated from `ConntrackTable::next_insert_gen` under `entries.write()` +
/// `ns_entry_counts` so `drain_ns_with_batch_limit` detects concurrent prefix
/// insertions and empty-then-recreated namespace rows without cross-namespace
/// collisions or ABA). Namespace teardown can leave provisional flows alive, so
/// the charge must stay with the row.
#[derive(Clone, Copy)]
struct NamespaceFlows {
    uid: u32,
    flows: u32,
    rollback_pins: u32,
    insert_gen: u64,
}
const _: () = assert!(CT_MAX_SCALED_ENTRIES <= u32::MAX as usize);

impl NamespaceFlows {
    /// Take one owner snapshot for both admission and publication. An
    /// existing charge wins even after the namespace registry has drained.
    /// `insert_gen` is stamped from `ConntrackTable::alloc_insert_gen()` at
    /// publication time under `entries.write()` + `ns_entry_counts`.
    fn first(counts: &AdmittedMap<u64, Self>, ns: u64) -> Self {
        let uid = counts.get(&ns).filter(|row| row.flows > 0).map_or_else(
            || crate::socket::quota_owner(ns).unwrap_or(0),
            |row| row.uid,
        );
        Self {
            uid,
            flows: 1,
            rollback_pins: 0,
            insert_gen: 0,
        }
    }

    fn count(&self) -> usize {
        self.flows as usize
    }
}

/// The connection tracking table.
pub struct ConntrackTable {
    /// Fallible, bounded entry storage with stable ordered iteration.
    entries: RwLock<AdmittedMap<FlowKey, Mutex<ConntrackEntry>>>,
    /// Strictly monotonic non-zero insertion generation allocator stamped into
    /// `NamespaceFlows::insert_gen` on every flow insertion or rollback so
    /// emptying and recreating a namespace row between `drain_ns` batches can
    /// never suffer an ABA collision with `sweep_start_gen`.
    next_insert_gen: AtomicU64,
    /// Per-namespace entry counts for fair quota enforcement.
    ns_entry_counts: Mutex<AdmittedMap<u64, NamespaceFlows>>,
    /// Keys of victims detached by in-flight creating egress transactions.
    /// Blocks competing creators from stealing a detached victim's key slot
    /// while `queue()` runs with `capacity_permit` released (`net-tcp-stack-9`).
    /// Canonical lock order:
    /// `entries -> ns_entry_counts -> detached_victims -> evict_index -> entry_lock`.
    detached_victims: Mutex<AdmittedMap<FlowKey, ()>>,
    /// Per-namespace eviction priority index keyed by
    /// `(net_ns_id, tier, local_origin, last_seen_ms, key)`.
    /// Canonical lock order:
    /// `entries -> ns_entry_counts -> detached_victims -> evict_index -> entry_lock`.
    evict_index: Mutex<EvictIndex>,
    /// Lock-free per-namespace set of namespaces that had a protected or pinned
    /// entry become replaceable (`ns_id.checked_add(1)`, `0` = empty), avoiding
    /// global cross-namespace scans on victim search without taking `evict_index`
    /// on the packet hot path.
    demoted_ns_slots: [AtomicU64; CT_DEMOTED_NS_SLOTS],
    /// Overflow fallback set only if more than `CT_DEMOTED_NS_SLOTS` distinct
    /// namespaces demote concurrently (or `ns_id == u64::MAX`).
    demoted_ns_overflow: AtomicBool,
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
    /// Deterministic test observation counter incremented inside
    /// `finalize_egress_reservation` immediately after publishing creation
    /// counters while `entry.pending_egress` is STILL set (proving
    /// counters become visible before unpinning).
    #[cfg(test)]
    finalized_counters_while_pinned: AtomicU64,
    /// Optional one-shot test hook executed right after `finalize_egress_reservation`
    /// unlocks the entry/table and right before `reclaim_deferred_drained_entry`.
    #[cfg(test)]
    pre_reclaim_hook: Mutex<Option<alloc::boxed::Box<dyn FnOnce() + Send>>>,
    /// Optional test hook invoked after each `drain_ns_with_batch_limit` batch
    /// releases `entries.write()`, receiving the 1-based batch index.
    #[cfg(test)]
    drain_after_batch_hook: Mutex<Option<alloc::boxed::Box<dyn FnMut(usize) + Send>>>,
    /// Test-only counters for `#457 net-filter-l2l3-1` regression tests.
    #[cfg(test)]
    lru_victim_visits: AtomicU64,
    #[cfg(test)]
    drain_batch_releases: AtomicU64,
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
            next_insert_gen: AtomicU64::new(1),
            ns_entry_counts: Mutex::new(AdmittedMap::new(HeapClass::SocketObject)),
            detached_victims: Mutex::new(AdmittedMap::new(HeapClass::SocketObject)),
            evict_index: Mutex::new(EvictIndex::new()),
            demoted_ns_slots: core::array::from_fn(|_| AtomicU64::new(0)),
            demoted_ns_overflow: AtomicBool::new(false),
            sweep_cursor: Mutex::new(None),
            capacity_preparing: AtomicBool::new(false),
            #[cfg(test)]
            fail_next_ns_publication: AtomicBool::new(false),
            #[cfg(test)]
            finalized_counters_while_pinned: AtomicU64::new(0),
            #[cfg(test)]
            pre_reclaim_hook: Mutex::new(None),
            #[cfg(test)]
            drain_after_batch_hook: Mutex::new(None),
            #[cfg(test)]
            lru_victim_visits: AtomicU64::new(0),
            #[cfg(test)]
            drain_batch_releases: AtomicU64::new(0),
            stats: ConntrackStats::new(),
        }
    }

    #[inline]
    fn alloc_insert_gen(&self) -> u64 {
        let g = self.next_insert_gen.fetch_add(1, Ordering::Relaxed);
        if g == 0 {
            self.next_insert_gen.fetch_add(1, Ordering::Relaxed)
        } else {
            g
        }
    }

    #[inline]
    fn bump_ns_insert_gen_locked(&self, counts: &mut AdmittedMap<u64, NamespaceFlows>, ns_id: u64) {
        if let Some(row) = counts.get_mut(&ns_id) {
            row.insert_gen = self.alloc_insert_gen();
        }
    }

    fn mark_ns_demoted(&self, ns_id: u64) {
        let Some(encoded) = ns_id.checked_add(1) else {
            self.demoted_ns_overflow.store(true, Ordering::Release);
            return;
        };
        for slot in &self.demoted_ns_slots {
            if slot.load(Ordering::Acquire) == encoded {
                return;
            }
        }
        for slot in &self.demoted_ns_slots {
            if slot
                .compare_exchange(0, encoded, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return;
            }
            if slot.load(Ordering::Acquire) == encoded {
                return;
            }
        }
        self.demoted_ns_overflow.store(true, Ordering::Release);
    }

    fn clear_ns_demoted(&self, ns_id: u64) {
        if let Some(encoded) = ns_id.checked_add(1) {
            for slot in &self.demoted_ns_slots {
                if slot.load(Ordering::Acquire) == encoded {
                    let _ = slot.compare_exchange(encoded, 0, Ordering::AcqRel, Ordering::Relaxed);
                }
            }
        }
    }

    fn take_ns_demoted(&self, ns_id: u64) -> (bool, bool) {
        let overflow = if self.demoted_ns_overflow.load(Ordering::Acquire) {
            self.demoted_ns_overflow.swap(false, Ordering::AcqRel)
        } else {
            false
        };
        if overflow {
            // The caller will run a global protected/pinned resync across all
            // namespaces; reclaim every occupied slot now so stale namespaces
            // cannot wedge `demoted_ns_slots` in permanent overflow.
            for slot in &self.demoted_ns_slots {
                if slot.load(Ordering::Acquire) != 0 {
                    slot.store(0, Ordering::Release);
                }
            }
            return (true, true);
        }
        let mut this_ns = false;
        if let Some(encoded) = ns_id.checked_add(1) {
            for slot in &self.demoted_ns_slots {
                if slot.load(Ordering::Acquire) == encoded
                    && slot
                        .compare_exchange(encoded, 0, Ordering::AcqRel, Ordering::Relaxed)
                        .is_ok()
                {
                    this_ns = true;
                }
            }
        }
        (this_ns, false)
    }

    #[cfg(test)]
    fn has_demoted_ns_for_test(&self, ns_id: u64) -> bool {
        if self.demoted_ns_overflow.load(Ordering::Acquire) {
            return true;
        }
        let Some(encoded) = ns_id.checked_add(1) else {
            return false;
        };
        self.demoted_ns_slots
            .iter()
            .any(|slot| slot.load(Ordering::Acquire) == encoded)
    }

    #[inline]
    fn note_possible_demotion(&self, entry: &ConntrackEntry) {
        if entry
            .indexed_evict
            .is_some_and(|k| k.tier >= EVICT_TIER_PROTECTED)
            && !entry.is_eviction_pinned()
            && !entry.pending_drain
            && (entry.replaceable() || matches!(entry.state, CtProtoState::Udp(_)))
        {
            self.mark_ns_demoted(entry.key.net_ns_id);
        }
    }

    #[inline]
    fn evict_index_insert_locked(
        evict_index: &mut EvictIndex,
        entry: &mut ConntrackEntry,
    ) -> Result<(), ()> {
        if let Some(old_slot) = entry.evict_slot.take() {
            evict_index.remove_slot(old_slot);
        }
        entry.indexed_evict = None;
        let ev_key = EvictKey::from_entry(entry);
        let slot = evict_index.insert_reserved(ev_key)?;
        entry.evict_slot = Some(slot);
        entry.indexed_evict = Some(ev_key);
        Ok(())
    }

    #[inline]
    fn evict_index_remove_locked(evict_index: &mut EvictIndex, entry: &mut ConntrackEntry) {
        if let Some(old_slot) = entry.evict_slot.take() {
            evict_index.remove_slot(old_slot);
        }
        entry.indexed_evict = None;
    }

    #[cfg(test)]
    pub(crate) fn set_next_pre_reclaim_hook_for_test<F: FnOnce() + Send + 'static>(&self, hook: F) {
        *self.pre_reclaim_hook.lock() = Some(alloc::boxed::Box::new(hook));
    }

    #[cfg(test)]
    fn run_pre_reclaim_hook_for_test(&self) {
        let hook = self.pre_reclaim_hook.lock().take();
        if let Some(hook) = hook {
            hook();
        }
    }

    #[cfg(test)]
    fn note_finalize_counter_published_before_unpin(&self, still_pinned: bool) {
        if still_pinned && self.stats.current_entries.load(Ordering::Relaxed) > 0 {
            self.finalized_counters_while_pinned
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    #[cfg(test)]
    pub(crate) fn is_eviction_pinned_for_test(&self, key: &FlowKey) -> bool {
        let entries = self.entries.read();
        entries
            .get(key)
            .is_some_and(|entry_lock| entry_lock.lock().is_eviction_pinned())
    }

    #[cfg(test)]
    pub(crate) fn deferred_sim_open_pins_for_test(&self, key: &FlowKey) -> u32 {
        let entries = self.entries.read();
        entries
            .get(key)
            .map_or(0, |entry_lock| entry_lock.lock().deferred_sim_open_pins)
    }

    #[cfg(test)]
    fn flow_count_for_test(&self, ns: u64) -> Option<usize> {
        self.ns_entry_counts
            .lock()
            .get(&ns)
            .filter(|row| row.flows > 0)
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
        mut first: NamespaceFlows,
    ) -> bool {
        #[cfg(test)]
        if self
            .fail_next_ns_publication
            .compare_exchange(true, false, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return false;
        }
        first.insert_gen = self.alloc_insert_gen();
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
            entry.has_committed_state().then(|| entry.clone())
        })
    }

    /// Whether a flow is tracked, including an unresolved egress transaction.
    /// Unlike `lookup`, this does not expose or require committed state.
    pub fn contains_flow(&self, key: &FlowKey) -> bool {
        self.entries.read().contains_key(key)
    }

    /// Observe the immutable flow incarnation for `key`, including an
    /// unresolved creating egress reservation hidden from `lookup()`.
    pub(crate) fn flow_incarnation_including_pending(&self, key: &FlowKey) -> Option<NonZeroU64> {
        let entries = self.entries.read();
        entries
            .get(key)
            .map(|entry_lock| entry_lock.lock().incarnation)
    }

    /// Atomically return both the committed entry snapshot (if any) and the
    /// `CtIngressObservation` from a single map + entry critical section so
    /// read-only loopback classification and reply pinning can never observe
    /// two different flow incarnations (R6-A4 / B6-3).
    pub(crate) fn lookup_with_observation(
        &self,
        key: &FlowKey,
    ) -> (Option<ConntrackEntry>, CtIngressObservation) {
        let entries = self.entries.read();
        let Some(entry_lock) = entries.get(key) else {
            return (None, CtIngressObservation::Absent);
        };
        let entry = entry_lock.lock();
        if entry.has_committed_state() {
            let inc = entry.incarnation;
            (Some(entry.clone()), CtIngressObservation::Committed(inc))
        } else {
            (
                None,
                CtIngressObservation::ObservedNonAdmitted(entry.incarnation),
            )
        }
    }

    /// Atomically classify a flow on read-only ingress (e.g. loopback RX)
    /// without a second tuple lookup (R5-A4 / B5-3).
    pub(crate) fn observe_flow_incarnation(&self, key: &FlowKey) -> CtIngressObservation {
        let entries = self.entries.read();
        let Some(entry_lock) = entries.get(key) else {
            return CtIngressObservation::Absent;
        };
        let entry = entry_lock.lock();
        if entry.has_committed_state() {
            CtIngressObservation::Committed(entry.incarnation)
        } else {
            CtIngressObservation::ObservedNonAdmitted(entry.incarnation)
        }
    }

    /// Whether a committed, non-expired flow exists for `key` at `now_ms`.
    pub fn has_live_flow(&self, key: &FlowKey, now_ms: u64) -> bool {
        let entries = self.entries.read();
        entries.get(key).is_some_and(|entry_lock| {
            let entry = entry_lock.lock();
            entry.has_committed_state() && !entry.is_expired(now_ms)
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
        self.update_on_packet_with_incarnation(
            net_ns_id, proto, src_ip, dst_ip, src_port, dst_port, l4, now_ms,
        )
        .0
    }

    /// Update conntrack state on packet arrival and return the observed
    /// immutable flow incarnation (if admitted on a committed flow) so delayed
    /// socket confirmations (handshake completion / validated RST) remain bound
    /// to this exact flow incarnation.
    pub(crate) fn update_on_packet_with_incarnation(
        &self,
        net_ns_id: u64,
        proto: u8,
        src_ip: Ipv4Addr,
        dst_ip: Ipv4Addr,
        src_port: u16,
        dst_port: u16,
        l4: &L4Meta,
        now_ms: u64,
    ) -> (CtUpdateResult, Option<NonZeroU64>) {
        let (result, obs) = self.update_on_packet_with_observation(
            net_ns_id, proto, src_ip, dst_ip, src_port, dst_port, l4, now_ms,
        );
        (result, obs.committed_incarnation())
    }

    /// Update conntrack state on packet arrival and return the atomic
    /// [`CtIngressObservation`] captured under the same entry lock (R5-A4 / B5-3).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_on_packet_with_observation(
        &self,
        net_ns_id: u64,
        proto: u8,
        src_ip: Ipv4Addr,
        dst_ip: Ipv4Addr,
        src_port: u16,
        dst_port: u16,
        l4: &L4Meta,
        now_ms: u64,
    ) -> (CtUpdateResult, CtIngressObservation) {
        let (key, dir) = FlowKey::from_packet(net_ns_id, proto, src_ip, dst_ip, src_port, dst_port);

        // Fast path: check existing entry with read lock
        {
            let entries = self.entries.read();
            if let Some(entry_lock) = entries.get(&key) {
                let mut entry = entry_lock.lock();

                if !entry.has_committed_state() {
                    return (
                        CtUpdateResult {
                            decision: CtDecision::Invalid,
                            state: entry.state,
                            dir,
                            resource_exhausted: false,
                        },
                        CtIngressObservation::ObservedNonAdmitted(entry.incarnation),
                    );
                }

                // Treat expired entries as absent so late packets don't revive
                // stale flows — UNLESS an existing-flow egress reservation is
                // still settling, in which case we must fail closed without
                // structurally removing the reserved entry.
                if entry.is_expired(now_ms) {
                    if entry.is_eviction_pinned() {
                        return (
                            CtUpdateResult {
                                decision: CtDecision::Invalid,
                                state: entry.state,
                                dir,
                                resource_exhausted: false,
                            },
                            CtIngressObservation::ObservedNonAdmitted(entry.incarnation),
                        );
                    }
                    drop(entry);
                    drop(entries);
                    return self.create_entry_with_observation(key, dir, proto, l4, now_ms);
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
                    return (
                        CtUpdateResult {
                            decision,
                            state: entry.state,
                            dir,
                            resource_exhausted: false,
                        },
                        CtIngressObservation::ObservedNonAdmitted(entry.incarnation),
                    );
                }

                entry.state = new_state;
                self.note_possible_demotion(&entry);
                entry.update_stats(state_dir, l4.payload_len, now_ms);
                let incarnation = entry.incarnation;

                // Propagate actual decision from state machine
                // instead of hardcoded Established. This prevents firewall
                // bypass via SYN retransmission seeding a conntrack entry.
                return (
                    CtUpdateResult {
                        decision,
                        state: new_state,
                        dir,
                        resource_exhausted: false,
                    },
                    CtIngressObservation::Committed(incarnation),
                );
            }
        }

        // Slow path: create new entry with write lock
        self.create_entry_with_observation(key, dir, proto, l4, now_ms)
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

    /// Pure egress state + handshake + decision proposal shared by single-pass
    /// planning and finalization recomputation.
    fn egress_proposal(
        &self,
        entry: &ConntrackEntry,
        state_dir: ConntrackDir,
        proto: u8,
        l4: &L4Meta,
    ) -> (CtProtoState, TcpLocalHandshake, CtDecision) {
        let tcp_handshake = self.egress_tcp_handshake(entry, state_dir, proto, l4);
        let (mut new_state, decision) =
            self.transition_state_with_handshake(entry, state_dir, proto, l4, tcp_handshake);
        // An RST this host sends ends the connection. R145-4 ignores RST
        // because ingress cannot validate it; our own is authoritative. Close
        // makes the flow replaceable and short-lived instead of pinning a slot
        // for the established timeout.
        if decision != CtDecision::Invalid && proto == IPPROTO_TCP && l4.is_rst() {
            new_state = CtProtoState::Tcp(TcpCtState::Close);
        }
        (new_state, tcp_handshake, decision)
    }

    /// Classify an existing entry (already locked) for egress, installing a
    /// non-creating reservation in place when the packet changes protocol state
    /// or handshake evidence.
    fn classify_existing_egress<'a>(
        &'a self,
        entry: &mut ConntrackEntry,
        key: FlowKey,
        dir: ConntrackDir,
        l4: &L4Meta,
        now_ms: u64,
    ) -> ExistingEgressPlan<'a> {
        if !entry.has_committed_state() || entry.pending_handshake_commit {
            return ExistingEgressPlan::Contended;
        }
        if entry.is_expired(now_ms) {
            return if entry.is_eviction_pinned() {
                ExistingEgressPlan::Contended
            } else {
                ExistingEgressPlan::NeedsCapacity
            };
        }
        let state_dir = if dir == entry.initiator_dir {
            ConntrackDir::Original
        } else {
            ConntrackDir::Reply
        };
        let (new_state, tcp_handshake, decision) =
            self.egress_proposal(entry, state_dir, key.proto, l4);
        if decision == CtDecision::Invalid {
            self.stats
                .invalid_transitions
                .fetch_add(1, Ordering::Relaxed);
            return ExistingEgressPlan::Rejected(CtUpdateResult {
                decision,
                state: entry.state,
                dir,
                resource_exhausted: false,
            });
        }
        if new_state == entry.state && tcp_handshake == entry.tcp_local_handshake {
            let Some(next_in_flight) = entry.in_flight_egress.checked_add(1) else {
                return ExistingEgressPlan::Contended;
            };
            entry.in_flight_egress = next_in_flight;
            return ExistingEgressPlan::Steady(SteadyEgress {
                pin: SteadyEgressPin {
                    table: self,
                    key,
                    incarnation: entry.incarnation,
                    armed: true,
                },
                state_dir,
                decision,
                expected_state: new_state,
            });
        }
        if entry.pending_egress.is_some()
            || entry.pending_handshake_commit
            || (entry.deferred_sim_open_pins > 0
                && (l4.is_rst()
                    || (entry.state == CtProtoState::Tcp(TcpCtState::SynRecv)
                        && entry.tcp_local_handshake == TcpLocalHandshake::SynAckQueued)))
        {
            return ExistingEgressPlan::Contended;
        }
        let Some(token) = alloc_egress_token() else {
            return ExistingEgressPlan::Rejected(CtUpdateResult {
                decision: CtDecision::Invalid,
                state: CtProtoState::Other,
                dir,
                resource_exhausted: true,
            });
        };
        entry.pending_egress = Some(PendingEgress {
            token,
            creating: false,
            new_state,
            decision,
            state_dir,
            l4: *l4,
            now_ms,
            tcp_handshake,
        });
        ExistingEgressPlan::Reserved(EgressReservation {
            key,
            dir,
            token,
            created_entry: false,
            victim: None,
            detached_victim_key: None,
            pinned_victim_ns: None,
        })
    }

    fn complete_steady_egress<E, F, S, C>(
        &self,
        key: FlowKey,
        dir: ConntrackDir,
        l4: &L4Meta,
        now_ms: u64,
        mut steady: SteadyEgress<'_>,
        require_live_incarnation_for_owner: bool,
        queue: F,
        on_settled_live: S,
        commit_owner: C,
    ) -> CtEgressResult<E>
    where
        F: FnOnce(&mut dyn FnMut()) -> Result<(), E>,
        S: FnOnce(),
        C: FnOnce() -> bool,
    {
        let mut settled: Option<(CtProtoState, bool, Option<NonZeroU64>)> = None;
        let mut on_settled_live = Some(on_settled_live);
        let settle_locked = |steady: &mut SteadyEgress<'_>,
                             on_settled_live: &mut Option<S>|
         -> (CtProtoState, bool, Option<NonZeroU64>) {
            let entries = self.entries.read();
            steady.pin.armed = false;
            if let Some(entry_lock) = entries.get(&key) {
                let mut entry = entry_lock.lock();
                if entry.incarnation == steady.pin.incarnation {
                    entry.in_flight_egress = entry.in_flight_egress.saturating_sub(1);
                    self.note_possible_demotion(&entry);
                    let drained = entry.pending_drain;
                    let drain_target = if drained && !entry.is_eviction_pinned() {
                        Some(entry.incarnation)
                    } else {
                        None
                    };
                    if entry.has_committed_state() {
                        entry.update_stats(steady.state_dir, l4.payload_len, now_ms);
                        let state = entry.state;
                        if !drained {
                            if let Some(hook) = on_settled_live.take() {
                                hook();
                            }
                        }
                        return (state, !drained, drain_target);
                    }
                    return (steady.expected_state, false, drain_target);
                }
            }
            // Original entry was explicitly removed or replaced while steady
            // egress was in flight: preserve ownerless accounting compatibility
            // (`require_live_incarnation_for_owner == false`) while vetoing any
            // bound TCP socket owner publication (R4-A3).
            (
                steady.expected_state,
                !require_live_incarnation_for_owner,
                None,
            )
        };
        let queue_res = {
            let mut on_accept = || {
                if settled.is_none() {
                    settled = Some(settle_locked(&mut steady, &mut on_settled_live));
                }
            };
            queue(&mut on_accept)
        };
        if let Err(error) = queue_res {
            if let Some((_, _, drain_target)) = settled {
                // `on_accept()` already finalized steady-state accounting and
                // disarmed `steady.pin` before the queue closure errored
                // (e.g. post-accept partial failure): perform any deferred
                // drain reclamation and report `StateLost { queued: true }`
                // rather than `QueueFailed` (R5-A3 / B5-2 / C-MAJOR 1).
                if let Some(incarnation) = drain_target {
                    #[cfg(test)]
                    self.run_pre_reclaim_hook_for_test();
                    self.reclaim_deferred_drained_entry(&key, incarnation);
                }
                return CtEgressResult::StateLost { queued: true };
            }
            // `steady.pin` drops here and releases `in_flight_egress` (and
            // reclaims any deferred drained entry if unpinned).
            return CtEgressResult::QueueFailed(error);
        }
        let (final_state, owner_allowed, drain_target) =
            settled.unwrap_or_else(|| settle_locked(&mut steady, &mut on_settled_live));
        if let Some(incarnation) = drain_target {
            #[cfg(test)]
            self.run_pre_reclaim_hook_for_test();
            self.reclaim_deferred_drained_entry(&key, incarnation);
        }
        let result = CtUpdateResult {
            decision: steady.decision,
            state: final_state,
            dir,
            resource_exhausted: false,
        };
        if !owner_allowed {
            return CtEgressResult::QueuedOwnerStale(result);
        }
        let owner_committed = commit_owner();
        if owner_committed {
            CtEgressResult::Committed(result)
        } else {
            CtEgressResult::QueuedOwnerStale(result)
        }
    }

    /// Coordinate outbound packet transmission with conntrack state publication
    /// without executing any device or socket callback under conntrack locks.
    ///
    /// Three execution modes are supported:
    /// 1. Steady-state existing flow (no protocol-state or handshake change):
    ///    classified under `entries.read()` without installing a reservation or
    ///    allocating a global token; completion validates flow incarnation
    ///    before applying accounting.
    /// 2. State-changing existing flow: reserves a non-creating token directly
    ///    under `entries.read()` + `entry.lock()`, keeping committed state
    ///    visible to live ingress while blocking structural removal/replacement
    ///    and competing state-changing egress (`Contended`).
    /// 3. Creating or expired-replacement flow: acquires the capacity permit,
    ///    prepares backing outside metadata locks, publishes a hidden
    ///    (`creating == true`) reservation under `entries.write()`, and after
    ///    `queue()` either rolls back on failure or finalizes conntrack and
    ///    releases `capacity_permit` BEFORE invoking `commit_owner()`.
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
        self.update_on_egress_transaction_with_accept_hooks(
            net_ns_id,
            proto,
            src_ip,
            dst_ip,
            src_port,
            dst_port,
            l4,
            now_ms,
            None,
            false,
            |_| queue(),
            || {},
            commit_owner,
        )
    }

    /// Full egress transaction helper accepting an optional incarnation pin
    /// and a lock-free `on_settled_live` publication hook executed under the
    /// finalized conntrack entry lock strictly when the flow settled live and
    /// was NOT marked `pending_drain` by a concurrent `drain_ns()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_on_egress_transaction_with_hooks<E, F, S, C>(
        &self,
        net_ns_id: u64,
        proto: u8,
        src_ip: Ipv4Addr,
        dst_ip: Ipv4Addr,
        src_port: u16,
        dst_port: u16,
        l4: &L4Meta,
        now_ms: u64,
        expected_incarnation: Option<NonZeroU64>,
        queue: F,
        on_settled_live: S,
        commit_owner: C,
    ) -> CtEgressResult<E>
    where
        F: FnOnce() -> Result<(), E>,
        S: FnOnce(),
        C: FnOnce() -> bool,
    {
        self.update_on_egress_transaction_with_accept_hooks(
            net_ns_id,
            proto,
            src_ip,
            dst_ip,
            src_port,
            dst_port,
            l4,
            now_ms,
            expected_incarnation,
            true,
            |_| queue(),
            on_settled_live,
            commit_owner,
        )
    }

    /// Hardware-synchronized egress transaction helper: passes an `on_accept`
    /// callback into `queue` so physical NIC drivers (`AuthorizedTxDevice::transmit_ref_on_accept`)
    /// finalize conntrack visibility and `on_settled_live` strictly AFTER
    /// `device.transmit(buf)` returns `Ok(())` and BEFORE releasing `dev.lock()`,
    /// closing the physical TX-acceptance to conntrack-visibility window against
    /// concurrent RX polling (R4-A2). Deferred victim drops, `drain_ns` map
    /// reclamation, and `commit_owner` still run strictly AFTER `queue` returns
    /// (outside `dev.lock()`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_on_egress_transaction_with_accept_hooks<E, F, S, C>(
        &self,
        net_ns_id: u64,
        proto: u8,
        src_ip: Ipv4Addr,
        dst_ip: Ipv4Addr,
        src_port: u16,
        dst_port: u16,
        l4: &L4Meta,
        now_ms: u64,
        expected_incarnation: Option<NonZeroU64>,
        require_live_incarnation_for_owner: bool,
        queue: F,
        on_settled_live: S,
        commit_owner: C,
    ) -> CtEgressResult<E>
    where
        F: FnOnce(&mut dyn FnMut()) -> Result<(), E>,
        S: FnOnce(),
        C: FnOnce() -> bool,
    {
        let (key, dir) = FlowKey::from_packet(net_ns_id, proto, src_ip, dst_ip, src_port, dst_port);

        // Single-pass existing-flow classification & reservation under the map
        // read lock: avoids global write locks, avoids token atomics on steady
        // traffic, and eliminates the snapshot gap between read-side fast-path
        // inspection and reservation installation.
        let initial_plan = {
            let entries = self.entries.read();
            if let Some(entry_lock) = entries.get(&key) {
                let mut entry = entry_lock.lock();
                if let Some(expected) = expected_incarnation {
                    if entry.incarnation != expected {
                        ExistingEgressPlan::Rejected(CtUpdateResult {
                            decision: CtDecision::Invalid,
                            state: entry.state,
                            dir,
                            resource_exhausted: false,
                        })
                    } else {
                        self.classify_existing_egress(&mut entry, key, dir, l4, now_ms)
                    }
                } else {
                    self.classify_existing_egress(&mut entry, key, dir, l4, now_ms)
                }
            } else if expected_incarnation.is_some() {
                ExistingEgressPlan::Rejected(CtUpdateResult {
                    decision: CtDecision::Invalid,
                    state: CtProtoState::Other,
                    dir,
                    resource_exhausted: false,
                })
            } else {
                ExistingEgressPlan::NeedsCapacity
            }
        };

        let mut capacity_permit: Option<ConntrackCapacityPermit<'_>> = None;
        let mut reservation = match initial_plan {
            ExistingEgressPlan::Steady(steady) => {
                return self.complete_steady_egress(
                    key,
                    dir,
                    l4,
                    now_ms,
                    steady,
                    require_live_incarnation_for_owner,
                    queue,
                    on_settled_live,
                    commit_owner,
                );
            }
            ExistingEgressPlan::Reserved(reservation) => reservation,
            ExistingEgressPlan::Contended => return CtEgressResult::Contended,
            ExistingEgressPlan::Rejected(result) => return CtEgressResult::Rejected(result),
            ExistingEgressPlan::NeedsCapacity => {
                if expected_incarnation.is_some() {
                    return CtEgressResult::Rejected(CtUpdateResult {
                        decision: CtDecision::Invalid,
                        state: CtProtoState::Other,
                        dir,
                        resource_exhausted: false,
                    });
                }
                let permit = match self.acquire_capacity_permit_bounded() {
                    Some(permit) => permit,
                    None => {
                        self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                        return CtEgressResult::Rejected(Self::resource_rejection(dir));
                    }
                };
                capacity_permit = Some(permit);

                let mut prepared_entries: Option<
                    PreparedAdmittedMapCapacity<FlowKey, Mutex<ConntrackEntry>>,
                > = None;
                let mut prepared_ns: Option<PreparedAdmittedMapCapacity<u64, NamespaceFlows>> =
                    None;
                let mut prepared_detached: Option<PreparedAdmittedMapCapacity<FlowKey, ()>> = None;
                let mut prepared_evict: Option<PreparedAdmittedVecCapacity<EvictNode>> = None;

                let mut prepared = false;
                for _ in 0..CT_CAPACITY_PREPARE_RETRIES {
                    let plans: Result<
                        (
                            Option<CapacityPlan>,
                            Option<CapacityPlan>,
                            Option<CapacityPlan>,
                            Option<CapacityPlan>,
                        ),
                        AdmittedAllocError,
                    > = (|| {
                        let mut entries = self.entries.write();
                        let replacing_expired = entries
                            .get(&key)
                            .map(|entry_lock| {
                                let entry = entry_lock.lock();
                                !entry.is_eviction_pinned() && entry.is_expired(now_ms)
                            })
                            .unwrap_or(false);
                        let existing_live = entries
                            .get(&key)
                            .map(|entry_lock| {
                                let entry = entry_lock.lock();
                                entry.is_eviction_pinned() || !entry.is_expired(now_ms)
                            })
                            .unwrap_or(false);
                        if existing_live {
                            Ok((None, None, None, None))
                        } else {
                            let mut ns_counts = self.ns_entry_counts.lock();
                            let mut detached = self.detached_victims.lock();
                            if detached.contains_key(&key) {
                                return Err(AdmittedAllocError::Duplicate);
                            }
                            let ns_count = ns_counts
                                .get(&key.net_ns_id)
                                .map_or(0, NamespaceFlows::count);
                            let first = NamespaceFlows::first(&ns_counts, key.net_ns_id);
                            // See `admission_locked`.
                            let admission = if replacing_expired {
                                Admission::Replace(key)
                            } else {
                                self.admission_locked(
                                    &entries,
                                    &ns_counts,
                                    key.net_ns_id,
                                    first.uid,
                                )
                            };
                            let victim_plan = match admission {
                                Admission::Replace(victim) => Some(victim),
                                Admission::Free | Admission::Full => None,
                            };
                            if admission == Admission::Full {
                                Ok((None, None, None, None))
                            } else {
                                let victim_in_requester_ns = victim_plan
                                    .is_some_and(|victim| victim.net_ns_id == key.net_ns_id);
                                if key.net_ns_id != CT_ROOT_NS
                                    && ns_count.saturating_sub(usize::from(victim_in_requester_ns))
                                        >= ct_effective_max_entries_per_ns()
                                {
                                    Ok((None, None, None, None))
                                } else {
                                    let entry_plan = if victim_plan.is_none() {
                                        entries.capacity_plan_for(1)?
                                    } else {
                                        None
                                    };
                                    // Always prepare a new namespace row when the requester row is
                                    // absent: cross-namespace victims keep their row pinned via
                                    // `rollback_pins` until settlement so rollback never needs
                                    // allocation after `capacity_permit` is released.
                                    let ns_plan = if !ns_counts.contains_key(&key.net_ns_id) {
                                        ns_counts.capacity_plan_for(1)?
                                    } else {
                                        None
                                    };
                                    let detached_plan =
                                        if victim_plan.is_some_and(|victim| victim != key) {
                                            detached.capacity_plan_for(1)?
                                        } else {
                                            None
                                        };
                                    let evict_plan = if victim_plan.is_none() {
                                        self.evict_index.lock().capacity_plan_for_one()?
                                    } else {
                                        None
                                    };
                                    Ok((entry_plan, ns_plan, detached_plan, evict_plan))
                                }
                            }
                        }
                    })();

                    let (entry_plan, ns_plan, detached_plan, evict_plan) = match plans {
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
                    let need_detached = detached_plan.filter(|plan| {
                        prepared_detached
                            .as_ref()
                            .map(|candidate| candidate.capacity() < plan.required())
                            .unwrap_or(true)
                    });
                    let need_evict = evict_plan.filter(|plan| {
                        prepared_evict
                            .as_ref()
                            .map(|candidate| candidate.capacity() < plan.required())
                            .unwrap_or(true)
                    });
                    if need_entries.is_none()
                        && need_ns.is_none()
                        && need_detached.is_none()
                        && need_evict.is_none()
                    {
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
                    if let Some(plan) = need_detached {
                        drop(prepared_detached.take());
                        prepared_detached = match PreparedAdmittedMapCapacity::try_from_plan(plan) {
                            Ok(candidate) => Some(candidate),
                            Err(_) => {
                                self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                                return CtEgressResult::Rejected(Self::resource_rejection(dir));
                            }
                        };
                    }
                    if let Some(plan) = need_evict {
                        drop(prepared_evict.take());
                        prepared_evict = match PreparedAdmittedVecCapacity::try_from_plan(plan) {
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

                let mut retired_entries: Option<
                    RetiredAdmittedMapCapacity<FlowKey, Mutex<ConntrackEntry>>,
                > = None;
                let mut retired_ns: Option<RetiredAdmittedMapCapacity<u64, NamespaceFlows>> = None;
                let mut retired_detached: Option<RetiredAdmittedMapCapacity<FlowKey, ()>> = None;
                let mut retired_evict: Option<RetiredAdmittedVecCapacity<EvictNode>> = None;
                let recheck_plan = {
                    let mut entries = self.entries.write();

                    let mut existing_plan = None;
                    let replacing_expired = if let Some(entry_lock) = entries.get(&key) {
                        let mut entry = entry_lock.lock();
                        match self.classify_existing_egress(&mut entry, key, dir, l4, now_ms) {
                            ExistingEgressPlan::NeedsCapacity => true,
                            plan => {
                                existing_plan = Some(plan);
                                false
                            }
                        }
                    } else {
                        false
                    };

                    if let Some(plan) = existing_plan {
                        drop(entries);
                        plan
                    } else {
                        let initial_state = match proto {
                            IPPROTO_TCP
                                if l4.is_syn() && !l4.is_ack() && !l4.is_fin() && !l4.is_rst() =>
                            {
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
                        let mut detached = self.detached_victims.lock();
                        if detached.contains_key(&key) {
                            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                            return CtEgressResult::Rejected(Self::resource_rejection(dir));
                        }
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
                            self.admission_locked(&entries, &ns_counts, key.net_ns_id, first.uid)
                        };
                        let victim_plan = match admission {
                            Admission::Free if replacing_expired => {
                                Some((key, EgressVictimKind::Expired))
                            }
                            Admission::Free => None,
                            Admission::Replace(victim_key) => {
                                Some((victim_key, EgressVictimKind::Evicted))
                            }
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

                        // Allocate both immutable incarnation and reservation token
                        // before installing prepared capacity or detaching any victim.
                        let Some(incarnation) = alloc_flow_incarnation() else {
                            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                            return CtEgressResult::Rejected(Self::resource_rejection(dir));
                        };
                        let Some(token) = alloc_egress_token() else {
                            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                            return CtEgressResult::Rejected(Self::resource_rejection(dir));
                        };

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
                                            // correctness assertion. A stale/rejected
                                            // candidate must become a normal resource
                                            // rejection instead of halting the kernel.
                                            self.stats
                                                .insert_failed
                                                .fetch_add(1, Ordering::Relaxed);
                                            return CtEgressResult::Rejected(
                                                Self::resource_rejection(dir),
                                            );
                                        }
                                    });
                            }
                            let mut evict_index = self.evict_index.lock();
                            let evict_plan = match evict_index.capacity_plan_for_one() {
                                Ok(plan) => plan,
                                Err(_) => {
                                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                                    return CtEgressResult::Rejected(Self::resource_rejection(dir));
                                }
                            };
                            if let Some(plan) = evict_plan {
                                let Some(candidate) = prepared_evict.take() else {
                                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                                    return CtEgressResult::Rejected(Self::resource_rejection(dir));
                                };
                                if candidate.capacity() < plan.required() {
                                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                                    return CtEgressResult::Rejected(Self::resource_rejection(dir));
                                }
                                retired_evict =
                                    Some(match evict_index.install_prepared_deferred(candidate) {
                                        Ok(retired) => retired,
                                        Err(_) => {
                                            self.stats
                                                .insert_failed
                                                .fetch_add(1, Ordering::Relaxed);
                                            return CtEgressResult::Rejected(
                                                Self::resource_rejection(dir),
                                            );
                                        }
                                    });
                            }
                        }

                        if !ns_counts.contains_key(&key.net_ns_id) {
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
                                retired_ns =
                                    Some(match ns_counts.install_prepared_deferred(candidate) {
                                        Ok(retired) => retired,
                                        Err(_) => {
                                            self.stats
                                                .insert_failed
                                                .fetch_add(1, Ordering::Relaxed);
                                            return CtEgressResult::Rejected(
                                                Self::resource_rejection(dir),
                                            );
                                        }
                                    });
                            }
                        }

                        let detached_victim_needed =
                            victim_plan.is_some_and(|(victim_key, _)| victim_key != key);
                        if detached_victim_needed {
                            let plan = match detached.capacity_plan_for(1) {
                                Ok(plan) => plan,
                                Err(_) => {
                                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                                    return CtEgressResult::Rejected(Self::resource_rejection(dir));
                                }
                            };
                            if let Some(plan) = plan {
                                let Some(candidate) = prepared_detached.take() else {
                                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                                    return CtEgressResult::Rejected(Self::resource_rejection(dir));
                                };
                                if candidate.capacity() < plan.required() {
                                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                                    return CtEgressResult::Rejected(Self::resource_rejection(dir));
                                }
                                retired_detached =
                                    Some(match detached.install_prepared_deferred(candidate) {
                                        Ok(retired) => retired,
                                        Err(_) => {
                                            self.stats
                                                .insert_failed
                                                .fetch_add(1, Ordering::Relaxed);
                                            return CtEgressResult::Rejected(
                                                Self::resource_rejection(dir),
                                            );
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
                                {
                                    let mut evict_index = self.evict_index.lock();
                                    Self::evict_index_remove_locked(
                                        &mut evict_index,
                                        &mut entry.lock(),
                                    );
                                }
                                Some(DetachedEgressVictim {
                                    key: victim_key,
                                    entry,
                                    kind,
                                })
                            }
                            None => None,
                        };

                        let mut entry = ConntrackEntry::new_with_incarnation(
                            key,
                            initial_state,
                            now_ms,
                            dir,
                            incarnation,
                        );
                        entry.local_origin = true;
                        // Index at the entry's nominal unpinned tier BEFORE
                        // attaching `pending_egress` so normal creating-egress
                        // completions never churn `EVICT_TIER_PINNED` or mark
                        // `demoted_ns_slots` unless an eviction actually visits
                        // the entry mid-`queue()` and lazily promotes it.
                        let evict_ok = {
                            let mut evict_index = self.evict_index.lock();
                            Self::evict_index_insert_locked(&mut evict_index, &mut entry).is_ok()
                        };
                        entry.pending_egress = Some(PendingEgress {
                            token,
                            creating: true,
                            new_state: initial_state,
                            decision: CtDecision::New,
                            state_dir: ConntrackDir::Original,
                            l4: *l4,
                            now_ms,
                            tcp_handshake,
                        });
                        if !evict_ok {
                            if let Some(victim) = victim {
                                let victim_evict_ok = {
                                    let mut evict_index = self.evict_index.lock();
                                    Self::evict_index_insert_locked(
                                        &mut evict_index,
                                        &mut victim.entry.lock(),
                                    )
                                    .is_ok()
                                };
                                if !victim_evict_ok {
                                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                                    return CtEgressResult::StateLost { queued: false };
                                }
                                let victim_ns = victim.key.net_ns_id;
                                if let Err((_k, failed_victim)) =
                                    entries.insert_unique_reserved(victim.key, victim.entry)
                                {
                                    let mut evict_index = self.evict_index.lock();
                                    Self::evict_index_remove_locked(
                                        &mut evict_index,
                                        &mut failed_victim.lock(),
                                    );
                                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                                    return CtEgressResult::StateLost { queued: false };
                                }
                                self.bump_ns_insert_gen_locked(&mut ns_counts, victim_ns);
                            }
                            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                            return CtEgressResult::Rejected(Self::resource_rejection(dir));
                        }
                        if let Err((_key, failed_entry)) =
                            entries.insert_unique_reserved(key, Mutex::new(entry))
                        {
                            {
                                let mut evict_index = self.evict_index.lock();
                                Self::evict_index_remove_locked(
                                    &mut evict_index,
                                    &mut failed_entry.lock(),
                                );
                            }
                            // The victim's namespace charge has deliberately not been
                            // changed yet. Restore the detached entry and leave both
                            // ledgers byte-for-byte as they were before this
                            // replacement attempt.
                            if let Some(victim) = victim {
                                let victim_evict_ok = {
                                    let mut evict_index = self.evict_index.lock();
                                    Self::evict_index_insert_locked(
                                        &mut evict_index,
                                        &mut victim.entry.lock(),
                                    )
                                    .is_ok()
                                };
                                if !victim_evict_ok {
                                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                                    return CtEgressResult::StateLost { queued: false };
                                }
                                let victim_ns = victim.key.net_ns_id;
                                if let Err((_k, failed_victim)) =
                                    entries.insert_unique_reserved(victim.key, victim.entry)
                                {
                                    let mut evict_index = self.evict_index.lock();
                                    Self::evict_index_remove_locked(
                                        &mut evict_index,
                                        &mut failed_victim.lock(),
                                    );
                                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                                    return CtEgressResult::StateLost { queued: false };
                                }
                                self.bump_ns_insert_gen_locked(&mut ns_counts, victim_ns);
                            }
                            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                            return CtEgressResult::Rejected(Self::resource_rejection(dir));
                        }
                        self.bump_ns_insert_gen_locked(&mut ns_counts, key.net_ns_id);

                        // Publish namespace accounting as the second half of the
                        // replacement transaction. Keep the victim charge intact
                        // until the new entry is present, and only use operations that
                        // have an explicit inverse on failure.
                        let requester_ns = key.net_ns_id;
                        let victim_ns = victim.as_ref().map(|item| item.key.net_ns_id);
                        let requester_before = ns_counts.get(&requester_ns).copied();
                        let victim_before = victim_ns.and_then(|ns| ns_counts.get(&ns).copied());
                        let same_namespace = victim_ns == Some(requester_ns);

                        let mut pinned_victim_ns: Option<u64> = None;
                        let publication_ok = if same_namespace {
                            requester_before.is_some_and(|count| count.flows > 0)
                        } else if let Some(victim_ns) = victim_ns {
                            if let Some(victim_count) =
                                victim_before.filter(|count| count.flows > 0)
                            {
                                let requester_ok =
                                    if let Some(count) = ns_counts.get_mut(&requester_ns) {
                                        if count.flows == 0 {
                                            count.uid = first.uid;
                                        }
                                        count
                                            .flows
                                            .checked_add(1)
                                            .map(|next| count.flows = next)
                                            .is_some()
                                    } else {
                                        self.insert_ns_count_reserved(
                                            &mut ns_counts,
                                            requester_ns,
                                            first,
                                        )
                                    };
                                if !requester_ok {
                                    false
                                } else if let Some(count) = ns_counts.get_mut(&victim_ns) {
                                    // Keep the victim namespace row pinned across `queue()` so
                                    // rollback can restore `flows += 1` without allocation even
                                    // after `capacity_permit` is released (`net-tcp-stack-9`).
                                    if let Some(next_pins) = count.rollback_pins.checked_add(1) {
                                        debug_assert_eq!(count.flows, victim_count.flows);
                                        count.flows -= 1;
                                        count.rollback_pins = next_pins;
                                        pinned_victim_ns = Some(victim_ns);
                                        true
                                    } else {
                                        false
                                    }
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        } else if let Some(count) = ns_counts.get_mut(&requester_ns) {
                            if count.flows == 0 {
                                count.uid = first.uid;
                            }
                            count
                                .flows
                                .checked_add(1)
                                .map(|next| count.flows = next)
                                .is_some()
                        } else {
                            self.insert_ns_count_reserved(&mut ns_counts, requester_ns, first)
                        };

                        let detached_victim_key = if publication_ok && detached_victim_needed {
                            if let Some(ref v) = victim {
                                if detached.insert_unique_reserved(v.key, ()).is_ok() {
                                    Some(v.key)
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        let publication_ok = publication_ok
                            && (!detached_victim_needed || detached_victim_key.is_some());

                        if !publication_ok {
                            if let Some(vk) = detached_victim_key {
                                detached.remove(&vk);
                            }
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
                                            ns_counts
                                                .insert_unique_reserved(victim_ns, before)
                                                .is_ok()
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
                            let removed_new = entries.remove(&key);
                            let entry_restore_ok = if let Some(ref removed) = removed_new {
                                let mut evict_index = self.evict_index.lock();
                                Self::evict_index_remove_locked(
                                    &mut evict_index,
                                    &mut removed.lock(),
                                );
                                true
                            } else {
                                false
                            };
                            let victim_entry_restore_ok = if let Some(victim) = victim {
                                let evict_ok = {
                                    let mut evict_index = self.evict_index.lock();
                                    Self::evict_index_insert_locked(
                                        &mut evict_index,
                                        &mut victim.entry.lock(),
                                    )
                                    .is_ok()
                                };
                                let victim_ns = victim.key.net_ns_id;
                                if !evict_ok {
                                    false
                                } else if let Err((_k, failed_victim)) =
                                    entries.insert_unique_reserved(victim.key, victim.entry)
                                {
                                    let mut evict_index = self.evict_index.lock();
                                    Self::evict_index_remove_locked(
                                        &mut evict_index,
                                        &mut failed_victim.lock(),
                                    );
                                    false
                                } else {
                                    self.bump_ns_insert_gen_locked(&mut ns_counts, victim_ns);
                                    true
                                }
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
                        drop(detached);
                        drop(ns_counts);
                        drop(entries);
                        ExistingEgressPlan::Reserved(EgressReservation {
                            key,
                            dir,
                            token,
                            created_entry: true,
                            victim,
                            detached_victim_key,
                            pinned_victim_ns,
                        })
                    }
                };

                // Physical frees are after all conntrack locks leave publication.
                drop(retired_evict.take());
                drop(retired_detached.take());
                drop(retired_ns.take());
                drop(retired_entries.take());
                drop(prepared_evict.take());
                drop(prepared_detached.take());
                drop(prepared_ns.take());
                drop(prepared_entries.take());
                // All rollback capacity (entries slot, detached victim key
                // reservation, and pinned victim namespace row) is now owned by
                // `reservation`, so release `capacity_permit` BEFORE running
                // POSTROUTING NAT and physical device transmit (`net-tcp-stack-9`).
                drop(capacity_permit.take());

                match recheck_plan {
                    ExistingEgressPlan::Steady(steady) => {
                        return self.complete_steady_egress(
                            key,
                            dir,
                            l4,
                            now_ms,
                            steady,
                            require_live_incarnation_for_owner,
                            queue,
                            on_settled_live,
                            commit_owner,
                        );
                    }
                    ExistingEgressPlan::Reserved(reservation) => reservation,
                    ExistingEgressPlan::Contended => return CtEgressResult::Contended,
                    ExistingEgressPlan::Rejected(result) => {
                        return CtEgressResult::Rejected(result);
                    }
                    ExistingEgressPlan::NeedsCapacity => {
                        self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                        return CtEgressResult::Rejected(Self::resource_rejection(dir));
                    }
                }
            }
        };

        // `capacity_permit` has already been released: competing CPUs can
        // admit unrelated new flows concurrently while POSTROUTING NAT and
        // physical device transmit run, while `detached_victims` and
        // `NamespaceFlows::rollback_pins` guarantee lossless rollback if
        // `queue()` fails (`net-tcp-stack-9`).
        // Physical NIC queues invoke `on_accept` right after `device.transmit`
        // returns `Ok(())` and BEFORE dropping `dev.lock()` so conntrack state
        // and `on_settled_live` become visible before any RX thread can observe
        // a peer response (R4-A2).
        let mut settled: Option<
            Option<(
                CtUpdateResult,
                bool,
                Option<NonZeroU64>,
                Option<DeferredSimOpenCtPin<'_>>,
            )>,
        > = None;
        let mut on_settled_live = Some(on_settled_live);
        let queue_res = {
            let mut on_accept = || {
                if settled.is_none() {
                    settled = Some(self.finalize_egress_reservation_locked(
                        &mut reservation,
                        || {
                            if let Some(hook) = on_settled_live.take() {
                                hook();
                            }
                        },
                    ));
                }
            };
            queue(&mut on_accept)
        };
        if let Err(error) = queue_res {
            if settled.is_none() {
                if !self.rollback_egress_reservation(&mut reservation) {
                    return CtEgressResult::StateLost { queued: false };
                }
                return CtEgressResult::QueueFailed(error);
            }
            // Defensive: if a caller invoked `on_accept` and still returned Err,
            // fall through to post-settlement cleanup and report `StateLost`.
            self.release_detached_victim_pins(&mut reservation);
            drop(reservation.victim.take());
            if let Some(Some((_, _, drain_inc, post_pin))) = settled {
                drop(post_pin);
                if let Some(incarnation) = drain_inc {
                    #[cfg(test)]
                    self.run_pre_reclaim_hook_for_test();
                    self.reclaim_deferred_drained_entry(&reservation.key, incarnation);
                }
            }
            drop(capacity_permit);
            return CtEgressResult::StateLost { queued: true };
        }

        // Complete finalization for virtual/test queues that did not invoke
        // `on_accept` inside `queue()`, release detached-victim rollback pins,
        // drop detached victims, and reclaim any deferred drained entry BEFORE
        // invoking `commit_owner()`. `post_finalize_pin` remains alive across
        // `commit_owner()` so a `SynRecv + SynAckQueued` entry cannot be
        // temporarily LRU-evicted before socket commit or concurrent crossing
        // SYN-ACK pin acquisition completes (R7-A1).
        let settled_outcome = settled.unwrap_or_else(|| {
            self.finalize_egress_reservation_locked(&mut reservation, || {
                if let Some(hook) = on_settled_live.take() {
                    hook();
                }
            })
        });
        self.release_detached_victim_pins(&mut reservation);
        let Some((result, drained_veto, drain_target, post_finalize_pin)) = settled_outcome else {
            drop(reservation.victim.take());
            return CtEgressResult::StateLost { queued: true };
        };
        // The detached victim may own nested heap allocations. Retire it only
        // after every conntrack/device/count lock has been released.
        drop(reservation.victim.take());
        if let Some(incarnation) = drain_target {
            #[cfg(test)]
            self.run_pre_reclaim_hook_for_test();
            self.reclaim_deferred_drained_entry(&reservation.key, incarnation);
        }
        drop(capacity_permit);
        if drained_veto {
            drop(post_finalize_pin);
            return CtEgressResult::QueuedOwnerStale(result);
        }
        let owner_committed = commit_owner();
        drop(post_finalize_pin);
        if owner_committed {
            CtEgressResult::Committed(result)
        } else {
            CtEgressResult::QueuedOwnerStale(result)
        }
    }

    fn release_detached_victim_pins(&self, reservation: &mut EgressReservation) {
        let detached_key = reservation.detached_victim_key.take();
        let pinned_ns = reservation.pinned_victim_ns.take();
        if let Some(vns) = pinned_ns {
            let mut ns_counts = self.ns_entry_counts.lock();
            Self::unpin_ns_rollback_locked(&mut ns_counts, vns);
        }
        if let Some(vk) = detached_key {
            self.detached_victims.lock().remove(&vk);
        }
    }

    fn rollback_egress_reservation(&self, reservation: &mut EgressReservation) -> bool {
        if !reservation.created_entry {
            let drain_target = {
                let entries = self.entries.read();
                let Some(entry_lock) = entries.get(&reservation.key) else {
                    return false;
                };
                let mut entry = entry_lock.lock();
                if entry.pending_egress.map(|pending| pending.token) != Some(reservation.token) {
                    return false;
                }
                entry.pending_egress = None;
                self.note_possible_demotion(&entry);
                if entry.pending_drain && !entry.is_eviction_pinned() {
                    Some(entry.incarnation)
                } else {
                    None
                }
            };
            if let Some(incarnation) = drain_target {
                self.reclaim_deferred_drained_entry(&reservation.key, incarnation);
            }
            return true;
        }

        let mut entries = self.entries.write();
        let mut ns_counts = self.ns_entry_counts.lock();
        let mut detached = self.detached_victims.lock();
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
            if let Some(vns) = reservation.pinned_victim_ns.take() {
                Self::unpin_ns_rollback_locked(&mut ns_counts, vns);
            }
            if let Some(vk) = reservation.detached_victim_key.take() {
                detached.remove(&vk);
            }
            return false;
        }
        let Some(removed) = entries.remove(&reservation.key) else {
            return false;
        };
        if let Some(vk) = reservation.detached_victim_key.take() {
            detached.remove(&vk);
        }
        let drained = {
            let mut evict_index = self.evict_index.lock();
            let mut removed_guard = removed.lock();
            Self::evict_index_remove_locked(&mut evict_index, &mut removed_guard);
            removed_guard.pending_drain
        };
        // Same-namespace publication never changed the charge. Keep it
        // intact when restoring the last flow of a live namespace; if the
        // namespace already drained, drop the detached same-ns victim instead
        // of resurrecting it into a torn-down namespace.
        let same_ns = reservation
            .victim
            .as_ref()
            .is_some_and(|v| v.key.net_ns_id == reservation.key.net_ns_id);
        if !same_ns || drained {
            Self::dec_ns_entry_count_locked(&mut ns_counts, reservation.key.net_ns_id);
        }

        if let Some(victim) = reservation.victim.take() {
            let victim_drained = victim.entry.lock().pending_drain;
            if (same_ns && drained) || victim_drained {
                if same_ns && !drained {
                    // Same-ns victim was marked `pending_drain` independently:
                    // release its namespace charge instead of restoring it (B5-4).
                    Self::dec_ns_entry_count_locked(&mut ns_counts, reservation.key.net_ns_id);
                }
                if let Some(vns) = reservation.pinned_victim_ns.take() {
                    Self::unpin_ns_rollback_locked(&mut ns_counts, vns);
                }
                self.stats.entries_deleted.fetch_add(1, Ordering::Relaxed);
                self.stats.current_entries.fetch_sub(1, Ordering::Relaxed);
                drop(detached);
                drop(ns_counts);
                drop(entries);
                drop(removed);
                drop(victim);
                return true;
            }
            let victim_ns = victim.key.net_ns_id;
            let (victim_key, victim_entry) = (victim.key, victim.entry);
            let evict_ok = {
                let mut evict_index = self.evict_index.lock();
                Self::evict_index_insert_locked(&mut evict_index, &mut victim_entry.lock()).is_ok()
            };
            if !evict_ok {
                if same_ns {
                    Self::dec_ns_entry_count_locked(&mut ns_counts, reservation.key.net_ns_id);
                }
                if let Some(vns) = reservation.pinned_victim_ns.take() {
                    Self::unpin_ns_rollback_locked(&mut ns_counts, vns);
                }
                reservation.victim = Some(DetachedEgressVictim {
                    key: victim_key,
                    entry: victim_entry,
                    kind: victim.kind,
                });
                return false;
            }
            if let Err((_key, entry)) = entries.insert_unique_reserved(victim_key, victim_entry) {
                {
                    let mut evict_index = self.evict_index.lock();
                    Self::evict_index_remove_locked(&mut evict_index, &mut entry.lock());
                }
                // Keep the detached owner attached to the reservation so a
                // caller can retry cleanup; never panic while unwinding a
                // user-triggered queue failure.
                if same_ns {
                    Self::dec_ns_entry_count_locked(&mut ns_counts, reservation.key.net_ns_id);
                }
                if let Some(vns) = reservation.pinned_victim_ns.take() {
                    Self::unpin_ns_rollback_locked(&mut ns_counts, vns);
                }
                reservation.victim = Some(DetachedEgressVictim {
                    key: victim_key,
                    entry,
                    kind: victim.kind,
                });
                return false;
            }
            self.bump_ns_insert_gen_locked(&mut ns_counts, victim_key.net_ns_id);
            if same_ns {
                return true;
            }
            // Only a root surplus victim can cross namespace boundaries.
            debug_assert_eq!(victim_ns, CT_ROOT_NS);
            let pinned_ns = reservation.pinned_victim_ns.take().unwrap_or(victim_ns);
            if let Some(count) = ns_counts.get_mut(&pinned_ns) {
                count.rollback_pins = count.rollback_pins.saturating_sub(1);
                let Some(next) = count.flows.checked_add(1) else {
                    return false;
                };
                count.flows = next;
            } else if ns_counts
                .insert_unique_reserved(
                    pinned_ns,
                    NamespaceFlows {
                        uid: 0,
                        flows: 1,
                        rollback_pins: 0,
                        insert_gen: self.alloc_insert_gen(),
                    },
                )
                .is_err()
            {
                return false;
            }
        } else if let Some(vns) = reservation.pinned_victim_ns.take() {
            Self::unpin_ns_rollback_locked(&mut ns_counts, vns);
        }
        true
    }

    fn finalize_egress_reservation_locked<S>(
        &self,
        reservation: &mut EgressReservation,
        on_settled_live: S,
    ) -> Option<(
        CtUpdateResult,
        bool,
        Option<NonZeroU64>,
        Option<DeferredSimOpenCtPin<'_>>,
    )>
    where
        S: FnOnce(),
    {
        let entries = self.entries.read();
        let entry_lock = entries.get(&reservation.key)?;
        let mut entry = entry_lock.lock();
        let pending = entry.pending_egress?;
        if pending.token != reservation.token {
            return None;
        }
        let proto = reservation.key.proto;
        let (final_state, final_handshake) =
            if !reservation.created_entry && proto == IPPROTO_TCP && pending.l4.is_rst() {
                // Priority 1: An accepted local RST on an existing flow is
                // authoritative and dominates graceful close / concurrent progress,
                // while preserving committed handshake evidence.
                (
                    CtProtoState::Tcp(TcpCtState::Close),
                    entry.tcp_local_handshake,
                )
            } else if matches!(
                entry.state,
                CtProtoState::Tcp(TcpCtState::Close | TcpCtState::TimeWait)
            ) {
                // Priority 2 & 3: Confirmed terminal state (Close or TimeWait)
                // cannot be resurrected by delayed settlement; preserve committed
                // handshake evidence.
                (entry.state, entry.tcp_local_handshake)
            } else if reservation.created_entry {
                // Priority 4: Newly created (or expired-replacement) entry.
                (pending.new_state, pending.tcp_handshake)
            } else {
                // Priority 5 & 6: Recompute against the current committed state and
                // handshake evidence so concurrent ingress/handshake confirmations
                // remain coherent with the settled transition.
                let (next_state, next_handshake, next_decision) =
                    self.egress_proposal(&entry, pending.state_dir, proto, &pending.l4);
                if next_decision == CtDecision::Invalid {
                    (entry.state, entry.tcp_local_handshake)
                } else {
                    (next_state, next_handshake)
                }
            };
        entry.state = final_state;
        entry.tcp_local_handshake = final_handshake;
        if entry.tcp_generation == 0 && final_handshake != TcpLocalHandshake::None {
            entry.tcp_generation = pending.token;
        }
        entry.update_stats(pending.state_dir, pending.l4.payload_len, pending.now_ms);
        // Publish creation/replacement counters BEFORE releasing pending_egress
        // so a concurrent remove()/drain_ns() cannot decrement current_entries
        // before this entry's increment has occurred.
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
            #[cfg(test)]
            self.note_finalize_counter_published_before_unpin(entry.pending_egress.is_some());
        }
        entry.pending_egress = None;
        let drained_veto = entry.pending_drain;
        // Transfer continuous eviction protection atomically under the same
        // `entry.lock()` across `SynRecv + SynAckQueued` finalization until
        // `commit_owner()` returns so a concurrent crossing SYN-ACK pausing
        // before `pin_deferred_sim_open_incarnation()` can never observe a
        // temporarily LRU-evicted entry (R7-A1).
        let post_finalize_pin = if !drained_veto
            && final_state == CtProtoState::Tcp(TcpCtState::SynRecv)
            && final_handshake == TcpLocalHandshake::SynAckQueued
        {
            entry.deferred_sim_open_pins.checked_add(1).map(|next| {
                entry.deferred_sim_open_pins = next;
                DeferredSimOpenCtPin {
                    table: self,
                    key: reservation.key,
                    incarnation: entry.incarnation,
                }
            })
        } else {
            None
        };
        self.note_possible_demotion(&entry);
        if !drained_veto {
            // Publish socket queue-settlement visibility strictly after
            // conntrack state is finalized and while confirmed non-drained
            // under the entry lock. `on_settled_live` is lock-free.
            on_settled_live();
        }
        let drain_target = if drained_veto && !entry.is_eviction_pinned() {
            Some(entry.incarnation)
        } else {
            None
        };
        let result = CtUpdateResult {
            decision: pending.decision,
            state: final_state,
            dir: reservation.dir,
            resource_exhausted: false,
        };
        drop(entry);
        drop(entries);
        Some((result, drained_veto, drain_target, post_finalize_pin))
    }

    /// Reclaim an entry previously marked `pending_drain` by `drain_ns()` once
    /// its final structural or steady-state egress pin has released, settling
    /// both global and per-namespace counters without requiring a second
    /// `drain_ns()` call.
    fn reclaim_deferred_drained_entry(&self, key: &FlowKey, incarnation: NonZeroU64) -> bool {
        let mut entries = self.entries.write();
        let mut ns_counts = self.ns_entry_counts.lock();
        let removable = entries.get(key).is_some_and(|entry_lock| {
            let entry = entry_lock.lock();
            entry.incarnation == incarnation && entry.pending_drain && !entry.is_eviction_pinned()
        });
        if removable {
            if let Some(removed) = entries.remove(key) {
                let mut evict_index = self.evict_index.lock();
                Self::evict_index_remove_locked(&mut evict_index, &mut removed.lock());
                drop(evict_index);
                Self::dec_ns_entry_count_locked(&mut ns_counts, key.net_ns_id);
                self.stats.entries_deleted.fetch_add(1, Ordering::Relaxed);
                self.stats.current_entries.fetch_sub(1, Ordering::Relaxed);
                return true;
            }
        }
        false
    }

    /// Create a new conntrack entry and return its atomic ingress observation.
    fn create_entry_with_observation(
        &self,
        key: FlowKey,
        dir: ConntrackDir,
        proto: u8,
        l4: &L4Meta,
        now_ms: u64,
    ) -> (CtUpdateResult, CtIngressObservation) {
        // Determine initial state first (before acquiring lock)
        let initial_state = match proto {
            IPPROTO_TCP => {
                if l4.is_syn() && !l4.is_ack() && !l4.is_fin() && !l4.is_rst() {
                    CtProtoState::Tcp(TcpCtState::SynSent)
                } else {
                    // Non-SYN packet without existing entry - invalid
                    self.stats
                        .invalid_transitions
                        .fetch_add(1, Ordering::Relaxed);
                    return (
                        CtUpdateResult {
                            decision: CtDecision::Invalid,
                            state: CtProtoState::Tcp(TcpCtState::None),
                            dir,
                            resource_exhausted: false,
                        },
                        CtIngressObservation::Absent,
                    );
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
                return (Self::resource_rejection(dir), CtIngressObservation::Absent);
            }
        };

        // Detached prepare: snapshot only fixed metadata under the locks, then
        // allocate and reserve with no conntrack lock held. Every new-flow
        // publication owns `capacity_permit`, so no competitor can invalidate
        // the required length between this snapshot and the write recheck.
        let plans: Result<
            (
                Option<CapacityPlan>,
                Option<CapacityPlan>,
                Option<CapacityPlan>,
            ),
            AdmittedAllocError,
        > = (|| {
            let mut entries = self.entries.write();
            let existing_live = entries
                .get(&key)
                .map(|entry_lock| {
                    let entry = entry_lock.lock();
                    !entry.can_replace_expired(now_ms)
                })
                .unwrap_or(false);
            if existing_live {
                return Ok((None, None, None));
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
            let evict_plan = if replacing_expired || table_full {
                None
            } else {
                self.evict_index.lock().capacity_plan_for_one()?
            };
            Ok((entry_plan, ns_plan, evict_plan))
        })();
        let (entry_plan, ns_plan, evict_plan) = match plans {
            Ok(plans) => plans,
            Err(_) => {
                self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                return (Self::resource_rejection(dir), CtIngressObservation::Absent);
            }
        };
        let mut prepared_entries: Option<
            PreparedAdmittedMapCapacity<FlowKey, Mutex<ConntrackEntry>>,
        > = match entry_plan {
            Some(plan) => match PreparedAdmittedMapCapacity::try_from_plan(plan) {
                Ok(candidate) => Some(candidate),
                Err(_) => {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return (Self::resource_rejection(dir), CtIngressObservation::Absent);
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
                        return (Self::resource_rejection(dir), CtIngressObservation::Absent);
                    }
                },
                None => None,
            };
        let mut prepared_evict: Option<PreparedAdmittedVecCapacity<EvictNode>> = match evict_plan {
            Some(plan) => match PreparedAdmittedVecCapacity::try_from_plan(plan) {
                Ok(candidate) => Some(candidate),
                Err(_) => {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return (Self::resource_rejection(dir), CtIngressObservation::Absent);
                }
            },
            None => None,
        };
        let mut retired_entries: Option<
            RetiredAdmittedMapCapacity<FlowKey, Mutex<ConntrackEntry>>,
        > = None;
        let mut retired_ns: Option<RetiredAdmittedMapCapacity<u64, NamespaceFlows>> = None;
        let mut retired_evict: Option<RetiredAdmittedVecCapacity<EvictNode>> = None;

        // Insert entry
        let mut entries = self.entries.write();
        if self.detached_victims.lock().contains_key(&key) {
            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
            return (Self::resource_rejection(dir), CtIngressObservation::Absent);
        }

        // Double-check after acquiring write lock
        // Entry was inserted concurrently. Reuse the packet's real
        // direction (`dir`) instead of calling update_on_packet with normalized
        // (ip_lo, ip_hi) which would re-normalize and lose direction information.
        let mut replacing_expired = false;
        if let Some(entry_lock) = entries.get(&key) {
            let mut entry = entry_lock.lock();

            if !entry.has_committed_state() {
                return (
                    CtUpdateResult {
                        decision: CtDecision::Invalid,
                        state: entry.state,
                        dir,
                        resource_exhausted: false,
                    },
                    CtIngressObservation::ObservedNonAdmitted(entry.incarnation),
                );
            }

            // If the existing entry is expired, never destroy an active
            // egress reservation; otherwise defer removal until after
            // incarnation allocation succeeds.
            if entry.is_expired(now_ms) {
                if entry.is_eviction_pinned() {
                    return (
                        CtUpdateResult {
                            decision: CtDecision::Invalid,
                            state: entry.state,
                            dir,
                            resource_exhausted: false,
                        },
                        CtIngressObservation::ObservedNonAdmitted(entry.incarnation),
                    );
                }
                replacing_expired = true;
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
                    return (
                        CtUpdateResult {
                            decision,
                            state: entry.state,
                            dir,
                            resource_exhausted: false,
                        },
                        CtIngressObservation::ObservedNonAdmitted(entry.incarnation),
                    );
                }

                entry.state = new_state;
                self.note_possible_demotion(&entry);
                entry.update_stats(state_dir, l4.payload_len, now_ms);
                let incarnation = entry.incarnation;

                // Propagate actual decision from state machine
                // (double-check path after write-lock acquisition).
                return (
                    CtUpdateResult {
                        decision,
                        state: new_state,
                        dir,
                        resource_exhausted: false,
                    },
                    CtIngressObservation::Committed(incarnation),
                );
            } // else (non-expired)
        }

        // Allocate immutable flow incarnation BEFORE any destructive structural
        // mutation (expired-entry removal, capacity install, or victim eviction).
        let Some(incarnation) = alloc_flow_incarnation() else {
            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
            return (Self::resource_rejection(dir), CtIngressObservation::Absent);
        };

        if replacing_expired {
            if let Some(removed) = entries.remove(&key) {
                {
                    let mut evict_index = self.evict_index.lock();
                    Self::evict_index_remove_locked(&mut evict_index, &mut removed.lock());
                }
                self.dec_ns_entry_count(key.net_ns_id);
                self.stats.timeout_deletes.fetch_add(1, Ordering::Relaxed);
                self.stats.entries_deleted.fetch_add(1, Ordering::Relaxed);
                self.stats.current_entries.fetch_sub(1, Ordering::Relaxed);
            }
        }

        // Reserve every potentially-growing metadata
        // store before eviction or publication. Requester quota is deliberately
        // checked first so a saturated namespace cannot evict another tenant.
        let mut ns_counts = self.ns_entry_counts.lock();
        // See `admission_locked`. The victim
        // is removed only after the namespace row is in place, so a metadata
        // failure rejects the new flow without having evicted one.
        let first = NamespaceFlows::first(&ns_counts, key.net_ns_id);
        let victim = match self.admission_locked(&entries, &ns_counts, key.net_ns_id, first.uid) {
            Admission::Free => None,
            Admission::Replace(victim) => Some(victim),
            Admission::Full => {
                self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                return (
                    CtUpdateResult {
                        decision: CtDecision::Invalid,
                        state: CtProtoState::Other,
                        dir,
                        resource_exhausted: true,
                    },
                    CtIngressObservation::Absent,
                );
            }
        };
        let ns_row_exists = ns_counts.get(&key.net_ns_id).is_some();

        if !ns_row_exists {
            let plan = match ns_counts.capacity_plan_for(1) {
                Ok(plan) => plan,
                Err(_) => {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return (Self::resource_rejection(dir), CtIngressObservation::Absent);
                }
            };
            if let Some(plan) = plan {
                let Some(candidate) = prepared_ns.take() else {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return (Self::resource_rejection(dir), CtIngressObservation::Absent);
                };
                if candidate.capacity() < plan.required() {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return (Self::resource_rejection(dir), CtIngressObservation::Absent);
                }
                retired_ns = Some(match ns_counts.install_prepared_deferred(candidate) {
                    Ok(retired) => retired,
                    Err(_) => {
                        self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                        return (Self::resource_rejection(dir), CtIngressObservation::Absent);
                    }
                });
            }
        }

        if victim.is_some() && !self.evict_victim_locked(&mut entries, &mut ns_counts, victim) {
            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
            return (Self::resource_rejection(dir), CtIngressObservation::Absent);
        }

        let table_full = entries.len() >= ct_effective_max_entries();
        if !table_full {
            let plan = match entries.capacity_plan_for(1) {
                Ok(plan) => plan,
                Err(_) => {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return (Self::resource_rejection(dir), CtIngressObservation::Absent);
                }
            };
            if let Some(plan) = plan {
                let Some(candidate) = prepared_entries.take() else {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return (Self::resource_rejection(dir), CtIngressObservation::Absent);
                };
                if candidate.capacity() < plan.required() {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return (Self::resource_rejection(dir), CtIngressObservation::Absent);
                }
                retired_entries = Some(match entries.install_prepared_deferred(candidate) {
                    Ok(retired) => retired,
                    Err(_) => {
                        self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                        return (Self::resource_rejection(dir), CtIngressObservation::Absent);
                    }
                });
            }
            let mut evict_index = self.evict_index.lock();
            let evict_plan = match evict_index.capacity_plan_for_one() {
                Ok(plan) => plan,
                Err(_) => {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return (Self::resource_rejection(dir), CtIngressObservation::Absent);
                }
            };
            if let Some(plan) = evict_plan {
                let Some(candidate) = prepared_evict.take() else {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return (Self::resource_rejection(dir), CtIngressObservation::Absent);
                };
                if candidate.capacity() < plan.required() {
                    self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                    return (Self::resource_rejection(dir), CtIngressObservation::Absent);
                }
                retired_evict = Some(match evict_index.install_prepared_deferred(candidate) {
                    Ok(retired) => retired,
                    Err(_) => {
                        self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                        return (Self::resource_rejection(dir), CtIngressObservation::Absent);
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
            return (
                CtUpdateResult {
                    decision: CtDecision::Invalid,
                    state: CtProtoState::Other,
                    dir,
                    resource_exhausted: true,
                },
                CtIngressObservation::Absent,
            );
        }

        // Pass initiator_dir to track the true connection initiator.
        // The first packet's direction (dir) is the initiator direction.
        let mut entry =
            ConntrackEntry::new_with_incarnation(key, initial_state, now_ms, dir, incarnation);
        // Use Original for stats since this is the first packet from initiator
        entry.update_stats(ConntrackDir::Original, l4.payload_len, now_ms);
        let evict_ok = {
            let mut evict_index = self.evict_index.lock();
            Self::evict_index_insert_locked(&mut evict_index, &mut entry).is_ok()
        };
        if !evict_ok {
            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
            return (Self::resource_rejection(dir), CtIngressObservation::Absent);
        }

        // Both backing stores have capacity now. Keep defensive error handling
        // so a future map implementation change cannot make admission fail open.
        if let Err((_key, failed_entry)) = entries.insert_unique_reserved(key, Mutex::new(entry)) {
            {
                let mut evict_index = self.evict_index.lock();
                Self::evict_index_remove_locked(&mut evict_index, &mut failed_entry.lock());
            }
            self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
            return (Self::resource_rejection(dir), CtIngressObservation::Absent);
        }
        self.bump_ns_insert_gen_locked(&mut ns_counts, key.net_ns_id);

        if let Some(count) = ns_counts.get_mut(&key.net_ns_id) {
            if count.flows == 0 {
                count.uid = first.uid;
            }
            count.flows += 1;
        } else {
            let mut first = first;
            first.insert_gen = self.alloc_insert_gen();
            if ns_counts
                .insert_unique_reserved(key.net_ns_id, first)
                .is_err()
            {
                // Transactional rollback: no flow may remain published without its
                // namespace charge.
                if let Some(removed) = entries.remove(&key) {
                    let mut evict_index = self.evict_index.lock();
                    Self::evict_index_remove_locked(&mut evict_index, &mut removed.lock());
                }
                self.stats.insert_failed.fetch_add(1, Ordering::Relaxed);
                return (
                    CtUpdateResult {
                        decision: CtDecision::Invalid,
                        state: CtProtoState::Other,
                        dir,
                        resource_exhausted: true,
                    },
                    CtIngressObservation::Absent,
                );
            }
        }

        self.stats.entries_created.fetch_add(1, Ordering::Relaxed);
        self.stats.current_entries.fetch_add(1, Ordering::Relaxed);

        drop(ns_counts);
        drop(entries);
        drop(retired_evict.take());
        drop(retired_ns.take());
        drop(retired_entries.take());
        drop(prepared_evict.take());
        drop(prepared_ns.take());
        drop(prepared_entries.take());
        drop(capacity_permit);

        (
            CtUpdateResult {
                decision: CtDecision::New,
                state: initial_state,
                dir,
                resource_exhausted: false,
            },
            CtIngressObservation::Committed(incarnation),
        )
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
        if proto != IPPROTO_TCP || l4.is_rst() {
            return entry.tcp_local_handshake;
        }
        if entry.tcp_local_handshake == TcpLocalHandshake::Complete {
            return TcpLocalHandshake::Complete;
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

    fn entry_handshake_commit_eligible(
        entry: &ConntrackEntry,
        expected_incarnation: Option<NonZeroU64>,
    ) -> bool {
        if !entry.has_committed_state() {
            return false;
        }
        if let Some(incarnation) = expected_incarnation {
            if entry.incarnation != incarnation {
                return false;
            }
        }
        entry.state == CtProtoState::Tcp(TcpCtState::SynRecv)
            && entry.tcp_local_handshake == TcpLocalHandshake::SynAckQueued
    }

    /// Pin `incarnation` against temporary LRU/expiry eviction while valid
    /// crossing simultaneous-open SYN-ACK evidence is staged on `TcpSocketState`
    /// awaiting local SYN-ACK settlement (R6-A1).
    pub(crate) fn pin_deferred_sim_open_incarnation(
        &self,
        net_ns_id: u64,
        src_ip: Ipv4Addr,
        dst_ip: Ipv4Addr,
        src_port: u16,
        dst_port: u16,
        incarnation: NonZeroU64,
    ) -> Option<DeferredSimOpenCtPin<'_>> {
        let (key, _) =
            FlowKey::from_packet(net_ns_id, IPPROTO_TCP, src_ip, dst_ip, src_port, dst_port);
        let entries = self.entries.read();
        let entry_lock = entries.get(&key)?;
        let mut entry = entry_lock.lock();
        if entry.incarnation != incarnation
            || entry.pending_drain
            || entry.pending_egress.is_some_and(|p| p.l4.is_rst())
            || matches!(
                entry.state,
                CtProtoState::Tcp(TcpCtState::Close | TcpCtState::TimeWait)
            )
        {
            return None;
        }
        entry.deferred_sim_open_pins = entry.deferred_sim_open_pins.checked_add(1)?;
        Some(DeferredSimOpenCtPin {
            table: self,
            key,
            incarnation,
        })
    }

    /// Pin an eligible flow incarnation for passive or simultaneous-open
    /// handshake completion across lock-free socket publication.
    ///
    /// Rejects flows that already have a pending local RST, a deferred
    /// namespace drain, or an active handshake pin. While the returned RAII pin
    /// is held, structural removal, eviction, sweep, drain, expiry replacement,
    /// direct handshake commits, and competing state-changing egress cannot
    /// invalidate or discard this flow incarnation.
    pub(crate) fn begin_tcp_ingress_handshake_commit(
        &self,
        net_ns_id: u64,
        src_ip: Ipv4Addr,
        dst_ip: Ipv4Addr,
        src_port: u16,
        dst_port: u16,
        incarnation: NonZeroU64,
    ) -> Option<TcpIngressHandshakePin<'_>> {
        let (key, _) =
            FlowKey::from_packet(net_ns_id, IPPROTO_TCP, src_ip, dst_ip, src_port, dst_port);
        let entries = self.entries.read();
        let entry_lock = entries.get(&key)?;
        let mut entry = entry_lock.lock();
        if entry.pending_handshake_commit
            || entry.pending_drain
            || entry.pending_egress.is_some_and(|p| p.l4.is_rst())
        {
            return None;
        }
        if !Self::entry_handshake_commit_eligible(&entry, Some(incarnation)) {
            return None;
        }
        entry.pending_handshake_commit = true;
        Some(TcpIngressHandshakePin {
            table: self,
            key,
            incarnation,
            armed: true,
        })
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
        self.commit_tcp_ingress_handshake_inner(net_ns_id, src_ip, dst_ip, src_port, dst_port, None)
    }

    /// Incarnation-bound variant of [`Self::commit_tcp_ingress_handshake`].
    /// Requires the exact `NonZeroU64` flow incarnation observed during ingress
    /// classification and refuses to mutate any replacement flow.
    pub(crate) fn commit_tcp_ingress_handshake_for_incarnation(
        &self,
        net_ns_id: u64,
        src_ip: Ipv4Addr,
        dst_ip: Ipv4Addr,
        src_port: u16,
        dst_port: u16,
        incarnation: NonZeroU64,
    ) -> bool {
        self.commit_tcp_ingress_handshake_inner(
            net_ns_id,
            src_ip,
            dst_ip,
            src_port,
            dst_port,
            Some(incarnation),
        )
    }

    fn commit_tcp_ingress_handshake_inner(
        &self,
        net_ns_id: u64,
        src_ip: Ipv4Addr,
        dst_ip: Ipv4Addr,
        src_port: u16,
        dst_port: u16,
        expected_incarnation: Option<NonZeroU64>,
    ) -> bool {
        let (key, _) =
            FlowKey::from_packet(net_ns_id, IPPROTO_TCP, src_ip, dst_ip, src_port, dst_port);
        let entries = self.entries.read();
        let Some(entry_lock) = entries.get(&key) else {
            return false;
        };
        let mut entry = entry_lock.lock();
        if entry.pending_handshake_commit || entry.pending_drain {
            return false;
        }
        if !Self::entry_handshake_commit_eligible(&entry, expected_incarnation) {
            return false;
        }
        entry.state = CtProtoState::Tcp(TcpCtState::Established);
        entry.tcp_local_handshake = TcpLocalHandshake::Complete;
        true
    }

    pub(crate) fn tcp_close_token(&self, key: &FlowKey) -> Option<TcpCloseToken> {
        let entries = self.entries.read();
        let entry = entries.get(key)?.lock();
        if !entry.has_committed_state()
            || entry.tcp_generation == 0
            || entry.tcp_local_handshake != TcpLocalHandshake::Complete
            || !matches!(entry.state, CtProtoState::Tcp(_))
        {
            return None;
        }
        Some(TcpCloseToken(NonZeroU64::new(entry.tcp_generation)?))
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
        if !entry.has_committed_state()
            || entry.pending_handshake_commit
            || entry.tcp_generation != token.0.get()
            || entry.state == CtProtoState::Tcp(TcpCtState::Close)
        {
            return false;
        }
        entry.state = CtProtoState::Tcp(TcpCtState::TimeWait);
        self.note_possible_demotion(&entry);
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
        self.commit_tcp_ingress_reset_inner(net_ns_id, src_ip, dst_ip, src_port, dst_port, None)
    }

    /// Incarnation-bound variant of [`Self::commit_tcp_ingress_reset`].
    /// Requires the exact `NonZeroU64` flow incarnation observed during ingress
    /// classification and refuses to clobber a provisional creating entry or a
    /// replacement flow that reused the same 5-tuple.
    pub(crate) fn commit_tcp_ingress_reset_for_incarnation(
        &self,
        net_ns_id: u64,
        src_ip: Ipv4Addr,
        dst_ip: Ipv4Addr,
        src_port: u16,
        dst_port: u16,
        incarnation: NonZeroU64,
    ) -> bool {
        self.commit_tcp_ingress_reset_inner(
            net_ns_id,
            src_ip,
            dst_ip,
            src_port,
            dst_port,
            Some(incarnation),
        )
    }

    fn commit_tcp_ingress_reset_inner(
        &self,
        net_ns_id: u64,
        src_ip: Ipv4Addr,
        dst_ip: Ipv4Addr,
        src_port: u16,
        dst_port: u16,
        expected_incarnation: Option<NonZeroU64>,
    ) -> bool {
        let (key, _) =
            FlowKey::from_packet(net_ns_id, IPPROTO_TCP, src_ip, dst_ip, src_port, dst_port);
        let entries = self.entries.read();
        let Some(entry_lock) = entries.get(&key) else {
            return false;
        };
        let mut entry = entry_lock.lock();
        if !entry.has_committed_state() || !matches!(entry.state, CtProtoState::Tcp(_)) {
            return false;
        }
        if let Some(incarnation) = expected_incarnation {
            if entry.incarnation != incarnation {
                return false;
            }
        }
        // If an exclusive handshake pin is currently armed, defer `Close` to
        // pin commit/drop so the pinned handshake settles atomically and fails
        // closed if the socket raced with a validated reset.
        if entry.pending_handshake_commit {
            entry.pending_ingress_reset = true;
            return true;
        }
        // Finalization preserves committed `Close` against any pending
        // non-creating reservation, and rollback leaves `state` as set here.
        entry.state = CtProtoState::Tcp(TcpCtState::Close);
        self.note_possible_demotion(&entry);
        true
    }

    /// Remove an entry by key.
    pub fn remove(&self, key: &FlowKey) -> bool {
        let mut entries = self.entries.write();
        if entries
            .get(key)
            .is_some_and(|entry_lock| entry_lock.lock().is_structurally_pinned())
        {
            return false;
        }
        if let Some(removed) = entries.remove(key) {
            {
                let mut evict_index = self.evict_index.lock();
                Self::evict_index_remove_locked(&mut evict_index, &mut removed.lock());
            }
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
            if c.flows == 0 && c.rollback_pins == 0 {
                counts.remove(&ns_id);
            }
        }
    }

    /// Release one cross-namespace victim rollback row pin under `ns_entry_counts`.
    fn unpin_ns_rollback_locked(counts: &mut AdmittedMap<u64, NamespaceFlows>, ns_id: u64) {
        if let Some(c) = counts.get_mut(&ns_id) {
            c.rollback_pins = c.rollback_pins.saturating_sub(1);
            if c.flows == 0 && c.rollback_pins == 0 {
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
        let Some(removed) = entries.remove(&victim_key) else {
            return false;
        };
        {
            let mut evict_index = self.evict_index.lock();
            Self::evict_index_remove_locked(&mut evict_index, &mut removed.lock());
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
        &self,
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
        match self.lru_victim_in_ns_locked(entries, scope) {
            Some(victim) => Admission::Replace(victim),
            None => Admission::Full,
        }
    }

    /// Select ordinary victims before UDP streams, remote-origin before local
    /// within each tier, then oldest first with a stable key tie-break.
    /// Established TCP and pending egress are never victims.
    ///
    /// Uses the arena-AVL `evict_index` (lazily re-keyed on timestamp/tier drift
    /// and per-namespace protected/pinned demotion) so victim selection runs in
    /// O(log N) per eviction with zero `memmove` (#457 `net-filter-l2l3-1`).
    fn lru_victim_in_ns_locked(
        &self,
        entries: &AdmittedMap<FlowKey, Mutex<ConntrackEntry>>,
        ns: u64,
    ) -> Option<FlowKey> {
        let mut evict = self.evict_index.lock();
        let (ns_demoted, overflow) = self.take_ns_demoted(ns);
        if overflow {
            // Rare overflow fallback (> CT_DEMOTED_NS_SLOTS concurrent demoting
            // namespaces): jump directly to each namespace's protected/pinned
            // tier via O(log N) AVL seeks, skipping all eligible entries.
            let mut probe = EvictKey::ns_protected_min(0);
            while let Some((slot, ev_key)) = evict.first_at_or_after(&probe) {
                if ev_key.tier < EVICT_TIER_PROTECTED {
                    probe = EvictKey::ns_protected_min(ev_key.net_ns_id);
                    continue;
                }
                let next_probe = evict.first_strictly_after(&ev_key).map(|(_, k)| k);
                if let Some(entry_lock) = entries.get(&ev_key.key) {
                    let mut entry = entry_lock.lock();
                    let cur_key = EvictKey::from_entry(&entry);
                    if cur_key.tier < EVICT_TIER_PROTECTED {
                        if entry.evict_slot != Some(slot) {
                            evict.remove_slot(slot);
                        }
                        let rekey_ok =
                            Self::evict_index_insert_locked(&mut evict, &mut entry).is_ok();
                        debug_assert!(rekey_ok, "AVL lazy rekey must reuse freed slot");
                    }
                } else {
                    evict.remove_slot(slot);
                }
                match next_probe {
                    Some(k) => probe = k,
                    None => break,
                }
            }
        } else if ns_demoted {
            // Common path: strictly scoped to `ns`'s protected/pinned tier range.
            let ns_max = EvictKey::ns_max(ns);
            let mut probe = EvictKey::ns_protected_min(ns);
            while let Some((slot, ev_key)) = evict.first_at_or_after(&probe) {
                if ev_key > ns_max {
                    break;
                }
                let next_probe = evict.first_strictly_after(&ev_key).map(|(_, k)| k);
                if let Some(entry_lock) = entries.get(&ev_key.key) {
                    let mut entry = entry_lock.lock();
                    let cur_key = EvictKey::from_entry(&entry);
                    if cur_key.tier < EVICT_TIER_PROTECTED {
                        if entry.evict_slot != Some(slot) {
                            evict.remove_slot(slot);
                        }
                        let rekey_ok =
                            Self::evict_index_insert_locked(&mut evict, &mut entry).is_ok();
                        debug_assert!(rekey_ok, "AVL lazy rekey must reuse freed slot");
                    }
                } else {
                    evict.remove_slot(slot);
                }
                match next_probe {
                    Some(k) => probe = k,
                    None => break,
                }
            }
        }

        let min_key = EvictKey::ns_min(ns);
        let max_eligible = EvictKey::ns_max_eligible(ns);
        loop {
            let Some((slot, ev_key)) = evict.first_at_or_after(&min_key) else {
                return None;
            };
            if ev_key > max_eligible {
                return None;
            }
            #[cfg(test)]
            self.lru_victim_visits.fetch_add(1, Ordering::Relaxed);
            let Some(entry_lock) = entries.get(&ev_key.key) else {
                evict.remove_slot(slot);
                continue;
            };
            let mut entry = entry_lock.lock();
            let cur_key = EvictKey::from_entry(&entry);
            if cur_key != ev_key {
                if entry.evict_slot != Some(slot) {
                    evict.remove_slot(slot);
                }
                let rekey_ok = Self::evict_index_insert_locked(&mut evict, &mut entry).is_ok();
                debug_assert!(rekey_ok, "AVL lazy rekey must reuse freed slot");
                continue;
            }
            if cur_key.tier > EVICT_TIER_UDP_STREAM {
                return None;
            }
            return Some(ev_key.key);
        }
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
                if entry.can_replace_expired(now_ms) {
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
                        if entry.can_replace_expired(now_ms) {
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
                // Re-verify expiry and structural pins under the write lock to prevent
                // deleting a newly created/refreshed or pinned active flow (TOCTOU).
                let removable = entries
                    .get(key)
                    .is_some_and(|entry_lock| entry_lock.lock().can_replace_expired(now_ms));
                if removable {
                    if let Some(removed) = entries.remove(key) {
                        {
                            let mut evict_index = self.evict_index.lock();
                            Self::evict_index_remove_locked(&mut evict_index, &mut removed.lock());
                        }
                        actually_removed += 1;
                        // Decrement per-namespace entry count.
                        self.dec_ns_entry_count(key.net_ns_id);
                    }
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
        self.drain_ns_with_batch_limit(ns_id, CT_DRAIN_BATCH_SIZE)
    }

    fn drain_ns_with_batch_limit(&self, ns_id: u64, batch_limit: usize) -> usize {
        // Remove ONLY the rows of `ns_id` using O(log N) range bounds in
        // bounded batches, releasing `entries.write()`, `ns_entry_counts`, and
        // `evict_index` between batches so destroying a namespace never walks
        // unrelated namespaces or stalls packet processing across the whole
        // table (#457 `net-filter-l2l3-1`).
        //
        // Every lock hold inspects at most `limit` rows. Cursor advances only
        // past retained pinned entries; once the end of `ns_id` is reached
        // after skipping pinned entries, a bounded batch-by-batch prefix pass
        // sweeps `[ns_min..=ns_max]` so any unpinned rollback OR newly inserted
        // pinned entry behind the cursor is removed or marked `pending_drain`.
        // `ns_entry_counts` is decremented strictly via
        // `dec_ns_entry_count_locked` (never unconditionally removed), which
        // also preserves rows held alive by `rollback_pins > 0` for in-flight
        // cross-namespace evictions (`net-tcp-stack-9`).
        let limit = batch_limit.max(1);
        let mut removed: u64 = 0;
        let mut pinned_cursor: Option<FlowKey> = None;
        let mut pass_made_progress = false;
        let mut full_sweep_started = false;
        let mut sweep_start_gen: u64 = 0;
        #[cfg(test)]
        let mut batch_index: usize = 0;
        loop {
            let mut batch_removed: u64 = 0;
            let mut batch_newly_marked = false;
            let mut continue_draining = false;
            {
                let mut entries = self.entries.write();
                // Keep the namespace-count and eviction-index ledgers under the
                // canonical entries -> counts -> evict_index -> entry lock order.
                let mut ns_counts = self.ns_entry_counts.lock();
                if pinned_cursor.is_none() {
                    sweep_start_gen = ns_counts.get(&ns_id).map_or(0, |r| r.insert_gen);
                }
                let mut evict_index = self.evict_index.lock();
                let start_bound = match pinned_cursor {
                    Some(prev) => core::ops::Bound::Excluded(prev),
                    None => core::ops::Bound::Included(FlowKey::ns_min(ns_id)),
                };
                let end_bound = core::ops::Bound::Included(FlowKey::ns_max(ns_id));
                let mut visited = 0usize;
                let mut last_key: Option<FlowKey> = None;
                let mut reached_limit = false;
                for (k, _) in entries.range((start_bound, end_bound)) {
                    last_key = Some(*k);
                    visited += 1;
                    if visited >= limit {
                        reached_limit = true;
                        break;
                    }
                }
                if let Some(batch_end) = last_key {
                    let mut last_pinned: Option<FlowKey> = None;
                    entries.retain_range(
                        (start_bound, core::ops::Bound::Included(batch_end)),
                        |key, entry_lock| {
                            let mut entry = entry_lock.lock();
                            if entry.is_eviction_pinned() {
                                // Mark every pinned entry for immediate deferred teardown
                                // when its last pin clears (R4-A3 / B4-1).
                                if !entry.pending_drain {
                                    entry.pending_drain = true;
                                    batch_newly_marked = true;
                                }
                                last_pinned = Some(*key);
                                return true;
                            }
                            Self::evict_index_remove_locked(&mut evict_index, &mut entry);
                            batch_removed += 1;
                            Self::dec_ns_entry_count_locked(&mut ns_counts, key.net_ns_id);
                            false
                        },
                    );
                    if let Some(pinned_key) = last_pinned {
                        pinned_cursor = Some(pinned_key);
                    }
                    if batch_removed > 0 || batch_newly_marked {
                        pass_made_progress = true;
                    }
                    if reached_limit {
                        continue_draining = true;
                    }
                }
                if !continue_draining {
                    // If we skipped over pinned entries earlier in this pass,
                    // run a bounded full sweep from `ns_min` and repeat
                    // whenever any pass deletes an entry, marks a newly
                    // arrived pinned entry, or sees a concurrent insertion /
                    // rollback for `ns_id` (`cur_gen != sweep_start_gen`) while
                    // the lock was released between batches.
                    let cur_gen = ns_counts.get(&ns_id).map_or(0, |r| r.insert_gen);
                    if pinned_cursor.is_some()
                        && (!full_sweep_started || pass_made_progress || cur_gen != sweep_start_gen)
                    {
                        pinned_cursor = None;
                        pass_made_progress = false;
                        full_sweep_started = true;
                        continue_draining = true;
                    }
                }
            }
            #[cfg(test)]
            {
                self.drain_batch_releases.fetch_add(1, Ordering::Relaxed);
                batch_index += 1;
                let hook_opt = self.drain_after_batch_hook.lock().take();
                if let Some(mut hook) = hook_opt {
                    hook(batch_index);
                    let mut slot = self.drain_after_batch_hook.lock();
                    if slot.is_none() {
                        *slot = Some(hook);
                    }
                }
            }
            if batch_removed > 0 {
                removed += batch_removed;
                self.stats
                    .entries_deleted
                    .fetch_add(batch_removed, Ordering::Relaxed);
                self.stats
                    .current_entries
                    .fetch_sub(batch_removed as u32, Ordering::Relaxed);
            }
            if !continue_draining {
                break;
            }
        }
        self.clear_ns_demoted(ns_id);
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
#[cfg(test)]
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
    ct_process_tcp_with_incarnation(
        net_ns_id,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        tcp_flags,
        payload_len,
        now_ms,
    )
    .0
}

/// Process a TCP packet through conntrack and return the atomic
/// [`CtIngressObservation`] captured under the same entry lock (R5-A4 / B5-3).
#[allow(clippy::too_many_arguments)]
pub(crate) fn ct_process_tcp_with_observation(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    tcp_flags: u8,
    payload_len: usize,
    now_ms: u64,
) -> (CtUpdateResult, CtIngressObservation) {
    let l4 = L4Meta::new(tcp_flags, payload_len);
    conntrack_table().update_on_packet_with_observation(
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

/// Process a TCP packet through conntrack and return its observed immutable
/// flow incarnation for binding delayed socket handshake/reset confirmations.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ct_process_tcp_with_incarnation(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    tcp_flags: u8,
    payload_len: usize,
    now_ms: u64,
) -> (CtUpdateResult, Option<NonZeroU64>) {
    let l4 = L4Meta::new(tcp_flags, payload_len);
    conntrack_table().update_on_packet_with_incarnation(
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

/// Hardware-synchronized TCP egress transaction (bindingless). See
/// [`ConntrackTable::update_on_egress_transaction_with_accept_hooks`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn ct_egress_tcp_on_accept<E, F>(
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
    F: FnOnce(&mut dyn FnMut()) -> Result<(), E>,
{
    let l4 = L4Meta::new(tcp_flags, payload_len);
    conntrack_table().update_on_egress_transaction_with_accept_hooks(
        net_ns_id,
        IPPROTO_TCP,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        &l4,
        now_ms,
        None,
        false,
        queue,
        || {},
        || true,
    )
}

/// Hardware-synchronized UDP egress transaction. See
/// [`ConntrackTable::update_on_egress_transaction_with_accept_hooks`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn ct_egress_udp_on_accept<E, F>(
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
    F: FnOnce(&mut dyn FnMut()) -> Result<(), E>,
{
    let l4 = L4Meta::new(0, payload_len);
    conntrack_table().update_on_egress_transaction_with_accept_hooks(
        net_ns_id,
        IPPROTO_UDP,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        &l4,
        now_ms,
        None,
        false,
        queue,
        || {},
        || true,
    )
}

/// Stateful TCP egress transaction that finalizes conntrack immediately after
/// device queue acceptance, publishes the lock-free `on_settled_live` hook
/// strictly when the flow settled live and non-drained under the finalized
/// conntrack entry lock, releases `capacity_permit`, and only then invokes
/// the identity-bound socket `commit_owner` callback.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ct_egress_tcp_with_hooks<E, F, S, C>(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    tcp_flags: u8,
    payload_len: usize,
    now_ms: u64,
    expected_incarnation: Option<NonZeroU64>,
    queue: F,
    on_settled_live: S,
    commit_owner: C,
) -> CtEgressResult<E>
where
    F: FnOnce() -> Result<(), E>,
    S: FnOnce(),
    C: FnOnce() -> bool,
{
    let l4 = L4Meta::new(tcp_flags, payload_len);
    conntrack_table().update_on_egress_transaction_with_hooks(
        net_ns_id,
        IPPROTO_TCP,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        &l4,
        now_ms,
        expected_incarnation,
        queue,
        on_settled_live,
        commit_owner,
    )
}

/// Hardware-synchronized variant of [`ct_egress_tcp_with_hooks`], allowing
/// physical NIC drivers to run conntrack + `on_settled_live` settlement right
/// after `device.transmit` returns `Ok(())` and BEFORE releasing `dev.lock()`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ct_egress_tcp_with_accept_hooks<E, F, S, C>(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    tcp_flags: u8,
    payload_len: usize,
    now_ms: u64,
    expected_incarnation: Option<NonZeroU64>,
    queue: F,
    on_settled_live: S,
    commit_owner: C,
) -> CtEgressResult<E>
where
    F: FnOnce(&mut dyn FnMut()) -> Result<(), E>,
    S: FnOnce(),
    C: FnOnce() -> bool,
{
    let l4 = L4Meta::new(tcp_flags, payload_len);
    conntrack_table().update_on_egress_transaction_with_accept_hooks(
        net_ns_id,
        IPPROTO_TCP,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        &l4,
        now_ms,
        expected_incarnation,
        true,
        queue,
        on_settled_live,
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

/// Incarnation-bound peer final-ACK handshake completion.
pub(crate) fn ct_commit_tcp_ingress_handshake_for_incarnation(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    incarnation: NonZeroU64,
) -> bool {
    conntrack_table().commit_tcp_ingress_handshake_for_incarnation(
        net_ns_id,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        incarnation,
    )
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

/// Incarnation-bound validated ingress RST confirmation.
pub(crate) fn ct_commit_tcp_ingress_reset_for_incarnation(
    net_ns_id: u64,
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    incarnation: NonZeroU64,
) -> bool {
    conntrack_table().commit_tcp_ingress_reset_for_incarnation(
        net_ns_id,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        incarnation,
    )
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
        for (outer_flags, expect_pending) in [(0x10u8, false), (0x11u8, true)] {
            for outer_succeeds in [true, false] {
                let flow_port = 20_001 + u16::from(outer_flags) * 2 + u16::from(outer_succeeds);
                let flow_key = establish_close_test_flow(&table, 5, flow_port);
                let outcome = table.update_on_egress_transaction(
                    5,
                    IPPROTO_TCP,
                    local,
                    remote,
                    flow_port,
                    443,
                    &L4Meta::new(outer_flags, 0),
                    4,
                    || {
                        let has_pending = table
                            .entries
                            .read()
                            .get(&flow_key)
                            .unwrap()
                            .lock()
                            .pending_egress
                            .is_some();
                        assert_eq!(has_pending, expect_pending);
                        // Egress can begin after ingress admission but before the
                        // socket captures its close token. Its generation stays valid.
                        let current = table.tcp_close_token(&flow_key).unwrap();
                        assert!(table.commit_tcp_close(&flow_key, current));
                        if outer_succeeds {
                            Ok(())
                        } else {
                            Err(QueueFault::Full)
                        }
                    },
                );
                if outer_succeeds {
                    assert!(matches!(outcome, CtEgressResult::Committed(_)));
                } else {
                    assert!(matches!(
                        outcome,
                        CtEgressResult::QueueFailed(QueueFault::Full)
                    ));
                }
                assert_eq!(
                    table.lookup(&flow_key).unwrap().state,
                    CtProtoState::Tcp(TcpCtState::TimeWait)
                );
                assert!(table
                    .entries
                    .read()
                    .get(&flow_key)
                    .unwrap()
                    .lock()
                    .pending_egress
                    .is_none());
            }
        }
        assert!(!table.lookup(&other).unwrap().replaceable());
        assert_eq!(table.drain_ns(5), 5);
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
        // both steady-state ACK completion and pending state-changing FIN+ACK
        // finalization/rollback.
        let mut next_port = 40_002u16;
        for (outer_flags, expect_pending) in [(0x10u8, false), (0x11u8, true)] {
            for outer_succeeds in [true, false] {
                let port = next_port;
                next_port += 1;
                if port > 40_002 {
                    establish(port);
                }
                let flow_key = FlowKey::from_packet(5, IPPROTO_TCP, local, remote, port, 443).0;
                let reset_in_flight = Cell::new(false);
                let outcome = table.update_on_egress_transaction(
                    5,
                    IPPROTO_TCP,
                    local,
                    remote,
                    port,
                    443,
                    &L4Meta::new(outer_flags, 0),
                    5,
                    || {
                        let has_pending = table
                            .entries
                            .read()
                            .get(&flow_key)
                            .unwrap()
                            .lock()
                            .pending_egress
                            .is_some();
                        assert_eq!(has_pending, expect_pending);
                        reset_in_flight
                            .set(table.commit_tcp_ingress_reset(5, remote, local, 443, port));
                        if outer_succeeds {
                            Ok::<(), QueueFault>(())
                        } else {
                            Err(QueueFault::Full)
                        }
                    },
                );
                if outer_succeeds {
                    assert!(matches!(outcome, CtEgressResult::Committed(_)));
                } else {
                    assert!(matches!(
                        outcome,
                        CtEgressResult::QueueFailed(QueueFault::Full)
                    ));
                }
                assert!(reset_in_flight.get());
                assert_eq!(state(port), closed);
                assert!(table
                    .entries
                    .read()
                    .get(&flow_key)
                    .unwrap()
                    .lock()
                    .pending_egress
                    .is_none());
            }
        }
        assert_eq!(table.drain_ns(5), 6);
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
        // Verify cached UID metadata survives non-drained same-namespace rollback.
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
            || Err(QueueFault::Full),
        );
        assert!(matches!(
            outcome,
            CtEgressResult::QueueFailed(QueueFault::Full)
        ));
        let restored = table.ns_entry_counts.lock().get(&5).copied().unwrap();
        assert_eq!(
            (restored.uid, restored.flows),
            (45, CT_MAX_ENTRIES_PER_NS as u32)
        );
        assert!(table.lookup(&victim).is_some());

        // Single-pass namespace drain during creating replacement settles the
        // detached same-namespace victim cleanly on rollback without leaving
        // any residual entry or per-namespace row requiring a second drain.
        let outcome = table.update_on_egress_transaction(
            5,
            IPPROTO_UDP,
            local,
            remote,
            12_002,
            53,
            &udp,
            6,
            || {
                assert_eq!(table.drain_ns(5), CT_MAX_ENTRIES_PER_NS - 1);
                Err(QueueFault::Full)
            },
        );
        assert!(matches!(
            outcome,
            CtEgressResult::QueueFailed(QueueFault::Full)
        ));
        assert!(table.ns_entry_counts.lock().get(&5).is_none());
        assert!(table.lookup(&victim).is_none());
        assert_eq!(table.len(), 0);
        assert_eq!(table.drain_ns(5), 0);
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
                // `net-tcp-stack-9`: `capacity_permit` is released BEFORE
                // `queue()` runs so unrelated new flows AND existing flows
                // are admitted concurrently while this send executes NAT / NIC TX.
                assert!(!table.capacity_preparing.load(Ordering::Acquire));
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
                    !table
                        .update_on_packet(5, IPPROTO_UDP, local, remote, 15_000, 53, &udp, 8)
                        .resource_exhausted,
                    "unrelated new flow must be admitted concurrently while another flow runs queue()"
                );
                Ok::<(), QueueFault>(())
            },
        );
        assert!(matches!(committed, CtEgressResult::Committed(_)));
        assert_eq!(table.entries.read().len(), CT_MAX_ENTRIES_PER_NS);
        assert_eq!(table.len(), CT_MAX_ENTRIES_PER_NS);
        assert_eq!(table.flow_count_for_test(5), Some(CT_MAX_ENTRIES_PER_NS));
        assert!(!table.capacity_preparing.load(Ordering::Acquire));
        assert!(table.detached_victims.lock().is_empty());
        assert_eq!(table.drain_ns(5), CT_MAX_ENTRIES_PER_NS);
    }

    #[test]
    fn audit_459_net_tcp_stack_9_concurrent_new_flow_and_cross_ns_rollback() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let table = ConntrackTable::new();
        let (local, remote) = endpoints();
        let udp = L4Meta::new(0, 0);

        // 1. Non-eviction new flow: blocking inside `queue()` MUST NOT block
        //    concurrent new flows in another namespace OR the same namespace.
        let other_ns_admitted = Cell::new(false);
        let same_ns_admitted = Cell::new(false);
        let outer = table.update_on_egress_transaction(
            10,
            IPPROTO_UDP,
            local,
            remote,
            40_000,
            53,
            &udp,
            10,
            || {
                assert!(!table.capacity_preparing.load(Ordering::Acquire));
                let r_other = table.update_on_egress_transaction(
                    11,
                    IPPROTO_UDP,
                    local,
                    remote,
                    40_001,
                    53,
                    &udp,
                    11,
                    || Ok::<(), QueueFault>(()),
                );
                other_ns_admitted.set(matches!(r_other, CtEgressResult::Committed(_)));
                let r_same =
                    table.update_on_packet(10, IPPROTO_UDP, local, remote, 40_002, 53, &udp, 12);
                same_ns_admitted.set(!r_same.resource_exhausted);
                Ok::<(), QueueFault>(())
            },
        );
        assert!(matches!(outer, CtEgressResult::Committed(_)));
        assert!(other_ns_admitted.get());
        assert!(same_ns_admitted.get());
        assert_eq!(table.drain_ns(10), 2);
        assert_eq!(table.drain_ns(11), 1);

        // 2. Cross-namespace root-surplus eviction: fill global table with 2
        //    tenants at share + root with the rest, evict root's oldest flow
        //    for tenant 99, admit an unrelated concurrent flow while tenant 99
        //    is inside `queue()`, then fail tenant 99's queue and assert
        //    lossless restoration of the evicted root victim + namespace row.
        let root_flows = CT_MAX_ENTRIES - 2 * CT_MAX_ENTRIES_PER_NS;
        let mut port = 50_000u16;
        for (ns_id, flows) in [
            (71u64, CT_MAX_ENTRIES_PER_NS),
            (72u64, CT_MAX_ENTRIES_PER_NS),
            (CT_ROOT_NS, root_flows),
        ] {
            for idx in 0..flows {
                let ts = if ns_id == CT_ROOT_NS && idx == 0 {
                    1
                } else {
                    2
                };
                assert!(
                    !table
                        .update_on_packet(ns_id, IPPROTO_UDP, local, remote, port, 53, &udp, ts)
                        .resource_exhausted
                );
                port = port.wrapping_add(1);
            }
        }
        let root_victim_port = 50_000 + 2 * CT_MAX_ENTRIES_PER_NS as u16;
        let root_victim_key =
            FlowKey::from_packet(CT_ROOT_NS, IPPROTO_UDP, local, remote, root_victim_port, 53).0;
        let concurrent_admitted = Cell::new(false);
        let victim_recreate_blocked = Cell::new(false);
        let outcome = table.update_on_egress_transaction(
            99,
            IPPROTO_UDP,
            local,
            remote,
            60_000,
            53,
            &udp,
            20,
            || {
                assert!(!table.capacity_preparing.load(Ordering::Acquire));
                // Trying to recreate the detached root victim key MUST fail.
                victim_recreate_blocked.set(
                    table
                        .update_on_packet(
                            CT_ROOT_NS,
                            IPPROTO_UDP,
                            local,
                            remote,
                            root_victim_port,
                            53,
                            &udp,
                            21,
                        )
                        .resource_exhausted,
                );
                // An unrelated tenant (71) replacing its own flow MUST succeed!
                let r = table.update_on_egress_transaction(
                    71,
                    IPPROTO_UDP,
                    local,
                    remote,
                    61_000,
                    53,
                    &udp,
                    22,
                    || Ok::<(), QueueFault>(()),
                );
                concurrent_admitted.set(matches!(r, CtEgressResult::Committed(_)));
                Err(QueueFault::Full)
            },
        );
        assert!(matches!(
            outcome,
            CtEgressResult::QueueFailed(QueueFault::Full)
        ));
        assert!(victim_recreate_blocked.get());
        assert!(concurrent_admitted.get());
        assert!(table.lookup(&root_victim_key).is_some());
        assert_eq!(table.flow_count_for_test(CT_ROOT_NS), Some(root_flows));
        assert_eq!(table.flow_count_for_test(99), None);
        assert!(table.detached_victims.lock().is_empty());
        assert_eq!(table.len(), CT_MAX_ENTRIES);
        assert_eq!(table.evict_index.lock().len(), CT_MAX_ENTRIES);
        table.evict_index.lock().verify_avl_invariants();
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
        let tcp_after = table.lookup(&key).expect("tcp flow must remain present");
        assert_eq!(tcp_after.last_seen_ms, 1_052);
        assert_eq!(tcp_after.packets_orig, 4);
        assert_eq!(tcp_after.packets_reply, 2);
        assert_eq!(tcp_after.bytes_orig, 128);
        assert_eq!(tcp_after.bytes_reply, 64);
        assert!(tcp_after.seen_reply);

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
        let (udp_key, _) = FlowKey::from_packet(ns, IPPROTO_UDP, src, dst, 50000, 53);
        let udp_after = table
            .lookup(&udp_key)
            .expect("udp flow must remain present");
        assert_eq!(udp_after.last_seen_ms, 2_022);
        assert_eq!(udp_after.packets_orig, 3);
        assert_eq!(udp_after.packets_reply, 2);
        assert_eq!(udp_after.bytes_orig, 96);
        assert_eq!(udp_after.bytes_reply, 64);
        assert!(udp_after.seen_reply);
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
        let after_fin = table.lookup(&key).expect("flow must stay present");
        assert_eq!(after_fin.last_seen_ms, 1_031);
        assert_eq!(after_fin.packets_orig, 3);
        assert_eq!(after_fin.packets_reply, 2);
        assert!(after_fin.pending_egress.is_none());
    }

    #[test]
    fn expired_non_creating_reservation_survives_concurrent_ingress() {
        let table = ConntrackTable::new();
        let ns = 7u64;
        let client = Ipv4Addr::new(10, 0, 2, 20);
        let server = Ipv4Addr::new(10, 0, 2, 21);
        let pkt = L4Meta::new(0, 16);

        for (idx, outer_succeeds) in [true, false].into_iter().enumerate() {
            let sport = 51_000 + idx as u16;
            let (key, dir) = FlowKey::from_packet(ns, IPPROTO_UDP, client, server, sport, 53);
            let created =
                table.update_on_packet(ns, IPPROTO_UDP, client, server, sport, 53, &pkt, 1_000);
            assert_eq!(created.decision, CtDecision::New);
            let orig_incarnation = table.lookup(&key).unwrap().incarnation();

            let expired_ts = 1_000 + CT_UDP_TIMEOUT_UNREPLIED_MS + 1;
            let outcome = table.update_on_egress_transaction(
                ns,
                IPPROTO_UDP,
                server,
                client,
                53,
                sport,
                &pkt,
                1_000 + CT_UDP_TIMEOUT_UNREPLIED_MS - 1,
                || {
                    // Concurrent ingress past the old Unreplied expiry must fail
                    // closed without destroying the pending non-creating entry.
                    let racing_read = table.update_on_packet(
                        ns,
                        IPPROTO_UDP,
                        client,
                        server,
                        sport,
                        53,
                        &pkt,
                        expired_ts,
                    );
                    assert_eq!(racing_read.decision, CtDecision::Invalid);
                    assert!(!racing_read.resource_exhausted);

                    // Also exercise create_entry_with_observation's write-lock
                    // recheck directly while the reservation is active.
                    let (racing_write, obs) = table.create_entry_with_observation(
                        key,
                        dir,
                        IPPROTO_UDP,
                        &pkt,
                        expired_ts,
                    );
                    assert_eq!(racing_write.decision, CtDecision::Invalid);
                    assert!(!racing_write.resource_exhausted);
                    assert_eq!(
                        obs,
                        CtIngressObservation::ObservedNonAdmitted(orig_incarnation)
                    );

                    assert_eq!(table.lookup(&key).unwrap().incarnation(), orig_incarnation);
                    if outer_succeeds {
                        Ok::<(), QueueFault>(())
                    } else {
                        Err(QueueFault::Full)
                    }
                },
            );

            if outer_succeeds {
                assert!(matches!(
                    outcome,
                    CtEgressResult::Committed(u)
                        if u.state == CtProtoState::Udp(UdpCtState::Replied)
                            && u.decision == CtDecision::Established
                ));
                let entry = table.lookup(&key).unwrap();
                assert_eq!(entry.incarnation(), orig_incarnation);
                assert_eq!(entry.state, CtProtoState::Udp(UdpCtState::Replied));
                assert!(entry.pending_egress.is_none());
            } else {
                assert!(matches!(
                    outcome,
                    CtEgressResult::QueueFailed(QueueFault::Full)
                ));
                let entry = table.lookup(&key).unwrap();
                assert_eq!(entry.incarnation(), orig_incarnation);
                assert_eq!(entry.state, CtProtoState::Udp(UdpCtState::Unreplied));
                assert!(entry.pending_egress.is_none());
            }
            assert_eq!(table.flow_count_for_test(ns), Some(1));
            assert_eq!(table.drain_ns(ns), 1);
            assert_eq!(table.len(), 0);
        }
    }

    #[test]
    fn steady_state_egress_never_mutates_replaced_flow_incarnation() {
        let table = ConntrackTable::new();
        let ns = 8u64;
        let a = Ipv4Addr::new(10, 0, 2, 30);
        let b = Ipv4Addr::new(10, 0, 2, 31);
        let pkt = L4Meta::new(0, 77);
        let small = L4Meta::new(0, 10);

        // 1. Replace with reversed-initiator flow sharing the exact 5-tuple and
        //    identical created_ms.
        let (key, _) = FlowKey::from_packet(ns, IPPROTO_UDP, a, b, 52_000, 5353);
        let u1 = table.update_on_egress_transaction(
            ns,
            IPPROTO_UDP,
            a,
            b,
            52_000,
            5353,
            &pkt,
            1_000,
            || Ok::<(), ()>(()),
        );
        assert!(matches!(u1, CtEgressResult::Committed(_)));
        let u2 = table.update_on_packet(ns, IPPROTO_UDP, b, a, 5353, 52_000, &pkt, 1_001);
        assert_eq!(u2.decision, CtDecision::Established);
        let inc1 = table.lookup(&key).unwrap().incarnation();

        let mut inc2 = None;
        let outer = table.update_on_egress_transaction(
            ns,
            IPPROTO_UDP,
            a,
            b,
            52_000,
            5353,
            &pkt,
            5_000,
            || {
                assert!(table.remove(&key));
                let recreated =
                    table.update_on_packet(ns, IPPROTO_UDP, b, a, 5353, 52_000, &small, 1_000);
                assert_eq!(recreated.decision, CtDecision::New);
                inc2 = Some(table.lookup(&key).unwrap().incarnation());
                Ok::<(), ()>(())
            },
        );
        assert!(matches!(
            outer,
            CtEgressResult::Committed(u)
                if u.state == CtProtoState::Udp(UdpCtState::Replied)
                    && u.decision == CtDecision::Established
        ));
        let inc2 = inc2.unwrap();
        assert_ne!(inc1, inc2);
        let replacement = table.lookup(&key).unwrap();
        assert_eq!(replacement.incarnation(), inc2);
        assert_eq!(replacement.state, CtProtoState::Udp(UdpCtState::Unreplied));
        assert_eq!(replacement.packets_orig, 1);
        assert_eq!(replacement.packets_reply, 0);
        assert_eq!(replacement.bytes_orig, 10);
        assert_eq!(replacement.bytes_reply, 0);
        assert!(!replacement.seen_reply);
        assert_eq!(replacement.last_seen_ms, 1_000);

        // 2. Original entry removed without replacement during steady-state
        //    egress: packet was accepted by the device and remains Committed.
        let outer_removed = table.update_on_egress_transaction(
            ns,
            IPPROTO_UDP,
            b,
            a,
            5353,
            52_000,
            &small,
            2_000,
            || {
                assert!(table.remove(&key));
                Ok::<(), ()>(())
            },
        );
        assert!(matches!(
            outer_removed,
            CtEgressResult::Committed(u)
                if u.state == CtProtoState::Udp(UdpCtState::Unreplied)
                    && u.decision == CtDecision::New
        ));
        assert!(!table.contains_flow(&key));
    }

    #[test]
    fn passive_handshake_commit_coordinates_with_queued_syn_ack_and_pending_rst() {
        let table = ConntrackTable::new();
        let ns = 9u64;
        let peer = Ipv4Addr::new(10, 0, 2, 40);
        let local = Ipv4Addr::new(10, 0, 2, 41);
        let syn = L4Meta::new(0x02, 0);
        let syn_ack = L4Meta::new(0x12, 0);
        let rst = L4Meta::new(0x04, 0);

        // Subcase A: Pre-queue SYN-ACK rejects early handshake commit; once
        // `queue()` returns `Ok(())`, conntrack finalizes `SynRecv + SynAckQueued`
        // BEFORE `commit_owner()`, so a concurrent peer final ACK during
        // `commit_owner()` can pin and commit `Established + Complete`.
        let (key_a, _) = FlowKey::from_packet(ns, IPPROTO_TCP, peer, local, 42_000, 8080);
        let (seeded, inc_a) = table.update_on_packet_with_incarnation(
            ns,
            IPPROTO_TCP,
            peer,
            local,
            42_000,
            8080,
            &syn,
            100,
        );
        assert_eq!(seeded.decision, CtDecision::New);
        let inc_a = inc_a.expect("seeded flow must carry incarnation");

        let syn_ack_res = table.update_on_egress_transaction_with_commit(
            ns,
            IPPROTO_TCP,
            local,
            peer,
            8080,
            42_000,
            &syn_ack,
            101,
            || {
                // Still reserved before queue acceptance: must NOT commit or pin.
                assert!(table
                    .begin_tcp_ingress_handshake_commit(ns, peer, local, 42_000, 8080, inc_a)
                    .is_none());
                assert!(!table.commit_tcp_ingress_handshake_for_incarnation(
                    ns, peer, local, 42_000, 8080, inc_a,
                ));
                Ok::<(), ()>(())
            },
            || {
                // Conntrack already finalized `SynRecv + SynAckQueued` before
                // `commit_owner()`: concurrent peer final ACK can pin & commit.
                let pin = table
                    .begin_tcp_ingress_handshake_commit(ns, peer, local, 42_000, 8080, inc_a)
                    .expect("finalized SYN-ACK must allow handshake pin");
                assert!(pin.commit());
                // Duplicate confirmation must return false.
                assert!(!table.commit_tcp_ingress_handshake_for_incarnation(
                    ns, peer, local, 42_000, 8080, inc_a,
                ));
                true
            },
        );
        assert!(matches!(
            syn_ack_res,
            CtEgressResult::Committed(u)
                if u.state == CtProtoState::Tcp(TcpCtState::SynRecv)
        ));
        let entry_a = table.lookup(&key_a).unwrap();
        assert_eq!(entry_a.state, CtProtoState::Tcp(TcpCtState::Established));
        assert_eq!(entry_a.tcp_local_handshake, TcpLocalHandshake::Complete);
        assert!(table.tcp_close_token(&key_a).is_some());

        // Subcase B: Committed SynRecv + SynAckQueued with competing pending
        // local RST: if RST rolls back, Established + Complete survives; if RST
        // succeeds, Close + Complete wins.
        for (idx, rst_succeeds) in [false, true].into_iter().enumerate() {
            let sport = 42_010 + idx as u16;
            let (key_b, _) = FlowKey::from_packet(ns, IPPROTO_TCP, peer, local, sport, 8080);
            let (_, inc_b) = table.update_on_packet_with_incarnation(
                ns,
                IPPROTO_TCP,
                peer,
                local,
                sport,
                8080,
                &syn,
                200,
            );
            let inc_b = inc_b.unwrap();
            let sa = table.update_on_egress_transaction(
                ns,
                IPPROTO_TCP,
                local,
                peer,
                8080,
                sport,
                &syn_ack,
                201,
                || Ok::<(), ()>(()),
            );
            assert!(matches!(sa, CtEgressResult::Committed(_)));

            let rst_res = table.update_on_egress_transaction(
                ns,
                IPPROTO_TCP,
                local,
                peer,
                8080,
                sport,
                &rst,
                202,
                || {
                    assert!(table.commit_tcp_ingress_handshake_for_incarnation(
                        ns, peer, local, sport, 8080, inc_b,
                    ));
                    if rst_succeeds {
                        Ok::<(), QueueFault>(())
                    } else {
                        Err(QueueFault::Full)
                    }
                },
            );
            let entry_b = table.lookup(&key_b).unwrap();
            assert_eq!(entry_b.tcp_local_handshake, TcpLocalHandshake::Complete);
            if rst_succeeds {
                assert!(matches!(rst_res, CtEgressResult::Committed(_)));
                assert_eq!(entry_b.state, CtProtoState::Tcp(TcpCtState::Close));
            } else {
                assert!(matches!(
                    rst_res,
                    CtEgressResult::QueueFailed(QueueFault::Full)
                ));
                assert_eq!(entry_b.state, CtProtoState::Tcp(TcpCtState::Established));
            }
        }

        // Subcase C: Stale incarnation cannot mutate a replacement flow, and
        // commit_tcp_ingress_reset cannot clobber a creating SYN reservation.
        let (key_c, _) = FlowKey::from_packet(ns, IPPROTO_TCP, peer, local, 42_020, 8080);
        let (_, stale_inc) = table.update_on_packet_with_incarnation(
            ns,
            IPPROTO_TCP,
            peer,
            local,
            42_020,
            8080,
            &syn,
            300,
        );
        let stale_inc = stale_inc.unwrap();
        assert!(table.remove(&key_c));
        let (_, new_inc) = table.update_on_packet_with_incarnation(
            ns,
            IPPROTO_TCP,
            peer,
            local,
            42_020,
            8080,
            &syn,
            301,
        );
        assert_ne!(stale_inc, new_inc.unwrap());
        let sa = table.update_on_egress_transaction(
            ns,
            IPPROTO_TCP,
            local,
            peer,
            8080,
            42_020,
            &syn_ack,
            302,
            || Ok::<(), ()>(()),
        );
        assert!(matches!(sa, CtEgressResult::Committed(_)));
        assert!(!table.commit_tcp_ingress_handshake_for_incarnation(
            ns, peer, local, 42_020, 8080, stale_inc,
        ));
        assert!(!table
            .commit_tcp_ingress_reset_for_incarnation(ns, peer, local, 42_020, 8080, stale_inc,));
        assert_eq!(
            table.lookup(&key_c).unwrap().state,
            CtProtoState::Tcp(TcpCtState::SynRecv)
        );
        assert!(table.remove(&key_c));

        let creating_syn = table.update_on_egress_transaction(
            ns,
            IPPROTO_TCP,
            local,
            peer,
            8080,
            42_020,
            &syn,
            305,
            || {
                assert!(!table.commit_tcp_ingress_reset(ns, peer, local, 42_020, 8080));
                Ok::<(), ()>(())
            },
        );
        assert!(matches!(
            creating_syn,
            CtEgressResult::Committed(u) if u.state == CtProtoState::Tcp(TcpCtState::SynSent)
        ));
        assert_eq!(table.drain_ns(ns), 4);
    }

    #[test]
    fn finalization_recomputation_and_terminal_precedence_invariants() {
        let table = ConntrackTable::new();
        let ns = 10u64;
        let client = Ipv4Addr::new(10, 0, 2, 50);
        let server = Ipv4Addr::new(10, 0, 2, 51);
        let syn = L4Meta::new(0x02, 0);
        let syn_ack = L4Meta::new(0x12, 0);
        let ack = L4Meta::new(0x10, 0);
        let fin_ack = L4Meta::new(0x11, 0);
        let rst = L4Meta::new(0x04, 0);
        let rst_ack = L4Meta::new(0x14, 0);
        let syn_rst = L4Meta::new(0x06, 0);

        // 1. Initial SYN+RST rejected on both ingress and egress.
        assert_eq!(
            table
                .update_on_packet(ns, IPPROTO_TCP, client, server, 43_000, 443, &syn_rst, 10)
                .decision,
            CtDecision::Invalid
        );
        assert!(matches!(
            table.update_on_egress_transaction(
                ns,
                IPPROTO_TCP,
                client,
                server,
                43_000,
                443,
                &syn_rst,
                11,
                || Ok::<(), ()>(()),
            ),
            CtEgressResult::Rejected(u) if u.decision == CtDecision::Invalid
        ));

        // 2. Local RST+ACK on SynRecv (SynQueued) must NOT fabricate Complete
        //    handshake evidence, and settles to Close.
        let (key_rst, _) = FlowKey::from_packet(ns, IPPROTO_TCP, client, server, 43_001, 443);
        assert!(matches!(
            table.update_on_egress_transaction(
                ns,
                IPPROTO_TCP,
                client,
                server,
                43_001,
                443,
                &syn,
                20,
                || Ok::<(), ()>(()),
            ),
            CtEgressResult::Committed(_)
        ));
        assert_eq!(
            table
                .update_on_packet(ns, IPPROTO_TCP, server, client, 443, 43_001, &syn_ack, 21)
                .decision,
            CtDecision::Related
        );
        assert!(matches!(
            table.update_on_egress_transaction(
                ns,
                IPPROTO_TCP,
                client,
                server,
                43_001,
                443,
                &rst_ack,
                22,
                || {
                    assert!(table
                        .entries
                        .read()
                        .get(&key_rst)
                        .unwrap()
                        .lock()
                        .pending_egress
                        .is_some());
                    Ok::<(), ()>(())
                },
            ),
            CtEgressResult::Committed(u)
                if u.state == CtProtoState::Tcp(TcpCtState::Close)
                    && u.decision == CtDecision::Related
        ));
        let after_rst = table.lookup(&key_rst).unwrap();
        assert_eq!(after_rst.tcp_local_handshake, TcpLocalHandshake::SynQueued);
        assert!(table.tcp_close_token(&key_rst).is_none());

        // Second RST on already-Close flow qualifies for steady-state fast path.
        assert!(matches!(
            table.update_on_egress_transaction(
                ns,
                IPPROTO_TCP,
                client,
                server,
                43_001,
                443,
                &rst,
                23,
                || {
                    assert!(table
                        .entries
                        .read()
                        .get(&key_rst)
                        .unwrap()
                        .lock()
                        .pending_egress
                        .is_none());
                    Ok::<(), ()>(())
                },
            ),
            CtEgressResult::Committed(u)
                if u.state == CtProtoState::Tcp(TcpCtState::Close)
                    && u.decision == CtDecision::Related
        ));

        // 3. Accepted local RST dominates concurrent commit_tcp_close (TimeWait)
        //    and retransmitted SYN-ACK never regresses Complete.
        let key_term = establish_close_test_flow(&table, ns, 43_002);
        let (local, remote) = endpoints();
        let token = table.tcp_close_token(&key_term).unwrap();
        assert!(matches!(
            table.update_on_egress_transaction(
                ns,
                IPPROTO_TCP,
                local,
                remote,
                43_002,
                443,
                &syn_ack,
                30,
                || {
                    assert!(table
                        .entries
                        .read()
                        .get(&key_term)
                        .unwrap()
                        .lock()
                        .pending_egress
                        .is_none());
                    Ok::<(), ()>(())
                },
            ),
            CtEgressResult::Committed(_)
        ));
        assert!(table.tcp_close_token(&key_term).is_some());
        assert!(matches!(
            table.update_on_egress_transaction(
                ns,
                IPPROTO_TCP,
                local,
                remote,
                43_002,
                443,
                &rst,
                31,
                || {
                    assert!(table.commit_tcp_close(&key_term, token));
                    assert_eq!(
                        table.lookup(&key_term).unwrap().state,
                        CtProtoState::Tcp(TcpCtState::TimeWait)
                    );
                    Ok::<(), ()>(())
                },
            ),
            CtEgressResult::Committed(u) if u.state == CtProtoState::Tcp(TcpCtState::Close)
        ));
        assert_eq!(
            table.lookup(&key_term).unwrap().state,
            CtProtoState::Tcp(TcpCtState::Close)
        );

        // 4. Recomputation on concurrent state advancement: Established -> FinWait,
        //    then reply-direction FIN pending while peer ACK advances FinWait -> FinWait2.
        let key_recomp = establish_close_test_flow(&table, ns, 43_003);
        assert!(matches!(
            table.update_on_egress_transaction(
                ns,
                IPPROTO_TCP,
                local,
                remote,
                43_003,
                443,
                &fin_ack,
                40,
                || Ok::<(), ()>(()),
            ),
            CtEgressResult::Committed(u) if u.state == CtProtoState::Tcp(TcpCtState::FinWait)
        ));
        let fin_only = L4Meta::new(0x01, 0);
        let recomp = table.update_on_egress_transaction(
            ns,
            IPPROTO_TCP,
            remote,
            local,
            443,
            43_003,
            &fin_only,
            41,
            || {
                // Peer ACK advances FinWait -> FinWait2 while reply FIN is queued.
                let ing =
                    table.update_on_packet(ns, IPPROTO_TCP, remote, local, 443, 43_003, &ack, 42);
                assert_eq!(ing.state, CtProtoState::Tcp(TcpCtState::FinWait2));
                Ok::<(), ()>(())
            },
        );
        // Recomputing reply FIN against FinWait2 advances cleanly to TimeWait
        // (instead of stale LastAck from the FinWait base state).
        assert!(matches!(
            recomp,
            CtEgressResult::Committed(u) if u.state == CtProtoState::Tcp(TcpCtState::TimeWait)
        ));
        assert_eq!(table.lookup(&key_recomp).unwrap().last_seen_ms, 42);
        assert_eq!(table.drain_ns(ns), 3);
    }

    #[test]
    fn udp_unreplied_burst_and_concurrent_first_reply() {
        let table = ConntrackTable::new();
        let ns = 11u64;
        let src = Ipv4Addr::new(10, 0, 2, 60);
        let dst = Ipv4Addr::new(10, 0, 2, 61);
        let pkt = L4Meta::new(0, 40);
        let (key, _) = FlowKey::from_packet(ns, IPPROTO_UDP, src, dst, 53_000, 53);

        let u1 = table.update_on_egress_transaction(
            ns,
            IPPROTO_UDP,
            src,
            dst,
            53_000,
            53,
            &pkt,
            500,
            || Ok::<(), ()>(()),
        );
        assert!(matches!(
            u1,
            CtEgressResult::Committed(u)
                if u.decision == CtDecision::New && u.state == CtProtoState::Udp(UdpCtState::Unreplied)
        ));

        // Second original-direction UDP datagram takes steady-state fast path
        // (Unreplied -> Unreplied, New); concurrent first reply transitions to
        // Replied while outer queue() runs.
        let u2 = table.update_on_egress_transaction(
            ns,
            IPPROTO_UDP,
            src,
            dst,
            53_000,
            53,
            &pkt,
            501,
            || {
                assert!(table
                    .entries
                    .read()
                    .get(&key)
                    .unwrap()
                    .lock()
                    .pending_egress
                    .is_none());
                let u3 = table.update_on_egress_transaction(
                    ns,
                    IPPROTO_UDP,
                    src,
                    dst,
                    53_000,
                    53,
                    &pkt,
                    502,
                    || Ok::<(), ()>(()),
                );
                assert!(matches!(
                    u3,
                    CtEgressResult::Committed(u) if u.decision == CtDecision::New
                ));
                let first_reply =
                    table.update_on_packet(ns, IPPROTO_UDP, dst, src, 53, 53_000, &pkt, 505);
                assert_eq!(first_reply.decision, CtDecision::Established);
                assert_eq!(first_reply.state, CtProtoState::Udp(UdpCtState::Replied));
                Ok::<(), ()>(())
            },
        );
        assert!(matches!(
            u2,
            CtEgressResult::Committed(u)
                if u.decision == CtDecision::New && u.state == CtProtoState::Udp(UdpCtState::Replied)
        ));
        let entry = table.lookup(&key).unwrap();
        assert_eq!(entry.state, CtProtoState::Udp(UdpCtState::Replied));
        assert_eq!(entry.packets_orig, 3);
        assert_eq!(entry.packets_reply, 1);
        assert_eq!(entry.bytes_orig, 120);
        assert_eq!(entry.bytes_reply, 40);
        assert_eq!(entry.last_seen_ms, 505);
        assert!(entry.seen_reply);
    }

    #[test]
    fn smp_barrier_concurrent_egress_ingress_and_drain() {
        extern crate std;
        use std::sync::{Arc, Barrier};
        use std::thread;

        let table = Arc::new(ConntrackTable::new());
        let ns = 12u64;
        let client = Ipv4Addr::new(10, 0, 2, 70);
        let server = Ipv4Addr::new(10, 0, 2, 71);
        let syn = L4Meta::new(0x02, 0);
        let syn_ack = L4Meta::new(0x12, 0);
        let ack = L4Meta::new(0x10, 0);
        let data = L4Meta::new(0x10, 48);
        let fin_ack = L4Meta::new(0x11, 0);

        // Establish TCP flow for parallel steady-state + pending-FIN overlap.
        assert!(matches!(
            table.update_on_egress_transaction(
                ns,
                IPPROTO_TCP,
                client,
                server,
                44_000,
                443,
                &syn,
                100,
                || Ok::<(), ()>(()),
            ),
            CtEgressResult::Committed(_)
        ));
        assert_eq!(
            table
                .update_on_packet(ns, IPPROTO_TCP, server, client, 443, 44_000, &syn_ack, 101)
                .decision,
            CtDecision::Related
        );
        assert!(matches!(
            table.update_on_egress_transaction(
                ns,
                IPPROTO_TCP,
                client,
                server,
                44_000,
                443,
                &ack,
                102,
                || Ok::<(), ()>(()),
            ),
            CtEgressResult::Committed(u) if u.decision == CtDecision::Established
        ));

        // Phase 1: Parallel steady-state egress on Thread A vs reply ingress +
        // second egress on Thread B.
        let b1 = Arc::new(Barrier::new(2));
        let b2 = Arc::new(Barrier::new(2));
        let worker = {
            let table = Arc::clone(&table);
            let b1 = Arc::clone(&b1);
            let b2 = Arc::clone(&b2);
            thread::spawn(move || {
                b1.wait();
                let ing = table.update_on_packet(
                    ns,
                    IPPROTO_TCP,
                    server,
                    client,
                    443,
                    44_000,
                    &data,
                    112,
                );
                let egr = table.update_on_egress_transaction(
                    ns,
                    IPPROTO_TCP,
                    client,
                    server,
                    44_000,
                    443,
                    &data,
                    113,
                    || Ok::<(), ()>(()),
                );
                b2.wait();
                (
                    ing.decision,
                    matches!(egr, CtEgressResult::Committed(u) if u.decision == CtDecision::Established),
                )
            })
        };
        let outer = table.update_on_egress_transaction(
            ns,
            IPPROTO_TCP,
            client,
            server,
            44_000,
            443,
            &data,
            110,
            || {
                b1.wait();
                b2.wait();
                Ok::<(), ()>(())
            },
        );
        let (worker_ing, worker_egr_ok) = worker.join().expect("worker 1");
        assert!(matches!(
            outer,
            CtEgressResult::Committed(u) if u.decision == CtDecision::Established
        ));
        assert_eq!(worker_ing, CtDecision::Established);
        assert!(worker_egr_ok);

        // Phase 2: Parallel state-changing FIN on Thread A vs reply ACK +
        // competing FIN (Contended) on Thread B.
        let b3 = Arc::new(Barrier::new(2));
        let b4 = Arc::new(Barrier::new(2));
        let worker2 = {
            let table = Arc::clone(&table);
            let b3 = Arc::clone(&b3);
            let b4 = Arc::clone(&b4);
            thread::spawn(move || {
                b3.wait();
                let ing =
                    table.update_on_packet(ns, IPPROTO_TCP, server, client, 443, 44_000, &ack, 122);
                let contended = table.update_on_egress_transaction(
                    ns,
                    IPPROTO_TCP,
                    client,
                    server,
                    44_000,
                    443,
                    &fin_ack,
                    123,
                    || Ok::<(), ()>(()),
                );
                b4.wait();
                (ing.decision, matches!(contended, CtEgressResult::Contended))
            })
        };
        let fin_outer = table.update_on_egress_transaction(
            ns,
            IPPROTO_TCP,
            client,
            server,
            44_000,
            443,
            &fin_ack,
            120,
            || {
                b3.wait();
                b4.wait();
                Ok::<(), ()>(())
            },
        );
        let (worker2_ing, worker2_contended) = worker2.join().expect("worker 2");
        assert!(matches!(
            fin_outer,
            CtEgressResult::Committed(u) if u.state == CtProtoState::Tcp(TcpCtState::FinWait)
        ));
        assert_eq!(worker2_ing, CtDecision::Established);
        assert!(worker2_contended);

        let (key, _) = FlowKey::from_packet(ns, IPPROTO_TCP, client, server, 44_000, 443);
        let final_entry = table.lookup(&key).unwrap();
        assert_eq!(final_entry.last_seen_ms, 122);
        assert_eq!(final_entry.packets_orig, 5);
        assert_eq!(final_entry.packets_reply, 3);

        // Drain the established flow FIRST so Phase 3 exercises `current_entries`
        // starting strictly from 0 (any decrement-before-increment would underflow).
        assert_eq!(table.drain_ns(ns), 1);
        assert_eq!(table.len(), 0);

        // Phase 3: Concurrent creation settlement vs drain_ns must never
        // underflow current_entries.
        let ns_drain = 13u64;
        let udp = L4Meta::new(0, 12);
        let b5 = Arc::new(Barrier::new(2));
        let worker3 = {
            let table = Arc::clone(&table);
            let b5 = Arc::clone(&b5);
            thread::spawn(move || {
                b5.wait();
                let mut total_drained = 0usize;
                for _ in 0..64 {
                    total_drained += table.drain_ns(ns_drain);
                    let len = table.len();
                    assert!(len <= CT_MAX_ENTRIES, "current_entries underflowed: {len}");
                }
                total_drained
            })
        };
        let created = table.update_on_egress_transaction(
            ns_drain,
            IPPROTO_UDP,
            client,
            server,
            54_000,
            53,
            &udp,
            200,
            || {
                b5.wait();
                Ok::<(), ()>(())
            },
        );
        let drained = worker3.join().expect("worker 3");
        let remaining = table.drain_ns(ns_drain);
        match created {
            CtEgressResult::Committed(_) => assert_eq!(drained + remaining, 1),
            // Worker's `drain_ns` caught the creating reservation before
            // finalization and vetoed owner commit (`pending_drain == true`);
            // either deferred reclamation (0) or a subsequent competing
            // `drain_ns` iteration (1) performed the final map removal.
            CtEgressResult::QueuedOwnerStale(_) => assert!(drained + remaining <= 1),
            other => panic!("unexpected creation outcome under concurrent drain: {other:?}"),
        }
        assert_eq!(table.len(), 0);
        assert_eq!(table.flow_count_for_test(ns_drain), None);
    }

    #[test]
    fn simultaneous_open_syn_ack_coordinates_queued_handshake_commit() {
        let table = ConntrackTable::new();
        let ns = 14u64;
        let local = Ipv4Addr::new(10, 0, 2, 80);
        let peer = Ipv4Addr::new(10, 0, 2, 81);
        let syn = L4Meta::new(0x02, 0);
        let syn_ack = L4Meta::new(0x12, 0);
        let (key, _) = FlowKey::from_packet(ns, IPPROTO_TCP, local, peer, 45_000, 45_001);

        // 1. Local SYN -> SynSent + SynQueued.
        assert!(matches!(
            table.update_on_egress_transaction(
                ns,
                IPPROTO_TCP,
                local,
                peer,
                45_000,
                45_001,
                &syn,
                100,
                || Ok::<(), ()>(()),
            ),
            CtEgressResult::Committed(_)
        ));
        // 2. Peer bare SYN -> simultaneous open SynRecv + SynQueued.
        let (sim_syn, inc) = table.update_on_packet_with_incarnation(
            ns,
            IPPROTO_TCP,
            peer,
            local,
            45_001,
            45_000,
            &syn,
            101,
        );
        assert_eq!(sim_syn.state, CtProtoState::Tcp(TcpCtState::SynRecv));
        let inc = inc.expect("simultaneous open must carry incarnation");

        // 3. Local SYN-ACK transitions SynRecv + SynQueued -> SynRecv + SynAckQueued.
        //    Before queue acceptance, handshake commit is rejected; once `queue()`
        //    succeeds, conntrack finalizes `SynRecv + SynAckQueued` before
        //    `commit_owner()`, so peer ACK commits Established + Complete.
        let res = table.update_on_egress_transaction_with_commit(
            ns,
            IPPROTO_TCP,
            local,
            peer,
            45_000,
            45_001,
            &syn_ack,
            102,
            || {
                assert!(!table.commit_tcp_ingress_handshake_for_incarnation(
                    ns, peer, local, 45_001, 45_000, inc,
                ));
                Ok::<(), ()>(())
            },
            || {
                assert!(table.commit_tcp_ingress_handshake_for_incarnation(
                    ns, peer, local, 45_001, 45_000, inc,
                ));
                true
            },
        );
        assert!(matches!(
            res,
            CtEgressResult::Committed(u) if u.state == CtProtoState::Tcp(TcpCtState::SynRecv)
        ));
        let entry = table.lookup(&key).unwrap();
        assert_eq!(entry.state, CtProtoState::Tcp(TcpCtState::Established));
        assert_eq!(entry.tcp_local_handshake, TcpLocalHandshake::Complete);
        assert!(table.tcp_close_token(&key).is_some());
    }

    #[test]
    fn handshake_pin_blocks_structural_removal_and_unpins_on_cancel_or_commit() {
        let table = ConntrackTable::new();
        let ns = 15u64;
        let peer = Ipv4Addr::new(10, 0, 2, 90);
        let local = Ipv4Addr::new(10, 0, 2, 91);
        let syn = L4Meta::new(0x02, 0);
        let syn_ack = L4Meta::new(0x12, 0);
        let (key, _) = FlowKey::from_packet(ns, IPPROTO_TCP, peer, local, 46_000, 8080);

        let (_, inc) = table.update_on_packet_with_incarnation(
            ns,
            IPPROTO_TCP,
            peer,
            local,
            46_000,
            8080,
            &syn,
            100,
        );
        let inc = inc.unwrap();
        assert!(matches!(
            table.update_on_egress_transaction(
                ns,
                IPPROTO_TCP,
                local,
                peer,
                8080,
                46_000,
                &syn_ack,
                101,
                || Ok::<(), ()>(()),
            ),
            CtEgressResult::Committed(_)
        ));

        // 1. Pin is exclusive (rejects overlapping handshake pin and direct
        //    handshake commit on the same incarnation) and blocks remove(),
        //    sweep(), expired ingress replacement, AND competing local RST/FIN egress.
        let pin = table
            .begin_tcp_ingress_handshake_commit(ns, peer, local, 46_000, 8080, inc)
            .expect("eligible SynRecv entry must pin");
        assert!(
            table
                .begin_tcp_ingress_handshake_commit(ns, peer, local, 46_000, 8080, inc)
                .is_none(),
            "overlapping handshake pin on the same incarnation must be rejected"
        );
        assert!(
            !table.commit_tcp_ingress_handshake_for_incarnation(ns, peer, local, 46_000, 8080, inc),
            "direct handshake commit must be rejected while exclusive pin is held"
        );
        assert!(
            !table.commit_tcp_ingress_handshake(ns, peer, local, 46_000, 8080),
            "tuple-only handshake commit must be rejected while exclusive pin is held"
        );
        assert!(!table.remove(&key));
        let expired_ts = 101 + CT_TCP_TIMEOUT_SYN_RECV_MS + 10;
        assert_eq!(table.sweep(expired_ts, 64), 0);
        let racing_expired =
            table.update_on_packet(ns, IPPROTO_TCP, peer, local, 46_000, 8080, &syn, expired_ts);
        assert_eq!(racing_expired.decision, CtDecision::Invalid);
        let racing_rst = table.update_on_egress_transaction(
            ns,
            IPPROTO_TCP,
            local,
            peer,
            8080,
            46_000,
            &L4Meta::new(0x04, 0),
            102,
            || Ok::<(), ()>(()),
        );
        assert!(matches!(racing_rst, CtEgressResult::Contended));
        // An immediate FIN while SynRecv is pinned for handshake commit must
        // also contend instead of taking the steady-state fast path.
        let racing_fin = table.update_on_egress_transaction(
            ns,
            IPPROTO_TCP,
            local,
            peer,
            8080,
            46_000,
            &L4Meta::new(0x11, 0),
            102,
            || Ok::<(), ()>(()),
        );
        assert!(matches!(racing_fin, CtEgressResult::Contended));
        assert_eq!(table.lookup(&key).unwrap().incarnation(), inc);

        // 2. Dropping without commit unpins cleanly (failed publication rollback).
        drop(pin);

        // 3. An already-pending local RST rejects acquiring a new handshake pin
        //    so socket publication never races ahead of an aborting reset.
        let rst_abort = table.update_on_egress_transaction(
            ns,
            IPPROTO_TCP,
            local,
            peer,
            8080,
            46_000,
            &L4Meta::new(0x04, 0),
            103,
            || {
                assert!(table
                    .begin_tcp_ingress_handshake_commit(ns, peer, local, 46_000, 8080, inc)
                    .is_none());
                Err(QueueFault::Full)
            },
        );
        assert!(matches!(
            rst_abort,
            CtEgressResult::QueueFailed(QueueFault::Full)
        ));

        let pin2 = table
            .begin_tcp_ingress_handshake_commit(ns, peer, local, 46_000, 8080, inc)
            .expect("re-pinning after cancel/rollback must succeed");
        assert!(pin2.commit());
        let after = table.lookup(&key).unwrap();
        assert_eq!(after.state, CtProtoState::Tcp(TcpCtState::Established));
        assert_eq!(after.tcp_local_handshake, TcpLocalHandshake::Complete);
        // After commit releases the pin, drain_ns can remove the flow.
        assert_eq!(table.drain_ns(ns), 1);
    }

    #[test]
    fn steady_state_in_flight_pin_prevents_victim_detachment_and_accounting_loss() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let table = ConntrackTable::new();
        let ns = 16u64;
        let (local, remote) = endpoints();
        let udp = L4Meta::new(0, 32);

        // Fill tenant ns to its exact fair share so any new flow in `ns` must
        // evict the oldest replaceable flow (`port 30_000`, `last_seen_ms = 2`).
        for idx in 0..CT_MAX_ENTRIES_PER_NS {
            let port = 30_000 + idx as u16;
            let seen = if idx == 0 { 2 } else { 10 + idx as u64 };
            let r = table.update_on_packet(ns, IPPROTO_UDP, local, remote, port, 53, &udp, seen);
            assert_eq!(r.decision, CtDecision::New);
        }
        let oldest_key = FlowKey::from_packet(ns, IPPROTO_UDP, local, remote, 30_000, 53).0;
        let second_key = FlowKey::from_packet(ns, IPPROTO_UDP, local, remote, 30_001, 53).0;

        // Start steady-state egress on the oldest UDP flow (`port 30_000`).
        // While its queue() callback runs, a competing creation in `ns` fails
        // to queue and rolls back; `port 30_000` must NOT be detached as its
        // rollback victim (so its stats/timestamp refresh is never lost).
        let outer = table.update_on_egress_transaction(
            ns,
            IPPROTO_UDP,
            local,
            remote,
            30_000,
            53,
            &udp,
            500,
            || {
                let competing = table.update_on_egress_transaction(
                    ns,
                    IPPROTO_UDP,
                    local,
                    remote,
                    39_999,
                    53,
                    &udp,
                    501,
                    || {
                        // Oldest flow stayed pinned in the map while the
                        // second-oldest (`30_001`) was detached as victim.
                        assert!(table.contains_flow(&oldest_key));
                        assert!(!table.contains_flow(&second_key));
                        Err(QueueFault::Full)
                    },
                );
                assert!(matches!(
                    competing,
                    CtEgressResult::QueueFailed(QueueFault::Full)
                ));
                assert!(table.contains_flow(&second_key));
                Ok::<(), QueueFault>(())
            },
        );
        assert!(matches!(outer, CtEgressResult::Committed(_)));
        let oldest = table.lookup(&oldest_key).unwrap();
        assert_eq!(oldest.packets_orig, 2);
        assert_eq!(oldest.bytes_orig, 64);
        assert_eq!(oldest.last_seen_ms, 500);
        assert_eq!(oldest.in_flight_egress, 0);
        assert_eq!(table.drain_ns(ns), CT_MAX_ENTRIES_PER_NS);
    }

    #[test]
    fn steady_state_in_flight_pin_blocks_expired_same_tuple_replacement() {
        let table = ConntrackTable::new();
        let ns = 17u64;
        let (local, remote) = endpoints();
        let udp = L4Meta::new(0, 24);
        let expired_ts = 1_000 + CT_UDP_TIMEOUT_UNREPLIED_MS + 10;

        for (idx, outer_succeeds) in [true, false].into_iter().enumerate() {
            let port = 31_000 + idx as u16;
            let (key, _) = FlowKey::from_packet(ns, IPPROTO_UDP, local, remote, port, 53);
            let r = table.update_on_packet(ns, IPPROTO_UDP, local, remote, port, 53, &udp, 1_000);
            assert_eq!(r.decision, CtDecision::New);

            let outer = table.update_on_egress_transaction(
                ns,
                IPPROTO_UDP,
                local,
                remote,
                port,
                53,
                &udp,
                1_000 + CT_UDP_TIMEOUT_UNREPLIED_MS - 1,
                || {
                    // Attempting same-tuple expired egress replacement while a
                    // steady-state egress holds `in_flight_egress > 0` must
                    // return `Contended` (never detaching the flow or leaking
                    // `in_flight_egress` on rollback).
                    let racing = table.update_on_egress_transaction(
                        ns,
                        IPPROTO_UDP,
                        local,
                        remote,
                        port,
                        53,
                        &udp,
                        expired_ts,
                        || Ok::<(), QueueFault>(()),
                    );
                    assert!(matches!(racing, CtEgressResult::Contended));
                    if outer_succeeds {
                        Ok::<(), QueueFault>(())
                    } else {
                        Err(QueueFault::Full)
                    }
                },
            );
            if outer_succeeds {
                assert!(matches!(outer, CtEgressResult::Committed(_)));
            } else {
                assert!(matches!(
                    outer,
                    CtEgressResult::QueueFailed(QueueFault::Full)
                ));
            }
            let entry = table.lookup(&key).unwrap();
            assert_eq!(
                entry.in_flight_egress, 0,
                "in_flight_egress must never leak on success or failure"
            );
        }
        assert_eq!(table.drain_ns(ns), 2);
    }

    #[test]
    fn active_open_final_ack_publishes_established_before_owner_commit() {
        let table = ConntrackTable::new();
        let ns = 18u64;
        let local = Ipv4Addr::new(10, 0, 2, 100);
        let peer = Ipv4Addr::new(10, 0, 2, 101);
        let syn = L4Meta::new(0x02, 0);
        let syn_ack = L4Meta::new(0x12, 0);
        let ack = L4Meta::new(0x10, 0);
        let peer_data = L4Meta::new(0x18, 32);

        // 1. Active SYN queued.
        assert!(matches!(
            table.update_on_egress_transaction(
                ns,
                IPPROTO_TCP,
                local,
                peer,
                50_100,
                80,
                &syn,
                100,
                || Ok::<(), ()>(()),
            ),
            CtEgressResult::Committed(_)
        ));
        // 2. Peer SYN-ACK received -> SynRecv + SynQueued.
        let r = table.update_on_packet(ns, IPPROTO_TCP, peer, local, 80, 50_100, &syn_ack, 101);
        assert_eq!(r.state, CtProtoState::Tcp(TcpCtState::SynRecv));

        // 3. Active final ACK: during `queue()`, peer data is still `New`;
        //    inside `commit_owner()`, conntrack MUST already be `Established + Complete`
        //    so peer's first data segment is classified `Established` (never `New`).
        let mut saw_established_in_owner = false;
        let res = table.update_on_egress_transaction_with_commit(
            ns,
            IPPROTO_TCP,
            local,
            peer,
            50_100,
            80,
            &ack,
            102,
            || {
                let pre = table.update_on_packet(
                    ns,
                    IPPROTO_TCP,
                    peer,
                    local,
                    80,
                    50_100,
                    &peer_data,
                    102,
                );
                assert_eq!(pre.decision, CtDecision::New);
                Ok::<(), ()>(())
            },
            || {
                let post = table.update_on_packet(
                    ns,
                    IPPROTO_TCP,
                    peer,
                    local,
                    80,
                    50_100,
                    &peer_data,
                    103,
                );
                saw_established_in_owner = post.decision == CtDecision::Established
                    && post.state == CtProtoState::Tcp(TcpCtState::Established);
                true
            },
        );
        assert!(matches!(
            res,
            CtEgressResult::Committed(u)
                if u.state == CtProtoState::Tcp(TcpCtState::Established)
        ));
        assert!(
            saw_established_in_owner,
            "conntrack must publish Established before commit_owner wakes connect waiters"
        );
        assert_eq!(table.drain_ns(ns), 1);
    }

    #[test]
    fn steady_state_in_flight_pin_blocks_sweep_including_wrap_and_ingress_expiry() {
        let table = ConntrackTable::new();
        let ns = 19u64;
        let (local, remote) = endpoints();
        let udp = L4Meta::new(0, 32);
        let expired_ts = 1_000 + CT_UDP_TIMEOUT_UNREPLIED_MS + 50;

        for (idx, queue_ok) in [true, false].into_iter().enumerate() {
            let port_a = 32_000 + (idx as u16) * 4;
            let port_b = port_a + 1;
            let port_c = port_a + 2;
            let (key_a, _) = FlowKey::from_packet(ns, IPPROTO_UDP, local, remote, port_a, 53);
            let (key_b, _) = FlowKey::from_packet(ns, IPPROTO_UDP, local, remote, port_b, 53);
            let (key_c, _) = FlowKey::from_packet(ns, IPPROTO_UDP, local, remote, port_c, 53);

            // Seed three flows so we can force sweep cursor wrap onto `key_a`.
            for port in [port_a, port_b, port_c] {
                let r =
                    table.update_on_packet(ns, IPPROTO_UDP, local, remote, port, 53, &udp, 1_000);
                assert_eq!(r.decision, CtDecision::New);
            }
            let inc_a = table.lookup(&key_a).unwrap().incarnation();
            // Position sweep cursor past `key_a` so the next sweep visits `key_a`
            // strictly in the wrapped range (`..=prev`).
            *table.sweep_cursor.lock() = Some(key_b);

            let res = table.update_on_egress_transaction(
                ns,
                IPPROTO_UDP,
                local,
                remote,
                port_a,
                53,
                &udp,
                1_000 + CT_UDP_TIMEOUT_UNREPLIED_MS - 1,
                || {
                    // 1. Periodic sweep across the wrapped range must NOT remove
                    //    `key_a` while `in_flight_egress > 0` (must remove only `key_b` & `key_c`).
                    assert_eq!(table.sweep(expired_ts, 2), 2);
                    assert!(table.contains_flow(&key_a));
                    assert!(!table.contains_flow(&key_b));
                    assert!(!table.contains_flow(&key_c));
                    // Second sweep with fresh cursor still must not remove `key_a`.
                    assert_eq!(table.sweep(expired_ts, 64), 0);
                    assert!(table.contains_flow(&key_a));

                    // 2. Concurrent ingress expiry replacement on `key_a` must fail
                    //    closed without replacing the pinned incarnation.
                    let (ing, ing_inc) = table.update_on_packet_with_incarnation(
                        ns,
                        IPPROTO_UDP,
                        local,
                        remote,
                        port_a,
                        53,
                        &udp,
                        expired_ts,
                    );
                    assert_eq!(ing.decision, CtDecision::Invalid);
                    assert!(ing_inc.is_none());
                    assert_eq!(table.lookup(&key_a).unwrap().incarnation(), inc_a);

                    if queue_ok {
                        Ok::<(), QueueFault>(())
                    } else {
                        Err(QueueFault::Full)
                    }
                },
            );
            let after = table.lookup(&key_a).unwrap();
            assert_eq!(after.incarnation(), inc_a);
            assert_eq!(after.in_flight_egress, 0);
            if queue_ok {
                assert!(matches!(res, CtEgressResult::Committed(_)));
                assert_eq!(after.packets_orig, 2);
                assert_eq!(after.bytes_orig, 64);
                assert_eq!(after.last_seen_ms, 1_000 + CT_UDP_TIMEOUT_UNREPLIED_MS - 1);
            } else {
                assert!(matches!(res, CtEgressResult::QueueFailed(QueueFault::Full)));
                assert_eq!(after.packets_orig, 1);
                assert_eq!(after.bytes_orig, 32);
                assert_eq!(after.last_seen_ms, 1_000);
            }
            assert_eq!(table.drain_ns(ns), 1);
        }
    }

    #[test]
    fn single_pass_drain_ns_reclaims_handshake_pinned_and_pending_egress_entries() {
        let table = ConntrackTable::new();
        let peer = Ipv4Addr::new(10, 0, 2, 110);
        let local = Ipv4Addr::new(10, 0, 2, 111);
        let syn = L4Meta::new(0x02, 0);
        let syn_ack = L4Meta::new(0x12, 0);
        let fin = L4Meta::new(0x11, 0);

        // Case 1 & 2: Single-pass drain_ns while handshake pin is held,
        // settled via commit() (fails closed) AND via drop().
        for (idx, do_commit) in [true, false].into_iter().enumerate() {
            let ns = 200 + idx as u64;
            let sport = 47_000 + idx as u16;
            let (key, _) = FlowKey::from_packet(ns, IPPROTO_TCP, peer, local, sport, 8080);
            let (_, inc) = table.update_on_packet_with_incarnation(
                ns,
                IPPROTO_TCP,
                peer,
                local,
                sport,
                8080,
                &syn,
                100,
            );
            let inc = inc.unwrap();
            assert!(matches!(
                table.update_on_egress_transaction(
                    ns,
                    IPPROTO_TCP,
                    local,
                    peer,
                    8080,
                    sport,
                    &syn_ack,
                    101,
                    || Ok::<(), ()>(()),
                ),
                CtEgressResult::Committed(_)
            ));
            let pin = table
                .begin_tcp_ingress_handshake_commit(ns, peer, local, sport, 8080, inc)
                .expect("pin must succeed");
            // Single-pass drain marks pending_drain without removing yet.
            assert_eq!(table.drain_ns(ns), 0);
            assert_eq!(table.len(), 1);
            assert_eq!(table.flow_count_for_test(ns), Some(1));

            if do_commit {
                assert!(
                    !pin.commit(),
                    "commit on a draining namespace must fail closed"
                );
            } else {
                drop(pin);
            }
            // Both global and per-namespace ledgers must hit 0 immediately with NO second drain!
            assert!(!table.contains_flow(&key));
            assert_eq!(table.len(), 0);
            assert_eq!(table.flow_count_for_test(ns), None);
        }

        // Case 3 & 4: Single-pass drain_ns during non-creating pending_egress
        // (both finalize and rollback auto-reclaim without a second drain).
        for (idx, queue_ok) in [true, false].into_iter().enumerate() {
            let ns = 210 + idx as u64;
            let sport = 47_100 + idx as u16;
            let (key, _) = FlowKey::from_packet(ns, IPPROTO_TCP, peer, local, sport, 8080);
            let (_, inc) = table.update_on_packet_with_incarnation(
                ns,
                IPPROTO_TCP,
                peer,
                local,
                sport,
                8080,
                &syn,
                100,
            );
            let inc = inc.unwrap();
            assert!(matches!(
                table.update_on_egress_transaction(
                    ns,
                    IPPROTO_TCP,
                    local,
                    peer,
                    8080,
                    sport,
                    &syn_ack,
                    101,
                    || Ok::<(), ()>(()),
                ),
                CtEgressResult::Committed(_)
            ));
            assert!(table
                .commit_tcp_ingress_handshake_for_incarnation(ns, peer, local, sport, 8080, inc,));
            let res = table.update_on_egress_transaction(
                ns,
                IPPROTO_TCP,
                local,
                peer,
                8080,
                sport,
                &fin,
                102,
                || {
                    assert_eq!(table.drain_ns(ns), 0);
                    if queue_ok {
                        Ok::<(), QueueFault>(())
                    } else {
                        Err(QueueFault::Full)
                    }
                },
            );
            if queue_ok {
                assert!(matches!(res, CtEgressResult::QueuedOwnerStale(_)));
            } else {
                assert!(matches!(res, CtEgressResult::QueueFailed(QueueFault::Full)));
            }
            assert!(!table.contains_flow(&key));
            assert_eq!(table.len(), 0);
            assert_eq!(table.flow_count_for_test(ns), None);
        }
    }

    #[test]
    fn handshake_pin_defers_ingress_reset_and_settles_atomically() {
        let table = ConntrackTable::new();
        let ns = 220u64;
        let peer = Ipv4Addr::new(10, 0, 2, 120);
        let local = Ipv4Addr::new(10, 0, 2, 121);
        let syn = L4Meta::new(0x02, 0);
        let syn_ack = L4Meta::new(0x12, 0);

        for (idx, do_commit) in [true, false].into_iter().enumerate() {
            let sport = 48_000 + idx as u16;
            let (key, _) = FlowKey::from_packet(ns, IPPROTO_TCP, peer, local, sport, 8080);
            let (_, inc) = table.update_on_packet_with_incarnation(
                ns,
                IPPROTO_TCP,
                peer,
                local,
                sport,
                8080,
                &syn,
                100,
            );
            let inc = inc.unwrap();
            assert!(matches!(
                table.update_on_egress_transaction(
                    ns,
                    IPPROTO_TCP,
                    local,
                    peer,
                    8080,
                    sport,
                    &syn_ack,
                    101,
                    || Ok::<(), ()>(()),
                ),
                CtEgressResult::Committed(_)
            ));
            let pin = table
                .begin_tcp_ingress_handshake_commit(ns, peer, local, sport, 8080, inc)
                .expect("pin must succeed");

            // A concurrent validated RST for this exact incarnation is deferred
            // until pin commit/drop.
            assert!(
                table.commit_tcp_ingress_reset_for_incarnation(ns, peer, local, sport, 8080, inc,)
            );
            if do_commit {
                assert!(
                    !pin.commit(),
                    "commit must fail closed when a validated RST arrived while pinned"
                );
            } else {
                drop(pin);
            }
            let after = table.lookup(&key).unwrap();
            assert_eq!(after.state, CtProtoState::Tcp(TcpCtState::Close));
            assert_ne!(after.tcp_local_handshake, TcpLocalHandshake::Complete);
        }
        assert_eq!(table.drain_ns(ns), 2);
    }

    #[test]
    fn queued_owner_stale_and_publication_boundary_drain_preserve_invariants() {
        let table = ConntrackTable::new();
        let ns = 230u64;
        let (local, remote) = endpoints();
        let udp = L4Meta::new(0, 40);
        let (key, _) = FlowKey::from_packet(ns, IPPROTO_UDP, local, remote, 33_000, 53);

        // 1. Deterministic publication-boundary proof (C-MINOR 2) + B2-3 + R2-A4:
        //    When `drain_ns` runs during `queue()` on a creating reservation,
        //    finalization publishes `current_entries` BEFORE releasing
        //    `pending_egress`, immediately reclaims the drained entry to 0, and
        //    SKIPS `commit_owner()` (reporting `QueuedOwnerStale`) so socket
        //    state is never promoted for a retired/drained flow.
        let mut drained_owner_called = false;
        let drained_created = table.update_on_egress_transaction_with_commit(
            ns,
            IPPROTO_UDP,
            local,
            remote,
            33_000,
            53,
            &udp,
            500,
            || {
                assert_eq!(table.drain_ns(ns), 0);
                assert_eq!(table.len(), 0);
                Ok::<(), QueueFault>(())
            },
            || {
                drained_owner_called = true;
                true
            },
        );
        assert!(matches!(
            drained_created,
            CtEgressResult::QueuedOwnerStale(_)
        ));
        assert!(
            !drained_owner_called,
            "deferred drain retirement must suppress commit_owner()"
        );
        assert_eq!(
            table
                .finalized_counters_while_pinned
                .load(Ordering::Relaxed),
            1,
            "current_entries must be published before pending_egress is cleared"
        );
        assert!(!table.contains_flow(&key));
        assert_eq!(table.len(), 0);
        assert_eq!(table.flow_count_for_test(ns), None);

        // 2. Non-drained creating reservation with stale owner (`commit_owner() == false`):
        //    conntrack finalizes BEFORE `commit_owner()`, leaving exact count = 1.
        let (key2, _) = FlowKey::from_packet(ns, IPPROTO_UDP, local, remote, 33_001, 53);
        let created = table.update_on_egress_transaction_with_commit(
            ns,
            IPPROTO_UDP,
            local,
            remote,
            33_001,
            53,
            &udp,
            501,
            || Ok::<(), QueueFault>(()),
            || {
                assert_eq!(table.len(), 1);
                assert!(table.contains_flow(&key2));
                false
            },
        );
        assert!(matches!(created, CtEgressResult::QueuedOwnerStale(_)));
        assert_eq!(
            table
                .finalized_counters_while_pinned
                .load(Ordering::Relaxed),
            2
        );
        assert_eq!(table.len(), 1);
        assert_eq!(table.lookup(&key2).unwrap().packets_orig, 1);

        // 3. QueuedOwnerStale on steady-state egress: queue succeeds, stats are
        //    recorded once, in_flight_egress returns to 0, and stale owner
        //    produces QueuedOwnerStale without rolling back the sent packet.
        let steady = table.update_on_egress_transaction_with_commit(
            ns,
            IPPROTO_UDP,
            local,
            remote,
            33_001,
            53,
            &udp,
            502,
            || Ok::<(), QueueFault>(()),
            || {
                let mid = table.lookup(&key2).unwrap();
                assert_eq!(mid.in_flight_egress, 0);
                assert_eq!(mid.packets_orig, 2);
                false
            },
        );
        assert!(matches!(steady, CtEgressResult::QueuedOwnerStale(_)));
        let final_entry = table.lookup(&key2).unwrap();
        assert_eq!(final_entry.in_flight_egress, 0);
        assert_eq!(final_entry.packets_orig, 2);
        assert_eq!(final_entry.bytes_orig, 80);
        assert_eq!(table.drain_ns(ns), 1);
        assert_eq!(table.len(), 0);
        assert_eq!(table.flow_count_for_test(ns), None);

        // 4. B2-3 active-open final ACK retired by deferred drain during queue():
        //    conntrack retires immediately and skips `commit_owner()`.
        let ns_act = 231u64;
        let peer = Ipv4Addr::new(10, 0, 2, 130);
        let syn = L4Meta::new(0x02, 0);
        let syn_ack = L4Meta::new(0x12, 0);
        let ack = L4Meta::new(0x10, 0);
        assert!(matches!(
            table.update_on_egress_transaction(
                ns_act,
                IPPROTO_TCP,
                local,
                peer,
                51_000,
                80,
                &syn,
                600,
                || Ok::<(), ()>(()),
            ),
            CtEgressResult::Committed(_)
        ));
        let _ = table.update_on_packet(ns_act, IPPROTO_TCP, peer, local, 80, 51_000, &syn_ack, 601);
        let mut active_owner_called = false;
        let act_res = table.update_on_egress_transaction_with_commit(
            ns_act,
            IPPROTO_TCP,
            local,
            peer,
            51_000,
            80,
            &ack,
            602,
            || {
                assert_eq!(table.drain_ns(ns_act), 0);
                Ok::<(), QueueFault>(())
            },
            || {
                active_owner_called = true;
                true
            },
        );
        assert!(matches!(act_res, CtEgressResult::QueuedOwnerStale(_)));
        assert!(!active_owner_called);
        assert_eq!(table.len(), 0);
        assert_eq!(table.flow_count_for_test(ns_act), None);
    }

    #[test]
    fn steady_egress_post_accept_error_reclaims_deferred_drain_and_reports_state_lost() {
        let table = ConntrackTable::new();
        let local = Ipv4Addr::new(10, 0, 2, 91);
        let peer = Ipv4Addr::new(10, 0, 2, 92);
        let udp = L4Meta::new(0, 48);

        // Case 1: Steady-state egress overlaps `drain_ns()`, invokes `on_accept()`
        // (simulating partial acceptance), and then returns `Err(())`. Must
        // reclaim the deferred drained entry + namespace row exactly once and
        // report `StateLost { queued: true }` (NOT `QueueFailed`, R5-A3 / B5-2 / C-MAJOR 1).
        let ns_drain = 91u64;
        assert!(matches!(
            table.update_on_egress_transaction(
                ns_drain,
                IPPROTO_UDP,
                local,
                peer,
                52_001,
                53,
                &udp,
                100,
                || Ok::<(), ()>(()),
            ),
            CtEgressResult::Committed(_)
        ));
        let _ = table.update_on_packet(ns_drain, IPPROTO_UDP, peer, local, 53, 52_001, &udp, 101);
        let deletes_before = table.stats().entries_deleted.load(Ordering::Relaxed);
        let mut commit_owner_ran = false;
        let res_drain = table.update_on_egress_transaction_with_accept_hooks(
            ns_drain,
            IPPROTO_UDP,
            local,
            peer,
            52_001,
            53,
            &udp,
            102,
            None,
            true,
            |on_accept| {
                assert_eq!(table.drain_ns(ns_drain), 0);
                on_accept();
                Err(())
            },
            || {},
            || {
                commit_owner_ran = true;
                true
            },
        );
        assert!(matches!(
            res_drain,
            CtEgressResult::StateLost { queued: true }
        ));
        assert!(!commit_owner_ran);
        assert_eq!(table.len(), 0);
        assert_eq!(table.flow_count_for_test(ns_drain), None);
        assert_eq!(
            table.stats().entries_deleted.load(Ordering::Relaxed),
            deletes_before + 1
        );

        // Case 2: Without overlapping drain, post-accept error STILL reports
        // `StateLost { queued: true }` instead of contradicting `QueueFailed`.
        let ns_live = 92u64;
        assert!(matches!(
            table.update_on_egress_transaction(
                ns_live,
                IPPROTO_UDP,
                local,
                peer,
                52_002,
                53,
                &udp,
                200,
                || Ok::<(), ()>(()),
            ),
            CtEgressResult::Committed(_)
        ));
        let _ = table.update_on_packet(ns_live, IPPROTO_UDP, peer, local, 53, 52_002, &udp, 201);
        let res_live = table.update_on_egress_transaction_with_accept_hooks(
            ns_live,
            IPPROTO_UDP,
            local,
            peer,
            52_002,
            53,
            &udp,
            202,
            None,
            true,
            |on_accept| {
                on_accept();
                Err(())
            },
            || {},
            || true,
        );
        assert!(matches!(
            res_live,
            CtEgressResult::StateLost { queued: true }
        ));
        assert_eq!(table.drain_ns(ns_live), 1);
        assert_eq!(table.len(), 0);
    }

    #[test]
    fn pending_drain_entry_is_excluded_from_lru_victim_selection() {
        let table = ConntrackTable::new();
        let ns = 93u64;
        let local = Ipv4Addr::new(10, 0, 2, 93);
        let peer = Ipv4Addr::new(10, 0, 2, 94);
        let udp = L4Meta::new(0, 32);

        // Seed an unassured UDP entry (normally eligible for LRU victim
        // selection), pin it via steady egress, mark `pending_drain` via
        // `drain_ns()`, and pause right before `reclaim_deferred_drained_entry`
        // when `is_eviction_pinned()` has just dropped to false (B5-4).
        assert!(matches!(
            table.update_on_egress_transaction(
                ns,
                IPPROTO_UDP,
                local,
                peer,
                53_001,
                53,
                &udp,
                300,
                || Ok::<(), ()>(()),
            ),
            CtEgressResult::Committed(_)
        ));
        let (key, _) = FlowKey::from_packet(ns, IPPROTO_UDP, local, peer, 53_001, 53);
        let observed_victim = alloc::sync::Arc::new(core::sync::atomic::AtomicBool::new(false));
        let observed_ref = observed_victim.clone();
        let table_arc = alloc::sync::Arc::new(table);
        let table_hook = table_arc.clone();
        table_arc.set_next_pre_reclaim_hook_for_test(move || {
            // Entry is unpinned (`in_flight_egress == 0`) and carries
            // `pending_drain == true`: `lru_victim_in_ns_locked` MUST skip it!
            let entries = table_hook.entries.read();
            let chosen = table_hook.lru_victim_in_ns_locked(&entries, ns);
            observed_ref.store(chosen.is_some(), Ordering::Release);
        });
        let res = table_arc.update_on_egress_transaction_with_accept_hooks(
            ns,
            IPPROTO_UDP,
            local,
            peer,
            53_001,
            53,
            &udp,
            301,
            None,
            true,
            |on_accept| {
                assert_eq!(table_arc.drain_ns(ns), 0);
                on_accept();
                Ok::<(), ()>(())
            },
            || {},
            || true,
        );
        assert!(matches!(res, CtEgressResult::QueuedOwnerStale(_)));
        assert!(
            !observed_victim.load(Ordering::Acquire),
            "pending_drain entry must never be chosen as an LRU eviction victim"
        );
        assert!(!table_arc.contains_flow(&key));
        assert_eq!(table_arc.len(), 0);
        assert_eq!(table_arc.flow_count_for_test(ns), None);
    }

    #[test]
    fn deferred_sim_open_pin_prevents_lru_eviction_and_reclaims_on_drain() {
        use crate::{TCP_FLAG_ACK, TCP_FLAG_RST, TCP_FLAG_SYN};

        // Use a STANDALONE ConntrackTable (not the global singleton) so this
        // test also proves R7-A4 / B7-2 (DeferredSimOpenCtPin releases against
        // its originating table) AND R7-A1 (continuous post-finalize eviction
        // protection across `SynRecv + SynAckQueued` until `commit_owner()`
        // returns)!
        let table = ConntrackTable::new();
        let ns = 0x7e57_9401u64;
        let local = Ipv4Addr::new(10, 0, 2, 95);
        let peer = Ipv4Addr::new(10, 0, 2, 96);
        let (key, _) = FlowKey::from_packet(ns, IPPROTO_TCP, local, peer, 49_001, 49_002);

        // Absent flow -> atomic lookup_with_observation returns (None, Absent).
        let (snap_absent, obs_absent) = table.lookup_with_observation(&key);
        assert!(snap_absent.is_none());
        assert_eq!(obs_absent, CtIngressObservation::Absent);

        // Creating reservation hidden from lookup -> ObservedNonAdmitted(inc) atomically.
        let mut hidden_obs = None;
        assert!(matches!(
            table.update_on_egress_transaction(
                ns,
                IPPROTO_TCP,
                local,
                peer,
                49_001,
                49_002,
                &L4Meta::new(TCP_FLAG_SYN, 0),
                400,
                || {
                    hidden_obs = Some(table.lookup_with_observation(&key));
                    Ok::<(), ()>(())
                },
            ),
            CtEgressResult::Committed(_)
        ));
        let (snap_hidden, obs_hidden) = hidden_obs.unwrap();
        assert!(snap_hidden.is_none());
        let inc = table.lookup(&key).unwrap().incarnation();
        assert_eq!(obs_hidden, CtIngressObservation::ObservedNonAdmitted(inc));
        let (snap_live, obs_live) = table.lookup_with_observation(&key);
        assert!(snap_live.is_some());
        assert_eq!(obs_live, CtIngressObservation::Committed(inc));

        // Transition to SynRecv + SynAckQueued while checking R7-A1: inside
        // `commit_owner()` (after `pending_egress = None` and before returning),
        // `post_finalize_pin` MUST keep `SynRecv` excluded from LRU eviction
        // even before any socket-side `DeferredSimOpenCtPin` is acquired!
        let _ = table.update_on_packet(
            ns,
            IPPROTO_TCP,
            peer,
            local,
            49_002,
            49_001,
            &L4Meta::new(TCP_FLAG_SYN, 0),
            401,
        );
        let mut post_finalize_lru_none = false;
        let mut post_finalize_pin_count = 0u32;
        let mut competing_rst_contended = false;
        assert!(matches!(
            table.update_on_egress_transaction_with_accept_hooks(
                ns,
                IPPROTO_TCP,
                local,
                peer,
                49_001,
                49_002,
                &L4Meta::new(TCP_FLAG_SYN | TCP_FLAG_ACK, 0),
                402,
                Some(inc),
                true,
                |on_accept| {
                    on_accept();
                    Ok::<(), ()>(())
                },
                || {},
                || {
                    post_finalize_pin_count = table.deferred_sim_open_pins_for_test(&key);
                    let entries = table.entries.read();
                    post_finalize_lru_none = table.lru_victim_in_ns_locked(&entries, ns).is_none();
                    drop(entries);
                    // R8-A1: A competing same-incarnation RST during the
                    // post-finalization settlement window MUST return Contended
                    // so it cannot transiently block `begin_tcp_ingress_handshake_commit()`.
                    let rst_res = table.update_on_egress_transaction_with_hooks(
                        ns,
                        IPPROTO_TCP,
                        local,
                        peer,
                        49_001,
                        49_002,
                        &L4Meta::new(TCP_FLAG_RST, 0),
                        403,
                        Some(inc),
                        || Err::<(), ()>(()),
                        || {},
                        || true,
                    );
                    competing_rst_contended = matches!(rst_res, CtEgressResult::Contended);
                    true
                },
            ),
            CtEgressResult::Committed(_)
        ));
        assert_eq!(post_finalize_pin_count, 1);
        assert!(
            post_finalize_lru_none,
            "post_finalize_pin must keep SynRecv eviction-pinned continuously through commit_owner()"
        );
        assert!(
            competing_rst_contended,
            "competing RST during deferred simultaneous-open settlement must return Contended"
        );
        assert_eq!(table.deferred_sim_open_pins_for_test(&key), 0);
        assert_eq!(
            table.lookup(&key).unwrap().state,
            CtProtoState::Tcp(TcpCtState::SynRecv)
        );
        // Once commit_owner() finished and post_finalize_pin dropped, SynRecv is selectable as LRU victim.
        {
            let entries = table.entries.read();
            assert_eq!(table.lru_victim_in_ns_locked(&entries, ns), Some(key));
        }

        // Acquire R6-A1/R7-A4 DeferredSimOpenCtPin on this standalone table:
        // LRU victim selection MUST skip it, and dropping it releases THIS table!
        let pin = table
            .pin_deferred_sim_open_incarnation(ns, peer, local, 49_002, 49_001, inc)
            .expect("pin live SynRecv simultaneous-open incarnation");
        assert!(table.is_eviction_pinned_for_test(&key));
        assert_eq!(table.deferred_sim_open_pins_for_test(&key), 1);
        {
            let entries = table.entries.read();
            assert_eq!(
                table.lru_victim_in_ns_locked(&entries, ns),
                None,
                "deferred_sim_open_pins must prevent temporary LRU victim detachment"
            );
        }

        // Concurrent drain_ns marks pending_drain; dropping the pin reclaims it automatically!
        assert_eq!(table.drain_ns(ns), 0);
        assert!(table.contains_flow(&key));
        drop(pin);
        assert!(!table.contains_flow(&key));
        assert_eq!(table.flow_count_for_test(ns), None);
    }

    #[test]
    fn conntrack_lru_victim_is_constant_visit_and_drain_ns_is_bounded_batched() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let table = ConntrackTable::new();
        let ns_a = 0x7e57_4571_0001u64;
        let ns_b = CT_ROOT_NS;
        let local = Ipv4Addr::new(10, 45, 7, 1);
        let peer = Ipv4Addr::new(10, 45, 7, 2);
        let udp = L4Meta::new(0, 16);

        let share = ct_effective_max_entries_per_ns();
        assert!(share >= 64);
        // Fill `ns_a` to its per-namespace share via ingress.
        for i in 0..share {
            let sport = 10_000u16.wrapping_add(i as u16);
            let res = table.update_on_packet(
                ns_a,
                IPPROTO_UDP,
                local,
                peer,
                sport,
                53,
                &udp,
                1_000 + i as u64,
            );
            assert_eq!(res.decision, CtDecision::New);
        }
        assert_eq!(table.flow_count_for_test(ns_a), Some(share));

        // Reset visit counter, then admit one more flow via egress (plan + commit):
        // O(log N) arena-AVL eviction index must visit a constant number of
        // entries instead of 2 * share. The first eviction on a fresh table also
        // allocates initial `detached_victims` capacity (plan -> allocate ->
        // re-plan -> commit = 3 visits); steady-state evictions visit <= 2.
        table.lru_victim_visits.store(0, Ordering::Relaxed);
        let egress = table.update_on_egress_transaction(
            ns_a,
            IPPROTO_UDP,
            local,
            peer,
            40_000,
            53,
            &udp,
            10_000,
            || Ok::<(), ()>(()),
        );
        assert!(matches!(egress, CtEgressResult::Committed(_)));
        let visits = table.lru_victim_visits.load(Ordering::Relaxed);
        assert!(
            visits <= 3,
            "first eviction at full share must visit O(1) entries (got {visits}, share={share})"
        );

        table.lru_victim_visits.store(0, Ordering::Relaxed);
        let egress2 = table.update_on_egress_transaction(
            ns_a,
            IPPROTO_UDP,
            local,
            peer,
            40_001,
            53,
            &udp,
            10_001,
            || Ok::<(), ()>(()),
        );
        assert!(matches!(egress2, CtEgressResult::Committed(_)));
        let steady_visits = table.lru_victim_visits.load(Ordering::Relaxed);
        assert!(
            steady_visits <= 2,
            "steady-state eviction at full share must visit O(1) entries (got {steady_visits}, share={share})"
        );

        // Also populate `ns_b` and ensure `drain_ns(ns_a)` only removes `ns_a` rows
        // while releasing table locks in bounded batches.
        let b_flows = 8usize;
        for i in 0..b_flows {
            let res = table.update_on_packet(
                ns_b,
                IPPROTO_UDP,
                local,
                peer,
                20_000 + i as u16,
                53,
                &udp,
                2_000 + i as u64,
            );
            assert_eq!(res.decision, CtDecision::New);
        }
        table.drain_batch_releases.store(0, Ordering::Relaxed);
        let drained = table.drain_ns(ns_a);
        assert_eq!(drained, share);
        assert_eq!(table.flow_count_for_test(ns_a), None);
        assert_eq!(table.flow_count_for_test(ns_b), Some(b_flows));
        let expected_batches = (share + CT_DRAIN_BATCH_SIZE - 1) / CT_DRAIN_BATCH_SIZE;
        assert!(
            table.drain_batch_releases.load(Ordering::Relaxed) >= expected_batches as u64,
            "drain_ns must release locks between bounded batches"
        );
        assert_eq!(table.drain_ns(ns_b), b_flows);
        assert_eq!(table.len(), 0);
    }

    #[test]
    fn conntrack_lru_demotion_across_namespaces_and_lazy_rekey_selection() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let table = ConntrackTable::new();
        let ns_a = 457_101u64;
        let ns_b = 457_102u64;
        let ns_c = 457_103u64;
        let local = Ipv4Addr::new(10, 45, 8, 1);
        let remote = Ipv4Addr::new(10, 45, 8, 2);
        let syn = L4Meta::new(0x02, 0);
        let udp = L4Meta::new(0, 16);
        let share = ct_effective_max_entries_per_ns();
        assert!(share >= 64);

        let tcp_key = |ns, port| FlowKey::from_packet(ns, IPPROTO_TCP, local, remote, port, 443).0;
        let establish_tcp = |ns: u64, port: u16, ts: u64| {
            let res = table.update_on_packet(ns, IPPROTO_TCP, local, remote, port, 443, &syn, ts);
            assert!(!res.resource_exhausted);
            assert_eq!(res.decision, CtDecision::New);
            let entries = table.entries.read();
            entries
                .get(&tcp_key(ns, port))
                .expect("tcp flow")
                .lock()
                .state = CtProtoState::Tcp(TcpCtState::Established);
        };

        // 1. Fill both `ns_a` and `ns_b` to full per-namespace share with protected
        //    established TCP flows.
        for i in 0..share {
            let port = 10_000u16.wrapping_add(i as u16);
            establish_tcp(ns_a, port, 1_000 + i as u64);
            establish_tcp(ns_b, port, 1_000 + i as u64);
        }
        assert_eq!(table.flow_count_for_test(ns_a), Some(share));
        assert_eq!(table.flow_count_for_test(ns_b), Some(share));

        // Attempt to admit one more flow in each namespace: both must hit
        // `Admission::Full` (`resource_exhausted == true`), lazily promoting
        // every established flow in `evict_index` to `EVICT_TIER_PROTECTED`.
        let full_a =
            table.update_on_packet(ns_a, IPPROTO_TCP, local, remote, 39_000, 443, &syn, 2_000);
        assert!(full_a.resource_exhausted);
        let full_b =
            table.update_on_packet(ns_b, IPPROTO_TCP, local, remote, 39_000, 443, &syn, 2_000);
        assert!(full_b.resource_exhausted);

        let victim_port_a = 10_000u16 + 7;
        let victim_port_b = 10_000u16 + 13;
        let victim_key_a = tcp_key(ns_a, victim_port_a);
        let victim_key_b = tcp_key(ns_b, victim_port_b);
        {
            let entries = table.entries.read();
            assert_eq!(
                entries
                    .get(&victim_key_a)
                    .unwrap()
                    .lock()
                    .indexed_evict
                    .map(|k| k.tier),
                Some(EVICT_TIER_PROTECTED)
            );
            assert_eq!(
                entries
                    .get(&victim_key_b)
                    .unwrap()
                    .lock()
                    .indexed_evict
                    .map(|k| k.tier),
                Some(EVICT_TIER_PROTECTED)
            );
        }

        // Demote one established flow in `ns_a` AND one in `ns_b` via validated
        // ingress RST, triggering per-namespace `note_possible_demotion`.
        assert!(table.commit_tcp_ingress_reset(ns_a, remote, local, 443, victim_port_a));
        assert!(table.commit_tcp_ingress_reset(ns_b, remote, local, 443, victim_port_b));
        assert!(table.has_demoted_ns_for_test(ns_a));
        assert!(table.has_demoted_ns_for_test(ns_b));

        // Next admission in `ns_a` sweeps ONLY `ns_a`'s protected demotions,
        // clears `ns_a`'s slot while keeping `ns_b` untouched, and evicts `victim_key_a`.
        let admit_a =
            table.update_on_packet(ns_a, IPPROTO_TCP, local, remote, 40_000, 443, &syn, 2_100);
        assert!(!admit_a.resource_exhausted);
        assert_eq!(admit_a.decision, CtDecision::New);
        assert!(table.lookup(&victim_key_a).is_none());
        assert!(table.lookup(&tcp_key(ns_a, 40_000)).is_some());
        assert!(table.lookup(&tcp_key(ns_a, 10_000)).is_some());
        assert!(!table.has_demoted_ns_for_test(ns_a));
        assert!(table.has_demoted_ns_for_test(ns_b));

        // Next admission in `ns_b` sweeps ONLY `ns_b`'s protected demotions
        // and evicts `victim_key_b`.
        let admit_b =
            table.update_on_packet(ns_b, IPPROTO_TCP, local, remote, 40_001, 443, &syn, 2_101);
        assert!(!admit_b.resource_exhausted);
        assert_eq!(admit_b.decision, CtDecision::New);
        assert!(table.lookup(&victim_key_b).is_none());
        assert!(table.lookup(&tcp_key(ns_b, 40_001)).is_some());
        assert!(table.lookup(&tcp_key(ns_b, 10_000)).is_some());
        assert!(!table.has_demoted_ns_for_test(ns_b));
        table.evict_index.lock().verify_avl_invariants();

        assert_eq!(table.drain_ns(ns_a), share);
        assert_eq!(table.drain_ns(ns_b), share);
        assert_eq!(table.len(), 0);
        assert_eq!(table.evict_index.lock().len(), 0);
        table.evict_index.lock().verify_avl_invariants();

        // 2. Lazy re-keying (`cur_key != ev_key`): fill `ns_c` with unassured
        //    UDP flows ordered by timestamp, refresh flow #0's timestamp without
        //    changing its tier, and assert flow #1 is evicted instead of stale-key #0.
        let udp_key = |port| FlowKey::from_packet(ns_c, IPPROTO_UDP, local, remote, port, 53).0;
        for i in 0..share {
            let sport = 20_000u16.wrapping_add(i as u16);
            let res = table.update_on_packet(
                ns_c,
                IPPROTO_UDP,
                local,
                remote,
                sport,
                53,
                &udp,
                1_000 + i as u64,
            );
            assert!(!res.resource_exhausted);
            assert_eq!(res.decision, CtDecision::New);
        }

        // Refresh flow #0 within the unreplied UDP timeout (original direction
        // keeps it unassured / replaceable) so its `last_seen_ms` moves to
        // 5_000 while `indexed_evict` remains 1_000 (`cur_key != ev_key`).
        let refresh =
            table.update_on_packet(ns_c, IPPROTO_UDP, local, remote, 20_000, 53, &udp, 5_000);
        assert!(!refresh.resource_exhausted);
        {
            let entries = table.entries.read();
            let e0 = entries.get(&udp_key(20_000)).unwrap().lock();
            assert_eq!(e0.last_seen_ms, 5_000);
            assert_eq!(e0.indexed_evict.map(|k| k.last_seen_ms), Some(1_000));
        }

        // Admit a new UDP flow into `ns_c`: flow #0 must be lazily re-keyed to
        // 5_000 and spared, while flow #1 (20_001, ts=1_001) is chosen as victim.
        let admit_c =
            table.update_on_packet(ns_c, IPPROTO_UDP, local, remote, 30_000, 53, &udp, 5_001);
        assert!(!admit_c.resource_exhausted);
        assert_eq!(admit_c.decision, CtDecision::New);
        assert!(
            table.lookup(&udp_key(20_000)).is_some(),
            "refreshed flow #0 must be lazily re-keyed and spared from eviction"
        );
        assert!(
            table.lookup(&udp_key(20_001)).is_none(),
            "flow #1 must be selected as LRU victim ahead of refreshed flow #0"
        );
        assert!(table.lookup(&udp_key(20_002)).is_some());
        assert!(table.lookup(&udp_key(30_000)).is_some());
        {
            let entries = table.entries.read();
            let e0 = entries.get(&udp_key(20_000)).unwrap().lock();
            assert_eq!(e0.indexed_evict.map(|k| k.last_seen_ms), Some(5_000));
        }

        assert_eq!(table.drain_ns(ns_c), share);
        assert_eq!(table.len(), 0);
        assert_eq!(table.evict_index.lock().len(), 0);
        table.evict_index.lock().verify_avl_invariants();
    }

    #[test]
    fn conntrack_batched_drain_ns_lossless_with_pinned_and_avl_invariants() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let table = ConntrackTable::new();
        let ns = 457_201u64;
        let local = Ipv4Addr::new(10, 45, 9, 1);
        let remote = Ipv4Addr::new(10, 45, 9, 2);
        let udp = L4Meta::new(0, 16);
        let total = 24usize;
        for i in 0..total {
            let res = table.update_on_packet(
                ns,
                IPPROTO_UDP,
                local,
                remote,
                30_000 + i as u16,
                53,
                &udp,
                1_000 + i as u64,
            );
            assert!(!res.resource_exhausted);
            assert_eq!(res.decision, CtDecision::New);
        }
        assert_eq!(table.evict_index.lock().len(), total);
        table.evict_index.lock().verify_avl_invariants();

        // Pin one middle flow so multi-batch drain must skip it without dropping
        // `ns_entry_counts` or missing any unpinned entries.
        let pinned_key = FlowKey::from_packet(ns, IPPROTO_UDP, local, remote, 30_007, 53).0;
        let pinned_inc = {
            let entries = table.entries.read();
            let mut e = entries.get(&pinned_key).unwrap().lock();
            e.deferred_sim_open_pins = 1;
            e.incarnation
        };
        table.drain_batch_releases.store(0, Ordering::Relaxed);
        let drained = table.drain_ns_with_batch_limit(ns, 4);
        assert_eq!(drained, total - 1);
        assert!(
            table.drain_batch_releases.load(Ordering::Relaxed) >= 6,
            "multi-batch drain must release locks across multiple batches"
        );
        assert_eq!(table.flow_count_for_test(ns), Some(1));
        assert_eq!(table.evict_index.lock().len(), 1);
        table.evict_index.lock().verify_avl_invariants();

        // Release the pin and reclaim the deferred drained flow cleanly.
        {
            let entries = table.entries.read();
            let mut e = entries.get(&pinned_key).unwrap().lock();
            assert!(e.pending_drain);
            e.deferred_sim_open_pins = 0;
        }
        assert!(table.reclaim_deferred_drained_entry(&pinned_key, pinned_inc));
        assert_eq!(table.flow_count_for_test(ns), None);
        assert_eq!(table.len(), 0);
        assert_eq!(table.evict_index.lock().len(), 0);
        table.evict_index.lock().verify_avl_invariants();
    }

    #[test]
    fn conntrack_avl_demotion_slot_reclaim_and_mixed_egress_no_tier2_storm() {
        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let table = ConntrackTable::new();
        let local = Ipv4Addr::new(10, 45, 10, 1);
        let remote = Ipv4Addr::new(10, 45, 10, 2);
        let syn = L4Meta::new(0x02, 0);
        let udp = L4Meta::new(0, 16);

        // 1. Overflow (> CT_DEMOTED_NS_SLOTS) and drain_ns reclaim all slots.
        for i in 0..(CT_DEMOTED_NS_SLOTS as u64 + 4) {
            table.mark_ns_demoted(457_500 + i);
        }
        assert!(table.demoted_ns_overflow.load(Ordering::Acquire));
        let (this_ns, overflow) = table.take_ns_demoted(457_500);
        assert!(this_ns && overflow);
        assert!(!table.demoted_ns_overflow.load(Ordering::Acquire));
        assert!(
            table
                .demoted_ns_slots
                .iter()
                .all(|s| s.load(Ordering::Acquire) == 0),
            "overflow sweep must reclaim all demoted_ns_slots"
        );
        table.mark_ns_demoted(457_600);
        assert!(table.has_demoted_ns_for_test(457_600));
        assert_eq!(table.drain_ns(457_600), 0);
        assert!(
            !table.has_demoted_ns_for_test(457_600),
            "drain_ns must clear torn-down namespace from demoted_ns_slots"
        );

        // 2. Mixed established TCP + creating egress churn must NOT mark
        //    demoted_ns_slots on normal egress completion or rescan tier 2.
        let ns_mix = 457_700u64;
        let share = ct_effective_max_entries_per_ns();
        let est_count = share - 2;
        for i in 0..est_count {
            let port = 12_000 + i as u16;
            let r = table.update_on_packet(
                ns_mix,
                IPPROTO_TCP,
                local,
                remote,
                port,
                443,
                &syn,
                1_000 + i as u64,
            );
            assert!(!r.resource_exhausted);
            let k = FlowKey::from_packet(ns_mix, IPPROTO_TCP, local, remote, port, 443).0;
            table.entries.read().get(&k).unwrap().lock().state =
                CtProtoState::Tcp(TcpCtState::Established);
        }
        // Two replaceable UDP flows fill the remaining share.
        for i in 0..2u16 {
            let r = table.update_on_packet(
                ns_mix,
                IPPROTO_UDP,
                local,
                remote,
                22_000 + i,
                53,
                &udp,
                2_000 + i as u64,
            );
            assert!(!r.resource_exhausted);
        }
        // Repeated creating egress transactions replace replaceable UDP flows
        // without ever promoting to EVICT_TIER_PINNED or setting demoted_ns_slots.
        for i in 0..8u16 {
            let res = table.update_on_egress_transaction(
                ns_mix,
                IPPROTO_UDP,
                local,
                remote,
                32_000 + i,
                53,
                &udp,
                3_000 + i as u64,
                || Ok::<(), ()>(()),
            );
            assert!(matches!(res, CtEgressResult::Committed(_)));
            assert!(
                !table.has_demoted_ns_for_test(ns_mix),
                "normal creating egress must not trigger demoted_ns_slots"
            );
        }
        table.evict_index.lock().verify_avl_invariants();
        assert_eq!(table.drain_ns(ns_mix), share);
        assert_eq!(table.evict_index.lock().len(), 0);
        table.evict_index.lock().verify_avl_invariants();
    }

    #[test]
    fn conntrack_drain_ns_restarts_final_sweep_on_concurrent_prefix_pinned_insert() {
        let table = alloc::sync::Arc::new(ConntrackTable::new());
        let ns_id = 45_789u64;
        let local = Ipv4Addr([10, 45, 7, 10]);
        let remote = Ipv4Addr([10, 45, 7, 20]);
        let udp = L4Meta::new(0, 16);

        // Seed 3 pinned entries so batch_limit = 1 takes 4 batches in Pass 1
        // (2000, 3000, 4000, empty-tail -> resets `pinned_cursor = None` and
        // sets `full_sweep_started = true`), then Batch 5 visits already-marked
        // 2000 with `pass_made_progress = false` and `pinned_cursor = Some(2000)`.
        let mut pinned_keys = alloc::vec::Vec::new();
        for port in [2000u16, 3000, 4000] {
            let r = table.update_on_packet(ns_id, IPPROTO_UDP, local, remote, port, 53, &udp, 100);
            assert!(!r.resource_exhausted);
            let k = FlowKey::from_packet(ns_id, IPPROTO_UDP, local, remote, port, 53).0;
            table
                .entries
                .read()
                .get(&k)
                .unwrap()
                .lock()
                .deferred_sim_open_pins = 1;
            pinned_keys.push(k);
        }

        // Right after Batch 5 (mid-final-sweep, `pinned_cursor == Some(2000)`,
        // `pass_made_progress == false`), inject a brand-new pinned entry at
        // port 1000 strictly behind `pinned_cursor`.
        let late_key = FlowKey::from_packet(ns_id, IPPROTO_UDP, local, remote, 1000, 53).0;
        assert!(late_key < pinned_keys[0]);
        let table_for_hook = alloc::sync::Arc::clone(&table);
        let injected = alloc::sync::Arc::new(core::sync::atomic::AtomicBool::new(false));
        let injected_for_hook = alloc::sync::Arc::clone(&injected);
        *table.drain_after_batch_hook.lock() = Some(alloc::boxed::Box::new(move |batch_idx| {
            if batch_idx == 5 && !injected_for_hook.swap(true, Ordering::AcqRel) {
                let r = table_for_hook.update_on_packet(
                    ns_id,
                    IPPROTO_UDP,
                    local,
                    remote,
                    1000,
                    53,
                    &udp,
                    200,
                );
                assert!(!r.resource_exhausted);
                table_for_hook
                    .entries
                    .read()
                    .get(&late_key)
                    .unwrap()
                    .lock()
                    .deferred_sim_open_pins = 1;
            }
        }));

        table.drain_batch_releases.store(0, Ordering::Relaxed);
        assert_eq!(table.drain_ns_with_batch_limit(ns_id, 1), 0);
        *table.drain_after_batch_hook.lock() = None;
        assert!(injected.load(Ordering::Acquire));
        assert!(
            table.drain_batch_releases.load(Ordering::Relaxed) >= 13,
            "final sweep must restart via per-ns insert_gen instead of exiting at batch 8"
        );

        // The late-inserted pinned entry behind `pinned_cursor` MUST have been
        // revisited and marked `pending_drain = true`.
        {
            let entries = table.entries.read();
            let late_entry = entries.get(&late_key).expect("late pinned entry present");
            assert!(
                late_entry.lock().pending_drain,
                "final sweep must detect per-ns insert_gen change and mark late prefix pinned entry"
            );
            for k in &pinned_keys {
                assert!(entries.get(k).unwrap().lock().pending_drain);
            }
        }
    }

    #[test]
    fn conntrack_drain_ns_restarts_after_empty_row_recreation_aba() {
        let table = alloc::sync::Arc::new(ConntrackTable::new());
        let ns_id = 45_790u64;
        let local = Ipv4Addr([10, 45, 7, 30]);
        let remote = Ipv4Addr([10, 45, 7, 40]);
        let udp = L4Meta::new(0, 16);

        // Seed 1 pinned entry at port 2000 so Pass 1 takes 2 batches (visit
        // 2000 + empty tail resetting `pinned_cursor = None` and setting
        // `full_sweep_started = true`), and Pass 2 Batch 3 visits already-marked
        // 2000 (`sweep_start_gen = g0`, `pinned_cursor = Some(2000)`).
        let r = table.update_on_packet(ns_id, IPPROTO_UDP, local, remote, 2000, 53, &udp, 100);
        assert!(!r.resource_exhausted);
        let p_key = FlowKey::from_packet(ns_id, IPPROTO_UDP, local, remote, 2000, 53).0;
        table
            .entries
            .read()
            .get(&p_key)
            .unwrap()
            .lock()
            .deferred_sim_open_pins = 1;

        // Between Pass 2 Batch 3 and Batch 4: unpin + reclaim `p_key` (which
        // deletes `ns_counts[ns_id]`), then insert a fresh entry at port 1000
        // strictly behind `pinned_cursor` (recreating `ns_counts[ns_id]`).
        let late_key = FlowKey::from_packet(ns_id, IPPROTO_UDP, local, remote, 1000, 53).0;
        assert!(late_key < p_key);
        let table_for_hook = alloc::sync::Arc::clone(&table);
        let swapped = alloc::sync::Arc::new(core::sync::atomic::AtomicBool::new(false));
        let swapped_for_hook = alloc::sync::Arc::clone(&swapped);
        *table.drain_after_batch_hook.lock() = Some(alloc::boxed::Box::new(move |batch_idx| {
            if batch_idx == 3 && !swapped_for_hook.swap(true, Ordering::AcqRel) {
                let p_inc = {
                    let entries = table_for_hook.entries.read();
                    let mut guard = entries.get(&p_key).unwrap().lock();
                    guard.deferred_sim_open_pins = 0;
                    assert!(guard.pending_drain);
                    guard.incarnation
                };
                assert!(table_for_hook.reclaim_deferred_drained_entry(&p_key, p_inc));
                assert_eq!(table_for_hook.flow_count_for_test(ns_id), None);
                let r = table_for_hook.update_on_packet(
                    ns_id,
                    IPPROTO_UDP,
                    local,
                    remote,
                    1000,
                    53,
                    &udp,
                    200,
                );
                assert!(!r.resource_exhausted);
            }
        }));

        // The newly inserted unpinned entry at port 1000 MUST be detected via
        // the monotonic `next_insert_gen` epoch (no ABA) and drained.
        let drained = table.drain_ns_with_batch_limit(ns_id, 1);
        *table.drain_after_batch_hook.lock() = None;
        assert!(swapped.load(Ordering::Acquire));
        assert_eq!(
            drained, 1,
            "recreated row behind pinned_cursor must be drained"
        );
        assert!(!table.contains_flow(&late_key));
        assert_eq!(table.flow_count_for_test(ns_id), None);
    }
}
