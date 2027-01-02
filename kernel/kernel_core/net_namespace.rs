//! Network Namespace Implementation for Zero-OS
//!
//! Provides isolated network stack for containerization support. Each network
//! namespace maintains its own:
//! - Network interfaces (devices)
//! - IP addresses and routing tables
//! - Socket bindings
//! - Firewall rules
//!
//! # Design
//!
//! Follows the same hierarchical model as other namespaces:
//! - Root namespace at level 0 (contains physical devices by default)
//! - Child namespaces created via CLONE_NEWNET or unshare(CLONE_NEWNET)
//! - Maximum nesting depth of 32 levels
//!
//! # Security
//!
//! - All network namespace operations require CAP_NET_ADMIN or CAP_SYS_ADMIN
//! - Namespace switching (setns) requires single-threaded process
//! - Network resources are isolated: sockets in different namespaces can bind same ports
//!
//! # Usage
//!
//! ```rust,ignore
//! // Create child namespace
//! let child_ns = clone_net_namespace(parent_ns)?;
//!
//! // Check socket visibility
//! let visible = is_socket_in_namespace(socket_id, &ns);
//! ```

extern crate alloc;

/// Default Linux interface transmit queue length (`SIOCGIFTXQLEN` / `IFLA_TXQLEN`).
pub const DEFAULT_TX_QUEUE_LEN: u32 = 1000;

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use cap::NamespaceId;
use core::any::Any;
use core::fmt;
use core::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, Ordering};
use mm::{arc_charge_bytes, try_reserve_heap, HeapCharge, HeapClass};
use spin::{Mutex, RwLock};

// per-namespace dataplane state (ARP cache) lives in the
// net crate; kernel_core owns the namespace objects and serves lookups to the
// net crate through the `NetNsDeviceHooks` trait (net cannot depend on
// kernel_core — dependency cycle).
use net::arp::ArpCache;

// ============================================================================
// Constants
// ============================================================================

/// Maximum network namespace nesting depth
pub const MAX_NET_NS_LEVEL: u8 = 32;

/// CLONE_NEWNET flag for clone/unshare
pub const CLONE_NEWNET: u64 = 0x4000_0000;

/// Maximum number of network namespaces allowed system-wide.
/// Prevents DoS via namespace exhaustion.
pub const MAX_NET_NS_COUNT: u32 = 4096;
#[cfg(test)]
const MAX_NET_NS_PER_UID: usize = MAX_NET_NS_COUNT as usize / 4;

// Copying the UID never acquires a strong reference under a network lock.
// A last Arc drop there would re-enter several network registries.
struct NetNsRegistration {
    namespace: Weak<NetNamespace>,
    quota_uid: u32,
}

#[cfg(test)]
fn namespace_share_full(registry: &mm::AdmittedMap<u64, NetNsRegistration>, uid: u32) -> bool {
    registry.len() >= MAX_NET_NS_PER_UID
        && registry.values().filter(|row| row.quota_uid == uid).count() >= MAX_NET_NS_PER_UID
}

/// Current network namespace count (root starts at 1).
static NET_NS_COUNT: AtomicU32 = AtomicU32::new(1);

// ============================================================================
// Inverse Device Ownership Table + Seqlock Generation (Phase I.3)
// ============================================================================

/// Per-device atomic ownership slot indexed by physical registry index
/// (`0..net::MAX_NET_DEVICES`).
///
/// Uses a seqlock on `generation` so TX mint, TX sink re-check (under the
/// per-device spinlock), and RX per-frame attribution can read a tear-free
/// `(owner_ns_id, generation)` without taking any namespace lock or upgrading
/// `Weak<NetNamespace>` refs:
/// - Odd `generation` (starts at `1`): stable committed ownership in `owner_ns_id`.
/// - Even `generation`: ownership transition in progress (TX sink / RX fail closed).
struct DeviceOwnershipSlot {
    owner_ns_id: AtomicU64,
    generation: AtomicU64,
    /// Non-zero while an ownership transition affecting this device (move,
    /// promotion to primary, demotion from primary, or Drop re-homing) has not
    /// yet finished rebinding the owning namespace's primary device, MAC,
    /// gateway, and ARP cache. While non-zero, TX mint and TX sink checks fail
    /// closed without acquiring any namespace lock.
    tx_rebind_inflight: AtomicU32,
}

impl DeviceOwnershipSlot {
    const fn new_root() -> Self {
        Self {
            owner_ns_id: AtomicU64::new(0),
            generation: AtomicU64::new(1),
            tx_rebind_inflight: AtomicU32::new(0),
        }
    }
}

static DEVICE_OWNERSHIP: [DeviceOwnershipSlot; net::MAX_NET_DEVICES] =
    [const { DeviceOwnershipSlot::new_root() }; net::MAX_NET_DEVICES];

/// Leaf mutex serializing all device ownership mutations (`move_device`,
/// `add_device`, `remove_device`, `NetNamespace::Drop` re-homing).
/// Lock order: `DEVICE_OWNERSHIP_LOCK` -> `ns.devices` (leaf RwLock).
/// Never held across `net::quiesce_device_tx()` or per-device mutexes.
static DEVICE_OWNERSHIP_LOCK: Mutex<()> = Mutex::new(());

/// Compile-time guard: `NetNamespace::physical_devices` stores one bit per
/// physical registry slot without any heap allocation.
const _: () = assert!(net::MAX_NET_DEVICES <= 64);

/// Close the lock-free TX rebind gate for `device_idx` until its owning
/// namespace finishes primary-NIC / neighbor-state rebinding.
#[inline]
fn tx_gate_close_device(device_idx: usize) {
    if let Some(slot) = DEVICE_OWNERSHIP.get(device_idx) {
        let _ = slot
            .tx_rebind_inflight
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                cur.checked_add(1)
            });
    }
}

/// Release one TX rebind gate hold on `device_idx` after rebinding completes.
#[inline]
fn tx_gate_open_device(device_idx: usize) {
    if let Some(slot) = DEVICE_OWNERSHIP.get(device_idx) {
        let _ = slot
            .tx_rebind_inflight
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_sub(1))
            });
    }
}

/// Release one TX rebind gate hold for every device slot set in `mask`.
#[inline]
fn tx_gate_open_mask(mask: u64) {
    for idx in 0..net::MAX_NET_DEVICES {
        if (mask & (1u64 << idx)) != 0 {
            tx_gate_open_device(idx);
        }
    }
}

/// Lock-free check: returns `true` iff `device_idx` is not currently blocked
/// on a primary-NIC / neighbor-state rebind transition.
#[inline]
pub fn device_tx_gate_open(device_idx: u32) -> bool {
    DEVICE_OWNERSHIP
        .get(device_idx as usize)
        .is_some_and(|slot| slot.tx_rebind_inflight.load(Ordering::Acquire) == 0)
}

/// Bump `device_idx`'s seqlock generation (`odd -> even -> odd`) under
/// `DEVICE_OWNERSHIP_LOCK` without changing its owner, revoking any in-flight
/// or pinned TX tokens when a device is promoted to or demoted from primary.
#[inline]
fn bump_device_generation_locked(device_idx: usize) {
    if let Some(slot) = DEVICE_OWNERSHIP.get(device_idx) {
        let cur_gen = slot.generation.load(Ordering::Relaxed);
        slot.generation
            .store(cur_gen.wrapping_add(1), Ordering::Release);
        core::sync::atomic::fence(Ordering::SeqCst);
        slot.generation
            .store(cur_gen.wrapping_add(2), Ordering::Release);
    }
}

/// Lowest registered physical slot owned by `ns_id` in `0..check_count` under
/// `DEVICE_OWNERSHIP_LOCK`.
#[inline]
fn primary_device_for_ns_locked(ns_id: u64, check_count: usize) -> Option<usize> {
    (0..check_count)
        .find(|&slot| DEVICE_OWNERSHIP[slot].owner_ns_id.load(Ordering::Acquire) == ns_id)
}

/// Lowest registered physical slot owned by `ns_id` in `0..check_count`
/// excluding `exclude_idx`, under `DEVICE_OWNERSHIP_LOCK`.
#[inline]
fn primary_device_for_ns_excluding_locked(
    ns_id: u64,
    exclude_idx: usize,
    check_count: usize,
) -> Option<usize> {
    (0..check_count).find(|&slot| {
        slot != exclude_idx && DEVICE_OWNERSHIP[slot].owner_ns_id.load(Ordering::Acquire) == ns_id
    })
}

/// Transition registered slot `device_idx` to `new_owner_ns_id` under
/// `DEVICE_OWNERSHIP_LOCK`, bumping the seqlock generation odd -> even -> odd.
#[inline]
fn transition_device_owner_locked(device_idx: usize, new_owner_ns_id: u64) {
    if let Some(slot) = DEVICE_OWNERSHIP.get(device_idx) {
        let cur_gen = slot.generation.load(Ordering::Relaxed);
        // Odd -> even: mark transition in progress (single writer holds DEVICE_OWNERSHIP_LOCK).
        slot.generation
            .store(cur_gen.wrapping_add(1), Ordering::Release);
        core::sync::atomic::fence(Ordering::SeqCst);
        slot.owner_ns_id.store(new_owner_ns_id, Ordering::Release);
        // Even -> odd: publish new committed ownership + bumped generation.
        slot.generation
            .store(cur_gen.wrapping_add(2), Ordering::Release);
    }
}

/// Lock-free atomic `(owner_ns_id, ownership_generation)` snapshot for
/// physical device `device_idx`, or `None` if `device_idx >= MAX_NET_DEVICES`.
pub fn device_ownership_snapshot(device_idx: u32) -> Option<(u64, u64)> {
    let slot = DEVICE_OWNERSHIP.get(device_idx as usize)?;
    loop {
        let g1 = slot.generation.load(Ordering::Acquire);
        if (g1 & 1) == 0 {
            core::hint::spin_loop();
            continue;
        }
        let owner = slot.owner_ns_id.load(Ordering::Acquire);
        let g2 = slot.generation.load(Ordering::Acquire);
        if g1 == g2 {
            return Some((owner, g1));
        }
    }
}

/// Lock-free non-blocking ownership re-check for TX/RX sinks.
///
/// Returns `true` iff `device_idx` is stably owned by `expected_ns_id` at
/// `expected_gen` (no transition in progress, no stale generation).
#[inline]
pub fn device_ownership_matches(device_idx: u32, expected_ns_id: u64, expected_gen: u64) -> bool {
    let Some(slot) = DEVICE_OWNERSHIP.get(device_idx as usize) else {
        return false;
    };
    let g1 = slot.generation.load(Ordering::Acquire);
    if g1 != expected_gen || (g1 & 1) == 0 {
        return false;
    }
    let owner = slot.owner_ns_id.load(Ordering::Acquire);
    let g2 = slot.generation.load(Ordering::Acquire);
    g1 == g2 && owner == expected_ns_id
}

// ============================================================================
// Error Types
// ============================================================================

/// Network namespace operation errors
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetNsError {
    /// Maximum namespace depth exceeded
    MaxDepthExceeded,
    /// Maximum system-wide namespace count exceeded
    MaxNamespaces,
    /// Namespace not found
    NotFound,
    /// Permission denied
    PermissionDenied,
    /// Device already exists in namespace
    DeviceExists,
    /// Device not found
    DeviceNotFound,
    /// Invalid namespace state
    InvalidState,
    /// Namespace ID counter overflow (u64 exhausted)
    NamespaceIdOverflow,
    /// A required allocation for the namespace, its ARP cache, its
    /// config budget, or the id registry row could not be satisfied.
    ///
    /// `MAX_NET_NS_COUNT` is a CARDINALITY bound, not a byte reservation, so a
    /// count check cannot stand in for admission: an unprivileged
    /// `CLONE_NEWUSER|CLONE_NEWNET` reaches namespace construction and must be
    /// able to fail with ENOMEM rather than reach the allocator's panic handler.
    OutOfMemory,
}

/// D3 NETNS-CONFIG: Errors from [`NetNamespace::set_net_config`].
///
/// A dedicated enum (not `NetNsError`): these are the validation contracts
/// the future netns-admin syscall surface will map to errnos, and they must
/// not disturb existing exhaustive matches on `NetNsError`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetConfigError {
    /// Root's addressing authority is the net crate's global config
    /// (single source of truth, delegated to by the `ns_net_config` hook);
    /// mutating it through the per-ns seam is not a valid operation this
    /// slice (Codex round-9: a root setter would let root config and the
    /// pre-registration fallback drift).
    RootImmutable,
    /// Prefix length outside 1..=32. /0 would put every address on-link,
    /// which is not host addressing.
    InvalidPrefix,
    /// Source MAC is zero, multicast, or broadcast. Zero means
    /// "autodetect pending" and is a ROOT-ONLY state — a child config must
    /// carry a concrete unicast MAC.
    InvalidSourceMac,
    /// Gateway MAC is zero, multicast, or broadcast.
    InvalidGatewayMac,
    /// Source IP fails the prefix-independent validity check (broadcast,
    /// multicast, unspecified, loopback, 0/8), or — for /1../30 prefixes —
    /// its host part is all-zeros (the subnet's network address) or
    /// all-ones (its directed broadcast). Exact subnet-relative rejection
    /// replaces the wire path's prefix-blind .255 heuristic (rounds
    /// 10-11).
    InvalidSourceIp,
    /// Gateway IP fails the same prefix-independent validity check, or —
    /// for /1../30 prefixes — is the subnet's network or directed-
    /// broadcast address.
    InvalidGatewayIp,
    /// Gateway is not on the configured subnet — this slice has no routing
    /// module, so an off-link gateway could never be reached. (A /32
    /// prefix therefore admits no gateway at all: point-to-point configs
    /// need the routing leg's on-link logic.)
    GatewayOffSubnet,
    /// Gateway equals the source address.
    GatewayIsSelf,
}

/// Netlink / ioctl address-update flags for [`NetNamespace::configure_eth0_ipv4_checked`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Eth0AddrFlags {
    pub excl: bool,
    pub replace: bool,
}

impl Eth0AddrFlags {
    pub const REPLACE: Self = Self {
        excl: false,
        replace: true,
    };
}

/// Errors returned by [`NetNamespace::configure_eth0_ipv4_checked`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Eth0AddrError {
    /// Namespace does not currently own a physical `eth0` link.
    NoDevice,
    /// `NLM_F_EXCL` rejected an already-configured address.
    Exists,
    /// Multi-address addition without `NLM_F_REPLACE` is unsupported on `eth0`.
    NotSupported,
    /// Address, prefix, or routing-table capacity validation failed.
    Route(net::RouteError),
}

enum Eth0ApplyError {
    NoDevice,
    Config(NetConfigError),
    Route(net::RouteError),
}

/// D3 NETNS-CONFIG: a MAC a namespace may be CONFIGURED with — a concrete
/// unicast address only. Zero (autodetect-pending) is a root-only state,
/// and any address with the I/G bit set (multicast, including broadcast)
/// can never source a frame.
#[inline]
fn is_configurable_unicast_mac(mac: net::EthAddr) -> bool {
    mac.0 != [0u8; 6] && (mac.0[0] & 0x01) == 0
}

/// D3 NETNS-CONFIG (round-11): configuration-time IP validity — the
/// prefix-INDEPENDENT half of `Ipv4Addr::is_valid_source`. The wire-path
/// "last octet 255" heuristic is deliberately OMITTED here: with the
/// configured prefix in hand, `set_net_config`'s exact subnet-relative
/// check decides broadcast-ness (R44-3's own TODO anticipated exactly this
/// call site). A .255 address that is NOT the configured subnet's
/// broadcast — an RFC 3021 /31 upper endpoint (x.y.z.254/31 ↔ x.y.z.255),
/// or a mid-subnet host like x.y.0.255/16 — is a legitimate host; one
/// that IS the broadcast is rejected exactly. The WIRE path keeps the
/// blunt prefix-blind heuristic unchanged (it validates untrusted remote
/// sources, where no prefix is known).
#[inline]
fn is_configurable_host_ip(ip: net::Ipv4Addr) -> bool {
    !(ip.is_broadcast() || ip.is_multicast() || ip.is_unspecified() || ip.is_loopback())
        && ip.octets()[0] != 0
}

// ============================================================================
// Namespace Count Guard
// ============================================================================

/// Guard for atomic namespace count management.
///
/// # R77-5 FIX
///
/// This guard owns the global namespace count until ownership is transferred to
/// a constructed `NetNamespace`. Before that point it automatically decrements
/// on failure. Afterwards `NetNamespace::drop` is the sole decrement owner,
/// including when `Arc::try_new` drops its input after an allocation failure.
///
/// ## Problem
///
/// Previously, the count was incremented before `Arc::new()`:
/// ```ignore
/// let prev = NET_NS_COUNT.fetch_add(1, ...);  // Count incremented
/// let child = Arc::new(Self { ... });          // If OOM here, count leaks!
/// ```
///
/// ## Solution
///
/// Use RAII pattern to ensure automatic rollback:
/// ```ignore
/// let guard = NsCountGuard::new(&NET_NS_COUNT)?; // Count incremented
/// let child = Self { ... };                       // NetNamespace::drop can now roll back
/// guard.commit();                                 // Transfer count ownership to child
/// let child = Arc::try_new(child)?;               // On OOM, child drops exactly once
/// ```
#[cfg(test)]
struct NsCountGuard {
    counter: &'static AtomicU32,
    committed: bool,
}

#[cfg(test)]
impl NsCountGuard {
    /// Create a new guard, incrementing the counter.
    ///
    /// Returns error if the count would exceed the limit.
    fn new(counter: &'static AtomicU32, max_count: u32) -> Result<Self, NetNsError> {
        counter
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |count| {
                if count < max_count {
                    count.checked_add(1)
                } else {
                    None
                }
            })
            .map_err(|_| NetNsError::MaxNamespaces)?;
        Ok(Self {
            counter,
            committed: false,
        })
    }

    /// Commit the count increment, preventing rollback on drop.
    ///
    /// Call immediately after constructing the namespace value and before any
    /// operation that may drop it.
    #[allow(dead_code)]
    fn commit(mut self) {
        self.committed = true;
    }
}

#[cfg(test)]
impl Drop for NsCountGuard {
    fn drop(&mut self) {
        if !self.committed {
            // Allocation failed - roll back the count increment
            self.counter.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

// ============================================================================
// Global State
// ============================================================================

lazy_static::lazy_static! {
    /// Root network namespace - contains physical devices by default
    pub static ref ROOT_NET_NAMESPACE: Arc<NetNamespace> = Arc::new(NetNamespace::new_root());

    /// Id -> namespace lookup for the TX
    /// device-ownership gate. Holds Weak so the registry never extends a
    /// namespace's lifetime (Drop still fires when the last process exits);
    /// rows are removed in NetNamespace::drop, so the map size tracks LIVE
    /// child namespaces (bounded by MAX_NET_NS_COUNT), not cumulative ids.
    ///
    /// Was `BTreeMap`, whose `insert` is INFALLIBLE — an unprivileged
    /// namespace creation under memory pressure aborted the kernel while growing
    /// this map. `AdmittedMap` makes the growth both fallible (`try_insert`) and
    /// charged against the aggregate heap ledger, so the registry participates in
    /// admission instead of merely being bounded by a count.
    static ref NET_NS_BY_ID: RwLock<mm::AdmittedMap<u64, NetNsRegistration>> =
        RwLock::new(mm::AdmittedMap::new(mm::HeapClass::NetnsConfig));
}

/// Next available namespace ID (starts at 1, 0 is reserved for root)
static NEXT_NET_NS_ID: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Network Namespace
// ============================================================================

pub use net::{runtime_netns_config_budget_bytes, NETNS_CONFIG_BUDGET_BYTES};

/// A network namespace providing isolated network stack.
///
/// Each namespace has its own:
/// - Set of network devices (interfaces)
/// - IP address assignments
/// - Routing table
/// - Socket bindings (same port can be used in different namespaces)
/// - Firewall rules
/// - D3-NETNS-DATAPLANE: Per-namespace ARP cache
pub struct NetNamespace {
    /// Unique namespace identifier
    id: NamespaceId,

    /// Parent namespace (None for root)
    parent: Option<Arc<NetNamespace>>,

    /// Owning user namespace (Linux `struct net::user_ns`) used for per-ns
    /// `CAP_NET_ADMIN` authorization (`ns_capable(net->user_ns, CAP_NET_ADMIN)`).
    owner_user_ns: Arc<crate::user_namespace::UserNamespace>,

    /// Nesting level (0 = root)
    level: u8,

    /// Reference count of processes using this namespace
    refcount: AtomicU32,

    /// Fixed bitmask of owned physical registry slots (`0..net::MAX_NET_DEVICES`).
    /// Mutated strictly under `DEVICE_OWNERSHIP_LOCK` with zero heap allocation
    /// so `sys_move_net_device`, `add_device`, `remove_device`, and `Drop`
    /// never perform an infallible `BTreeSet` allocation on physical NIC slots.
    physical_devices: AtomicU64,

    /// Synthetic/extended device indices (`>= net::MAX_NET_DEVICES`) assigned to
    /// this namespace (used by test harnesses with synthetic indices such as 100).
    devices: RwLock<BTreeSet<u32>>,

    /// Loopback interface is always present (127.0.0.1)
    has_loopback: bool,

    /// FIRST-SLICE: Per-namespace ARP cache.
    ///
    /// Each namespace (including root) owns isolated IP->MAC mappings; entry
    /// storage is heap-admitted to `HeapClass::NetnsConfig`. Held behind an
    /// `Arc` so the net crate's hook accessor can hand the cache out WITHOUT
    /// handing out a namespace reference — ARP processing then never holds
    /// anything whose drop could run `NetNamespace::Drop` teardown.
    ///
    /// The global cache in the net crate remains only as the TX fallback for
    /// the pre-hook-registration window (early boot / host tests), where the
    /// TX ownership gate restricts traffic to the root namespace.
    arp_cache: Arc<Mutex<ArpCache>>,

    /// D3 NETNS-SUBBUDGET-1: this namespace's config byte budget, shared as
    /// a capability — every allocation-owning object charged against it
    /// (ARP entries and firewall rules) holds an `Arc` clone and takes a
    /// dual lease (shared class + this budget) on growth. Root is NOT
    /// exempt. `Drop` closes it to NEW leases; usage is never zeroed —
    /// orphaned allocations release when they really drop.
    config_budget: Arc<mm::NsByteBudget>,

    /// D3 NETNS-CONFIG: this namespace's network addressing (PO-NET-01
    /// §4.3 Phase 2). `None` = unconfigured — TX in this namespace fails
    /// closed (`TxError::LinkDown`) BEFORE firewall/conntrack evaluation,
    /// so a child can never borrow the root's identity.
    ///
    /// ROOT'S FIELD IS ALWAYS `None`: the root namespace's addressing
    /// authority is the net crate's global config, DELEGATED to by the
    /// `ns_net_config` hook — storing a root copy here would create a
    /// second authority that could drift from the pre-registration
    /// fallback (Codex round-9). Mutation is child-only via
    /// [`Self::set_net_config`]; nothing mutates the global config.
    ///
    /// Serializes `eth0` configuration updates (`set_net_config`,
    /// `configure_eth0_ipv4_checked`, `set_eth0_prefix_len`) against concurrent
    /// `RTM_NEWADDR`/`SIOCSIFADDR` calls and post-move NIC rebinding/cleanup.
    /// Lock order: strictly above `net_config`, `route_table`, `arp_cache`,
    /// and `net::device_mac_by_index`; never nested across two namespaces and
    /// never acquired while holding `DEVICE_OWNERSHIP_LOCK` or `NET_NS_BY_ID`.
    eth0_config_lock: Mutex<()>,

    /// Tiny inline `Copy` value behind a leaf mutex — no heap, no
    /// `config_budget` interaction.
    net_config: Mutex<Option<net::NetConfigSnapshot>>,

    /// Per-namespace routing table (child namespaces only; root delegates
    /// to `net::root_*` as single source of truth). Lazily populated on first
    /// `set_net_config` / route mutation so `new_child` performs zero extra
    /// infallible heap allocations.
    route_table: Mutex<Option<net::RouteTable>>,

    /// Per-namespace `eth0` interface flags (`IFF_*`) for child namespaces.
    eth0_flags: AtomicU16,

    /// Per-namespace `eth0` MTU for child namespaces.
    eth0_mtu: AtomicU32,

    /// Per-namespace `lo` MTU for child namespaces.
    lo_mtu: AtomicU32,

    /// Per-namespace `eth0` txqueuelen (`SIOCGIFTXQLEN`/`SIOCSIFTXQLEN`, default 1000).
    eth0_txqlen: AtomicU32,

    /// Per-namespace `lo` txqueuelen (`SIOCGIFTXQLEN`/`SIOCSIFTXQLEN`, default 1000).
    lo_txqlen: AtomicU32,

    /// Most recently bound primary physical device index (`u32::MAX` = none).
    /// Tracked alongside `our_mac` so switching between two NICs on separate
    /// LANs that share a MAC still invalidates link-specific ARP and gateway state.
    bound_primary_device: AtomicU32,

    /// Global + per-host-UID namespace quota permit (None for root).
    /// Dropped automatically after `NetNamespace::drop` completes all
    /// synchronous network drains and removes this namespace from `NET_NS_BY_ID`.
    _count_permit: Option<crate::namespace_accounting::NamespaceCountPermit>,

    /// exact-lifetime charge for this namespace's Arc allocation.
    /// Root is constructed before runtime admission is published and stores
    /// `None`; every user-reachable child stores `Some`.
    _arc_heap_charge: Option<HeapCharge>,
}

fn reserve_netns_arc_charge<T>() -> Result<HeapCharge, NetNsError> {
    let bytes = arc_charge_bytes::<T>().map_err(|_| NetNsError::OutOfMemory)?;
    try_reserve_heap(HeapClass::NetnsConfig, bytes)
        .map_err(|_| NetNsError::OutOfMemory)?
        .commit()
        .map_err(|_| NetNsError::OutOfMemory)
}

impl fmt::Debug for NetNamespace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NetNamespace")
            .field("id", &self.id.raw())
            .field("level", &self.level)
            .field("refcount", &self.refcount.load(Ordering::Relaxed))
            .field("has_loopback", &self.has_loopback)
            .finish()
    }
}

impl NetNamespace {
    /// Create the root network namespace.
    fn new_root() -> Self {
        // D3 NETNS-SUBBUDGET-1: root gets the same ceiling as children —
        // no exemption, so a root-ns dataplane leak is bounded identically.
        let config_budget =
            net::try_root_netns_config_budget().expect("root network config budget");
        Self {
            id: NamespaceId::new(0),
            parent: None,
            owner_user_ns: crate::user_namespace::ROOT_USER_NAMESPACE.clone(),
            level: 0,
            refcount: AtomicU32::new(1),
            physical_devices: AtomicU64::new(0),
            devices: RwLock::new(BTreeSet::new()),
            has_loopback: true,
            // Bounded per-ns cache (256 entries), entry
            // storage dual-leased against the NetnsConfig class ceiling AND
            // this namespace's config budget.
            arp_cache: Arc::new(Mutex::new(ArpCache::with_defaults_budgeted(
                mm::HeapClass::NetnsConfig,
                Arc::clone(&config_budget),
            ))),
            config_budget,
            eth0_config_lock: Mutex::new(()),
            // D3 NETNS-CONFIG: root NEVER stores a config here — the
            // ns_net_config hook delegates ns 0 to the net crate's global
            // config (single authority, see the field doc).
            net_config: Mutex::new(None),
            route_table: Mutex::new(None),
            eth0_flags: AtomicU16::new(
                net::IFF_UP | net::IFF_BROADCAST | net::IFF_RUNNING | net::IFF_MULTICAST,
            ),
            eth0_mtu: AtomicU32::new(net::DEFAULT_ETH_MTU),
            lo_mtu: AtomicU32::new(net::DEFAULT_LO_MTU),
            eth0_txqlen: AtomicU32::new(DEFAULT_TX_QUEUE_LEN),
            lo_txqlen: AtomicU32::new(DEFAULT_TX_QUEUE_LEN),
            bound_primary_device: AtomicU32::new(u32::MAX),
            _count_permit: None,
            _arc_heap_charge: None,
        }
    }

    /// Create a new child namespace inheriting its parent's owning user namespace.
    ///
    /// Child namespaces start with only a loopback interface.
    /// Physical devices must be explicitly moved into child namespaces.
    ///
    /// # R77-5 FIX
    ///
    /// Uses `NsCountGuard` to own the global namespace count until a concrete
    /// `NetNamespace` exists; ownership then transfers to `NetNamespace::drop`.
    pub fn new_child(parent: Arc<NetNamespace>) -> Result<Arc<Self>, NetNsError> {
        let owner_user_ns = Arc::clone(&parent.owner_user_ns);
        Self::new_child_in_user_ns(parent, owner_user_ns)
    }

    /// Create a new child network namespace owned by `owner_user_ns`.
    pub fn new_child_in_user_ns(
        parent: Arc<NetNamespace>,
        owner_user_ns: Arc<crate::user_namespace::UserNamespace>,
    ) -> Result<Arc<Self>, NetNsError> {
        let creator_host_uid = crate::namespace_accounting::current_effective_host_uid();
        Self::new_child_in_user_ns_with_creator(parent, owner_user_ns, creator_host_uid)
    }

    /// Create a new child network namespace owned by `owner_user_ns`, charging
    /// a pre-snapshotted `creator_host_uid`.
    pub fn new_child_in_user_ns_with_creator(
        parent: Arc<NetNamespace>,
        owner_user_ns: Arc<crate::user_namespace::UserNamespace>,
        creator_host_uid: u32,
    ) -> Result<Arc<Self>, NetNsError> {
        if parent.level >= MAX_NET_NS_LEVEL {
            return Err(NetNsError::MaxDepthExceeded);
        }

        // Enforce global cap (preserving ROOT_NS_RESERVE for host root) and
        // per-host-UID quota across the owning user namespace ancestry. The
        // RAII permit auto-rolls back on any allocation or publication failure
        // and releases after `NetNamespace::drop` completes synchronous drains.
        let quota_uid = owner_user_ns.network_owner_uid();
        let charge_set = crate::namespace_accounting::NamespaceChargeSet::from_user_ns(
            &owner_user_ns,
            creator_host_uid,
        );
        let count_permit =
            crate::namespace_accounting::NamespaceCountPermit::try_acquire_with_quota(
                &NET_NS_COUNT,
                MAX_NET_NS_COUNT,
                crate::namespace_accounting::NamespaceKind::Net,
                charge_set,
            )
            .map_err(|e| match e {
                crate::namespace_accounting::NamespaceCreateError::OutOfMemory => {
                    NetNsError::OutOfMemory
                }
                _ => NetNsError::MaxNamespaces,
            })?;

        // overflow-safe namespace ID allocation
        let id = NEXT_NET_NS_ID
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_add(1))
            .map_err(|_| {
                // count_guard will auto-rollback on drop (R77-5 pattern)
                NetNsError::NamespaceIdOverflow
            })?;

        // Every allocation on this path is fallible. The count guard
        // owns rollback until a concrete NetNamespace exists; its Drop owns
        // rollback from that point through registry publication.
        //
        // Before, `Arc::new` (three times) and `BTreeMap::insert` were infallible:
        // an unprivileged `CLONE_NEWUSER|CLONE_NEWNET` under memory pressure
        // reached the allocator's panic handler instead of returning ENOMEM.
        // `MAX_NET_NS_COUNT` did not prevent this — it bounds how MANY namespaces
        // exist, not how many BYTES each one needs.
        //
        // Ordering: allocate subordinate objects, construct the namespace,
        // transfer count ownership to its Drop, then publish the weak registry
        // row. Every failure therefore has exactly one rollback owner.

        // D3 NETNS-SUBBUDGET-1: per-child config budget, created before the
        // child so the cache can hold its clone from birth.
        let config_budget_charge = reserve_netns_arc_charge::<mm::NsByteBudget>()?;
        let config_budget = Arc::try_new(
            mm::NsByteBudget::new(runtime_netns_config_budget_bytes())
                .retain_arc_heap_charge(config_budget_charge),
        )
        .map_err(|_| NetNsError::OutOfMemory)?;

        // Bounded per-ns cache (256 entries), entry storage
        // dual-leased against the NetnsConfig class ceiling AND this namespace's
        // config budget.
        let arp_cache_charge = reserve_netns_arc_charge::<Mutex<ArpCache>>()?;
        let arp_cache = Arc::try_new(Mutex::new(
            ArpCache::with_defaults_budgeted(
                mm::HeapClass::NetnsConfig,
                Arc::clone(&config_budget),
            )
            .retain_arc_heap_charge(arp_cache_charge),
        ))
        .map_err(|_| NetNsError::OutOfMemory)?;

        let namespace_charge = reserve_netns_arc_charge::<NetNamespace>()?;

        let child = Self {
            id: NamespaceId::new(id),
            parent: Some(parent.clone()),
            owner_user_ns,
            level: parent.level.saturating_add(1),
            refcount: AtomicU32::new(1),
            physical_devices: AtomicU64::new(0),
            devices: RwLock::new(BTreeSet::new()), // Empty - only loopback
            has_loopback: true,
            arp_cache,
            config_budget,
            eth0_config_lock: Mutex::new(()),
            // D3 NETNS-CONFIG: children are born UNCONFIGURED — TX fails
            // closed (LinkDown) until set_net_config gives this namespace
            // its own identity. No inherited addressing: inheriting the
            // parent's IP/MAC is exactly the identity-borrowing class the
            // per-ns config exists to close.
            net_config: Mutex::new(None),
            route_table: Mutex::new(None),
            eth0_flags: AtomicU16::new(
                net::IFF_UP | net::IFF_BROADCAST | net::IFF_RUNNING | net::IFF_MULTICAST,
            ),
            eth0_mtu: AtomicU32::new(net::DEFAULT_ETH_MTU),
            lo_mtu: AtomicU32::new(net::DEFAULT_LO_MTU),
            eth0_txqlen: AtomicU32::new(DEFAULT_TX_QUEUE_LEN),
            lo_txqlen: AtomicU32::new(DEFAULT_TX_QUEUE_LEN),
            bound_primary_device: AtomicU32::new(u32::MAX),
            _count_permit: Some(count_permit),
            _arc_heap_charge: Some(namespace_charge),
        };

        // `_count_permit` now lives inside `child`: if `Arc::try_new`,
        // firewall table admission, or registry publication fails, dropping
        // `child` releases the firewall table, global counter, and per-UID
        // charges cleanly via `Drop`.
        let child = Arc::try_new(child).map_err(|_| NetNsError::OutOfMemory)?;

        // Eagerly create this namespace's firewall table before publishing the
        // namespace so packet paths only perform pure lookups and can never
        // re-create a table for a dying/destroyed namespace (#457 net-filter-l2l3-12).
        net::firewall_create_ns(id, child.config_budget()).ok_or(NetNsError::OutOfMemory)?;

        // Publish the id -> namespace row consumed
        // by the TX device-ownership gate. Weak: the registry must never keep a
        // dead namespace alive; the matching remove is in Drop.
        //
        // Fallible insert. On failure the row is absent and `child`
        // drops, rolling the namespace count back exactly once.
        {
            let mut registry = NET_NS_BY_ID.write();
            let row = NetNsRegistration {
                namespace: Arc::downgrade(&child),
                quota_uid,
            };
            registry
                .try_insert(id, row)
                .map_err(|_| NetNsError::OutOfMemory)?;
        }

        Ok(child)
    }

    /// Get the namespace identifier.
    #[inline]
    pub fn id(&self) -> NamespaceId {
        self.id
    }

    /// Get the parent namespace.
    #[inline]
    pub fn parent(&self) -> Option<Arc<NetNamespace>> {
        self.parent.clone()
    }

    /// Get the nesting level.
    #[inline]
    pub fn level(&self) -> u8 {
        self.level
    }

    /// Check if this is the root namespace.
    #[inline]
    pub fn is_root(&self) -> bool {
        self.parent.is_none()
    }

    /// Return the owning user namespace for per-namespace capability checks.
    #[inline]
    pub fn owner_user_ns(&self) -> &Arc<crate::user_namespace::UserNamespace> {
        &self.owner_user_ns
    }

    /// Get current reference count.
    #[inline]
    pub fn ref_count(&self) -> u32 {
        self.refcount.load(Ordering::Acquire)
    }

    /// Increment reference count (R112-2: overflow-safe).
    #[inline]
    pub fn inc_ref(&self) {
        self.refcount
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| v.checked_add(1))
            .expect("NetNamespace refcount overflow");
    }

    /// Decrement reference count.
    #[inline]
    pub fn dec_ref(&self) {
        self.refcount.fetch_sub(1, Ordering::AcqRel);
    }

    /// Check if namespace has loopback interface.
    #[inline]
    pub fn has_loopback(&self) -> bool {
        self.has_loopback
    }

    /// Add a device to this namespace.
    ///
    /// For physical registry indices `< net::MAX_NET_DEVICES`, updates the
    /// inverse atomic ownership table under `DEVICE_OWNERSHIP_LOCK` (refusing
    /// to steal a device owned by another non-root namespace).
    pub fn add_device(&self, device_idx: u32) -> Result<(), NetNsError> {
        let mut quiesce_mask: u64 = 0;
        let mut closed_from_mask: u64 = 0;
        let mut closed_to_mask: u64 = 0;
        {
            let _guard = DEVICE_OWNERSHIP_LOCK.lock();
            let idx = device_idx as usize;
            if idx < net::MAX_NET_DEVICES {
                let bit = 1u64 << idx;
                let current_owner = DEVICE_OWNERSHIP[idx].owner_ns_id.load(Ordering::Acquire);
                let check_count = net::device_count().min(net::MAX_NET_DEVICES);
                if self.is_root() {
                    if current_owner == 0
                        && (idx < net::device_count()
                            || (self.physical_devices.load(Ordering::Acquire) & bit) != 0)
                    {
                        return Err(NetNsError::DeviceExists);
                    }
                    if current_owner != 0 {
                        return Err(NetNsError::DeviceExists);
                    }
                    tx_gate_close_device(idx);
                    closed_to_mask |= bit;
                    quiesce_mask |= bit;
                    self.physical_devices.fetch_or(bit, Ordering::AcqRel);
                    transition_device_owner_locked(idx, 0);
                } else {
                    if current_owner == self.id.raw()
                        || current_owner != 0
                        || (self.physical_devices.load(Ordering::Acquire) & bit) != 0
                    {
                        return Err(NetNsError::DeviceExists);
                    }
                    let root_primary_before = primary_device_for_ns_locked(0, check_count);
                    let root_primary_after =
                        primary_device_for_ns_excluding_locked(0, idx, check_count);
                    let self_primary_before =
                        primary_device_for_ns_locked(self.id.raw(), check_count);
                    let self_primary_after = Some(match self_primary_before {
                        Some(p) => p.min(idx),
                        None => idx,
                    });
                    tx_gate_close_device(idx);
                    closed_to_mask |= bit;
                    quiesce_mask |= bit;
                    if root_primary_after != root_primary_before {
                        if let Some(promoted) = root_primary_after {
                            tx_gate_close_device(promoted);
                            bump_device_generation_locked(promoted);
                            closed_from_mask |= 1u64 << promoted;
                            quiesce_mask |= 1u64 << promoted;
                        }
                    }
                    if self_primary_after != self_primary_before {
                        if let Some(demoted) = self_primary_before {
                            if demoted != idx {
                                tx_gate_close_device(demoted);
                                bump_device_generation_locked(demoted);
                                closed_to_mask |= 1u64 << demoted;
                                quiesce_mask |= 1u64 << demoted;
                            }
                        }
                    }
                    self.physical_devices.fetch_or(bit, Ordering::AcqRel);
                    ROOT_NET_NAMESPACE
                        .physical_devices
                        .fetch_and(!bit, Ordering::AcqRel);
                    transition_device_owner_locked(idx, self.id.raw());
                }
            } else {
                let mut devices = self.devices.write();
                if devices.contains(&device_idx) {
                    return Err(NetNsError::DeviceExists);
                }
                devices.insert(device_idx);
            }
        }
        if quiesce_mask != 0 {
            for slot in 0..net::MAX_NET_DEVICES {
                if (quiesce_mask & (1u64 << slot)) != 0 {
                    net::quiesce_device_tx(slot);
                }
            }
        }
        if closed_from_mask != 0 {
            let _cfg_guard = ROOT_NET_NAMESPACE.eth0_config_lock.lock();
            if ROOT_NET_NAMESPACE.has_physical_eth0() {
                ROOT_NET_NAMESPACE.rebind_primary_physical_mac_if_changed_locked();
            }
            tx_gate_open_mask(closed_from_mask);
        }
        if closed_to_mask != 0 {
            let _cfg_guard = self.eth0_config_lock.lock();
            if self.has_physical_eth0() {
                self.rebind_primary_physical_mac_if_changed_locked();
            }
            tx_gate_open_mask(closed_to_mask);
        }
        Ok(())
    }

    /// Remove a device from this namespace.
    ///
    /// For child namespaces owning a physical index `< net::MAX_NET_DEVICES`,
    /// re-homes ownership back to the root namespace (ns 0), bumps the
    /// ownership generation, and drains/flushes any in-flight TX/RX via
    /// `quiesce_device_tx` so no device is orphaned and no stale TX/RX remains.
    pub fn remove_device(&self, device_idx: u32) -> Result<(), NetNsError> {
        let mut quiesce_mask: u64 = 0;
        let mut closed_self_mask: u64 = 0;
        let mut closed_root_mask: u64 = 0;
        {
            let _guard = DEVICE_OWNERSHIP_LOCK.lock();
            let idx = device_idx as usize;
            if idx < net::MAX_NET_DEVICES {
                let bit = 1u64 << idx;
                let prev = self.physical_devices.fetch_and(!bit, Ordering::AcqRel);
                if (prev & bit) == 0 {
                    return Err(NetNsError::DeviceNotFound);
                }
                if !self.is_root() {
                    let current_owner = DEVICE_OWNERSHIP[idx].owner_ns_id.load(Ordering::Acquire);
                    if current_owner == self.id.raw() {
                        let check_count = net::device_count().min(net::MAX_NET_DEVICES);
                        let self_primary_before =
                            primary_device_for_ns_locked(self.id.raw(), check_count);
                        let self_primary_after =
                            primary_device_for_ns_excluding_locked(self.id.raw(), idx, check_count);
                        let root_primary_before = primary_device_for_ns_locked(0, check_count);
                        let root_primary_after = Some(match root_primary_before {
                            Some(p) => p.min(idx),
                            None => idx,
                        });
                        tx_gate_close_device(idx);
                        closed_root_mask |= bit;
                        quiesce_mask |= bit;
                        if self_primary_after != self_primary_before {
                            if let Some(promoted) = self_primary_after {
                                tx_gate_close_device(promoted);
                                bump_device_generation_locked(promoted);
                                closed_self_mask |= 1u64 << promoted;
                                quiesce_mask |= 1u64 << promoted;
                            }
                        }
                        if root_primary_after != root_primary_before {
                            if let Some(demoted) = root_primary_before {
                                if demoted != idx {
                                    tx_gate_close_device(demoted);
                                    bump_device_generation_locked(demoted);
                                    closed_root_mask |= 1u64 << demoted;
                                    quiesce_mask |= 1u64 << demoted;
                                }
                            }
                        }
                        transition_device_owner_locked(idx, 0);
                    }
                }
            } else {
                let removed = self.devices.write().remove(&device_idx);
                if !removed {
                    return Err(NetNsError::DeviceNotFound);
                }
            }
        }
        if quiesce_mask != 0 {
            for slot in 0..net::MAX_NET_DEVICES {
                if (quiesce_mask & (1u64 << slot)) != 0 {
                    net::quiesce_device_tx(slot);
                }
            }
            {
                let _cfg_guard = self.eth0_config_lock.lock();
                if self.has_physical_eth0() {
                    self.rebind_primary_physical_mac_if_changed_locked();
                }
                tx_gate_open_mask(closed_self_mask);
            }
            {
                let _cfg_guard = ROOT_NET_NAMESPACE.eth0_config_lock.lock();
                if ROOT_NET_NAMESPACE.has_physical_eth0() {
                    ROOT_NET_NAMESPACE.rebind_primary_physical_mac_if_changed_locked();
                }
                tx_gate_open_mask(closed_root_mask);
            }
        }
        Ok(())
    }

    /// Run `f` while holding this namespace's `eth0` control-plane lock
    /// (serializing `IFINDEX_ETH0` VLAN creation against physical NIC move-out
    /// teardown so concurrent adds cannot leave orphaned VLANs).
    #[inline]
    pub fn with_eth0_config_lock<R>(&self, f: impl FnOnce() -> R) -> R {
        let _cfg_guard = self.eth0_config_lock.lock();
        f()
    }

    /// Rebind this namespace's primary physical MAC identity (surviving
    /// `IFINDEX_ETH0` VLAN sub-interfaces for both root and children, plus a
    /// child's `net_config.our_mac`) to the currently owned primary physical
    /// NIC when its hardware MAC changed (e.g. a different NIC became primary
    /// after moving devices in or out), clearing any stale static gateway and
    /// flushing the child ARP cache.
    ///
    /// Allocation-free and infallible: leaves the unchanged subnet's routes
    /// intact (removing only a stale auto-installed default gateway) so a full
    /// routing table can never leave the remaining NIC stuck on an old MAC.
    /// Caller MUST hold `self.eth0_config_lock`.
    fn rebind_primary_physical_mac_if_changed_locked(&self) {
        let Some(primary_idx) = self.owned_physical_device_index() else {
            return;
        };
        let Some(hw_mac) = net::device_mac_by_index(primary_idx as usize) else {
            return;
        };
        let hw_eth = net::EthAddr(hw_mac);
        if !is_configurable_unicast_mac(hw_eth) {
            return;
        }
        // Always refresh inherited MACs on surviving `IFINDEX_ETH0` VLANs,
        // including on root and on children whose VLAN was created before
        // `net_config` had an IP address.
        let _ = net::vlan::update_vlans_mac_for_parent(self.id.0, net::IFINDEX_ETH0, hw_eth);
        let prev_idx = self
            .bound_primary_device
            .swap(primary_idx, Ordering::AcqRel);
        let index_switched = prev_idx != u32::MAX && prev_idx != primary_idx;
        if self.is_root() {
            // Keep root's active `network_config().our_mac` bound to the owned
            // primary NIC (and clear stale gateway/ARP state when the primary
            // device index or MAC switched, or was revoked on last-NIC loss)
            // so TX/RX and `RTM_NEWADDR` stay coherent.
            let switched = net::rebind_root_primary_device(primary_idx, hw_eth);
            // When netns hooks are unregistered (hosted tests), ensure root's
            // own `arp_cache` mirror is also cleanly flushed/restored.
            let root_cfg = net::network_config();
            let restored_gw = (!switched
                && !root_cfg.gateway_ip.is_unspecified()
                && root_cfg.gateway_mac != net::EthAddr::ZERO)
                .then_some((root_cfg.gateway_ip, root_cfg.gateway_mac));
            let mut arp = self.arp_cache.lock();
            if switched || !arp.allows_identity(root_cfg.our_ip, hw_eth) {
                let flushed =
                    arp.clear_all_for_identity(Some(Some((root_cfg.our_ip, hw_eth))), restored_gw);
                drop(arp);
                drop(flushed);
            }
            return;
        }
        let mut changed_ip: Option<net::Ipv4Addr> = None;
        {
            let mut cfg_guard = self.net_config.lock();
            if let Some(ref mut cfg) = *cfg_guard {
                if cfg.our_mac != hw_eth || index_switched {
                    cfg.our_mac = hw_eth;
                    cfg.gateway_ip = net::Ipv4Addr::UNSPECIFIED;
                    cfg.gateway_mac = net::EthAddr::ZERO;
                    changed_ip = Some(cfg.our_ip);
                }
            }
        }
        if let Some(our_ip) = changed_ip {
            if let Some(table) = self.route_table.lock().as_mut() {
                table.clear_auto_default_gateway_v4();
            }
            let flushed = self
                .arp_cache
                .lock()
                .clear_all_for_identity(Some(Some((our_ip, hw_eth))), None);
            drop(flushed);
        }
    }

    /// Clear a child namespace's `eth0` configuration, routes, and ARP cache
    /// when its last physical NIC is moved out via `move_device`. Caller MUST
    /// hold `self.eth0_config_lock`.
    fn clear_eth0_state_after_last_nic_moved_locked(&self) {
        if self.is_root() {
            return;
        }
        self.bound_primary_device.store(u32::MAX, Ordering::Release);
        {
            *self.net_config.lock() = None;
        }
        self.remove_routes_for_ifindex(net::IFINDEX_ETH0);
        let flushed = self
            .arp_cache
            .lock()
            .clear_all_for_identity(Some(None), None);
        drop(flushed);
    }

    /// Check if device is in this namespace.
    pub fn has_device(&self, device_idx: u32) -> bool {
        let idx = device_idx as usize;
        if idx < net::MAX_NET_DEVICES {
            let bit = 1u64 << idx;
            let Some((owner, _)) = device_ownership_snapshot(device_idx) else {
                return false;
            };
            if self.is_root() {
                if owner != 0 {
                    return false;
                }
                if idx < net::device_count() {
                    return true;
                }
                return (self.physical_devices.load(Ordering::Acquire) & bit) != 0;
            }
            return owner == self.id.raw()
                && (self.physical_devices.load(Ordering::Acquire) & bit) != 0;
        }
        self.devices.read().contains(&device_idx)
    }

    /// Return the lowest registered physical device registry index owned by
    /// this namespace, or `None` if it currently owns no registered physical NIC.
    pub fn owned_physical_device_index(&self) -> Option<u32> {
        let reg_count = net::device_count().min(net::MAX_NET_DEVICES);
        let my_id = self.id.raw();
        let mask = self.physical_devices.load(Ordering::Acquire);
        for idx in 0..reg_count {
            let idx_u32 = idx as u32;
            if let Some((owner, _)) = device_ownership_snapshot(idx_u32) {
                if owner == my_id && (self.is_root() || (mask & (1u64 << idx)) != 0) {
                    return Some(idx_u32);
                }
            }
        }
        None
    }

    /// Common ownership-based presence check for the primary physical Ethernet
    /// interface (`eth0` / `IFINDEX_ETH0`) shared across `net_ioctl`, Netlink,
    /// sysfs, and socket/packet-socket interface resolution.
    ///
    /// - When at least one physical NIC is registered (`net::device_count() > 0`),
    ///   presence strictly tracks physical device ownership: an unconfigured
    ///   child that received a moved NIC immediately exposes the link, and the
    ///   prior owner (including root) stops listing it.
    /// - When no physical NIC is registered (headless host tests), preserves
    ///   root and explicitly configured child `eth0` visibility.
    pub fn has_physical_eth0(&self) -> bool {
        if net::device_count() > 0 {
            return self.owned_physical_device_index().is_some();
        }
        self.is_root() || self.net_config().is_some()
    }

    /// Resolve the hardware/configured MAC address of this namespace's primary
    /// physical Ethernet interface (`eth0`), or `[0; 6]` if absent/uninitialized.
    pub fn physical_eth0_mac(&self) -> [u8; 6] {
        if !self.has_physical_eth0() {
            return [0u8; 6];
        }
        if let Some(hw_mac) = self
            .owned_physical_device_index()
            .and_then(|idx| net::device_mac_by_index(idx as usize))
        {
            if hw_mac != [0u8; 6] {
                return hw_mac;
            }
        }
        if self.is_root() {
            return net::network_config().our_mac.0;
        }
        self.net_config().map(|c| c.our_mac.0).unwrap_or([0u8; 6])
    }

    /// Get list of devices in this namespace.
    pub fn devices(&self) -> Vec<u32> {
        let mut set = self.devices.read().clone();
        let reg_count = net::device_count().min(net::MAX_NET_DEVICES);
        let mask = self.physical_devices.load(Ordering::Acquire);
        let my_id = self.id.raw();
        for idx in 0..net::MAX_NET_DEVICES {
            let idx_u32 = idx as u32;
            let bit_set = (mask & (1u64 << idx)) != 0;
            let owned = device_ownership_snapshot(idx_u32).is_some_and(|(owner, _)| {
                if self.is_root() {
                    owner == 0 && (idx < reg_count || bit_set)
                } else {
                    owner == my_id && bit_set
                }
            });
            if owned {
                set.insert(idx_u32);
            }
        }
        set.into_iter().collect()
    }

    /// Get number of devices in this namespace.
    pub fn device_count(&self) -> usize {
        let reg_count = net::device_count().min(net::MAX_NET_DEVICES);
        let mask = self.physical_devices.load(Ordering::Acquire);
        let my_id = self.id.raw();
        let mut phys_count = 0usize;
        for idx in 0..net::MAX_NET_DEVICES {
            let bit_set = (mask & (1u64 << idx)) != 0;
            let owned = device_ownership_snapshot(idx as u32).is_some_and(|(owner, _)| {
                if self.is_root() {
                    owner == 0 && (idx < reg_count || bit_set)
                } else {
                    owner == my_id && bit_set
                }
            });
            if owned {
                phys_count += 1;
            }
        }
        phys_count + self.devices.read().len()
    }

    /// Get this namespace's ARP cache.
    ///
    /// Returns a clone of the cache `Arc`, NOT a namespace reference: the
    /// caller (ultimately the net crate's RX/TX paths, via the
    /// `NetNsDeviceHooks::ns_arp_cache` hook) can lock and use the cache
    /// while holding nothing that pins this namespace, so dropping what it
    /// holds can never run `NetNamespace::Drop` teardown. A clone held
    /// across namespace destruction merely delays freeing the cache
    /// allocation itself — per-ns entries are private to the namespace and
    /// no registry row is affected.
    #[inline]
    pub fn arp_cache(&self) -> Arc<Mutex<ArpCache>> {
        Arc::clone(&self.arp_cache)
    }

    /// D3 NETNS-SUBBUDGET-1: shared handle to this namespace's config byte
    /// budget. Same capability the namespace's own consumers hold — used
    /// for observability (`snapshot`) and by future budgeted config state
    /// (routing tables, firewall stores). Holding it across namespace
    /// destruction is safe: `Drop` only closes the budget to NEW leases.
    ///
    /// CAPABILITY CONTRACT (round-6 review): the returned `Arc` carries
    /// accounting authority (`try_lease`) and close authority (`close`).
    /// Kernel-internal only — never derivable from a user-controlled
    /// surface. Pass it ONLY to consumers owned by THIS namespace; charging
    /// another namespace's state against it mis-attributes consumption
    /// (accounting confusion / per-ns DoS) even though neither ledger can
    /// be corrupted and the shared class ceiling still binds.
    #[inline]
    pub fn config_budget(&self) -> Arc<mm::NsByteBudget> {
        Arc::clone(&self.config_budget)
    }

    /// D3 NETNS-CONFIG: this namespace's stored addressing, or `None` when
    /// unconfigured. Root always reads `None` here — its authority is the
    /// net crate's global config (see the field doc); the `ns_net_config`
    /// hook performs that delegation, so dataplane callers never see the
    /// asymmetry. `Copy` snapshot out from under a leaf mutex; no lock is
    /// held across the return.
    #[inline]
    pub fn net_config(&self) -> Option<net::NetConfigSnapshot> {
        *self.net_config.lock()
    }

    /// D3 NETNS-CONFIG: configure (or reconfigure) this CHILD namespace's
    /// addressing. This is the seam the future netns-admin syscall will
    /// call — validation therefore lives HERE, not at the (future) ABI
    /// layer (Codex round-9 Q4: validate before it becomes a syscall seam).
    ///
    /// # Validation (fail-closed, all checks precede any state change)
    ///
    /// - Child namespaces only — root's authority is the global config
    ///   ([`NetConfigError::RootImmutable`]).
    /// - `subnet_prefix_len` in 1..=32.
    /// - Source and gateway MACs: concrete unicast (zero = the root-only
    ///   autodetect state; I/G-bit addresses can never source a frame).
    /// - Source and gateway IPs: prefix-independent validity
    ///   (`is_configurable_host_ip` — broadcast/multicast/unspecified/
    ///   loopback/0-net) plus the EXACT subnet-relative network/
    ///   directed-broadcast rejection for /1../30 below. The wire path's
    ///   prefix-blind .255 heuristic is deliberately not used here
    ///   (round-11: it would block RFC 3021 /31 endpoints and mid-subnet
    ///   .255 hosts that are genuinely valid for the configured prefix).
    /// - Gateway distinct from the source and ON the configured subnet —
    ///   no routing module exists this slice, so an off-link gateway could
    ///   never be reached.
    ///
    /// # Reconfiguration semantics
    ///
    /// On success the namespace's ARP cache is cleared — static AND
    /// dynamic: every prior mapping was learned under the old addressing,
    /// and the static gateway seed maps the OLD gateway. Reconfiguration
    /// is NOT a quiescence barrier: a send that already acquired its
    /// config snapshot completes with the old identity, bounded by one
    /// in-flight send (the same envelope as the move_device TX-revocation
    /// contract).
    ///
    /// # Lock context
    ///
    /// Takes the config mutex, releases it, THEN takes the ARP-cache mutex
    /// — strictly sequential leaf locks, never nested.
    pub fn set_net_config(&self, cfg: net::NetConfigSnapshot) -> Result<(), NetConfigError> {
        let _cfg_guard = self.eth0_config_lock.lock();
        self.apply_validated_net_config_locked(cfg, false, false)
            .map_err(|e| match e {
                Eth0ApplyError::Config(ce) => ce,
                // `set_net_config` preserves its historical signature; route table
                // overflow on direct internal calls should not happen on fresh
                // children, and falls back to `InvalidSourceIp` if ever hit.
                Eth0ApplyError::Route(_) | Eth0ApplyError::NoDevice => {
                    NetConfigError::InvalidSourceIp
                }
            })
    }

    /// Internal validated configuration committer shared by [`Self::set_net_config`]
    /// (strict static gateway required) and [`Self::configure_eth0_ipv4_checked`]
    /// (which permits an explicitly unset gateway `(0.0.0.0, 00:..:00)` so
    /// address-only configuration never seeds a fabricated static gateway MAC
    /// into ARP).
    ///
    /// Caller MUST hold `self.eth0_config_lock`. Reserves and installs connected
    /// route capacity BEFORE publishing `net_config` so `RouteError::TableFull`
    /// leaves existing addressing and routes completely unchanged.
    fn apply_validated_net_config_locked(
        &self,
        cfg: net::NetConfigSnapshot,
        allow_unset_gateway: bool,
        require_physical_eth0: bool,
    ) -> Result<(), Eth0ApplyError> {
        if self.level == 0 {
            return Err(Eth0ApplyError::Config(NetConfigError::RootImmutable));
        }
        if cfg.subnet_prefix_len == 0 || cfg.subnet_prefix_len > 32 {
            return Err(Eth0ApplyError::Config(NetConfigError::InvalidPrefix));
        }
        if !is_configurable_unicast_mac(cfg.our_mac) {
            return Err(Eth0ApplyError::Config(NetConfigError::InvalidSourceMac));
        }
        if !is_configurable_host_ip(cfg.our_ip) {
            return Err(Eth0ApplyError::Config(NetConfigError::InvalidSourceIp));
        }
        let mask: u32 = u32::MAX << (32 - u32::from(cfg.subnet_prefix_len));
        let our = u32::from_be_bytes(cfg.our_ip.octets());
        if cfg.subnet_prefix_len <= 30 {
            let host_mask = !mask;
            let our_host = our & host_mask;
            if our_host == 0 || our_host == host_mask {
                return Err(Eth0ApplyError::Config(NetConfigError::InvalidSourceIp));
            }
        }

        let gateway_unset = allow_unset_gateway
            && cfg.gateway_ip.is_unspecified()
            && cfg.gateway_mac == net::EthAddr::ZERO;
        if !gateway_unset {
            if !is_configurable_unicast_mac(cfg.gateway_mac) {
                return Err(Eth0ApplyError::Config(NetConfigError::InvalidGatewayMac));
            }
            if !is_configurable_host_ip(cfg.gateway_ip) {
                return Err(Eth0ApplyError::Config(NetConfigError::InvalidGatewayIp));
            }
            if cfg.gateway_ip == cfg.our_ip {
                return Err(Eth0ApplyError::Config(NetConfigError::GatewayIsSelf));
            }
            let gw = u32::from_be_bytes(cfg.gateway_ip.octets());
            if (our ^ gw) & mask != 0 {
                return Err(Eth0ApplyError::Config(NetConfigError::GatewayOffSubnet));
            }
            if cfg.subnet_prefix_len <= 30 {
                let host_mask = !mask;
                let gw_host = gw & host_mask;
                if gw_host == 0 || gw_host == host_mask {
                    return Err(Eth0ApplyError::Config(NetConfigError::InvalidGatewayIp));
                }
            }
        }

        if require_physical_eth0 && !self.has_physical_eth0() {
            return Err(Eth0ApplyError::NoDevice);
        }

        // Sync routes FIRST (fallible capacity reservation) so a full routing
        // table never publishes an address without its connected subnet route.
        {
            let mut rt = self.route_table.lock();
            if let Some(table) = rt.as_mut() {
                table
                    .try_sync_connected_and_default(&cfg)
                    .map_err(Eth0ApplyError::Route)?;
            } else {
                let mut table = net::RouteTable::new_loopback_only();
                table
                    .try_sync_connected_and_default(&cfg)
                    .map_err(Eth0ApplyError::Route)?;
                *rt = Some(table);
            }
        }
        {
            *self.net_config.lock() = Some(cfg);
        }
        if let Some(primary_idx) = self.owned_physical_device_index() {
            self.bound_primary_device
                .store(primary_idx, Ordering::Release);
        }
        // Reconfiguration flush (config mutex already released; see the
        // lock-context doc). Capacity and its budget charge are retained, and
        // the cache records the authorized active source MAC and static gateway
        // pair atomically.
        let gw = (!cfg.gateway_ip.is_unspecified() && cfg.gateway_mac != net::EthAddr::ZERO)
            .then_some((cfg.gateway_ip, cfg.gateway_mac));
        let active_identity =
            (cfg.our_mac != net::EthAddr::ZERO).then_some(Some((cfg.our_ip, cfg.our_mac)));
        let flushed = self
            .arp_cache
            .lock()
            .clear_all_for_identity(active_identity, gw);
        drop(flushed);
        Ok(())
    }

    /// Read `eth0` interface flags (`IFF_*`) for this namespace.
    pub fn eth0_flags(&self) -> u16 {
        if self.level == 0 {
            net::root_eth0_flags()
        } else {
            self.eth0_flags.load(Ordering::Acquire)
        }
    }

    /// Update `eth0` interface flags (`SIOCSIFFLAGS`) for this namespace.
    pub fn set_eth0_flags(&self, requested: u16) -> u16 {
        if self.level == 0 {
            net::set_root_eth0_flags(requested)
        } else {
            let up = (requested & net::IFF_UP) != 0;
            let mut normalized =
                (requested & !net::IFF_RUNNING) | net::IFF_BROADCAST | net::IFF_MULTICAST;
            if up {
                normalized |= net::IFF_UP | net::IFF_RUNNING;
            } else {
                normalized &= !(net::IFF_UP | net::IFF_RUNNING);
            }
            self.eth0_flags.store(normalized, Ordering::Release);
            normalized
        }
    }

    /// Check whether `eth0` is physically present, configured (for children),
    /// and administratively UP in this namespace.
    #[inline]
    pub fn eth0_is_up(&self) -> bool {
        self.has_physical_eth0()
            && (self.is_root() || self.net_config().is_some())
            && (self.eth0_flags() & net::IFF_UP) != 0
    }

    /// Get `eth0` MTU for this namespace.
    pub fn eth0_mtu(&self) -> u32 {
        if self.level == 0 {
            net::root_eth0_mtu()
        } else {
            self.eth0_mtu.load(Ordering::Acquire)
        }
    }

    /// Set `eth0` MTU (`MIN_ETH_MTU..=MAX_ETH_MTU`) for this namespace.
    pub fn set_eth0_mtu(&self, mtu: u32) -> Result<(), net::RouteError> {
        if self.level == 0 {
            net::set_root_eth0_mtu(mtu)
        } else if !(net::MIN_ETH_MTU..=net::MAX_ETH_MTU).contains(&mtu) {
            Err(net::RouteError::InvalidAddress)
        } else {
            self.eth0_mtu.store(mtu, Ordering::Release);
            Ok(())
        }
    }

    /// Get `lo` MTU for this namespace.
    pub fn lo_mtu(&self) -> u32 {
        if self.level == 0 {
            net::root_lo_mtu()
        } else {
            self.lo_mtu.load(Ordering::Acquire)
        }
    }

    /// Set `lo` MTU (`MIN_LO_MTU..=MAX_LO_MTU`) for this namespace.
    pub fn set_lo_mtu(&self, mtu: u32) -> Result<(), net::RouteError> {
        if self.level == 0 {
            net::set_root_lo_mtu(mtu)
        } else if !(net::MIN_LO_MTU..=net::MAX_LO_MTU).contains(&mtu) {
            Err(net::RouteError::InvalidAddress)
        } else {
            self.lo_mtu.store(mtu, Ordering::Release);
            Ok(())
        }
    }

    /// Get `eth0` txqueuelen (`SIOCGIFTXQLEN` / `IFLA_TXQLEN`).
    pub fn eth0_txqlen(&self) -> u32 {
        self.eth0_txqlen.load(Ordering::Acquire)
    }

    /// Set `eth0` txqueuelen (`SIOCSIFTXQLEN`).
    pub fn set_eth0_txqlen(&self, qlen: u32) {
        self.eth0_txqlen.store(qlen, Ordering::Release);
    }

    /// Get `lo` txqueuelen (`SIOCGIFTXQLEN` / `IFLA_TXQLEN`).
    pub fn lo_txqlen(&self) -> u32 {
        self.lo_txqlen.load(Ordering::Acquire)
    }

    /// Set `lo` txqueuelen (`SIOCSIFTXQLEN`).
    pub fn set_lo_txqlen(&self, qlen: u32) {
        self.lo_txqlen.store(qlen, Ordering::Release);
    }

    /// Configure (or reconfigure) `eth0` IPv4 addressing under `self.eth0_config_lock`,
    /// atomically serializing presence checks, `NLM_F_EXCL`/`NLM_F_REPLACE`
    /// policy, MAC binding, route-table capacity reservation, and config commit
    /// against concurrent `RTM_NEWADDR`/`SIOCSIFADDR` calls and `move_device`
    /// cleanup/rebind.
    ///
    /// Returns `Ok(true)` when configuration changed, or `Ok(false)` for an
    /// idempotent duplicate without `replace` (leaving ARP/pending frames intact).
    pub fn configure_eth0_ipv4_checked(
        &self,
        ip: net::Ipv4Addr,
        prefix_len: Option<u8>,
        flags: Eth0AddrFlags,
    ) -> Result<bool, Eth0AddrError> {
        let _cfg_guard = self.eth0_config_lock.lock();
        self.configure_eth0_ipv4_locked(ip, prefix_len, flags)
    }

    fn configure_eth0_ipv4_locked(
        &self,
        ip: net::Ipv4Addr,
        prefix_len: Option<u8>,
        flags: Eth0AddrFlags,
    ) -> Result<bool, Eth0AddrError> {
        if !self.has_physical_eth0() {
            return Err(Eth0AddrError::NoDevice);
        }

        let current_addr = if self.level == 0 {
            let root_cfg = net::network_config();
            Some((root_cfg.our_ip, root_cfg.subnet_prefix_len))
        } else {
            self.net_config().map(|c| (c.our_ip, c.subnet_prefix_len))
        };
        let eff_prefix = prefix_len.unwrap_or_else(|| current_addr.map(|(_, p)| p).unwrap_or(24));
        if eff_prefix == 0 || eff_prefix > 32 {
            return Err(Eth0AddrError::Route(net::RouteError::InvalidPrefix));
        }

        if let Some((cur_ip, cur_prefix)) = current_addr {
            if cur_ip == ip && cur_prefix == eff_prefix {
                if flags.excl {
                    return Err(Eth0AddrError::Exists);
                }
                if !flags.replace {
                    return Ok(false);
                }
            } else if !flags.replace {
                return Err(if flags.excl {
                    Eth0AddrError::Exists
                } else {
                    Eth0AddrError::NotSupported
                });
            }
        }

        if self.level == 0 {
            let res = match prefix_len {
                Some(p) => net::set_root_ipv4_and_prefix(ip, p),
                None => net::set_root_ipv4(ip),
            };
            res.map_err(Eth0AddrError::Route)?;
            return Ok(true);
        }

        if !is_configurable_host_ip(ip) {
            return Err(Eth0AddrError::Route(net::RouteError::InvalidAddress));
        }

        let existing = self.net_config();

        // Always bind to the currently owned physical NIC's MAC first so moving
        // `eth0` out and `eth1` into the same child updates `our_mac` cleanly;
        // preserve configured MAC fallback for headless setups (`device_count == 0`).
        let our_mac = self
            .owned_physical_device_index()
            .and_then(|idx| net::device_mac_by_index(idx as usize))
            .map(net::EthAddr)
            .or_else(|| existing.map(|c| c.our_mac))
            .or_else(|| (net::device_count() == 0).then(|| net::network_config().our_mac))
            .unwrap_or(net::EthAddr::ZERO);

        // Preserve a previously configured static `(gateway_ip, gateway_mac)`
        // ONLY when the same physical link MAC is still bound and that gateway
        // remains a valid distinct on-subnet host. Never fabricate a gateway IP
        // or copy root's gateway MAC onto another link/subnet.
        let (gateway_ip, gateway_mac) = match existing {
            Some(prev)
                if prev.our_mac == our_mac
                    && !prev.gateway_ip.is_unspecified()
                    && is_configurable_unicast_mac(prev.gateway_mac)
                    && is_configurable_host_ip(prev.gateway_ip)
                    && prev.gateway_ip != ip =>
            {
                let mask: u32 = u32::MAX << (32 - u32::from(eff_prefix));
                let ip_u32 = u32::from_be_bytes(ip.octets());
                let gw_u32 = u32::from_be_bytes(prev.gateway_ip.octets());
                let on_subnet = (gw_u32 ^ ip_u32) & mask == 0;
                let host_ok = if eff_prefix <= 30 {
                    let host = gw_u32 & !mask;
                    host != 0 && host != !mask
                } else {
                    true
                };
                if on_subnet && host_ok {
                    (prev.gateway_ip, prev.gateway_mac)
                } else {
                    (net::Ipv4Addr::UNSPECIFIED, net::EthAddr::ZERO)
                }
            }
            _ => (net::Ipv4Addr::UNSPECIFIED, net::EthAddr::ZERO),
        };

        let candidate = net::NetConfigSnapshot {
            our_ip: ip,
            our_mac,
            gateway_ip,
            gateway_mac,
            subnet_prefix_len: eff_prefix,
        };
        self.apply_validated_net_config_locked(candidate, true, true)
            .map_err(|e| match e {
                Eth0ApplyError::NoDevice => Eth0AddrError::NoDevice,
                Eth0ApplyError::Route(re) => Eth0AddrError::Route(re),
                Eth0ApplyError::Config(ce) => Eth0AddrError::Route(match ce {
                    NetConfigError::InvalidPrefix => net::RouteError::InvalidPrefix,
                    NetConfigError::GatewayOffSubnet
                    | NetConfigError::GatewayIsSelf
                    | NetConfigError::InvalidGatewayIp
                    | NetConfigError::InvalidGatewayMac => net::RouteError::InvalidGateway,
                    NetConfigError::InvalidSourceIp
                    | NetConfigError::InvalidSourceMac
                    | NetConfigError::RootImmutable => net::RouteError::InvalidAddress,
                }),
            })?;
        Ok(true)
    }

    /// Configure (or reconfigure) `eth0` IPv4 addressing with replace semantics
    /// (used by `SIOCSIFADDR` and unit tests).
    pub fn configure_eth0_ipv4(
        &self,
        ip: net::Ipv4Addr,
        prefix_len: Option<u8>,
    ) -> Result<(), net::RouteError> {
        self.configure_eth0_ipv4_checked(ip, prefix_len, Eth0AddrFlags::REPLACE)
            .map(|_| ())
            .map_err(|e| match e {
                Eth0AddrError::NoDevice => net::RouteError::NotFound,
                Eth0AddrError::Exists => net::RouteError::Exists,
                Eth0AddrError::NotSupported => net::RouteError::InvalidAddress,
                Eth0AddrError::Route(re) => re,
            })
    }

    /// Update `eth0` IPv4 address (`SIOCSIFADDR`) in this namespace.
    pub fn set_eth0_ipv4(&self, ip: net::Ipv4Addr) -> Result<(), net::RouteError> {
        self.configure_eth0_ipv4(ip, None)
    }

    /// Update `eth0` IPv4 netmask prefix length (`SIOCSIFNETMASK`) in this namespace.
    pub fn set_eth0_prefix_len(&self, prefix_len: u8) -> Result<(), net::RouteError> {
        let _cfg_guard = self.eth0_config_lock.lock();
        if !self.has_physical_eth0() {
            return Err(net::RouteError::NotFound);
        }
        if self.level == 0 {
            return net::set_root_prefix_len(prefix_len);
        }
        let Some(existing) = self.net_config() else {
            return Err(net::RouteError::NotFound);
        };
        self.configure_eth0_ipv4_locked(existing.our_ip, Some(prefix_len), Eth0AddrFlags::REPLACE)
            .map(|_| ())
            .map_err(|e| match e {
                Eth0AddrError::NoDevice => net::RouteError::NotFound,
                Eth0AddrError::Exists => net::RouteError::Exists,
                Eth0AddrError::NotSupported => net::RouteError::InvalidAddress,
                Eth0AddrError::Route(re) => re,
            })
    }

    /// Add an IPv4 route to this namespace's routing table.
    ///
    /// Routes targeting `IFINDEX_ETH0` or a VLAN sub-interface are serialized
    /// under `eth0_config_lock` (and `VIRTUAL_IFACE_ADMIN_LOCK` for virtual
    /// links, preserving `eth0_config_lock -> VIRTUAL_IFACE_ADMIN_LOCK`) with a
    /// live interface presence recheck so concurrent NIC moves or virtual link
    /// deletions cannot race a route insertion into leaving an orphan route.
    pub fn add_v4_route(&self, entry: net::Ipv4RouteEntry) -> Result<(), net::RouteError> {
        let insert_route = || {
            if self.level == 0 {
                return net::root_add_v4_route(entry);
            }
            let mut rt = self.route_table.lock();
            let table = rt.get_or_insert_with(net::RouteTable::new_loopback_only);
            table.add_v4(entry)
        };
        if entry.ifindex == net::IFINDEX_ETH0 || net::vlan::is_vlan_ifindex(entry.ifindex) {
            let _cfg_guard = self.eth0_config_lock.lock();
            if entry.ifindex == net::IFINDEX_ETH0 {
                if !self.has_physical_eth0() {
                    return Err(net::RouteError::NotFound);
                }
                return insert_route();
            }
            return net::with_virtual_iface_admin_lock(|| {
                if !net::vlan::vlan_exists_in_ns(self.id.0, entry.ifindex) {
                    return Err(net::RouteError::NotFound);
                }
                insert_route()
            });
        }
        if net::is_virtual_ifindex(entry.ifindex) {
            return net::with_virtual_iface_admin_lock(|| {
                if !net::virtual_ifindex_exists_in_ns(self.id.0, entry.ifindex) {
                    return Err(net::RouteError::NotFound);
                }
                insert_route()
            });
        }
        insert_route()
    }

    /// Purge all `kernel_core`-owned references for a removed or moved-out
    /// `ifindex` in this namespace (routes and XDP attachment).
    ///
    /// Must be called outside `eth0_config_lock` and `VIRTUAL_IFACE_ADMIN_LOCK`
    /// while the link's `IfindexRetireGuard` is alive so detached BPF program
    /// teardown runs outside networking locks and the `ifindex` cannot be
    /// recycled before cleanup completes.
    pub fn cleanup_deleted_ifindex(&self, ifindex: u32) {
        self.remove_routes_for_ifindex(ifindex);
        drop(crate::syscall::detach_xdp_for_ifindex(self.id.0, ifindex));
    }

    /// Delete an IPv4 route from this namespace's routing table.
    pub fn del_v4_route(
        &self,
        dst: net::Ipv4Addr,
        prefix_len: u8,
        gateway: Option<net::Ipv4Addr>,
    ) -> Result<(), net::RouteError> {
        self.del_v4_route_scoped(dst, prefix_len, gateway, None)
    }

    /// Delete an IPv4 route optionally restricted to `ifindex`.
    ///
    /// When this namespace currently owns no physical NIC (`!has_physical_eth0()`),
    /// excludes retained `IFINDEX_ETH0` routes so deleting an overlapping virtual
    /// route (e.g. `veth`) without `RTA_OIF` removes the visible route and leaves
    /// hidden root `eth0` routes intact across re-homing.
    pub fn del_v4_route_scoped(
        &self,
        dst: net::Ipv4Addr,
        prefix_len: u8,
        gateway: Option<net::Ipv4Addr>,
        ifindex: Option<u32>,
    ) -> Result<(), net::RouteError> {
        self.del_v4_route_filtered(dst, prefix_len, gateway, ifindex, None)
    }

    /// Apply the optional metric alongside the gateway, interface and namespace visibility.
    pub(crate) fn del_v4_route_filtered(
        &self,
        dst: net::Ipv4Addr,
        prefix_len: u8,
        gateway: Option<net::Ipv4Addr>,
        ifindex: Option<u32>,
        metric: Option<u32>,
    ) -> Result<(), net::RouteError> {
        let exclude_eth0 = !self.has_physical_eth0();
        if self.level == 0 {
            return net::stack::root_del_v4_route_filtered(
                dst,
                prefix_len,
                gateway,
                ifindex,
                metric,
                exclude_eth0,
            );
        }
        let mut rt = self.route_table.lock();
        let Some(table) = rt.as_mut() else {
            return Err(net::RouteError::NotFound);
        };
        table.del_v4_filtered(dst, prefix_len, gateway, ifindex, metric, exclude_eth0)
    }

    /// Remove all IPv4 and IPv6 routes referencing `ifindex` in this namespace.
    pub fn remove_routes_for_ifindex(&self, ifindex: u32) {
        if self.level == 0 {
            net::root_remove_routes_for_ifindex(ifindex);
            return;
        }
        let mut rt = self.route_table.lock();
        if let Some(table) = rt.as_mut() {
            table.remove_routes_for_ifindex(ifindex);
        }
    }

    /// Longest-prefix-match IPv4 route lookup in this namespace.
    ///
    /// When this namespace currently owns no physical NIC (`!has_physical_eth0()`),
    /// excludes `IFINDEX_ETH0` routes and `eth0`'s IP from local matching so
    /// virtual routes (e.g. `veth`) to the old IP resolve normally instead of
    /// looping back locally.
    pub fn lookup_v4_route(
        &self,
        dst: net::Ipv4Addr,
        our_ip: Option<net::Ipv4Addr>,
    ) -> net::RouteLookupV4 {
        if net::stack::is_local_virtual_ip(self.id.0, dst) {
            return net::RouteLookupV4::Local;
        }
        let has_eth0 = self.has_physical_eth0();
        if self.level == 0 {
            if !has_eth0 {
                return net::root_lookup_v4_route_excluding_eth0(dst);
            }
            return net::root_lookup_v4_route(dst).unwrap_or(net::RouteLookupV4::Unreachable);
        }
        let rt = self.route_table.lock();
        match rt.as_ref() {
            Some(table) if has_eth0 => table.lookup_v4(dst, our_ip),
            Some(table) => table.lookup_v4_excluding_ifindex(dst, None, net::IFINDEX_ETH0),
            None => {
                if dst.is_loopback() || (has_eth0 && our_ip == Some(dst)) {
                    net::RouteLookupV4::Local
                } else {
                    net::RouteLookupV4::Unreachable
                }
            }
        }
    }

    /// List all IPv4 routes in this namespace (fallible, heap-accounted).
    ///
    /// Excludes `IFINDEX_ETH0` routes while no physical NIC is owned by this
    /// namespace so `RTM_GETROUTE` and `/proc/net/route` agree with `RTM_GETLINK`.
    pub fn list_v4_routes(&self) -> Result<mm::AdmittedVec<net::Ipv4RouteEntry>, net::RouteError> {
        let has_eth0 = self.has_physical_eth0();
        if self.level == 0 {
            return if has_eth0 {
                net::root_list_v4_routes()
            } else {
                net::root_list_v4_routes_excluding_eth0()
            };
        }
        let rt = self.route_table.lock();
        match rt.as_ref() {
            Some(table) if has_eth0 => table.try_list_v4(),
            Some(table) => table.try_list_v4_excluding_ifindex(net::IFINDEX_ETH0),
            None => {
                let mut out = mm::AdmittedVec::new(mm::HeapClass::NetnsConfig);
                out.try_push(net::Ipv4RouteEntry {
                    dst: net::Ipv4Addr([127, 0, 0, 0]),
                    prefix_len: 8,
                    gateway: None,
                    ifindex: net::IFINDEX_LO,
                    metric: 0,
                    flags: net::RTF_UP,
                })
                .map_err(|_| net::RouteError::TableFull)?;
                Ok(out)
            }
        }
    }
}

// ============================================================================
// Public API
// ============================================================================

/// Initialize the network namespace subsystem.
///
/// Called during kernel initialization to set up the root namespace.
pub fn init() -> Arc<NetNamespace> {
    ROOT_NET_NAMESPACE.clone()
}

/// Create a new child network namespace (for CLONE_NEWNET).
///
/// # Arguments
///
/// * `parent` - Parent namespace to derive from
///
/// # Returns
///
/// New child namespace with isolated network stack (only loopback)
///
/// # Errors
///
/// * `MaxDepthExceeded` - Maximum nesting depth reached
pub fn clone_net_namespace(parent: Arc<NetNamespace>) -> Result<Arc<NetNamespace>, NetNsError> {
    NetNamespace::new_child(parent)
}

/// Create a new child network namespace owned by `owner_user_ns`.
pub fn clone_net_namespace_in_user_ns(
    parent: Arc<NetNamespace>,
    owner_user_ns: Arc<crate::user_namespace::UserNamespace>,
) -> Result<Arc<NetNamespace>, NetNsError> {
    NetNamespace::new_child_in_user_ns(parent, owner_user_ns)
}

/// Create a new child network namespace owned by `owner_user_ns` using a
/// pre-snapshotted `creator_host_uid`.
pub fn clone_net_namespace_in_user_ns_with_creator(
    parent: Arc<NetNamespace>,
    owner_user_ns: Arc<crate::user_namespace::UserNamespace>,
    creator_host_uid: u32,
) -> Result<Arc<NetNamespace>, NetNsError> {
    NetNamespace::new_child_in_user_ns_with_creator(parent, owner_user_ns, creator_host_uid)
}

/// Print namespace information for debugging.
pub fn print_net_namespace_info(ns: &Arc<NetNamespace>) {
    kprintln!(
        "[NET NS] id={}, level={}, refcount={}, devices={}",
        ns.id().raw(),
        ns.level(),
        ns.ref_count(),
        ns.device_count()
    );
}

/// Get the root network namespace.
#[inline]
pub fn root_net_namespace() -> Arc<NetNamespace> {
    ROOT_NET_NAMESPACE.clone()
}

/// Does namespace `ns_id` own device `device_idx`?
///
/// Ownership truth for the net crate's TX gate (via `NetNsDeviceHooks`):
/// - ns 0 (root) owns every registered physical device by default — physical
///   devices live in the root namespace unless explicitly moved out;
/// - a child namespace owns exactly the devices in its `devices` set
///   (populated only by `add_device` / `move_device`, which require
///   CAP_NET_ADMIN or host root);
/// - an unknown or already-destroyed ns id owns nothing (fail-closed: the
///   Weak row is gone or upgrades to None).
///
/// Lock context: takes only NET_NS_BY_ID (read) then the namespace's own
/// `devices` RwLock (read) — both leaf locks, never held together with any
/// process/socket/device-registry lock. Callable from any TX context.
///
/// D1ISO mint-time contract (TX-gate callers, via `NetNsDeviceHooks`): both
/// physical TX sinks mint their `AuthorizedTxDevice` token — i.e. call this —
/// BEFORE taking the per-socket `operation` spinlock. Process-driven send
/// paths may hold per-socket send locks here, but a send implies a live
/// process whose PCB pins the namespace Arc, so the Weak upgrade below can
/// never hold the LAST strong reference on those paths. On the RX-reply path
/// no socket lock is held at mint, and a last-reference teardown triggered by
/// dropping the upgraded Arc is lock-safe: the NET_NS_BY_ID read guard is
/// released (scoped block below) before `ns` drops, so `NetNamespace::Drop`'s
/// NET_NS_BY_ID.write() cannot self-deadlock.
pub fn net_ns_owns_device(ns_id: u64, device_idx: u32) -> bool {
    if (device_idx as usize) < net::MAX_NET_DEVICES {
        let Some((owner, _)) = device_ownership_snapshot(device_idx) else {
            return false;
        };
        if owner != ns_id {
            return false;
        }
        if ns_id == 0 {
            return true;
        }
        let ns = {
            let map = NET_NS_BY_ID.read();
            map.get(&ns_id).and_then(|row| row.namespace.upgrade())
        };
        return ns.is_some_and(|ns| ns.has_device(device_idx));
    }
    if ns_id == 0 {
        return true;
    }
    let ns = {
        let map = NET_NS_BY_ID.read();
        match map.get(&ns_id) {
            Some(row) => row.namespace.upgrade(),
            None => None,
        }
    };
    match ns {
        Some(ns) => ns.has_device(device_idx),
        None => false,
    }
}

/// Leaf lookup. Do not upgrade the Weak, including during teardown.
pub(crate) fn net_ns_quota_uid(ns_id: u64) -> Option<u32> {
    NET_NS_BY_ID.read().get(&ns_id).map(|row| row.quota_uid)
}

/// Look up a network namespace by ID.
///
/// Returns the root namespace for ID 0, or looks up child namespaces
/// in the registry. Returns None if the namespace ID is unknown or
/// the namespace has been destroyed.
///
/// # Lock context
///
/// Takes NET_NS_BY_ID (read) — a leaf lock. Safe to call from any context.
pub fn lookup_net_ns(ns_id: u64) -> Option<Arc<NetNamespace>> {
    if ns_id == 0 {
        return Some(ROOT_NET_NAMESPACE.clone());
    }
    let map = NET_NS_BY_ID.read();
    map.get(&ns_id).and_then(|row| row.namespace.upgrade())
}

/// Pure per-namespace `CAP_NET_ADMIN` predicate (`ns_capable(target->user_ns, CAP_NET_ADMIN)`).
///
/// A caller in `caller_user_ns` holding effective `CAP_NET_ADMIN` (or
/// `CAP_SYS_ADMIN` / root-userns `CapRights::ADMIN`) has network-admin
/// authority over `target` iff `caller_user_ns` is the same as or an ancestor
/// of `target.owner_user_ns()`. A process inside a child or sibling user
/// namespace is always denied over parent/root/sibling network namespaces.
#[inline]
pub fn caller_has_net_admin_in(
    caller_user_ns: &crate::user_namespace::UserNamespace,
    has_effective_net_admin: bool,
    target: &NetNamespace,
) -> bool {
    has_effective_net_admin && caller_user_ns.is_same_or_ancestor_of(target.owner_user_ns())
}

/// Returns `true` iff the current process holds `CAP_NET_ADMIN` in `target`'s
/// owning user namespace (`ns_capable(target->user_ns, CAP_NET_ADMIN)`).
pub fn current_has_net_admin_in(target: &NetNamespace) -> bool {
    let Some(pid) = crate::process::current_pid() else {
        return false;
    };
    let Some(proc_arc) = crate::process::get_process(pid) else {
        return false;
    };
    let (caller_user_ns, creds_arc, has_root_cap_admin) = {
        let proc = proc_arc.lock();
        (
            Arc::clone(&proc.user_ns),
            proc.shared_credentials(),
            proc.user_ns.is_root() && proc.has_cap_rights(cap::CapRights::ADMIN),
        )
    };
    let has_effective_net_admin = if has_root_cap_admin {
        true
    } else {
        let auth = creds_arc.begin_authorization();
        let creds = auth.read();
        creds.has_cap(crate::process::CAP_NET_ADMIN) || creds.has_cap(crate::process::CAP_SYS_ADMIN)
    };
    caller_has_net_admin_in(&caller_user_ns, has_effective_net_admin, target)
}

/// Outer serialization lock for physical device moves (`move_device_core`).
///
/// Serializes overlapping moves from before the `DEVICE_OWNERSHIP_LOCK` swap
/// through `net::quiesce_device_tx` and both source/destination
/// `eth0_config_lock` cleanup/rebind blocks so a concurrent reverse move
/// (`B -> A`) cannot restore a NIC into `A` before `A`'s last-NIC VLAN/route/
/// config/ARP teardown has run. Never acquired in `Drop`.
static MOVE_DEVICE_LOCK: Mutex<()> = Mutex::new(());

/// Internal device-move core shared by [`move_device`] and unit tests.
///
/// Validates registration bounds (`device_idx < registered_count.min(MAX_NET_DEVICES)`),
/// serializes overlapping moves under `MOVE_DEVICE_LOCK`, atomically moves
/// `device_idx` from `from` to `to` under `DEVICE_OWNERSHIP_LOCK` while
/// bumping the seqlock generation (`odd -> even -> odd`), runs
/// `net::quiesce_device_tx()` outside `DEVICE_OWNERSHIP_LOCK`, and completes
/// source/destination configuration cleanup and MAC rebinding before releasing
/// `MOVE_DEVICE_LOCK`.
fn move_device_core(
    device_idx: u32,
    from: &Arc<NetNamespace>,
    to: &Arc<NetNamespace>,
    registered_count: usize,
) -> Result<(), NetNsError> {
    if from.id() == to.id() {
        return Err(NetNsError::InvalidState);
    }
    let idx = device_idx as usize;
    if idx >= net::MAX_NET_DEVICES || idx >= registered_count {
        return Err(NetNsError::DeviceNotFound);
    }

    let mut cascade_vlans: Option<net::vlan::DrainedVlans> = None;
    {
        let _move_guard = MOVE_DEVICE_LOCK.lock();
        let mut closed_from_mask: u64 = 0;
        let mut closed_to_mask: u64 = 0;
        let mut quiesce_mask: u64 = 0;
        let from_lost_last_nic = {
            let _guard = DEVICE_OWNERSHIP_LOCK.lock();
            let bit = 1u64 << idx;
            let from_id = from.id().raw();
            let to_id = to.id().raw();
            let current_owner = DEVICE_OWNERSHIP[idx].owner_ns_id.load(Ordering::Acquire);
            if current_owner != from_id {
                return Err(NetNsError::DeviceNotFound);
            }
            if !from.is_root() && (from.physical_devices.load(Ordering::Acquire) & bit) == 0 {
                return Err(NetNsError::DeviceNotFound);
            }
            if !to.is_root() && (to.physical_devices.load(Ordering::Acquire) & bit) != 0 {
                return Err(NetNsError::DeviceExists);
            }

            let check_count = registered_count.min(net::MAX_NET_DEVICES);
            let from_primary_before = primary_device_for_ns_locked(from_id, check_count);
            let from_primary_after =
                primary_device_for_ns_excluding_locked(from_id, idx, check_count);
            let to_primary_before = primary_device_for_ns_locked(to_id, check_count);
            let to_primary_after = Some(match to_primary_before {
                Some(p) => p.min(idx),
                None => idx,
            });

            // Close TX rebind gates and bump generations on promoted/demoted
            // primaries BEFORE publishing the ownership swap so there is zero
            // window where a concurrent TX can resolve a newly promoted NIC
            // against pre-rebind gateway/ARP state (even when two NICs share
            // the same MAC on different LANs).
            tx_gate_close_device(idx);
            closed_to_mask |= bit;
            quiesce_mask |= bit;
            if from_primary_after != from_primary_before {
                if let Some(promoted) = from_primary_after {
                    tx_gate_close_device(promoted);
                    bump_device_generation_locked(promoted);
                    closed_from_mask |= 1u64 << promoted;
                    quiesce_mask |= 1u64 << promoted;
                }
            }
            if to_primary_after != to_primary_before {
                if let Some(demoted) = to_primary_before {
                    if demoted != idx {
                        tx_gate_close_device(demoted);
                        bump_device_generation_locked(demoted);
                        closed_to_mask |= 1u64 << demoted;
                        quiesce_mask |= 1u64 << demoted;
                    }
                }
            }

            // Allocation-free bitmask swap under `DEVICE_OWNERSHIP_LOCK`: cannot
            // allocate or panic under memory pressure.
            if !from.is_root() {
                from.physical_devices.fetch_and(!bit, Ordering::AcqRel);
            } else {
                ROOT_NET_NAMESPACE
                    .physical_devices
                    .fetch_and(!bit, Ordering::AcqRel);
            }
            if !to.is_root() {
                to.physical_devices.fetch_or(bit, Ordering::AcqRel);
            }
            transition_device_owner_locked(idx, to_id);
            from_primary_after.is_none()
        };

        // Strong TX drain + one-shot RX ownership-boundary barrier outside
        // `DEVICE_OWNERSHIP_LOCK` (still serialized by `MOVE_DEVICE_LOCK`):
        // waits for any single in-flight `NetDevice::transmit()` on the moved
        // NIC and any promoted/demoted primary NIC whose generation was bumped,
        // while any pre-move token arriving afterwards fails closed with
        // `TxError::FirewallDenied`.
        for slot in 0..net::MAX_NET_DEVICES {
            if (quiesce_mask & (1u64 << slot)) != 0 {
                net::quiesce_device_tx(slot);
            }
        }

        // Keep source and destination namespaces' primary physical MAC and
        // neighbor/config state coherent after ownership changes:
        // - If `from` lost its last physical NIC, cascade-delete `IFINDEX_ETH0`
        //   VLANs and purge their routes (and clear child config/routes/ARP).
        // - If `from` still owns another physical NIC (or root regained one via
        //   concurrent child Drop), rebind to its current primary NIC's MAC.
        // - Rebind `to` to its current primary physical NIC's MAC.
        let mut detached_eth0_xdp = None;
        {
            let _cfg_guard = from.eth0_config_lock.lock();
            if from_lost_last_nic || !from.has_physical_eth0() {
                detached_eth0_xdp = Some(crate::syscall::detach_xdp_for_ifindex(
                    from.id.0,
                    net::IFINDEX_ETH0,
                ));
                let drained = net::vlan::remove_vlans_for_parent(from.id.0, net::IFINDEX_ETH0);
                for &vidx in drained.as_slice() {
                    from.remove_routes_for_ifindex(vidx);
                }
                if !drained.is_empty() {
                    cascade_vlans = Some(drained);
                }
                if !from.is_root() {
                    from.clear_eth0_state_after_last_nic_moved_locked();
                } else {
                    // Discard parked root frames and neighbor entries AND
                    // revoke root's active ARP identity when root loses its
                    // last physical NIC so an in-flight pre-move RX poll
                    // cannot learn stale neighbors before the NIC returns.
                    let flushed = from
                        .arp_cache
                        .lock()
                        .clear_all_for_identity(Some(None), None);
                    drop(flushed);
                    net::revoke_root_arp_identity();
                }
            }
            if from.has_physical_eth0() {
                from.rebind_primary_physical_mac_if_changed_locked();
            }
            tx_gate_open_mask(closed_from_mask);
        }
        // Drop any detached XDP program and run Phase 2 VLAN cached-ref/XDP
        // cleanup strictly outside `from.eth0_config_lock` while `cascade_vlans`
        // keeps every removed VLAN `ifindex` reserved against recycling.
        drop(detached_eth0_xdp);
        if let Some(ref drained) = cascade_vlans {
            net::vlan::purge_drained_vlan_refs(from.id.0, drained);
            for &vidx in drained.as_slice() {
                drop(crate::syscall::detach_xdp_for_ifindex(from.id.0, vidx));
            }
        }
        {
            let _cfg_guard = to.eth0_config_lock.lock();
            if to.has_physical_eth0() {
                to.rebind_primary_physical_mac_if_changed_locked();
            }
            tx_gate_open_mask(closed_to_mask);
        }
    }
    if let Some(ref drained) = cascade_vlans {
        crate::netlink::broadcast_drained_vlans(from.id.0, drained);
    }
    Ok(())
}

/// Move a registered network device from `from` to `to`.
///
/// # Security
///
/// Enforces per-namespace `CAP_NET_ADMIN` in **both** `from` and `to`
/// (`current_has_net_admin_in(from) && current_has_net_admin_in(to)`).
///
/// # Phase I.3 TX/RX Revocation Contract
///
/// Updates the inverse atomic `DEVICE_OWNERSHIP` seqlock (bumping generation
/// `odd -> even -> odd`) and then synchronizes with the per-device mutex via
/// `net::quiesce_device_tx()`, guaranteeing that no frame from `from` can be
/// enqueued onto the driver after `move_device` returns and no subsequent RX
/// poll attributes frames to `from`.
pub fn move_device(
    device_idx: u32,
    from: &Arc<NetNamespace>,
    to: &Arc<NetNamespace>,
) -> Result<(), NetNsError> {
    if !current_has_net_admin_in(from) || !current_has_net_admin_in(to) {
        return Err(NetNsError::PermissionDenied);
    }
    move_device_core(device_idx, from, to, net::device_count())
}

// ============================================================================
// Namespace Resource Cleanup
// ============================================================================

/// Decrement global namespace counter when namespace is destroyed.
impl Drop for NetNamespace {
    fn drop(&mut self) {
        // D3 NETNS-SUBBUDGET-1: a dying namespace stops admitting config
        // bytes immediately. close() only blocks NEW leases — outstanding
        // ones (e.g. an ARP cache Arc still held by an in-flight RX path)
        // release when their allocations really drop, so usage stays
        // truthful and the class ledger never double-releases. Lock-free
        // atomic store: safe in this arbitrary drop context. (Root is
        // immortal — a static Arc — so this fires for children only.)
        self.config_budget.close();
        if self.level > 0 {
            // Phase I.3 (Blocker 5): re-home every physical device owned by
            // this dying child namespace back to the root namespace (ns 0)
            // before removing its registry row so no device is ever orphaned.
            // Uses only the leaf `DEVICE_OWNERSHIP_LOCK` -> `self.devices`
            // locks inside the ownership transition block (no allocation).
            let mut rehomed_mask: u64 = 0;
            let mut extra_gate_mask: u64 = 0;
            {
                let _guard = DEVICE_OWNERSHIP_LOCK.lock();
                let owned_mask = self.physical_devices.swap(0, Ordering::AcqRel);
                let check_count = net::device_count().min(net::MAX_NET_DEVICES);
                let root_primary_before = primary_device_for_ns_locked(0, check_count);
                for idx in 0..net::MAX_NET_DEVICES {
                    let bit = 1u64 << idx;
                    if (owned_mask & bit) != 0
                        && DEVICE_OWNERSHIP[idx].owner_ns_id.load(Ordering::Acquire)
                            == self.id.raw()
                    {
                        tx_gate_close_device(idx);
                        rehomed_mask |= bit;
                    }
                }
                if rehomed_mask != 0 {
                    let lowest_rehomed = rehomed_mask.trailing_zeros() as usize;
                    if let Some(old_p) = root_primary_before {
                        if lowest_rehomed < old_p && (rehomed_mask & (1u64 << old_p)) == 0 {
                            tx_gate_close_device(old_p);
                            bump_device_generation_locked(old_p);
                            extra_gate_mask |= 1u64 << old_p;
                        }
                    }
                    for idx in 0..net::MAX_NET_DEVICES {
                        if (rehomed_mask & (1u64 << idx)) != 0 {
                            transition_device_owner_locked(idx, 0);
                        }
                    }
                }
                self.devices.write().clear();
            }
            // After releasing the leaf `DEVICE_OWNERSHIP_LOCK`:
            // 1. Run the shared generation-checked TX/RX ownership boundary
            //    drain for each re-homed device and any displaced root primary
            //    so old child RX completions are recycled immediately and any
            //    in-flight TX on the displaced primary is drained before
            //    rebind.
            // 2. Refresh root's primary physical device/MAC (`network_config`
            //    and surviving root `IFINDEX_ETH0` VLAN sub-interfaces) and
            //    only then re-open the TX rebind gates.
            let all_mask = rehomed_mask | extra_gate_mask;
            if all_mask != 0 {
                for idx in 0..net::MAX_NET_DEVICES {
                    if (all_mask & (1u64 << idx)) != 0 {
                        net::quiesce_device_tx(idx);
                    }
                }
                let _cfg_guard = ROOT_NET_NAMESPACE.eth0_config_lock.lock();
                if ROOT_NET_NAMESPACE.has_physical_eth0() {
                    ROOT_NET_NAMESPACE.rebind_primary_physical_mac_if_changed_locked();
                }
                tx_gate_open_mask(all_mask);
            }
            // Clean up per-namespace NAT/forwarding state, bridges, TUN/TAP, VLANs, XDP,
            // packet sockets, and veth pairs BEFORE the final IGMP/MLD namespace sweeps
            // and BEFORE removing the firewall table so no in-flight packet on a
            // still-registered virtual link can race with firewall teardown
            // (#457 net-filter-l2l3-12).
            net::nat::nat_drain_ns(self.id.0);
            net::tcp::tfo_cache_cleanup_namespace(self.id.0);
            let _ = net::bridge::bridge_drain_ns(self.id.0);
            net::tuntap::tuntap_drain_ns(self.id.0);
            net::vlan::vlan_drain_ns(self.id.0);
            crate::syscall::drain_xdp_for_netns(self.id.0);
            net::packet_sock::packet_sock_drain_ns(self.id.0);
            net::veth::veth_drain_ns_each(self.id.0, |peer_ns_id, peer_ifindex| {
                cleanup_deleted_ifindex_by_ns_id(peer_ns_id, peer_ifindex);
            });
            net::igmp::cleanup_namespace(self.id.0);
            net::mld::cleanup_namespace_v6(self.id.0);
            // Backstop the per-cgroup ephemeral-port budget — once this
            // namespace is destroyed, nothing ever allocates an ephemeral port in
            // it again, so the alloc-time reaper would never run and any still
            // -charged binding for this ns would leak forever. Remove all (ns,*)
            // bindings and enqueue their charges (Drop runs in arbitrary context,
            // so this is enqueue-only; the Level-5 uncharge happens at the next
            // process-context drain).
            net::socket_table().drain_ns_port_bindings(self.id);
            // Also drain the five per-ns COUNTER maps (socket /
            // conn / syn counts, send / recv byte budgets). They self-prune
            // at zero on the decrement paths, but a namespace destroyed with
            // any counter still non-zero leaked its row forever (ns ids are
            // never reused). Pure-leaf mutexes, locked one at a time — see
            // the lock-context proof on `drain_ns_counters` itself.
            net::socket_table().drain_ns_counters(self.id);
            // Drain the 6th per-ns map the R170-7 backstop missed —
            // conntrack's per-namespace flow rows + entry-count. `ct_drain_ns`
            // removes every (ns, *) flow and drops the ns's CT_MAX_ENTRIES_PER_NS
            // counter row, so a destroyed namespace reclaims its conntrack budget +
            // global table slots immediately (ns ids are never reused; otherwise
            // the row + flows leak until each flow individually times out).
            net::conntrack::ct_drain_ns(self.id.0);
            // Clean up per-namespace firewall table and netfilter control-plane state
            // AFTER all virtual links and ingress paths into this namespace are drained
            // (#457 net-filter-l2l3-12).
            net::firewall::firewall_remove_ns(self.id.0);
            crate::netlink::netfilter_drain_ns(self.id.0);
            // The dead Weak already fails device lookup. Keep the UID and
            // namespace charge until all synchronous network drains finish;
            // `_count_permit` drops immediately after `Drop::drop` returns.
            NET_NS_BY_ID.write().remove(&self.id.0);
        }
    }
}

/// Purge all `kernel_core`-owned references (routes and XDP attachment) for a
/// removed or moved-out `ifindex` in `ns_id`.
///
/// Detaches XDP even when `lookup_net_ns(ns_id)` returns `None`, because the
/// BPF attachment table is independently keyed by `ns_id`.
pub fn cleanup_deleted_ifindex_by_ns_id(ns_id: u64, ifindex: u32) {
    if ns_id == 0 {
        net::root_remove_routes_for_ifindex(ifindex);
    } else if let Some(ns) = lookup_net_ns(ns_id) {
        ns.remove_routes_for_ifindex(ifindex);
    }
    drop(crate::syscall::detach_xdp_for_ifindex(ns_id, ifindex));
}

pub use net::socket::TCP_SYN_COOKIES_ON_PRESSURE;
/// Inclusive socket allocator bounds, shared by TCP and UDP in every namespace.
pub use net::udp::{EPHEMERAL_PORT_END, EPHEMERAL_PORT_START};
pub use net::FirewallControlError;

/// Maximum total bytes emitted by `/proc/net/firewall` (firewall + NAT status).
const MAX_PROC_FIREWALL_BYTES: usize = 16 * 1024;

/// Returns `true` when the calling process belongs to the initial (root) user
/// namespace and holds effective `CAP_NET_ADMIN`, `CAP_SYS_ADMIN`, or
/// capability-table `CapRights::ADMIN`.
///
/// Enforces `user_ns.is_root()` so processes inside non-root user namespaces
/// cannot mutate host or sibling network namespaces, and reads credentials
/// outside the PCB lock via `begin_authorization()`.
pub fn current_has_net_admin() -> bool {
    let Some(pid) = crate::process::current_pid() else {
        return false;
    };
    let Some(proc_arc) = crate::process::get_process(pid) else {
        return false;
    };
    let (creds_arc, has_cap_admin) = {
        let proc = proc_arc.lock();
        if !proc.user_ns.is_root() {
            return false;
        }
        (
            proc.shared_credentials(),
            proc.has_cap_rights(cap::CapRights::ADMIN),
        )
    };
    if has_cap_admin {
        return true;
    }
    let auth = creds_arc.begin_authorization();
    let creds = auth.read();
    creds.has_cap(crate::process::CAP_NET_ADMIN) || creds.has_cap(crate::process::CAP_SYS_ADMIN)
}

/// Return `true` iff the current process belongs to the root user namespace and
/// holds POSIX capability `cap_bit` (or `CapRights::ADMIN`).
fn current_has_root_userns_cap(cap_bit: u32) -> bool {
    let Some(pid) = crate::process::current_pid() else {
        return false;
    };
    let Some(proc_arc) = crate::process::get_process(pid) else {
        return false;
    };
    let (creds_arc, has_cap_admin) = {
        let proc = proc_arc.lock();
        if !proc.user_ns.is_root() {
            return false;
        }
        (
            proc.shared_credentials(),
            proc.has_cap_rights(cap::CapRights::ADMIN),
        )
    };
    if has_cap_admin {
        return true;
    }
    let auth = creds_arc.begin_authorization();
    let creds = auth.read();
    creds.has_cap(cap_bit)
}

/// Return `true` iff the current process belongs to the root user namespace and
/// holds `CAP_AUDIT_CONTROL` (or `CapRights::ADMIN`).
pub fn current_has_audit_control() -> bool {
    current_has_root_userns_cap(crate::process::CAP_AUDIT_CONTROL)
}

/// Return `true` iff the current process belongs to the root user namespace and
/// holds `CAP_AUDIT_WRITE` (or `CapRights::ADMIN`).
pub fn current_has_audit_write() -> bool {
    current_has_root_userns_cap(crate::process::CAP_AUDIT_WRITE)
}

/// Return `true` iff the current process belongs to the root user namespace and
/// holds `CAP_AUDIT_READ` (or `CapRights::ADMIN`).
pub fn current_has_audit_read() -> bool {
    current_has_root_userns_cap(crate::process::CAP_AUDIT_READ)
}

/// Return `true` iff the current process belongs to the root user namespace and
/// holds `CAP_NET_RAW` or `CapRights::ADMIN`.
pub fn current_has_net_raw() -> bool {
    let Some(pid) = crate::process::current_pid() else {
        return false;
    };
    let Some(proc_arc) = crate::process::get_process(pid) else {
        return false;
    };
    let (creds_arc, has_cap_admin) = {
        let proc = proc_arc.lock();
        if !proc.user_ns.is_root() {
            return false;
        }
        (
            proc.shared_credentials(),
            proc.has_cap_rights(cap::CapRights::ADMIN),
        )
    };
    if has_cap_admin {
        return true;
    }
    let auth = creds_arc.begin_authorization();
    let creds = auth.read();
    creds.has_cap(crate::process::CAP_NET_RAW)
}

/// Verify caller has network-administration privilege (`CAP_NET_ADMIN` / root userns)
/// and return the caller's network namespace ID.
fn require_current_netns_firewall_admin() -> Result<u64, net::FirewallControlError> {
    let ns_id =
        crate::process::current_net_ns_id().ok_or(net::FirewallControlError::PermissionDenied)?;
    if !current_has_net_admin() {
        return Err(net::FirewallControlError::PermissionDenied);
    }
    Ok(ns_id.raw())
}

/// Check whether the current process may administer its network namespace firewall.
pub fn current_can_admin_netns_firewall() -> bool {
    require_current_netns_firewall_admin().is_ok()
}

/// Format the current network namespace's firewall rules for `/proc/net/firewall`.
///
/// Strictly scoped to the caller's network namespace and gated by root-userns
/// `CAP_NET_ADMIN` / `CapRights::ADMIN` so unprivileged processes cannot inspect
/// host/container policy. Bounded by `MAX_PROC_FIREWALL_BYTES`.
pub fn format_current_netns_firewall() -> Result<alloc::string::String, net::FirewallControlError> {
    let ns_id = require_current_netns_firewall_admin()?;
    let table =
        net::try_firewall_table_for_ns(ns_id).ok_or(net::FirewallControlError::OutOfMemory)?;
    let mut out = table.format_rules()?;
    let remaining = MAX_PROC_FIREWALL_BYTES.saturating_sub(out.len());
    if remaining > 0 {
        let nat_info = net::nat::format_nat_status(ns_id, remaining)
            .map_err(|_| net::FirewallControlError::OutOfMemory)?;
        if !nat_info.is_empty() {
            out.try_reserve(nat_info.len())
                .map_err(|_| net::FirewallControlError::OutOfMemory)?;
            out.push_str(&nat_info);
        }
    }
    Ok(out)
}

/// Apply a single control-plane command to the current network namespace's
/// firewall or NAT/forwarding table (via `/proc/net/firewall`).
///
/// Strictly scoped to the caller's network namespace and gated by host root or
/// `CapRights::ADMIN`.
pub fn apply_current_netns_firewall_cmd(cmd: &str) -> Result<(), net::FirewallControlError> {
    let ns_id = require_current_netns_firewall_admin()?;
    let trimmed = cmd.trim();
    if let Some(nat_res) = net::nat::try_apply_nat_control_command(ns_id, trimmed) {
        return nat_res.map_err(|err| match err {
            net::nat::NatError::InvalidArgument => net::FirewallControlError::InvalidCommand,
            net::nat::NatError::TableFull => net::FirewallControlError::TooManyRules,
            net::nat::NatError::NoMemory => net::FirewallControlError::OutOfMemory,
        });
    }
    let table =
        net::try_firewall_table_for_ns(ns_id).ok_or(net::FirewallControlError::OutOfMemory)?;
    table.apply_control_command(cmd)
}

/// Snapshot of one network interface in the caller's network namespace for `/sys/class/net`.
#[derive(Debug, Clone)]
pub struct SysfsNetIfaceSnapshot {
    pub name: alloc::string::String,
    pub ifindex: u32,
    pub mtu: u32,
    pub flags: u16,
    pub mac: [u8; 6],
    pub arphrd: u16,
    pub up: bool,
}

/// Return the current task's network namespace (or the root network namespace).
pub fn current_or_root_net_ns() -> Arc<NetNamespace> {
    if let Some(pid) = crate::process::current_pid() {
        if let Some(proc_arc) = crate::process::get_process(pid) {
            let proc = proc_arc.lock();
            return Arc::clone(&proc.net_ns);
        }
    }
    Arc::clone(&ROOT_NET_NAMESPACE)
}

fn try_copy_string(s: &str) -> Result<alloc::string::String, ()> {
    let mut out = alloc::string::String::new();
    out.try_reserve_exact(s.len()).map_err(|_| ())?;
    out.push_str(s);
    Ok(out)
}

impl SysfsNetIfaceSnapshot {
    fn loopback(ns: &NetNamespace) -> Result<Self, ()> {
        Ok(Self {
            name: try_copy_string("lo")?,
            ifindex: net::IFINDEX_LO,
            mtu: ns.lo_mtu(),
            flags: net::IFF_UP | net::IFF_LOOPBACK | net::IFF_RUNNING,
            mac: [0u8; 6],
            arphrd: net::packet_sock::ARPHRD_LOOPBACK,
            up: true,
        })
    }

    fn ethernet(name: String, ifindex: u32, mtu: u32, flags: u16, mac: [u8; 6]) -> Self {
        Self {
            name,
            ifindex,
            mtu,
            flags,
            mac,
            arphrd: net::packet_sock::ARPHRD_ETHER,
            up: (flags & net::IFF_UP) != 0,
        }
    }

    fn tuntap(t: net::tuntap::TunTapLinkSnapshot) -> Self {
        let mut iface = Self::ethernet(t.name, t.ifindex, t.mtu, t.flags, t.mac.0);
        if t.mode == net::tuntap::TunTapMode::Tun {
            iface.arphrd = net::packet_sock::ARPHRD_NONE;
            iface.mac = [0u8; 6];
        }
        iface
    }

    fn vlan(v: &net::vlan::VlanSnapshot) -> Result<Self, ()> {
        Ok(Self::ethernet(
            try_copy_string(v.name_str())?,
            v.ifindex,
            v.mtu,
            v.flags,
            v.mac.0,
        ))
    }
}

/// The namespace's eth0 can be any registry slot. Discard a snapshot if the
/// NIC moved or changed primary status while we waited for the driver lock.
fn netns_eth0_link(ns: &NetNamespace) -> Option<([u8; 6], net::DeviceStats)> {
    if net::device_count() == 0 {
        return ns
            .has_physical_eth0()
            .then(|| (ns.physical_eth0_mac(), net::DeviceStats::default()));
    }
    let idx = ns.owned_physical_device_index()?;
    let (owner, generation) = device_ownership_snapshot(idx)?;
    if owner != ns.id().0 {
        return None;
    }
    let (mut mac, stats) = net::device_link_by_index(idx as usize)?;
    if mac == [0; 6] {
        mac = ns.physical_eth0_mac();
    }
    (ns.owned_physical_device_index() == Some(idx)
        && device_ownership_matches(idx, owner, generation))
    .then_some((mac, stats))
}

fn packet_stats(
    rx_bytes: u64,
    rx_packets: u64,
    tx_bytes: u64,
    tx_packets: u64,
) -> net::DeviceStats {
    net::DeviceStats {
        rx_bytes,
        rx_packets,
        tx_bytes,
        tx_packets,
        ..net::DeviceStats::default()
    }
}

/// Render each interface from one namespace-filtered snapshot. Keep names and
/// counters together even if the link is moved or deleted during the read.
fn visit_netns_ifaces(
    ns: &NetNamespace,
    mut visit: impl FnMut(SysfsNetIfaceSnapshot, net::DeviceStats) -> Result<(), ()>,
) -> Result<(), ()> {
    let ns_id = ns.id().0;
    visit(
        SysfsNetIfaceSnapshot::loopback(ns)?,
        net::DeviceStats::default(),
    )?;
    if let Some((mac, stats)) = netns_eth0_link(ns) {
        let iface = SysfsNetIfaceSnapshot::ethernet(
            try_copy_string("eth0")?,
            net::IFINDEX_ETH0,
            ns.eth0_mtu(),
            ns.eth0_flags(),
            mac,
        );
        visit(iface, stats)?;
    }
    for v in net::veth::list_veth_links(ns_id).map_err(|_| ())? {
        let stats = packet_stats(v.rx_bytes, v.rx_packets, v.tx_bytes, v.tx_packets);
        let iface = SysfsNetIfaceSnapshot::ethernet(v.name, v.ifindex, v.mtu, v.flags, v.mac.0);
        visit(iface, stats)?;
    }
    for b in net::bridge::list_bridges(ns_id).map_err(|_| ())? {
        let stats = packet_stats(b.rx_bytes, b.rx_packets, b.tx_bytes, b.tx_packets);
        let iface = SysfsNetIfaceSnapshot::ethernet(b.name, b.ifindex, b.mtu, b.flags, b.mac.0);
        visit(iface, stats)?;
    }
    for t in net::tuntap::list_tuntap_links(ns_id).map_err(|_| ())? {
        let stats = packet_stats(t.rx_bytes, t.rx_packets, t.tx_bytes, t.tx_packets);
        visit(SysfsNetIfaceSnapshot::tuntap(t), stats)?;
    }
    let vlans = net::vlan::list_vlans_in_ns(ns_id).map_err(|_| ())?;
    for v in vlans.iter() {
        let stats = packet_stats(v.rx_bytes, v.rx_packets, v.tx_bytes, v.tx_packets);
        visit(SysfsNetIfaceSnapshot::vlan(v)?, stats)?;
    }
    Ok(())
}

/// Inline name for a retained `/sys/class/net` listing. No interface attributes,
/// peer references or per-name allocations survive a directory read.
#[derive(Clone, Copy)]
pub struct SysfsNetIfaceName {
    bytes: [u8; net::veth::MAX_IFNAME_LEN],
    len: u8,
}

impl SysfsNetIfaceName {
    pub fn as_str(&self) -> &str {
        // Only complete UTF-8 names are copied below.
        core::str::from_utf8(&self.bytes[..usize::from(self.len)]).expect("valid interface name")
    }
}

/// Use the same namespace filtering and order as the live interface snapshot.
/// Retain only the directory names, with admission for their full capacity.
pub fn list_netns_sysfs_names(ns: &NetNamespace) -> Result<mm::AdmittedVec<SysfsNetIfaceName>, ()> {
    let mut names = mm::AdmittedVec::new(HeapClass::Vfs);
    visit_netns_ifaces(ns, |iface, _| {
        let mut bytes = [0; net::veth::MAX_IFNAME_LEN];
        let len = iface.name.len();
        bytes
            .get_mut(..len)
            .ok_or(())?
            .copy_from_slice(iface.name.as_bytes());
        names
            .try_push(SysfsNetIfaceName {
                bytes,
                len: u8::try_from(len).map_err(|_| ())?,
            })
            .map_err(|_| ())
    })?;
    Ok(names)
}

/// List all network interfaces visible inside `ns`.
pub fn list_netns_sysfs_ifaces(
    ns: &Arc<NetNamespace>,
) -> Result<alloc::vec::Vec<SysfsNetIfaceSnapshot>, ()> {
    let mut out = Vec::new();
    visit_netns_ifaces(ns, |iface, _| {
        out.try_reserve(1).map_err(|_| ())?;
        out.push(iface);
        Ok(())
    })?;
    Ok(out)
}

/// List all network interfaces visible inside the current task's network namespace.
pub fn list_current_netns_sysfs_ifaces() -> Result<alloc::vec::Vec<SysfsNetIfaceSnapshot>, ()> {
    let ns = current_or_root_net_ns();
    list_netns_sysfs_ifaces(&ns)
}

/// Return whether IPv4 forwarding is enabled in the caller's network namespace.
pub fn current_ip_forward_enabled() -> bool {
    let ns_id = crate::process::current_net_ns_id()
        .map(|id| id.raw())
        .unwrap_or(0);
    net::nat::is_ip_forward_enabled(ns_id)
}

/// Enable or disable IPv4 forwarding in the caller's network namespace (`CAP_NET_ADMIN`).
pub fn set_current_ip_forward(enabled: bool) -> Result<(), net::FirewallControlError> {
    let ns_id = require_current_netns_firewall_admin()?;
    net::nat::set_ip_forward(ns_id, enabled).map_err(|_| net::FirewallControlError::OutOfMemory)
}

/// Format `/proc/net/dev` for the caller's network namespace.
pub fn format_current_net_dev() -> Result<mm::AdmittedString, ()> {
    format_net_dev(&current_or_root_net_ns())
}

fn format_net_dev(ns: &NetNamespace) -> Result<mm::AdmittedString, ()> {
    use core::fmt::Write;
    let mut out = mm::AdmittedString::new(mm::HeapClass::Procfs);
    out.try_push_str(
        "Inter-|   Receive                                                |  Transmit\n\
         face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed\n",
    )
    .map_err(|_| ())?;
    visit_netns_ifaces(ns, |iface, stats| {
        writeln!(
            &mut out,
            "{:>6}: {:>7} {:>7} {:>4} {:>4} {:>4} {:>5} {:>10} {:>9} {:>8} {:>7} {:>4} {:>4} {:>4} {:>5} {:>7} {:>10}",
            iface.name,
            stats.rx_bytes, stats.rx_packets, stats.rx_errors, stats.rx_dropped, 0, 0, 0, 0,
            stats.tx_bytes, stats.tx_packets, stats.tx_errors, 0, 0, 0, 0, 0
        )
        .map_err(|_| ())
    })?;
    Ok(out)
}

/// Format `/proc/net/route` in Linux hex format for the caller's network namespace.
pub fn format_current_net_route() -> Result<mm::AdmittedString, ()> {
    use core::fmt::Write;
    let ns = current_or_root_net_ns();
    let ifaces = list_netns_sysfs_ifaces(&ns)?;
    let routes = ns.list_v4_routes().map_err(|_| ())?;
    let mut out = mm::AdmittedString::new(mm::HeapClass::Procfs);
    out.try_push_str(
        "Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT\n",
    )
    .map_err(|_| ())?;
    for r in routes.as_slice() {
        let ifname = ifaces
            .iter()
            .find(|i| i.ifindex == r.ifindex)
            .map(|i| i.name.as_str());
        let Some(ifname) = ifname else {
            continue;
        };
        let dst_le = u32::from_le_bytes(r.dst.0);
        let gw_le = r.gateway.map(|g| u32::from_le_bytes(g.0)).unwrap_or(0);
        let mask_host = if r.prefix_len == 0 {
            0u32
        } else {
            !0u32 << (32 - r.prefix_len)
        };
        let mask_le = u32::from_le_bytes(mask_host.to_be_bytes());
        write!(
            &mut out,
            "{}\t{:08X}\t{:08X}\t{:04X}\t0\t0\t{}\t{:08X}\t0\t0\t0\n",
            ifname, dst_le, gw_le, r.flags, r.metric, mask_le
        )
        .map_err(|_| ())?;
    }
    Ok(out)
}

/// Look up a single network interface by name in `ns`, propagating allocation failures.
pub fn lookup_netns_sysfs_iface(
    ns: &Arc<NetNamespace>,
    name: &str,
) -> Result<Option<SysfsNetIfaceSnapshot>, ()> {
    let ns_id = ns.id().0;
    if name == "lo" {
        return SysfsNetIfaceSnapshot::loopback(ns).map(Some);
    }
    if name == "eth0" {
        let Some((mac, _)) = netns_eth0_link(ns) else {
            return Ok(None);
        };
        return Ok(Some(SysfsNetIfaceSnapshot::ethernet(
            try_copy_string("eth0")?,
            net::IFINDEX_ETH0,
            ns.eth0_mtu(),
            ns.eth0_flags(),
            mac,
        )));
    }
    match net::veth::lookup_veth_by_name(ns_id, name) {
        Ok(v) => {
            return Ok(Some(SysfsNetIfaceSnapshot::ethernet(
                v.name, v.ifindex, v.mtu, v.flags, v.mac.0,
            )));
        }
        Err(net::veth::VethError::NoMemory) => return Err(()),
        Err(_) => {}
    }
    match net::bridge::lookup_bridge_by_name(ns_id, name) {
        Ok(b) => {
            return Ok(Some(SysfsNetIfaceSnapshot::ethernet(
                b.name, b.ifindex, b.mtu, b.flags, b.mac.0,
            )));
        }
        Err(net::bridge::BridgeError::NoMemory) => return Err(()),
        Err(_) => {}
    }
    match net::tuntap::lookup_tuntap_by_name(ns_id, name) {
        Ok(t) => return Ok(Some(SysfsNetIfaceSnapshot::tuntap(t))),
        Err(net::tuntap::TunTapError::NoMemory) => return Err(()),
        Err(_) => {}
    }
    match net::vlan::lookup_vlan_by_name(ns_id, name) {
        Ok(v) => SysfsNetIfaceSnapshot::vlan(&v).map(Some),
        Err(net::vlan::VlanError::NotFound) => Ok(None),
        Err(_) => Err(()),
    }
}

/// Look up a single network interface by name in the current task's network namespace.
pub fn lookup_current_netns_sysfs_iface(name: &str) -> Result<Option<SysfsNetIfaceSnapshot>, ()> {
    let ns = current_or_root_net_ns();
    lookup_netns_sysfs_iface(&ns, name)
}

// ============================================================================
// Network Namespace File Descriptor (for sys_setns)
// ============================================================================

use crate::{FileDescriptor, FileOps, SyscallError};

/// File descriptor wrapper for network namespace (used by sys_setns).
///
/// When a process opens /proc/[pid]/ns/net, it gets this file descriptor
/// that references the target process's network namespace.
pub struct NetNamespaceFd {
    ns: Arc<NetNamespace>,
}

impl NetNamespaceFd {
    /// Create a new network namespace file descriptor.
    pub fn new(ns: Arc<NetNamespace>) -> Self {
        ns.inc_ref();
        Self { ns }
    }

    /// Get the underlying namespace.
    pub fn namespace(&self) -> Arc<NetNamespace> {
        self.ns.clone()
    }
}

impl Drop for NetNamespaceFd {
    fn drop(&mut self) {
        self.ns.dec_ref();
    }
}

impl FileOps for NetNamespaceFd {
    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        self.try_clone_box()
    }

    fn try_clone_box(&self) -> Result<FileDescriptor, ()> {
        let prepared = FileDescriptor::try_prepare(HeapClass::CoreProcess)?;
        self.ns.inc_ref();
        Ok(prepared.finalize(Self {
            ns: Arc::clone(&self.ns),
        }))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "net_namespace_fd"
    }

    fn is_namespace_fd(&self) -> bool {
        true
    }

    fn stat(&self) -> Result<crate::VfsStat, SyscallError> {
        Ok(crate::namespace_fd_stat(CLONE_NEWNET, self.ns.id().raw()))
    }
}

// ============================================================================
// Test Support
// ============================================================================

/// Test helper: Check if network namespace subsystem is initialized.
pub fn test_is_net_ns_initialized() -> bool {
    ROOT_NET_NAMESPACE.id().raw() == 0 && ROOT_NET_NAMESPACE.is_root()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn net_guard_rejection_and_rollback() {
        static COUNTER: AtomicU32 = AtomicU32::new(1);
        static FULL: AtomicU32 = AtomicU32::new(u32::MAX);
        let guard = NsCountGuard::new(&COUNTER, 2).unwrap();
        assert_eq!(COUNTER.load(Ordering::SeqCst), 2);
        assert!(matches!(
            NsCountGuard::new(&COUNTER, 2),
            Err(NetNsError::MaxNamespaces)
        ));
        assert_eq!(COUNTER.load(Ordering::SeqCst), 2);
        drop(guard);
        assert_eq!(COUNTER.load(Ordering::SeqCst), 1);
        assert!(matches!(
            NsCountGuard::new(&FULL, u32::MAX),
            Err(NetNsError::MaxNamespaces)
        ));
        assert_eq!(FULL.load(Ordering::SeqCst), u32::MAX);
    }

    #[test]
    fn net_guard_concurrent_limit() {
        extern crate std;
        use std::sync::Barrier;
        use std::thread;

        static COUNTER: AtomicU32 = AtomicU32::new(1);
        let barrier = Barrier::new(17);
        thread::scope(|scope| {
            for _worker in 0..16 {
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    let guard = NsCountGuard::new(&COUNTER, 4);
                    barrier.wait();
                    barrier.wait();
                    drop(guard);
                });
            }
            barrier.wait();
            barrier.wait();
            let count = COUNTER.load(Ordering::SeqCst);
            barrier.wait();
            assert_eq!(count, 4);
        });
        assert_eq!(COUNTER.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_root_namespace() {
        let root = ROOT_NET_NAMESPACE.clone();
        assert!(root.is_root());
        assert_eq!(root.level(), 0);
        assert_eq!(root.id().raw(), 0);
        assert!(root.has_loopback());
    }

    #[test]
    fn test_child_namespace() {
        let root = ROOT_NET_NAMESPACE.clone();
        let child = clone_net_namespace(root.clone()).unwrap();

        assert!(!child.is_root());
        assert_eq!(child.level(), 1);
        assert!(child.parent().is_some());
        assert_eq!(child.parent().unwrap().id(), root.id());
        assert!(child.has_loopback());
        assert_eq!(child.device_count(), 0); // Only loopback, no physical devices
    }

    #[test]
    fn child_net_namespace_eagerly_creates_and_drops_firewall_table() {
        let child = clone_net_namespace(ROOT_NET_NAMESPACE.clone()).expect("clone child netns");
        let child_id = child.id().raw();
        assert!(
            net::try_firewall_table_for_ns(child_id).is_some(),
            "child NetNamespace must eagerly publish its firewall table on construction"
        );
        drop(child);
        assert!(
            net::try_firewall_table_for_ns(child_id).is_none(),
            "dropping child NetNamespace must remove its firewall table without lazy re-creation"
        );
    }

    #[test]
    fn firewall_shares_config_budget_and_releases_on_last_handle() {
        assert!(Arc::ptr_eq(
            &ROOT_NET_NAMESPACE.config_budget(),
            &net::try_root_netns_config_budget().unwrap()
        ));
        let child = clone_net_namespace(ROOT_NET_NAMESPACE.clone()).unwrap();
        let budget = child.config_budget();
        let fw = net::try_firewall_table_for_ns(child.id().raw()).unwrap();
        let before = budget.snapshot();
        assert_eq!(
            before.used_bytes,
            mm::vec_charge_bytes::<net::FirewallRule>(3).unwrap()
        );
        let hold = budget
            .try_lease(before.limit_bytes - before.used_bytes)
            .unwrap();
        assert_eq!(
            fw.apply_control_command("allow icmp"),
            Err(net::FirewallControlError::OutOfMemory)
        );
        assert_eq!(fw.rule_count(), 3);
        drop(hold);
        fw.apply_control_command("allow icmp").unwrap();
        let used = budget.snapshot().used_bytes;
        assert!(used > before.used_bytes);
        drop(child);
        assert!(budget.snapshot().closed);
        assert_eq!(budget.snapshot().used_bytes, used);
        assert_eq!(
            fw.replace_rules(net::firewall_default_rules()),
            Err(net::FirewallError::OutOfMemory)
        );
        drop(fw);
        assert_eq!(budget.snapshot().used_bytes, 0);
    }

    #[test]
    fn network_owner_share_is_fixed_until_drop() {
        let owner = crate::user_namespace::UserNamespace::new_child_with_owner(
            crate::user_namespace::root_user_namespace(),
            Some((7123, 7123)),
        )
        .unwrap();
        let sibling =
            NetNamespace::new_child_in_user_ns(ROOT_NET_NAMESPACE.clone(), owner).unwrap();
        let id = sibling.id().raw();
        assert_eq!(net_ns_quota_uid(id), Some(7123));
        drop(sibling);
        assert_eq!(net_ns_quota_uid(id), None);

        let mut registry = mm::AdmittedMap::new(mm::HeapClass::NetnsConfig);
        for id in 1..=MAX_NET_NS_PER_UID as u64 {
            registry
                .try_insert(
                    id,
                    NetNsRegistration {
                        namespace: Weak::new(),
                        quota_uid: 7123,
                    },
                )
                .unwrap();
        }
        assert!(namespace_share_full(&registry, 7123));
        assert!(!namespace_share_full(&registry, 7124));
        registry.remove(&1);
        assert!(!namespace_share_full(&registry, 7123));
    }

    fn assert_net_dev_row(dev: &str, name: &str, rx: (u64, u64), tx: (u64, u64)) {
        let mut rows = dev
            .lines()
            .filter_map(|line| line.split_once(':'))
            .filter(|(iface, _)| iface.trim() == name);
        let (_, counters) = rows.next().expect("missing /proc/net/dev row");
        assert!(rows.next().is_none(), "duplicate row for {name}");
        let fields: Vec<u64> = counters
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        assert_eq!(
            fields,
            [rx.0, rx.1, 0, 0, 0, 0, 0, 0, tx.0, tx.1, 0, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn net_dev_reports_scoped_interface_counters() {
        use net::{bridge, tuntap, veth};

        let ns = clone_net_namespace(ROOT_NET_NAMESPACE.clone()).unwrap();
        let other = clone_net_namespace(ROOT_NET_NAMESPACE.clone()).unwrap();
        let id = ns.id().0;
        let (a, b) = veth::create_veth_pair(id, "qa0", id, "qa1").unwrap();
        for idx in [a, b] {
            veth::set_veth_flags(id, idx, net::IFF_UP, net::IFF_UP).unwrap();
        }
        veth::record_veth_transfer(a, b, 96);
        let br = bridge::create_bridge(id, "br0").unwrap();
        bridge::record_bridge_tx(id, br, 120);
        let tun = tuntap::attach_or_create_tuntap(id, "tun0", tuntap::IFF_TUN).unwrap();
        tuntap::record_tuntap_rx_accepted(id, tun.ifindex, 80);

        let dev = format_net_dev(&ns).unwrap();
        assert_net_dev_row(&dev, "qa0", (0, 0), (96, 1));
        assert_net_dev_row(&dev, "qa1", (96, 1), (0, 0));
        assert_net_dev_row(&dev, "br0", (0, 0), (120, 1));
        assert_net_dev_row(&dev, "tun0", (80, 1), (0, 0));

        veth::record_veth_transfer(b, a, 64);
        veth::record_veth_transfer(a, b, 100);
        let updated = format_net_dev(&ns).unwrap();
        assert_net_dev_row(&updated, "qa0", (64, 1), (196, 2));
        assert_net_dev_row(&updated, "qa1", (196, 2), (64, 1));
        assert_eq!(format_net_dev(&other).unwrap().lines().count(), 3);
    }

    #[test]
    fn vlan_visible_in_net_dev_and_sysfs_until_parent_removed() {
        use net::{veth, vlan};

        let ns = clone_net_namespace(ROOT_NET_NAMESPACE.clone()).unwrap();
        let other = clone_net_namespace(ROOT_NET_NAMESPACE.clone()).unwrap();
        let id = ns.id().0;
        let (a, _) = veth::create_veth_pair(id, "qa0", id, "qa1").unwrap();
        let parent = veth::lookup_veth_by_index(id, a).unwrap();
        let idx = vlan::create_vlan(id, "qa0.42", a, 42, parent.mac, parent.mtu).unwrap();
        vlan::set_vlan_flags(id, idx, net::IFF_UP, net::IFF_UP).unwrap();
        vlan::set_vlan_mtu(id, idx, 1400).unwrap();
        vlan::record_vlan_rx(id, idx, 104);
        vlan::record_vlan_tx(id, idx, 88);

        let listed = list_netns_sysfs_ifaces(&ns).unwrap();
        let by_name = lookup_netns_sysfs_iface(&ns, "qa0.42").unwrap().unwrap();
        let by_list = listed.iter().find(|i| i.name == "qa0.42").unwrap();
        for iface in [by_list, &by_name] {
            assert_eq!(iface.ifindex, idx);
            assert_eq!(iface.mac, parent.mac.0);
            assert_eq!(iface.mtu, 1400);
            assert_eq!(iface.arphrd, net::packet_sock::ARPHRD_ETHER);
            assert!(iface.up && iface.flags & net::IFF_UP != 0);
        }
        assert_net_dev_row(&format_net_dev(&ns).unwrap(), "qa0.42", (104, 1), (88, 1));

        let assert_absent = |ns: &Arc<NetNamespace>| {
            assert!(lookup_netns_sysfs_iface(ns, "qa0.42").unwrap().is_none());
            assert!(list_netns_sysfs_ifaces(ns)
                .unwrap()
                .iter()
                .all(|i| i.name != "qa0.42"));
            assert!(!format_net_dev(ns).unwrap().contains("qa0.42:"));
        };
        assert_absent(&other);
        veth::delete_veth_link(id, a).unwrap();
        assert_absent(&ns);
    }

    #[test]
    fn test_device_management() {
        let root = ROOT_NET_NAMESPACE.clone();
        let ns = clone_net_namespace(root.clone()).unwrap();

        // Add device
        assert!(ns.add_device(1).is_ok());
        assert!(ns.has_device(1));
        assert_eq!(ns.device_count(), 1);
        assert!(net_ns_owns_device(ns.id().raw(), 1));
        assert!(!net_ns_owns_device(0, 1));

        // Duplicate add fails
        assert!(matches!(ns.add_device(1), Err(NetNsError::DeviceExists)));

        // Remove device re-homes back to root
        assert!(ns.remove_device(1).is_ok());
        assert!(!ns.has_device(1));
        assert_eq!(ns.device_count(), 0);
        assert!(!net_ns_owns_device(ns.id().raw(), 1));
        assert!(net_ns_owns_device(0, 1));

        // Remove non-existent fails
        assert!(matches!(
            ns.remove_device(1),
            Err(NetNsError::DeviceNotFound)
        ));

        // Phase I.3: move_device_core ownership exclusivity, seqlock generation
        // monotonicity, revocation, and Drop re-homing back to root.
        let child_a = clone_net_namespace(root.clone()).unwrap();
        let child_b = clone_net_namespace(root.clone()).unwrap();
        let a_id = child_a.id().raw();
        let b_id = child_b.id().raw();

        let (owner0, gen0) = device_ownership_snapshot(0).expect("slot 0 snapshot");
        let (slot1_owner_before, slot1_gen_before) =
            device_ownership_snapshot(1).expect("slot 1 snapshot");
        assert_eq!(owner0, 0);
        assert_eq!(slot1_owner_before, 0);
        assert_eq!(gen0 & 1, 1);
        assert!(device_ownership_matches(0, 0, gen0));
        assert!(device_tx_gate_open(0));
        assert!(device_tx_gate_open(1));

        // Verify the lock-free TX rebind gate blocks TX while held and re-opens cleanly.
        tx_gate_close_device(1);
        assert!(!device_tx_gate_open(1));
        tx_gate_open_device(1);
        assert!(device_tx_gate_open(1));

        // Unregistered / out-of-range device index rejected with DeviceNotFound.
        assert_eq!(
            move_device_core(2, &root, &child_a, 2),
            Err(NetNsError::DeviceNotFound)
        );
        // Same-namespace move rejected with InvalidState.
        assert_eq!(
            move_device_core(0, &root, &root, 2),
            Err(NetNsError::InvalidState)
        );

        // Move device 0: root -> child_a (promotes slot 1 as root's primary NIC,
        // bumping slot 1's generation while gating TX through rebind).
        assert_eq!(move_device_core(0, &root, &child_a, 2), Ok(()));
        assert!(!net_ns_owns_device(0, 0));
        assert!(net_ns_owns_device(a_id, 0));
        let (owner1, gen1) = device_ownership_snapshot(0).expect("slot 0 after move to a");
        let (slot1_owner_after, slot1_gen_after) =
            device_ownership_snapshot(1).expect("slot 1 after root promotion");
        assert_eq!(owner1, a_id);
        assert_eq!(gen1, gen0 + 2);
        assert_eq!(slot1_owner_after, 0);
        assert_eq!(slot1_gen_after, slot1_gen_before + 2);
        assert!(!device_ownership_matches(0, 0, gen0));
        assert!(device_ownership_matches(0, a_id, gen1));
        assert!(!device_ownership_matches(1, 0, slot1_gen_before));
        assert!(device_ownership_matches(1, 0, slot1_gen_after));
        assert!(device_tx_gate_open(0));
        assert!(device_tx_gate_open(1));

        // Root no longer owns device 0; moving from root again fails DeviceNotFound.
        assert_eq!(
            move_device_core(0, &root, &child_b, 2),
            Err(NetNsError::DeviceNotFound)
        );

        // Move device 0: child_a -> child_b.
        assert_eq!(move_device_core(0, &child_a, &child_b, 2), Ok(()));
        assert!(!net_ns_owns_device(a_id, 0));
        assert!(net_ns_owns_device(b_id, 0));
        let (owner2, gen2) = device_ownership_snapshot(0).expect("slot 0 after move to b");
        assert_eq!(owner2, b_id);
        assert_eq!(gen2, gen1 + 2);
        assert!(!device_ownership_matches(0, a_id, gen1));
        assert!(device_ownership_matches(0, b_id, gen2));

        // Drop child_b: device 0 must re-home automatically to root with bumped gen.
        drop(child_b);
        assert!(!net_ns_owns_device(b_id, 0));
        assert!(net_ns_owns_device(0, 0));
        let (owner3, gen3) = device_ownership_snapshot(0).expect("slot 0 after drop b");
        assert_eq!(owner3, 0);
        assert_eq!(gen3, gen2 + 2);
        assert!(!device_ownership_matches(0, b_id, gen2));
        assert!(device_ownership_matches(0, 0, gen3));

        // Phase I.3 (Blocker 3): per-namespace CAP_NET_ADMIN matrix.
        let root_uns = crate::user_namespace::ROOT_USER_NAMESPACE.clone();
        let child_uns_a =
            crate::user_namespace::UserNamespace::new_child(root_uns.clone()).expect("child uns a");
        let child_uns_b =
            crate::user_namespace::UserNamespace::new_child(root_uns.clone()).expect("child uns b");
        let grand_uns_a = crate::user_namespace::UserNamespace::new_child(child_uns_a.clone())
            .expect("grand uns a");
        let netns_ua =
            clone_net_namespace_in_user_ns(root.clone(), child_uns_a.clone()).expect("netns_ua");
        let netns_ub =
            clone_net_namespace_in_user_ns(root.clone(), child_uns_b.clone()).expect("netns_ub");
        let netns_ga = clone_net_namespace_in_user_ns(netns_ua.clone(), grand_uns_a.clone())
            .expect("netns_ga");

        // Root userns admin manages root and all descendant netns.
        assert!(caller_has_net_admin_in(&root_uns, true, &root));
        assert!(caller_has_net_admin_in(&root_uns, true, &netns_ua));
        assert!(caller_has_net_admin_in(&root_uns, true, &netns_ga));
        // Unprivileged caller denied everywhere.
        assert!(!caller_has_net_admin_in(&root_uns, false, &root));
        assert!(!caller_has_net_admin_in(&child_uns_a, false, &netns_ua));
        // Child userns A admin manages own + grandchild netns, NEVER root or sibling B.
        assert!(caller_has_net_admin_in(&child_uns_a, true, &netns_ua));
        assert!(caller_has_net_admin_in(&child_uns_a, true, &netns_ga));
        assert!(!caller_has_net_admin_in(&child_uns_a, true, &root));
        assert!(!caller_has_net_admin_in(&child_uns_a, true, &netns_ub));

        // Initial eth0 configuration path on child namespaces validates through
        // `apply_validated_net_config` and keeps traffic disabled (`net_config == None`) on error.
        let cfg_child = clone_net_namespace(root.clone()).unwrap();
        assert!(!cfg_child.has_physical_eth0());
        assert!(lookup_netns_sysfs_iface(&cfg_child, "eth0")
            .unwrap()
            .is_none());
        assert_eq!(
            cfg_child.configure_eth0_ipv4(net::Ipv4Addr([10, 88, 0, 10]), Some(24)),
            Err(net::RouteError::NotFound)
        );
        assert!(cfg_child.net_config().is_none());

        // Child without a physical NIC reports `eth0_is_up() == false` even
        // though child `eth0_flags` default to UP|RUNNING, and rejects routes
        // targeting a deleted/absent VLAN ifindex with `NotFound`.
        assert!(!cfg_child.has_physical_eth0());
        assert!(!cfg_child.eth0_is_up());
        let deleted_vlan_route = net::Ipv4RouteEntry {
            dst: net::Ipv4Addr([10, 200, 50, 0]),
            prefix_len: 24,
            gateway: None,
            ifindex: net::vlan::VLAN_IFINDEX_MIN + 777,
            metric: 0,
            flags: net::RTF_UP,
        };
        assert_eq!(
            cfg_child.add_v4_route(deleted_vlan_route),
            Err(net::RouteError::NotFound)
        );

        // Strict `set_net_config` preserves concrete gateway requirement.
        let valid_cfg = net::NetConfigSnapshot {
            our_ip: net::Ipv4Addr([10, 88, 0, 10]),
            our_mac: net::EthAddr([0x02, 0xaa, 0xbb, 0xcc, 0xdd, 0x01]),
            gateway_ip: net::Ipv4Addr([10, 88, 0, 1]),
            gateway_mac: net::EthAddr([0x02, 0xaa, 0xbb, 0xcc, 0xdd, 0x02]),
            subnet_prefix_len: 24,
        };
        assert_eq!(cfg_child.set_net_config(valid_cfg), Ok(()));
        assert!(cfg_child.has_physical_eth0());
        assert_eq!(
            lookup_netns_sysfs_iface(&cfg_child, "eth0")
                .unwrap()
                .expect("eth0 sysfs lookup")
                .mac,
            valid_cfg.our_mac.0
        );
        // Reject directed broadcast without corrupting existing config.
        assert!(cfg_child
            .configure_eth0_ipv4(net::Ipv4Addr([10, 88, 0, 255]), Some(24))
            .is_err());
        assert_eq!(
            cfg_child.net_config().unwrap().our_ip,
            net::Ipv4Addr([10, 88, 0, 10])
        );
        // Explicit user-added metric-0 route on IFINDEX_ETH0 is preserved even
        // when its subnet matches a subsequent address assignment and that
        // address is later replaced by a different subnet.
        let explicit_route = net::Ipv4RouteEntry {
            dst: net::Ipv4Addr([192, 0, 2, 0]),
            prefix_len: 24,
            gateway: None,
            ifindex: net::IFINDEX_ETH0,
            metric: 0,
            flags: net::RTF_UP,
        };
        assert_eq!(cfg_child.add_v4_route(explicit_route), Ok(()));
        assert_eq!(
            cfg_child.configure_eth0_ipv4(net::Ipv4Addr([192, 0, 2, 10]), Some(24)),
            Ok(())
        );
        // Exclusive duplicate and non-replace distinct add must both fail
        // without altering the live address.
        assert_eq!(
            cfg_child.configure_eth0_ipv4_checked(
                net::Ipv4Addr([192, 0, 2, 10]),
                Some(24),
                Eth0AddrFlags {
                    excl: true,
                    replace: false,
                },
            ),
            Err(Eth0AddrError::Exists)
        );
        assert_eq!(
            cfg_child.configure_eth0_ipv4_checked(
                net::Ipv4Addr([10, 88, 1, 25]),
                Some(24),
                Eth0AddrFlags {
                    excl: true,
                    replace: false,
                },
            ),
            Err(Eth0AddrError::Exists)
        );
        // Moving to a different subnet leaves gateway unset (0.0.0.0 / 00:..:00)
        // rather than fabricating a gateway IP or copying root's gateway MAC,
        // and preserves the previously explicit 192.0.2.0/24 route.
        assert_eq!(
            cfg_child.configure_eth0_ipv4(net::Ipv4Addr([10, 88, 1, 25]), Some(24)),
            Ok(())
        );
        let child_routes = cfg_child.list_v4_routes().expect("list child routes");
        assert!(
            child_routes
                .as_slice()
                .iter()
                .any(|r| r.dst == net::Ipv4Addr([192, 0, 2, 0])
                    && r.prefix_len == 24
                    && r.ifindex == net::IFINDEX_ETH0),
            "explicit metric-0 eth0 route must be preserved across address updates"
        );
        let updated = cfg_child.net_config().unwrap();
        assert_eq!(updated.our_ip, net::Ipv4Addr([10, 88, 1, 25]));
        assert_eq!(updated.our_mac, valid_cfg.our_mac);
        assert_eq!(updated.subnet_prefix_len, 24);
        assert_eq!(updated.gateway_ip, net::Ipv4Addr::UNSPECIFIED);
        assert_eq!(updated.gateway_mac, net::EthAddr::ZERO);

        // Root joint IP + prefix validation rejects directed broadcasts under
        // the requested prefix and accepts valid mid-subnet hosts.
        let orig_root = net::network_config();
        assert_eq!(
            net::set_root_ipv4_and_prefix(net::Ipv4Addr([10, 0, 2, 127]), 25),
            Err(net::RouteError::InvalidAddress)
        );
        assert_eq!(
            net::set_root_ipv4_and_prefix(net::Ipv4Addr([10, 0, 3, 0]), 23),
            Ok(())
        );
        assert_eq!(
            net::set_root_ipv4_and_prefix(orig_root.our_ip, orig_root.subnet_prefix_len),
            Ok(())
        );
    }

    #[test]
    fn test_max_depth() {
        let mut current = ROOT_NET_NAMESPACE.clone();

        for level in 1..=MAX_NET_NS_LEVEL {
            match clone_net_namespace(current.clone()) {
                Ok(child) => {
                    assert_eq!(child.level(), level);
                    current = child;
                }
                Err(NetNsError::MaxDepthExceeded) => {
                    assert_eq!(level, MAX_NET_NS_LEVEL + 1);
                    break;
                }
                Err(e) => panic!("Unexpected error: {:?}", e),
            }
        }
    }
}
