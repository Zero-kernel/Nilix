//! Basic stateful firewall with priority-ordered match/action rules.
//!
//! # Features
//!
//! - **Match criteria**: src/dst IP (CIDR), src/dst port ranges, protocol, conntrack state
//! - **Actions**: ACCEPT, DROP, REJECT (with ICMP error)
//! - **Priority ordering**: Higher priority rules evaluated first (tie-break by rule ID)
//! - **Conntrack integration**: Stateful filtering based on connection tracking decisions
//! - **Logging**: Per-rule optional logging for debugging and audit
//!
//! # Default Policy
//!
//! The default rule set implements a stateful firewall:
//! 1. DROP packets with Invalid conntrack state (priority 1000)
//! 2. ACCEPT packets with Established/Related state (priority 900)
//! 3. ACCEPT loopback traffic (priority 850), then DROP by default
//!
//! # Security Design
//!
//! - Rules are evaluated in priority order (descending), first match wins
//! - Rule table replacement is atomic via RwLock
//! - Control-plane updates reserve capacity before publishing a new rule
//!
//! # References
//! - Linux netfilter/iptables conceptual model
//! - RFC 5765: Security threats and solutions for connections states

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use spin::RwLock;

use crate::conntrack::CtDecision;
use crate::ipv4::{Ipv4Addr, Ipv4Proto};
use mm::{AdmittedMap, AdmittedVec, HeapClass, NsBudgetLease, NsByteBudget};

// ============================================================================
// Firewall Statistics
// ============================================================================

/// Global firewall statistics.
pub struct FirewallStats {
    /// Packets accepted by firewall rules
    pub packets_accepted: AtomicU64,
    /// Packets dropped by firewall rules
    pub packets_dropped: AtomicU64,
    /// Packets rejected (with ICMP response) by firewall rules
    pub packets_rejected: AtomicU64,
    /// Rule evaluations performed
    pub rule_evaluations: AtomicU64,
    /// Default policy hits (no rule matched)
    pub default_hits: AtomicU64,
}

impl FirewallStats {
    pub const fn new() -> Self {
        Self {
            packets_accepted: AtomicU64::new(0),
            packets_dropped: AtomicU64::new(0),
            packets_rejected: AtomicU64::new(0),
            rule_evaluations: AtomicU64::new(0),
            default_hits: AtomicU64::new(0),
        }
    }

    /// Get a snapshot of current statistics.
    pub fn snapshot(&self) -> FirewallStatsSnapshot {
        FirewallStatsSnapshot {
            packets_accepted: self.packets_accepted.load(AtomicOrdering::Relaxed),
            packets_dropped: self.packets_dropped.load(AtomicOrdering::Relaxed),
            packets_rejected: self.packets_rejected.load(AtomicOrdering::Relaxed),
            rule_evaluations: self.rule_evaluations.load(AtomicOrdering::Relaxed),
            default_hits: self.default_hits.load(AtomicOrdering::Relaxed),
        }
    }
}

/// Snapshot of firewall statistics.
#[derive(Debug, Clone, Copy)]
pub struct FirewallStatsSnapshot {
    pub packets_accepted: u64,
    pub packets_dropped: u64,
    pub packets_rejected: u64,
    pub rule_evaluations: u64,
    pub default_hits: u64,
}

// ============================================================================
// Action Types
// ============================================================================

/// Action taken when a firewall rule matches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirewallAction {
    /// Allow the packet to proceed
    Accept,
    /// Silently discard the packet
    Drop,
    /// Discard the packet and send an ICMP error response
    Reject {
        /// ICMP destination unreachable code to send
        icmp_code: u8,
    },
}

// Default to Drop (fail-closed). The previous Accept default was
// a footgun: FirewallRuleBuilder::new() would silently create ACCEPT-all rules
// if the caller forgot to call .action(). Drop-by-default ensures any
// accidental omission is safe.
impl Default for FirewallAction {
    fn default() -> Self {
        Self::Drop
    }
}

// ============================================================================
// Match Criteria Types
// ============================================================================

/// Inclusive port range matcher.
///
/// Matches ports in the range [start, end] inclusive.
#[derive(Debug, Clone, Copy)]
pub struct PortRange {
    pub start: u16,
    pub end: u16,
}

impl PortRange {
    /// Create a new port range.
    pub const fn new(start: u16, end: u16) -> Self {
        Self { start, end }
    }

    /// Create a range matching a single port.
    pub const fn single(port: u16) -> Self {
        Self {
            start: port,
            end: port,
        }
    }

    /// Create a range matching all ports.
    pub const fn any() -> Self {
        Self {
            start: 0,
            end: 65535,
        }
    }

    /// Check if a port falls within this range.
    #[inline]
    pub fn matches(&self, port: u16) -> bool {
        port >= self.start && port <= self.end
    }
}

impl From<u16> for PortRange {
    fn from(port: u16) -> Self {
        Self::single(port)
    }
}

/// CIDR-style IPv4 address matcher.
///
/// Matches addresses that share the same prefix bits.
#[derive(Debug, Clone, Copy)]
pub struct IpCidrMatch {
    /// Network address
    pub addr: Ipv4Addr,
    /// Prefix length (0-32)
    pub prefix_len: u8,
}

impl IpCidrMatch {
    /// Create a new CIDR matcher.
    pub const fn new(addr: Ipv4Addr, prefix_len: u8) -> Self {
        Self { addr, prefix_len }
    }

    /// Create a matcher for a single host (/32).
    pub const fn host(addr: Ipv4Addr) -> Self {
        Self {
            addr,
            prefix_len: 32,
        }
    }

    /// Create a matcher that matches any address (/0).
    pub const fn any() -> Self {
        Self {
            addr: Ipv4Addr([0, 0, 0, 0]),
            prefix_len: 0,
        }
    }

    /// Check if an IP address matches this CIDR.
    #[inline]
    pub fn matches(&self, ip: Ipv4Addr) -> bool {
        let prefix = self.prefix_len.min(32);
        if prefix == 0 {
            return true;
        }
        let mask = u32::MAX << (32 - prefix);
        (ipv4_to_u32(self.addr) & mask) == (ipv4_to_u32(ip) & mask)
    }
}

/// Bitmask for conntrack state matching.
///
/// Multiple states can be combined to match any of them.
#[derive(Debug, Clone, Copy)]
pub struct CtStateMask(u8);

impl CtStateMask {
    /// Match any connection state
    pub const ANY: Self = Self(0x0f);
    /// Match only NEW connections
    pub const NEW: Self = Self(0x01);
    /// Match only ESTABLISHED connections
    pub const ESTABLISHED: Self = Self(0x02);
    /// Match only RELATED connections
    pub const RELATED: Self = Self(0x04);
    /// Match only INVALID packets
    pub const INVALID: Self = Self(0x08);

    /// Create a state mask from a slice of states.
    pub fn from_states(states: &[CtDecision]) -> Self {
        let mut bits = 0u8;
        for state in states {
            bits |= Self::bit_for_state(*state);
        }
        Self(bits)
    }

    /// Combine two state masks (OR operation).
    pub const fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    fn bit_for_state(state: CtDecision) -> u8 {
        match state {
            CtDecision::New => Self::NEW.0,
            CtDecision::Established => Self::ESTABLISHED.0,
            CtDecision::Related => Self::RELATED.0,
            CtDecision::Invalid => Self::INVALID.0,
        }
    }

    /// Check if a conntrack decision matches this mask.
    #[inline]
    pub fn matches(self, state: Option<CtDecision>) -> bool {
        match state {
            Some(s) => self.0 & Self::bit_for_state(s) != 0,
            // If no conntrack state, only match if mask is ANY
            None => self.0 == Self::ANY.0,
        }
    }
}

// ============================================================================
// Firewall Rule
// ============================================================================

/// A firewall rule with match criteria and action.
///
/// Rules are evaluated in priority order (descending). The first matching
/// rule determines the packet's fate. If no rule matches, the default
/// action is applied.
#[derive(Debug, Clone)]
pub struct FirewallRule {
    /// Unique rule identifier for logging
    pub id: u32,
    /// Rule priority (higher = evaluated first)
    pub priority: i32,
    /// Source IP CIDR (None = any)
    pub src_ip: Option<IpCidrMatch>,
    /// Destination IP CIDR (None = any)
    pub dst_ip: Option<IpCidrMatch>,
    /// Source port range (None = any, only for TCP/UDP)
    pub src_port: Option<PortRange>,
    /// Destination port range (None = any, only for TCP/UDP)
    pub dst_port: Option<PortRange>,
    /// IP protocol (None = any)
    pub proto: Option<Ipv4Proto>,
    /// Conntrack state mask
    pub ct_state: CtStateMask,
    /// Loopback interface match (None = any, Some(true) = lo only, Some(false) = non-lo only)
    pub loopback: Option<bool>,
    /// Action to take on match
    pub action: FirewallAction,
    /// Whether to log when this rule matches
    pub log: bool,
}

impl FirewallRule {
    /// Create a builder for constructing rules.
    pub fn builder(id: u32) -> FirewallRuleBuilder {
        FirewallRuleBuilder::new(id)
    }

    /// Check if this rule matches a packet.
    #[inline]
    fn matches(&self, packet: &FirewallPacket) -> bool {
        match_field_ip(self.src_ip, packet.src_ip)
            && match_field_ip(self.dst_ip, packet.dst_ip)
            && match_field_port(self.src_port, packet.src_port)
            && match_field_port(self.dst_port, packet.dst_port)
            && match_field_proto(self.proto, packet.proto)
            && self.ct_state.matches(packet.ct_state)
            && match_field_bool(self.loopback, packet.is_loopback)
    }
}

/// Builder for constructing firewall rules.
pub struct FirewallRuleBuilder {
    rule: FirewallRule,
}

impl FirewallRuleBuilder {
    pub fn new(id: u32) -> Self {
        Self {
            rule: FirewallRule {
                id,
                priority: 0,
                src_ip: None,
                dst_ip: None,
                src_port: None,
                dst_port: None,
                proto: None,
                ct_state: CtStateMask::ANY,
                loopback: None,
                // Use default() (Drop) instead of Accept.
                action: FirewallAction::default(),
                log: false,
            },
        }
    }

    pub fn priority(mut self, priority: i32) -> Self {
        self.rule.priority = priority;
        self
    }

    pub fn src_ip(mut self, cidr: IpCidrMatch) -> Self {
        self.rule.src_ip = Some(cidr);
        self
    }

    pub fn dst_ip(mut self, cidr: IpCidrMatch) -> Self {
        self.rule.dst_ip = Some(cidr);
        self
    }

    pub fn src_port(mut self, range: PortRange) -> Self {
        self.rule.src_port = Some(range);
        self
    }

    pub fn dst_port(mut self, range: PortRange) -> Self {
        self.rule.dst_port = Some(range);
        self
    }

    pub fn proto(mut self, proto: Ipv4Proto) -> Self {
        self.rule.proto = Some(proto);
        self
    }

    pub fn ct_state(mut self, mask: CtStateMask) -> Self {
        self.rule.ct_state = mask;
        self
    }

    pub fn loopback(mut self, is_loopback: bool) -> Self {
        self.rule.loopback = Some(is_loopback);
        self
    }

    pub fn action(mut self, action: FirewallAction) -> Self {
        self.rule.action = action;
        self
    }

    pub fn log(mut self, log: bool) -> Self {
        self.rule.log = log;
        self
    }

    pub fn build(self) -> FirewallRule {
        self.rule
    }
}

// ============================================================================
// Packet Metadata
// ============================================================================

/// Packet metadata presented to the firewall for evaluation.
#[derive(Debug, Clone, Copy)]
pub struct FirewallPacket {
    /// Network namespace ID for per-namespace rule isolation.
    pub net_ns_id: u64,
    pub src_ip: Ipv4Addr,
    pub dst_ip: Ipv4Addr,
    pub proto: Ipv4Proto,
    pub src_port: Option<u16>,
    pub dst_port: Option<u16>,
    pub ct_state: Option<CtDecision>,
    /// True iff this packet is traversing the per-namespace loopback (`lo`) path.
    /// External NIC (`eth0`) frames always set this to `false`.
    pub is_loopback: bool,
}

// ============================================================================
// Firewall Verdict
// ============================================================================

/// Result of firewall rule evaluation.
#[derive(Debug, Clone, Copy)]
pub struct FirewallVerdict {
    /// Action to take
    pub action: FirewallAction,
    /// ID of the matching rule (None if default policy)
    pub rule_id: Option<u32>,
    /// Whether to log this verdict
    pub log: bool,
}

// ============================================================================
// Firewall Table
// ============================================================================

/// Maximum rules in one firewall table.
///
/// [`FirewallTable::evaluate`] walks the rule vector linearly for every packet
/// on the RX path, under the table's read lock, so the rule count bounds
/// per-packet work. The shared class and namespace budgets can reject growth
/// before this logical limit.
pub const MAX_FIREWALL_RULES: usize = 4096;

/// Firewall table administration errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirewallError {
    /// The rule vector exceeds [`MAX_FIREWALL_RULES`].
    TooManyRules,
    /// Heap admission or the namespace configuration budget rejected the backing.
    OutOfMemory,
}

/// Errors returned by the userspace firewall control plane (`/proc/net/firewall`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirewallControlError {
    /// Caller lacks `CAP_NET_ADMIN` / host-root privilege.
    PermissionDenied,
    /// Malformed command syntax or out-of-range port.
    InvalidCommand,
    /// Rule table is at [`MAX_FIREWALL_RULES`].
    TooManyRules,
    /// Kernel heap allocation or admission failed.
    OutOfMemory,
}

/// First rule ID reserved for administrator-installed control-plane rules.
/// Default boot rules (`1..=3`) are strictly `< USER_FIREWALL_RULE_ID_BASE` and
/// cannot be removed by `reset` or `deny`.
const USER_FIREWALL_RULE_ID_BASE: u32 = 100;

/// Priority for administrator-installed port/protocol rules.
/// Strictly below `INVALID -> DROP` (1000), `ESTABLISHED|RELATED -> ACCEPT` (900),
/// and `loopback -> ACCEPT` (850), so `INVALID` packets always drop first.
const USER_FIREWALL_RULE_PRIORITY: i32 = 800;

/// Maximum byte length rendered by [`FirewallTable::format_rules`].
const MAX_FIREWALL_FORMAT_BYTES: usize = 16 * 1024;

/// Keep the namespace lease and admitted backing under one lock. Field order
/// releases the backing before its lease, including on atomic replacement.
struct FirewallRules {
    entries: AdmittedVec<FirewallRule>,
    lease: Option<NsBudgetLease>,
}

impl FirewallRules {
    fn lease_for(
        budget: Option<&Arc<NsByteBudget>>,
        capacity: usize,
    ) -> Result<Option<NsBudgetLease>, FirewallError> {
        let Some(budget) = budget else {
            return Ok(None);
        };
        let bytes = mm::vec_charge_bytes::<FirewallRule>(capacity)
            .map_err(|_| FirewallError::OutOfMemory)?;
        budget
            .try_lease(bytes)
            .map(Some)
            .map_err(|_| FirewallError::OutOfMemory)
    }

    fn adopt(
        rules: Vec<FirewallRule>,
        budget: Option<&Arc<NsByteBudget>>,
        unowned: bool,
    ) -> Result<Self, FirewallError> {
        FirewallTable::check_rule_count(&rules)?;
        let mut entries = if unowned {
            AdmittedVec::try_adopt_unowned(rules, HeapClass::NetnsConfig)
        } else {
            AdmittedVec::try_adopt(rules, HeapClass::NetnsConfig)
        }
        .map_err(|_| FirewallError::OutOfMemory)?;
        let lease = Self::lease_for(budget, entries.capacity())?;
        FirewallTable::sort_rules(&mut entries);
        Ok(Self { entries, lease })
    }

    fn try_push(
        &mut self,
        rule: FirewallRule,
        budget: Option<&Arc<NsByteBudget>>,
        unowned: bool,
    ) -> Result<(), FirewallControlError> {
        let prepared = if unowned {
            self.entries.prepare_capacity_unowned(1)
        } else {
            self.entries.prepare_capacity_for(1)
        }
        .map_err(|_| FirewallControlError::OutOfMemory)?;
        if let Some(prepared) = prepared {
            // Charge the actual new capacity while the old one is still live.
            // A refused lease drops the detached reservation without publication.
            let lease = Self::lease_for(budget, prepared.capacity())
                .map_err(|_| FirewallControlError::OutOfMemory)?;
            self.entries
                .install_prepared(prepared)
                .map_err(|_| FirewallControlError::OutOfMemory)?;
            self.lease = lease;
        }
        self.entries
            .push_reserved(rule)
            .map_err(|_| FirewallControlError::OutOfMemory)?;
        FirewallTable::sort_rules(&mut self.entries);
        Ok(())
    }

    fn retain(&mut self, keep: impl FnMut(&FirewallRule) -> bool) {
        self.entries.retain(keep);
        if self.entries.is_empty() {
            self.lease = None;
        }
    }
}

/// Thread-safe container for firewall rules with atomic replacement support.
pub struct FirewallTable {
    rules: RwLock<FirewallRules>,
    // Standalone tables have no namespace. Registered tables always share
    // their namespace's config budget with its ARP cache.
    budget: Option<Arc<NsByteBudget>>,
    /// Permanent root-namespace (`ns_id == 0`) tables keep all initial and
    /// subsequent rule allocations unowned so admin updates never pin a
    /// caller's personal `HeapOwner` / UID quota forever.
    unowned: bool,
    default_action: FirewallAction,
    stats: FirewallStats,
}

impl FirewallTable {
    /// Admit the backing of a standalone table before publishing its rules.
    pub fn new_with_rules(
        default_action: FirewallAction,
        rules: Vec<FirewallRule>,
    ) -> Result<Self, FirewallError> {
        Ok(Self {
            rules: RwLock::new(FirewallRules::adopt(rules, None, false)?),
            budget: None,
            unowned: false,
            default_action,
            stats: FirewallStats::new(),
        })
    }

    fn for_namespace(budget: Arc<NsByteBudget>, unowned: bool) -> Option<Self> {
        let defaults = default_rules();
        let entries = if unowned {
            let mut v = AdmittedVec::new(HeapClass::NetnsConfig);
            v.try_reserve_exact_unowned(defaults.len()).ok()?;
            for rule in defaults {
                v.push_reserved(rule).ok()?;
            }
            v
        } else {
            AdmittedVec::try_copy_from_slice(HeapClass::NetnsConfig, &defaults).ok()?
        };
        let lease = FirewallRules::lease_for(Some(&budget), entries.capacity()).ok()?;
        Some(Self {
            rules: RwLock::new(FirewallRules { entries, lease }),
            budget: Some(budget),
            unowned,
            default_action: FirewallAction::Drop,
            stats: FirewallStats::new(),
        })
    }

    /// Admit and sort the replacement before taking the write lock. Any
    /// failure leaves the current policy and both of its charges intact.
    pub fn replace_rules(&self, rules: Vec<FirewallRule>) -> Result<(), FirewallError> {
        let replacement = FirewallRules::adopt(rules, self.budget.as_ref(), self.unowned)?;
        let retired = core::mem::replace(&mut *self.rules.write(), replacement);
        drop(retired);
        Ok(())
    }

    #[inline]
    fn check_rule_count(rules: &[FirewallRule]) -> Result<(), FirewallError> {
        if rules.len() > MAX_FIREWALL_RULES {
            Err(FirewallError::TooManyRules)
        } else {
            Ok(())
        }
    }

    /// Get the number of rules.
    pub fn rule_count(&self) -> usize {
        self.rules.read().entries.len()
    }

    /// Get firewall statistics.
    pub fn stats(&self) -> FirewallStatsSnapshot {
        self.stats.snapshot()
    }

    /// Remove administrator-installed rules in place. This also works when
    /// there is no budget left for a replacement buffer.
    pub fn reset_user_rules(&self) {
        self.rules
            .write()
            .retain(|r| r.id < USER_FIREWALL_RULE_ID_BASE);
    }

    /// Apply a single bounded control-plane command from `/proc/net/firewall`.
    ///
    /// Supported commands (ASCII, trimmed of leading/trailing whitespace):
    /// - `allow tcp dport <1..=65535>`
    /// - `allow udp dport <1..=65535>`
    /// - `allow icmp`
    /// - `reject tcp dport <1..=65535>`
    /// - `deny tcp dport <1..=65535>` (removes matching user-installed rule)
    /// - `deny udp dport <1..=65535>` (removes matching user-installed rule)
    /// - `deny icmp` (removes matching user-installed rule)
    /// - `reset` (removes all user-installed rules, restoring R94-12 default-deny)
    pub fn apply_control_command(&self, cmd: &str) -> Result<(), FirewallControlError> {
        let mut parts = cmd.split_ascii_whitespace();
        let verb = parts.next().ok_or(FirewallControlError::InvalidCommand)?;

        if verb == "reset" {
            if parts.next().is_some() {
                return Err(FirewallControlError::InvalidCommand);
            }
            self.reset_user_rules();
            return Ok(());
        }

        let proto_tok = parts.next().ok_or(FirewallControlError::InvalidCommand)?;
        let (proto, dport): (Ipv4Proto, Option<u16>) = match proto_tok {
            "icmp" | "igmp" => {
                if parts.next().is_some() {
                    return Err(FirewallControlError::InvalidCommand);
                }
                if verb == "reject" {
                    return Err(FirewallControlError::InvalidCommand);
                }
                let p = if proto_tok == "icmp" {
                    Ipv4Proto::Icmp
                } else {
                    Ipv4Proto::Igmp
                };
                (p, None)
            }
            "tcp" | "udp" => {
                let field = parts.next().ok_or(FirewallControlError::InvalidCommand)?;
                if field != "dport" {
                    return Err(FirewallControlError::InvalidCommand);
                }
                let port_str = parts.next().ok_or(FirewallControlError::InvalidCommand)?;
                if parts.next().is_some() {
                    return Err(FirewallControlError::InvalidCommand);
                }
                let port: u16 = port_str
                    .parse()
                    .map_err(|_| FirewallControlError::InvalidCommand)?;
                if port == 0 {
                    return Err(FirewallControlError::InvalidCommand);
                }
                if verb == "reject" && proto_tok != "tcp" {
                    return Err(FirewallControlError::InvalidCommand);
                }
                let p = if proto_tok == "tcp" {
                    Ipv4Proto::Tcp
                } else {
                    Ipv4Proto::Udp
                };
                (p, Some(port))
            }
            _ => return Err(FirewallControlError::InvalidCommand),
        };

        let target_action = match verb {
            "allow" => Some(FirewallAction::Accept),
            "reject" => Some(FirewallAction::Reject { icmp_code: 3 }),
            "deny" => None,
            _ => return Err(FirewallControlError::InvalidCommand),
        };

        let mut rules = self.rules.write();
        let matches_target = |r: &FirewallRule| -> bool {
            r.id >= USER_FIREWALL_RULE_ID_BASE
                && r.proto == Some(proto)
                && r.src_ip.is_none()
                && r.dst_ip.is_none()
                && r.src_port.is_none()
                && r.loopback.is_none()
                && match (r.dst_port, dport) {
                    (Some(range), Some(p)) => range.start == p && range.end == p,
                    (None, None) => true,
                    _ => false,
                }
        };

        let Some(action) = target_action else {
            rules.retain(|r| !matches_target(r));
            return Ok(());
        };

        // Update in-place if a user rule for this exact (proto, dport) already exists.
        if let Some(existing) = rules.entries.iter_mut().find(|r| matches_target(r)) {
            existing.action = action;
            return Ok(());
        }

        if rules.entries.len() >= MAX_FIREWALL_RULES {
            return Err(FirewallControlError::TooManyRules);
        }
        let next_id = rules
            .entries
            .iter()
            .map(|r| r.id)
            .max()
            .unwrap_or(0)
            .max(USER_FIREWALL_RULE_ID_BASE - 1)
            .checked_add(1)
            .ok_or(FirewallControlError::TooManyRules)?;

        let mut builder = FirewallRule::builder(next_id)
            .priority(USER_FIREWALL_RULE_PRIORITY)
            .proto(proto)
            .action(action)
            .log(false);
        if let Some(port) = dport {
            builder = builder.dst_port(PortRange::single(port));
        }

        rules.try_push(builder.build(), self.budget.as_ref(), self.unowned)
    }

    /// Format the current rule table for `/proc/net/firewall` (fallible & bounded).
    pub fn format_rules(&self) -> Result<alloc::string::String, FirewallControlError> {
        use core::fmt::Write;
        let rules = &self.rules.read().entries;
        let mut out = alloc::string::String::new();
        let reserve =
            (rules.len().saturating_mul(64).saturating_add(64)).min(MAX_FIREWALL_FORMAT_BYTES);
        out.try_reserve(reserve)
            .map_err(|_| FirewallControlError::OutOfMemory)?;

        let policy = match self.default_action {
            FirewallAction::Accept => "accept",
            FirewallAction::Drop => "drop",
            FirewallAction::Reject { .. } => "reject",
        };
        let _ = writeln!(out, "policy={}", policy);

        for rule in rules.iter() {
            let mut line = alloc::string::String::new();
            line.try_reserve(96)
                .map_err(|_| FirewallControlError::OutOfMemory)?;
            let action = match rule.action {
                FirewallAction::Accept => "accept",
                FirewallAction::Drop => "drop",
                FirewallAction::Reject { .. } => "reject",
            };
            let _ = write!(
                line,
                "id={} prio={} action={}",
                rule.id, rule.priority, action
            );
            if let Some(proto) = rule.proto {
                let p = match proto {
                    Ipv4Proto::Tcp => "tcp",
                    Ipv4Proto::Udp => "udp",
                    Ipv4Proto::Icmp => "icmp",
                    Ipv4Proto::Igmp => "igmp",
                };
                let _ = write!(line, " proto={}", p);
            }
            if let Some(port) = rule.dst_port {
                if port.start == port.end {
                    let _ = write!(line, " dport={}", port.start);
                } else {
                    let _ = write!(line, " dport={}-{}", port.start, port.end);
                }
            }
            if let Some(lo) = rule.loopback {
                let _ = write!(line, " loopback={}", if lo { 1 } else { 0 });
            }
            let _ = writeln!(line);
            if out.len().saturating_add(line.len()) > MAX_FIREWALL_FORMAT_BYTES {
                break;
            }
            out.try_reserve(line.len())
                .map_err(|_| FirewallControlError::OutOfMemory)?;
            out.push_str(&line);
        }
        Ok(out)
    }

    /// Evaluate a packet against the rule table.
    pub fn evaluate(&self, packet: &FirewallPacket) -> FirewallVerdict {
        let rules = &self.rules.read().entries;
        // Batch rule evaluation counter to reduce atomic operations
        // Instead of one atomic per rule, we count locally and do one atomic per packet
        let mut evals: u64 = 0;

        for rule in rules.iter() {
            evals += 1;
            if rule.matches(packet) {
                // Update stats atomically (once per packet)
                self.stats
                    .rule_evaluations
                    .fetch_add(evals, AtomicOrdering::Relaxed);
                match rule.action {
                    FirewallAction::Accept => {
                        self.stats
                            .packets_accepted
                            .fetch_add(1, AtomicOrdering::Relaxed);
                    }
                    FirewallAction::Drop => {
                        self.stats
                            .packets_dropped
                            .fetch_add(1, AtomicOrdering::Relaxed);
                    }
                    FirewallAction::Reject { .. } => {
                        self.stats
                            .packets_rejected
                            .fetch_add(1, AtomicOrdering::Relaxed);
                    }
                }

                return FirewallVerdict {
                    action: rule.action,
                    rule_id: Some(rule.id),
                    log: rule.log,
                };
            }
        }

        // No rule matched, use default action
        // Update rule evaluations count for default path
        self.stats
            .rule_evaluations
            .fetch_add(evals, AtomicOrdering::Relaxed);
        self.stats
            .default_hits
            .fetch_add(1, AtomicOrdering::Relaxed);
        match self.default_action {
            FirewallAction::Accept => {
                self.stats
                    .packets_accepted
                    .fetch_add(1, AtomicOrdering::Relaxed);
            }
            FirewallAction::Drop => {
                self.stats
                    .packets_dropped
                    .fetch_add(1, AtomicOrdering::Relaxed);
            }
            FirewallAction::Reject { .. } => {
                self.stats
                    .packets_rejected
                    .fetch_add(1, AtomicOrdering::Relaxed);
            }
        }

        FirewallVerdict {
            action: self.default_action,
            rule_id: None,
            log: false,
        }
    }

    /// Sort rules by priority (descending), then by ID (ascending).
    fn sort_rules(rules: &mut [FirewallRule]) {
        rules.sort_unstable_by(|a, b| b.priority.cmp(&a.priority).then_with(|| a.id.cmp(&b.id)));
    }
}

// ============================================================================
// Match Helper Functions
// ============================================================================

#[inline]
fn match_field_ip(rule: Option<IpCidrMatch>, value: Ipv4Addr) -> bool {
    match rule {
        Some(cidr) => cidr.matches(value),
        None => true,
    }
}

#[inline]
fn match_field_port(rule: Option<PortRange>, value: Option<u16>) -> bool {
    match (rule, value) {
        (Some(range), Some(port)) => range.matches(port),
        (Some(_), None) => false, // Rule requires port but packet has none
        (None, _) => true,        // No port requirement
    }
}

#[inline]
fn match_field_proto(rule: Option<Ipv4Proto>, value: Ipv4Proto) -> bool {
    match rule {
        Some(p) => p == value,
        None => true,
    }
}

#[inline]
fn match_field_bool(rule: Option<bool>, value: bool) -> bool {
    match rule {
        Some(expected) => expected == value,
        None => true,
    }
}

#[inline]
fn ipv4_to_u32(addr: Ipv4Addr) -> u32 {
    u32::from_be_bytes(addr.0)
}

// ============================================================================
// Default Rules
// ============================================================================

/// Create the default stateful firewall rule set.
///
/// # R94-12 FIX: Default Deny Policy
///
/// The firewall uses a "default deny" (DROP) policy for external interfaces:
/// - INVALID packets are dropped (conntrack detected invalid state, prio 1000)
/// - ESTABLISHED/RELATED packets are accepted (replies to existing connections, prio 900)
/// - Loopback (`lo`) traffic is accepted by default (N2.8, prio 850, below INVALID DROP;
///   only matches packets tagged `is_loopback == true` by the loopback path, never `eth0`)
/// - All other external traffic is dropped by default
///
/// Administrators may replace the rule table atomically (including denying `lo`).
fn default_rules() -> [FirewallRule; 3] {
    [
        // Rule 1: Drop INVALID packets (high priority)
        FirewallRule::builder(1)
            .priority(1000)
            .ct_state(CtStateMask::INVALID)
            .action(FirewallAction::Drop)
            .log(true)
            .build(),
        // Rule 2: Accept ESTABLISHED and RELATED packets
        FirewallRule::builder(2)
            .priority(900)
            .ct_state(CtStateMask::ESTABLISHED.or(CtStateMask::RELATED))
            .action(FirewallAction::Accept)
            .log(false)
            .build(),
        // Rule 3: Accept loopback (lo) traffic by default.
        // Below INVALID DROP (1000); external NIC (eth0) frames always set
        // `is_loopback = false`, preserving default-DROP on external wire.
        FirewallRule::builder(3)
            .priority(850)
            .loopback(true)
            .action(FirewallAction::Accept)
            .log(false)
            .build(),
    ]
}

// ============================================================================
// Per-Namespace Instances
// ============================================================================

/// The registry and each table's Arc allocation are configuration memory.
pub type FirewallTableRef = Arc<FirewallTable, mm::AdmittedArcAllocator>;

static FIREWALL_TABLES: RwLock<AdmittedMap<u64, FirewallTableRef>> =
    RwLock::new(AdmittedMap::new(HeapClass::NetnsConfig));

/// Register a default-deny firewall with the namespace's shared config budget
/// before making that namespace visible to the packet path.
pub fn firewall_create_ns(ns_id: u64, budget: Arc<NsByteBudget>) -> Option<FirewallTableRef> {
    {
        let guard = FIREWALL_TABLES.read();
        if let Some(table) = guard.get(&ns_id) {
            return Some(Arc::clone(table));
        }
    }

    let mut guard = FIREWALL_TABLES.write();
    if let Some(table) = guard.get(&ns_id) {
        return Some(Arc::clone(table));
    }

    // The root namespace (ns_id == 0) is permanent kernel state and may be
    // initialized lazily on the first packet from an arbitrary unprivileged
    // user task. Allocate its table and default rules unowned so it never
    // permanently pins the first caller's per-owner quota or fails closed when
    // that caller's personal quota is exhausted.
    let unowned = ns_id == 0;
    let table = FirewallTable::for_namespace(budget, unowned)?;
    let alloc = if unowned {
        mm::AdmittedArcAllocator::new_unowned(HeapClass::NetnsConfig)
    } else {
        mm::AdmittedArcAllocator::new(HeapClass::NetnsConfig)
    };
    let table = Arc::try_new_in(table, alloc).ok()?;
    guard.try_insert_unowned(ns_id, Arc::clone(&table)).ok()?;
    Some(table)
}

/// Look up the firewall table for a specific network namespace.
///
/// The root namespace (`ns_id == 0`) is lazily initialized on first use. Every
/// non-root namespace MUST be created eagerly by [`firewall_create_ns`] when
/// the `NetNamespace` is constructed; unknown or already-torn-down non-root
/// namespace IDs fail closed (`None`) without re-inserting into `FIREWALL_TABLES`
/// (#457 `net-filter-l2l3-12`).
///
/// The Arc is cloned so callers can evaluate rules without holding the global
/// map lock, avoiding contention in the packet processing hot path.
pub fn try_firewall_table_for_ns(ns_id: u64) -> Option<FirewallTableRef> {
    // Fast path: read lock for existing entry
    {
        let guard = FIREWALL_TABLES.read();
        if let Some(table) = guard.get(&ns_id) {
            return Some(Arc::clone(table));
        }
    }

    if ns_id != 0 {
        return None;
    }

    firewall_create_ns(0, crate::try_root_netns_config_budget()?)
}

/// Hosted fixtures use synthetic namespaces without a kernel-core owner.
#[cfg(test)]
pub fn firewall_table_for_ns(ns_id: u64) -> FirewallTableRef {
    if ns_id == 0 {
        return try_firewall_table_for_ns(0).expect("root firewall");
    }
    let budget = Arc::new(NsByteBudget::new(crate::runtime_netns_config_budget_bytes()));
    firewall_create_ns(ns_id, budget).expect("test namespace firewall")
}

/// The pristine R94-12 default-deny rule set
/// (INVALID-drop + ESTABLISHED/RELATED-accept; the DROP default policy applies
/// to everything else). For tests and administrative restore after a scoped
/// rule change — pair every root-table `replace_rules` with a restore to this
/// set.
pub fn firewall_default_rules() -> Vec<FirewallRule> {
    default_rules().into()
}

/// Remove the firewall table for a destroyed namespace.
///
/// Must be called when a network namespace is destroyed to prevent unbounded
/// growth of `FIREWALL_TABLES`. Namespace IDs are monotonically allocated,
/// so without cleanup the map would grow proportionally to cumulative namespace
/// create/destroy events, not just concurrent namespaces.
///
/// Safe to call for non-existent or already-removed namespace IDs (no-op).
pub fn firewall_remove_ns(ns_id: u64) {
    // Never remove the root namespace (namespace 0).
    if ns_id == 0 {
        return;
    }
    let mut guard = FIREWALL_TABLES.write();
    guard.remove(&ns_id);
}

// ============================================================================
// Logging
// ============================================================================

/// Simple log rate limiter for firewall (100 logs/sec burst).
///
/// Rate limit firewall logs to prevent console flooding
/// from invalid traffic or DoS attempts.
///
/// Use CAS loop for atomic token decrement to prevent race condition
/// where multiple threads can simultaneously pass the `current > 0` check and
/// underflow the counter to u64::MAX, effectively disabling rate limiting.
static FW_LOG_TOKENS: AtomicU64 = AtomicU64::new(100);
static FW_LOG_WINDOW_START: AtomicU64 = AtomicU64::new(0);

/// Check if we can log (simple token bucket, 100/sec).
///
/// Uses atomic compare-and-swap to safely decrement tokens.
/// This prevents race conditions where multiple threads could consume
/// the "last" token simultaneously, causing counter underflow.
fn can_log(now_ms: u64) -> bool {
    const LOG_RATE_LIMIT: u64 = 100;
    const LOG_RATE_WINDOW_MS: u64 = 1000;

    // Use compare_exchange instead of store() for window reset.
    // On SMP, two CPUs can both observe an expired window and both call store(),
    // causing a double-refill that admits up to 2x the intended rate. CAS ensures
    // only one CPU wins the reset; the loser harmlessly proceeds with existing tokens.
    let window_start = FW_LOG_WINDOW_START.load(AtomicOrdering::Relaxed);
    if now_ms.saturating_sub(window_start) >= LOG_RATE_WINDOW_MS {
        if FW_LOG_WINDOW_START
            .compare_exchange(
                window_start,
                now_ms,
                AtomicOrdering::Relaxed,
                AtomicOrdering::Relaxed,
            )
            .is_ok()
        {
            FW_LOG_TOKENS.store(LOG_RATE_LIMIT, AtomicOrdering::Relaxed);
        }
    }

    // Use fetch_update with CAS loop to atomically check and decrement.
    // This ensures only one thread can consume each token, preventing underflow.
    // If current is 0, the closure returns None and fetch_update returns Err,
    // indicating no token was available.
    FW_LOG_TOKENS
        .fetch_update(
            AtomicOrdering::Relaxed,
            AtomicOrdering::Relaxed,
            |current| {
                if current > 0 {
                    Some(current - 1)
                } else {
                    None
                }
            },
        )
        .is_ok()
}

/// Log a firewall match (only if verdict.log is true and not rate limited).
///
/// # Arguments
/// * `verdict` - Firewall verdict containing log flag
/// * `packet` - Packet metadata
/// * `now_ms` - Current timestamp for rate limiting
pub fn log_match(verdict: &FirewallVerdict, packet: &FirewallPacket, now_ms: u64) {
    if !verdict.log {
        return;
    }

    // Rate limit firewall logs
    if !can_log(now_ms) {
        return;
    }

    kprintln!(
        "[fw] rule={:?} action={:?} proto={:?} {:?}:{:?} -> {:?}:{:?} ct_state={:?}",
        verdict.rule_id,
        verdict.action,
        packet.proto,
        packet.src_ip,
        packet.src_port,
        packet.dst_ip,
        packet.dst_port,
        packet.ct_state
    );
}

// ============================================================================
// Tests (compile-time only)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cidr_match() {
        let cidr = IpCidrMatch::new(Ipv4Addr([192, 168, 1, 0]), 24);
        assert!(cidr.matches(Ipv4Addr([192, 168, 1, 1])));
        assert!(cidr.matches(Ipv4Addr([192, 168, 1, 255])));
        assert!(!cidr.matches(Ipv4Addr([192, 168, 2, 1])));
    }

    #[test]
    fn test_port_range() {
        let range = PortRange::new(80, 443);
        assert!(range.matches(80));
        assert!(range.matches(443));
        assert!(range.matches(200));
        assert!(!range.matches(79));
        assert!(!range.matches(444));
    }

    #[test]
    fn firewall_admission_and_priority_order_hold_at_namespace_limit() {
        let ns = 916_101;
        let owner = crate::TestHeapOwner::enter(ns as u32);
        let initial = mm::vec_charge_bytes::<FirewallRule>(3).unwrap();
        let full = mm::vec_charge_bytes::<FirewallRule>(256).unwrap();
        let too_small = Arc::new(NsByteBudget::new(initial - 1));
        assert!(firewall_create_ns(ns, too_small.clone()).is_none());
        assert!(try_firewall_table_for_ns(ns).is_none());
        assert_eq!(too_small.snapshot().used_bytes, 0);
        owner.assert_bytes(0);

        // Allow exactly the old and new buffers to coexist during replacement.
        let budget = Arc::new(NsByteBudget::new(initial + full));
        let table = firewall_create_ns(ns, budget.clone()).unwrap();
        assert_eq!(FIREWALL_TABLES.read().class(), HeapClass::NetnsConfig);
        assert_eq!(budget.snapshot().used_bytes, initial);
        let original_charge = owner.0.class_used_bytes(HeapClass::NetnsConfig);
        assert!(original_charge >= initial);
        let mut input = Vec::with_capacity(256);
        for id in (1..=255).rev() {
            input.push(FirewallRule::builder(id).priority((id % 7) as i32).build());
        }
        table.replace_rules(input).unwrap();
        let expected = original_charge - initial + full;
        owner.assert_bytes(expected);
        assert_eq!(owner.0.class_used_bytes(HeapClass::NetnsConfig), expected);
        assert_eq!(budget.snapshot().used_bytes, full);

        // No budget for any further allocation. Insertion into the last spare
        // slot must still sort equal-priority groups deterministically in place.
        let fill = budget.try_lease(initial).unwrap();
        let ptr = table.rules.read().entries.as_ptr();
        table.apply_control_command("allow udp dport 9016").unwrap();
        {
            let rules = table.rules.read();
            assert_eq!(rules.entries.as_ptr(), ptr);
            assert_eq!(rules.entries.len(), 256);
            assert_eq!(rules.entries[0].id, 256);
            assert!(rules.entries.windows(2).all(|pair| {
                pair[0].priority > pair[1].priority
                    || (pair[0].priority == pair[1].priority && pair[0].id < pair[1].id)
            }));
        }
        assert_eq!(
            table.apply_control_command("allow icmp"),
            Err(FirewallControlError::OutOfMemory)
        );
        assert_eq!(
            table.replace_rules(firewall_default_rules()),
            Err(FirewallError::OutOfMemory)
        );
        assert_eq!(table.rule_count(), 256);
        assert_eq!(table.rules.read().entries.as_ptr(), ptr);
        owner.assert_bytes(expected);
        table.reset_user_rules();
        assert_eq!(
            table.rule_count(),
            (USER_FIREWALL_RULE_ID_BASE - 1) as usize
        );
        assert_eq!(table.rules.read().entries.as_ptr(), ptr);
        owner.assert_bytes(expected);
        drop(fill);
        assert_eq!(budget.snapshot().used_bytes, full);
        firewall_remove_ns(ns);
        assert!(try_firewall_table_for_ns(ns).is_none());
        assert_eq!(budget.snapshot().used_bytes, full);
        drop(table);
        assert_eq!(budget.snapshot().used_bytes, 0);
        owner.assert_bytes(0);
    }

    #[test]
    fn replace_rules_is_bounded_and_atomic() {
        let rule = |id| {
            FirewallRule::builder(id)
                .action(FirewallAction::Accept)
                .build()
        };
        let table = FirewallTable::new_with_rules(FirewallAction::Drop, alloc::vec![rule(1)])
            .expect("one rule fits");

        let mut oversized = Vec::new();
        oversized.resize_with(MAX_FIREWALL_RULES + 1, || rule(2));
        assert_eq!(
            table.replace_rules(oversized),
            Err(FirewallError::TooManyRules)
        );
        assert_eq!(
            table.rule_count(),
            1,
            "rejected replace must keep old rules"
        );

        let mut at_limit = Vec::new();
        at_limit.resize_with(MAX_FIREWALL_RULES, || rule(3));
        assert_eq!(table.replace_rules(at_limit), Ok(()));
        assert_eq!(table.rule_count(), MAX_FIREWALL_RULES);

        let mut oversized = Vec::new();
        oversized.resize_with(MAX_FIREWALL_RULES + 1, || rule(4));
        assert!(matches!(
            FirewallTable::new_with_rules(FirewallAction::Drop, oversized),
            Err(FirewallError::TooManyRules)
        ));
    }

    #[test]
    fn test_ct_state_mask() {
        let mask = CtStateMask::ESTABLISHED.or(CtStateMask::RELATED);
        assert!(mask.matches(Some(CtDecision::Established)));
        assert!(mask.matches(Some(CtDecision::Related)));
        assert!(!mask.matches(Some(CtDecision::New)));
        assert!(!mask.matches(Some(CtDecision::Invalid)));
    }

    #[test]
    fn default_firewall_loopback_policy() {
        let table = FirewallTable::new_with_rules(FirewallAction::Drop, firewall_default_rules())
            .expect("default rules fit");
        let lo_new = FirewallPacket {
            net_ns_id: 0,
            src_ip: Ipv4Addr::LOCALHOST,
            dst_ip: Ipv4Addr::LOCALHOST,
            proto: Ipv4Proto::Udp,
            src_port: Some(40000),
            dst_port: Some(40001),
            ct_state: Some(CtDecision::New),
            is_loopback: true,
        };
        let verdict = table.evaluate(&lo_new);
        assert_eq!(verdict.action, FirewallAction::Accept);
        assert_eq!(verdict.rule_id, Some(3));

        // INVALID still drops even on loopback (rule 1 prio 1000 > rule 3 prio 850).
        let lo_invalid = FirewallPacket {
            ct_state: Some(CtDecision::Invalid),
            ..lo_new
        };
        let verdict = table.evaluate(&lo_invalid);
        assert_eq!(verdict.action, FirewallAction::Drop);
        assert_eq!(verdict.rule_id, Some(1));

        // External wire (is_loopback = false) stays default-DROP even with 127.0.0.1 IPs.
        let wire_new = FirewallPacket {
            is_loopback: false,
            ..lo_new
        };
        let verdict = table.evaluate(&wire_new);
        assert_eq!(verdict.action, FirewallAction::Drop);
        assert_eq!(verdict.rule_id, None);

        // Admin replace_rules can explicitly deny loopback.
        table
            .replace_rules(alloc::vec![FirewallRule::builder(99)
                .priority(1000)
                .loopback(true)
                .action(FirewallAction::Drop)
                .build()])
            .expect("replace fits");
        let verdict = table.evaluate(&lo_new);
        assert_eq!(verdict.action, FirewallAction::Drop);
        assert_eq!(verdict.rule_id, Some(99));
    }

    #[test]
    fn firewall_control_plane_commands_and_invariants() {
        let table = FirewallTable::new_with_rules(FirewallAction::Drop, firewall_default_rules())
            .expect("default rules fit");

        let make_pkt = |proto, dport, ct_state| FirewallPacket {
            net_ns_id: 0,
            src_ip: Ipv4Addr([10, 0, 2, 2]),
            dst_ip: Ipv4Addr([10, 0, 2, 15]),
            proto,
            src_port: Some(54321),
            dst_port: dport,
            ct_state: Some(ct_state),
            is_loopback: false,
        };

        // Default-deny blocks new external TCP/8080 and ICMP.
        assert_eq!(
            table
                .evaluate(&make_pkt(Ipv4Proto::Tcp, Some(8080), CtDecision::New))
                .action,
            FirewallAction::Drop
        );
        assert_eq!(
            table
                .evaluate(&make_pkt(Ipv4Proto::Icmp, None, CtDecision::New))
                .action,
            FirewallAction::Drop
        );

        // Allow TCP dport 8080, UDP dport 5353, ICMP, and reject TCP dport 8081.
        assert_eq!(
            table.apply_control_command("allow tcp dport 8080\n"),
            Ok(())
        );
        assert_eq!(table.apply_control_command("allow tcp dport 8080"), Ok(())); // idempotent
        assert_eq!(table.apply_control_command("allow udp dport 5353"), Ok(()));
        assert_eq!(table.apply_control_command("allow icmp"), Ok(()));
        assert_eq!(table.apply_control_command("reject tcp dport 8081"), Ok(()));
        assert_eq!(table.rule_count(), 3 + 4);

        // Allowed port accepts NEW traffic, but INVALID still drops (rule 1 prio 1000 > 800).
        let v_ok = table.evaluate(&make_pkt(Ipv4Proto::Tcp, Some(8080), CtDecision::New));
        assert_eq!(v_ok.action, FirewallAction::Accept);
        assert!(v_ok.rule_id.unwrap() >= USER_FIREWALL_RULE_ID_BASE);

        let v_inv = table.evaluate(&make_pkt(Ipv4Proto::Tcp, Some(8080), CtDecision::Invalid));
        assert_eq!(v_inv.action, FirewallAction::Drop);
        assert_eq!(v_inv.rule_id, Some(1));

        // Reject rule returns Reject (ICMP port unreachable) while unconfigured port 8082 stays default-Drop.
        assert_eq!(
            table
                .evaluate(&make_pkt(Ipv4Proto::Tcp, Some(8081), CtDecision::New))
                .action,
            FirewallAction::Reject { icmp_code: 3 }
        );
        assert_eq!(
            table
                .evaluate(&make_pkt(Ipv4Proto::Tcp, Some(8082), CtDecision::New))
                .action,
            FirewallAction::Drop
        );
        assert_eq!(
            table
                .evaluate(&make_pkt(Ipv4Proto::Udp, Some(5353), CtDecision::New))
                .action,
            FirewallAction::Accept
        );
        assert_eq!(
            table
                .evaluate(&make_pkt(Ipv4Proto::Icmp, None, CtDecision::New))
                .action,
            FirewallAction::Accept
        );

        let rendered = table.format_rules().expect("format_rules succeeds");
        assert!(rendered.starts_with("policy=drop\n"));
        assert!(rendered.contains("action=accept proto=tcp dport=8080\n"));
        assert!(rendered.contains("action=reject proto=tcp dport=8081\n"));

        // Deny removes a single user rule; reset removes all user rules while keeping 1..=3.
        assert_eq!(table.apply_control_command("deny tcp dport 8080"), Ok(()));
        assert_eq!(
            table
                .evaluate(&make_pkt(Ipv4Proto::Tcp, Some(8080), CtDecision::New))
                .action,
            FirewallAction::Drop
        );
        assert_eq!(table.apply_control_command("reset"), Ok(()));
        assert_eq!(table.rule_count(), 3);
        assert_eq!(
            table
                .evaluate(&make_pkt(Ipv4Proto::Icmp, None, CtDecision::New))
                .action,
            FirewallAction::Drop
        );

        // Malformed commands fail closed.
        for bad in [
            "",
            "   ",
            "allow",
            "allow tcp dport 0",
            "allow tcp dport 70000",
            "allow tcp dport 80 extra",
            "allow tcp sport 80",
            "allow icmp dport 80",
            "reject icmp",
            "reject udp dport 53",
            "reset all",
            "flush",
        ] {
            assert_eq!(
                table.apply_control_command(bad),
                Err(FirewallControlError::InvalidCommand),
                "expected InvalidCommand for {bad:?}"
            );
        }
    }

    #[test]
    fn removed_or_unknown_non_root_ns_never_recreates_firewall_table() {
        mm::publish_heap_budgets();
        let ns = 0x7e57_4571_2012u64;
        firewall_remove_ns(ns);
        assert!(
            try_firewall_table_for_ns(ns).is_none(),
            "unknown non-root namespace must fail closed without creating a table"
        );
        assert!(!FIREWALL_TABLES.read().contains_key(&ns));

        assert!(firewall_create_ns(ns, Arc::new(NsByteBudget::new(4096))).is_some());
        assert!(try_firewall_table_for_ns(ns).is_some());
        firewall_remove_ns(ns);
        assert!(
            try_firewall_table_for_ns(ns).is_none(),
            "removed namespace must not be lazily recreated by try_firewall_table_for_ns"
        );
        assert!(!FIREWALL_TABLES.read().contains_key(&ns));
    }

    #[test]
    fn root_firewall_unowned_allocation_never_charges_caller_owner() {
        mm::publish_heap_budgets();
        let owner = crate::TestHeapOwner::enter(916_199);
        let budget = Arc::new(NsByteBudget::new(crate::runtime_netns_config_budget_bytes()));
        let table = FirewallTable::for_namespace(budget.clone(), true).expect("unowned root table");
        let arc_table = Arc::try_new_in(
            table,
            mm::AdmittedArcAllocator::new_unowned(HeapClass::NetnsConfig),
        )
        .expect("unowned root arc");
        owner.assert_bytes(0);
        assert_eq!(arc_table.rule_count(), 3);
        assert!(budget.snapshot().used_bytes > 0);
        // Growing via `apply_control_command` (3 -> 8) and replacing via
        // `replace_rules` on an unowned root table must keep caller owner at 0.
        arc_table
            .apply_control_command("allow icmp")
            .expect("unowned grow via try_push");
        owner.assert_bytes(0);
        assert_eq!(arc_table.rule_count(), 4);
        arc_table
            .replace_rules(firewall_default_rules())
            .expect("unowned replace_rules");
        owner.assert_bytes(0);
        assert_eq!(arc_table.rule_count(), 3);
        drop(arc_table);
        assert_eq!(budget.snapshot().used_bytes, 0);

        // Also ensure lazy root lookup under a user owner charges 0 bytes to it.
        let root_tbl = try_firewall_table_for_ns(0).expect("root firewall");
        owner.assert_bytes(0);
        drop(root_tbl);
    }
}
