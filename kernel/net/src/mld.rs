//! MLDv1/v2 (RFC 2710 / RFC 3810) and IPv6 Multicast Group Management
//!
//! Provides:
//! - MLDv1 (ICMPv6 types 130/131/132) and MLDv2 (type 143) wire parsing & serialization
//! - RFC 2710 Hop-by-Hop Router Alert option header (8 bytes)
//! - RFC 2464 IPv6 multicast Ethernet MAC mapping (`33:33:xx:xx:xx:xx`)
//! - Per-namespace admitted IPv6 multicast membership table with reference counts

use spin::Mutex;

use crate::admitted::{AdmittedMap, AdmittedVec, WirePacket};
use crate::ethernet::EthAddr;
use crate::ipv6::{compute_ipv6_upper_checksum, Ipv6Addr, IPV6_NEXT_ICMPV6};
use mm::HeapClass;

// ============================================================================
// MLD Wire Constants (RFC 2710 / RFC 3810)
// ============================================================================

/// ICMPv6 type: Multicast Listener Query (MLDv1 and MLDv2).
pub const ICMPV6_TYPE_MLD_QUERY: u8 = 130;

/// ICMPv6 type: Version 1 Multicast Listener Report (RFC 2710).
pub const ICMPV6_TYPE_MLD_V1_REPORT: u8 = 131;

/// ICMPv6 type: Version 1 Multicast Listener Done (RFC 2710).
pub const ICMPV6_TYPE_MLD_V1_DONE: u8 = 132;

/// ICMPv6 type: Version 2 Multicast Listener Report (RFC 3810).
pub const ICMPV6_TYPE_MLD_V2_REPORT: u8 = 143;

/// MLDv2 Multicast Address Record Type: MODE_IS_INCLUDE.
pub const MLDV2_MODE_IS_INCLUDE: u8 = 1;

/// MLDv2 Multicast Address Record Type: MODE_IS_EXCLUDE (joined all sources).
pub const MLDV2_MODE_IS_EXCLUDE: u8 = 2;

/// MLDv2 Multicast Address Record Type: CHANGE_TO_INCLUDE_MODE (leave group).
pub const MLDV2_CHANGE_TO_INCLUDE: u8 = 3;

/// MLDv2 Multicast Address Record Type: CHANGE_TO_EXCLUDE_MODE (join group).
pub const MLDV2_CHANGE_TO_EXCLUDE: u8 = 4;

/// Fixed length of an MLDv1 message (Query / Report / Done) in bytes.
pub const MLD_V1_LEN: usize = 24;

/// Minimum length of an MLDv2 Multicast Listener Query in bytes.
pub const MLD_V2_QUERY_MIN_LEN: usize = 28;

/// Length of an MLDv2 Multicast Listener Report header in bytes.
pub const MLD_V2_REPORT_HEADER_LEN: usize = 8;

/// Fixed length of an MLDv2 Multicast Address Record with 0 sources & 0 aux words.
pub const MLD_V2_RECORD_BASE_LEN: usize = 20;

/// IPv6 All-MLDv2-Capable Routers link-local multicast address (`ff02::16`).
pub const IPV6_ALL_MLD_V2_ROUTERS: Ipv6Addr =
    Ipv6Addr([0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x16]);

/// Maximum distinct `(group, ifindex)` IPv6 multicast memberships per namespace.
pub const MAX_IPV6_MULTICAST_GROUPS_PER_NS: usize = 256;

/// Maximum IPv6 multicast groups a single socket may join (`IPV6_MAX_MEMBERSHIPS`).
pub const IPV6_MAX_MEMBERSHIPS: usize = 20;

/// Default IPv6 multicast hop limit (RFC 3493 §5.2: link-local scope = 1).
pub const DEFAULT_IPV6_MULTICAST_HOPS: u8 = 1;

/// Length of an IPv6 Hop-by-Hop Options header carrying the 4-byte Router Alert
/// option (MLD value 0) plus 2-byte PadN padding (RFC 2710 §3 / RFC 2711).
pub const IPV6_HBH_ROUTER_ALERT_LEN: usize = 8;

// ============================================================================
// Errors & Parsed Message Types
// ============================================================================

/// MLD wire parsing or serialization error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MldError {
    /// Packet shorter than minimum MLD header size.
    Truncated,
    /// Invalid ICMPv6 pseudo-header checksum.
    BadChecksum,
    /// Unsupported ICMPv6 MLD message type.
    UnsupportedType(u8),
    /// Allocation or admission failure.
    NoMemory,
}

/// IPv6 multicast membership management error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MldMulticastError {
    /// Address is not in the IPv6 multicast range (`ff00::/8`).
    InvalidGroup,
    /// Namespace multicast group table is full or heap admission failed.
    NoMemory,
}

/// Maximum distinct source addresses retained per MLDv2 Address-and-Source-Specific Query.
pub const MLD_V2_MAX_QUERY_SOURCES: usize = 64;

/// Parsed MLDv1/v2 message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MldMessage {
    /// Multicast Listener Query (`::` = General Query, non-zero = Group-Specific,
    /// `num_sources > 0` = Address-and-Source-Specific Query).
    Query {
        max_resp_code: u16,
        group: Ipv6Addr,
        is_v2: bool,
        num_sources: u16,
    },
    /// MLDv1 Multicast Listener Report for a single group.
    V1Report { group: Ipv6Addr },
    /// MLDv1 Multicast Listener Done for a single group.
    V1Done { group: Ipv6Addr },
    /// MLDv2 Multicast Listener Report containing one or more address records.
    V2Report {
        num_records: u16,
        first_group: Option<Ipv6Addr>,
    },
}

// ============================================================================
// Helpers, Wire Parser & Serializers
// ============================================================================

/// Map an IPv6 multicast address to its RFC 2464 §7 Ethernet MAC (`33:33:xx:xx:xx:xx`).
#[inline]
pub const fn ipv6_multicast_mac(group: Ipv6Addr) -> EthAddr {
    EthAddr([
        0x33,
        0x33,
        group.0[12],
        group.0[13],
        group.0[14],
        group.0[15],
    ])
}

/// Build an 8-byte IPv6 Hop-by-Hop Options header with Router Alert (MLD = 0)
/// and PadN(0) padding (RFC 2710 §3 / RFC 2711).
#[inline]
pub const fn build_ipv6_hbh_router_alert_mld(next_header: u8) -> [u8; IPV6_HBH_ROUTER_ALERT_LEN] {
    [
        next_header, // Next Header (58 = ICMPv6)
        0,           // Hdr Ext Len = 0 (8 bytes total)
        5,           // Option Type = Router Alert (0x05)
        2,           // Opt Data Len = 2
        0,
        0, // Value = 0 (Multicast Listener Discovery)
        1, // Option Type = PadN
        0, // Opt Data Len = 0 (2 bytes total)
    ]
}

/// Parse and checksum-verify an incoming MLDv1/v2 ICMPv6 payload.
pub fn parse_mld(src: Ipv6Addr, dst: Ipv6Addr, data: &[u8]) -> Result<MldMessage, MldError> {
    if data.len() < MLD_V2_REPORT_HEADER_LEN {
        return Err(MldError::Truncated);
    }
    if compute_ipv6_upper_checksum(src, dst, IPV6_NEXT_ICMPV6, data) != 0 {
        return Err(MldError::BadChecksum);
    }

    let msg_type = data[0];
    match msg_type {
        ICMPV6_TYPE_MLD_QUERY => {
            // RFC 2710 §3 / RFC 3810 §5.1 / §8.1: MLDv1 Query is strictly 24 octets;
            // MLDv2 Query is at least 28 octets plus `num_sources * 16` octets.
            // Lengths 25..=27 are malformed and MUST be dropped.
            let (is_v2, num_sources) = if data.len() == MLD_V1_LEN {
                (false, 0u16)
            } else if data.len() >= MLD_V2_QUERY_MIN_LEN {
                let raw_sources = u16::from_be_bytes([data[26], data[27]]);
                let required = MLD_V2_QUERY_MIN_LEN
                    .saturating_add(usize::from(raw_sources).saturating_mul(16));
                if data.len() < required {
                    return Err(MldError::Truncated);
                }
                (true, raw_sources)
            } else {
                return Err(MldError::Truncated);
            };
            let max_resp_code = u16::from_be_bytes([data[4], data[5]]);
            let mut g = [0u8; 16];
            g.copy_from_slice(&data[8..24]);
            Ok(MldMessage::Query {
                max_resp_code,
                group: Ipv6Addr(g),
                is_v2,
                num_sources,
            })
        }
        ICMPV6_TYPE_MLD_V1_REPORT => {
            if data.len() < MLD_V1_LEN {
                return Err(MldError::Truncated);
            }
            let mut g = [0u8; 16];
            g.copy_from_slice(&data[8..24]);
            Ok(MldMessage::V1Report { group: Ipv6Addr(g) })
        }
        ICMPV6_TYPE_MLD_V1_DONE => {
            if data.len() < MLD_V1_LEN {
                return Err(MldError::Truncated);
            }
            let mut g = [0u8; 16];
            g.copy_from_slice(&data[8..24]);
            Ok(MldMessage::V1Done { group: Ipv6Addr(g) })
        }
        ICMPV6_TYPE_MLD_V2_REPORT => {
            let num_records = u16::from_be_bytes([data[6], data[7]]);
            let first_group = if num_records > 0
                && data.len() >= MLD_V2_REPORT_HEADER_LEN + MLD_V2_RECORD_BASE_LEN
            {
                let mut g = [0u8; 16];
                g.copy_from_slice(&data[12..28]);
                Some(Ipv6Addr(g))
            } else {
                None
            };
            Ok(MldMessage::V2Report {
                num_records,
                first_group,
            })
        }
        other => Err(MldError::UnsupportedType(other)),
    }
}

/// Serialize a 24-byte MLDv1 Multicast Listener Report (type 131, sent to `group`).
pub fn build_mld_v1_report(src: Ipv6Addr, group: Ipv6Addr) -> [u8; MLD_V1_LEN] {
    let mut buf = [0u8; MLD_V1_LEN];
    buf[0] = ICMPV6_TYPE_MLD_V1_REPORT;
    buf[8..24].copy_from_slice(&group.0);
    let csum = compute_ipv6_upper_checksum(src, group, IPV6_NEXT_ICMPV6, &buf);
    buf[2..4].copy_from_slice(&csum.to_be_bytes());
    buf
}

/// Serialize a 24-byte MLDv1 Multicast Listener Done (type 132, sent to `ff02::2`).
pub fn build_mld_v1_done(src: Ipv6Addr, group: Ipv6Addr) -> [u8; MLD_V1_LEN] {
    let mut buf = [0u8; MLD_V1_LEN];
    buf[0] = ICMPV6_TYPE_MLD_V1_DONE;
    buf[8..24].copy_from_slice(&group.0);
    let csum = compute_ipv6_upper_checksum(
        src,
        Ipv6Addr::ALL_ROUTERS_LINK_LOCAL,
        IPV6_NEXT_ICMPV6,
        &buf,
    );
    buf[2..4].copy_from_slice(&csum.to_be_bytes());
    buf
}

/// Extract deduplicated source addresses from a validated MLDv2 Address-and-Source-Specific
/// Query payload (`data[28..]`) into an admitted vector (bounded by `MLD_V2_MAX_QUERY_SOURCES`).
pub fn extract_mld_v2_query_sources(data: &[u8], num_sources: u16) -> AdmittedVec<Ipv6Addr> {
    let mut out = AdmittedVec::new(HeapClass::SocketPayload);
    let count = usize::from(num_sources).min(MLD_V2_MAX_QUERY_SOURCES);
    for idx in 0..count {
        let off = MLD_V2_QUERY_MIN_LEN + idx * 16;
        if off + 16 > data.len() {
            break;
        }
        let mut raw = [0u8; 16];
        raw.copy_from_slice(&data[off..off + 16]);
        let addr = Ipv6Addr(raw);
        if !out.iter().any(|&existing| existing == addr) && out.try_push(addr).is_err() {
            break;
        }
    }
    out
}

/// Serialize an MLDv2 Multicast Listener Report (type 143, sent to `ff02::16`)
/// for a single group carrying an explicit source list (e.g., `MODE_IS_INCLUDE`
/// in response to an MLDv2 Address-and-Source-Specific Query per RFC 3810 §6.3).
pub fn build_mld_v2_source_report(
    src: Ipv6Addr,
    group: Ipv6Addr,
    sources: &[Ipv6Addr],
    record_type: u8,
) -> Result<WirePacket, MldError> {
    let count = sources.len().min(u16::MAX as usize);
    let total_len = MLD_V2_REPORT_HEADER_LEN
        .checked_add(MLD_V2_RECORD_BASE_LEN)
        .and_then(|n| n.checked_add(count.saturating_mul(16)))
        .ok_or(MldError::NoMemory)?;
    let mut pkt = WirePacket::try_zeroed(total_len).map_err(|_| MldError::NoMemory)?;
    let buf = pkt.as_mut_slice();
    buf[0] = ICMPV6_TYPE_MLD_V2_REPORT;
    buf[6..8].copy_from_slice(&1u16.to_be_bytes());
    let off = MLD_V2_REPORT_HEADER_LEN;
    buf[off] = record_type;
    buf[off + 1] = 0; // Aux Data Len
    buf[off + 2..off + 4].copy_from_slice(&(count as u16).to_be_bytes());
    buf[off + 4..off + 20].copy_from_slice(&group.0);
    for (idx, source) in sources.iter().take(count).enumerate() {
        let soff = off + MLD_V2_RECORD_BASE_LEN + idx * 16;
        buf[soff..soff + 16].copy_from_slice(&source.0);
    }
    let csum = compute_ipv6_upper_checksum(src, IPV6_ALL_MLD_V2_ROUTERS, IPV6_NEXT_ICMPV6, buf);
    buf[2..4].copy_from_slice(&csum.to_be_bytes());
    Ok(pkt)
}

/// Serialize an MLDv2 Multicast Listener Report (type 143, sent to `ff02::16`)
/// into an admitted `WirePacket`.
pub fn build_mld_v2_report(
    src: Ipv6Addr,
    groups: &[Ipv6Addr],
    record_type: u8,
) -> Result<WirePacket, MldError> {
    let count = groups.len().min(u16::MAX as usize);
    let total_len = MLD_V2_REPORT_HEADER_LEN
        .checked_add(count.saturating_mul(MLD_V2_RECORD_BASE_LEN))
        .ok_or(MldError::NoMemory)?;
    let mut pkt = WirePacket::try_zeroed(total_len).map_err(|_| MldError::NoMemory)?;
    let buf = pkt.as_mut_slice();
    buf[0] = ICMPV6_TYPE_MLD_V2_REPORT;
    buf[6..8].copy_from_slice(&(count as u16).to_be_bytes());
    for (idx, group) in groups.iter().take(count).enumerate() {
        let off = MLD_V2_REPORT_HEADER_LEN + idx * MLD_V2_RECORD_BASE_LEN;
        buf[off] = record_type;
        buf[off + 1] = 0; // Aux Data Len
        buf[off + 2] = 0; // Num Sources hi
        buf[off + 3] = 0; // Num Sources lo
        buf[off + 4..off + 20].copy_from_slice(&group.0);
    }
    let csum = compute_ipv6_upper_checksum(src, IPV6_ALL_MLD_V2_ROUTERS, IPV6_NEXT_ICMPV6, buf);
    buf[2..4].copy_from_slice(&csum.to_be_bytes());
    Ok(pkt)
}

// ============================================================================
// Per-Namespace IPv6 Multicast Group Membership Table
// ============================================================================

/// MLDv1 compatibility mode duration per RFC 3810 §9.12 (Older Version Querier Present Timeout: 260s).
pub const MLD_V1_COMPAT_TIMEOUT_MS: u64 = 260_000;

/// Maximum per-interface MLDv1 compatibility state entries across all namespaces.
const MAX_MLD_COMPAT_ENTRIES: usize = 256;

/// Keyed by `(net_ns_id, group_u128_be, ifindex)`.
type MldGroupKey = (u64, u128, u32);

/// Maximum inbound MLD Query immediate replies per second per `(net_ns_id, ifindex, group)`.
const MLD_QUERY_RL_MAX_PER_SEC: u32 = 4;

/// Maximum per-namespace pending delayed MLD Query replies (1 per admitted
/// membership plus 1 general-query slot, isolating namespaces from each other).
const MAX_PENDING_MLD_REPORTS_PER_NS: usize = MAX_IPV6_MULTICAST_GROUPS_PER_NS + 1;

/// Maximum coalesced pending delayed MLD Query replies across all interfaces/namespaces.
pub const MAX_PENDING_MLD_REPORTS: usize = 4096;

/// Maximum rate-limiter buckets across all namespaces/interfaces/groups.
const MAX_MLD_QUERY_RL_ENTRIES: usize = 1024;

/// Maximum rate-limiter buckets a single non-root namespace may occupy so one
/// noisy tenant cannot fill `query_rl` and starve other namespaces (#457 net-filter-l2l3-14).
const MAX_MLD_QUERY_RL_PER_NS: usize = 64;

/// Reserved slots in `query_rl` that non-root namespaces may never consume.
const MLD_QUERY_RL_ROOT_RESERVE: usize = 64;

/// Decode RFC 3810 §5.1.3 Maximum Response Code into milliseconds.
///
/// For MLDv1 (`is_v2 == false`) or `code < 32768`, value is directly in milliseconds.
/// For MLDv2 with `code >= 32768`, floating-point `(mant | 0x1000) << (exp + 3)` ms.
#[inline]
pub fn decode_mld_max_resp_delay_ms(max_resp_code: u16, is_v2: bool) -> u64 {
    if !is_v2 || max_resp_code < 32_768 {
        u64::from(max_resp_code)
    } else {
        let exp = u32::from((max_resp_code >> 12) & 0x07);
        let mant = u64::from(max_resp_code & 0x0fff);
        (mant | 0x1000) << (exp + 3)
    }
}

/// Default MLDv2 Robustness Variable per RFC 3810 §9.1 (number of unsolicited
/// state-change transmissions on first join / last leave).
pub const MLD_ROBUSTNESS_VARIABLE: u8 = 2;

/// Default MLDv2 Unsolicited Report Interval in milliseconds (RFC 3810 §9.11: 1s).
pub const MLD_UNSOLICITED_REPORT_INTERVAL_MS: u64 = 1_000;

/// A due pending delayed MLD query reply drained by `drain_next_due_mld_report`.
pub struct PendingMldReport {
    pub net_ns_id: u64,
    pub ifindex: u32,
    pub link_gen: u64,
    /// `Ipv6Addr::UNSPECIFIED` means General Query (report all joined groups on `ifindex`).
    pub group: Ipv6Addr,
    pub is_v2: bool,
    /// Queried source list for MLDv2 Address-and-Source-Specific queries (RFC 3810 §6.3).
    /// Empty when replying for the whole group (`MODE_IS_EXCLUDE`).
    pub sources: AdmittedVec<Ipv6Addr>,
}

struct PendingMldReportState {
    due_ms: u64,
    link_gen: u64,
    is_v2: bool,
    /// True once a general or group-specific query requires a whole-group report
    /// (subsuming pending source-specific queries for the same group per RFC 3810 §6.2).
    report_whole_group: bool,
    sources: AdmittedVec<Ipv6Addr>,
}

/// A due pending unsolicited MLD state-change retransmission (RFC 3810 §6.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendingMldStateChange {
    pub net_ns_id: u64,
    pub ifindex: u32,
    pub link_gen: u64,
    pub group: Ipv6Addr,
    pub is_leave: bool,
}

struct MldMulticastTable {
    entries: AdmittedMap<MldGroupKey, u32>,
    /// Per-`(net_ns_id, ifindex)` MLDv1 querier compatibility expiry timestamp in ms.
    /// Absent or expired means the interface operates in MLDv2 mode (RFC 3810 §8).
    v1_compat_until: AdmittedMap<(u64, u32), u64>,
    /// Per-`(net_ns_id, ifindex, group_u128)` MLD query reply rate limiter
    /// `(window_start_ms, count)` so distinct joined groups with short deadlines
    /// do not starve each other while duplicate queries for the same group remain
    /// rate-limited.
    query_rl: AdmittedMap<(u64, u32, u128), (u64, u32)>,
    /// Coalesced delayed MLD query replies keyed by `(net_ns_id, ifindex, group_u128)`
    /// (RFC 3810 §6.2 / §6.3).
    pending_reports: AdmittedMap<(u64, u32, u128), PendingMldReportState>,
    /// Pending unsolicited MLD state-change retransmissions keyed by
    /// `(net_ns_id, ifindex, group_u128)` mapping to `(due_ms, is_leave, remaining, link_gen)`.
    unsolicited_reports: AdmittedMap<(u64, u32, u128), (u64, bool, u8, u64)>,
}

impl MldMulticastTable {
    const fn new() -> Self {
        Self {
            entries: AdmittedMap::new(HeapClass::SocketObject),
            v1_compat_until: AdmittedMap::new(HeapClass::SocketObject),
            query_rl: AdmittedMap::new(HeapClass::SocketObject),
            pending_reports: AdmittedMap::new(HeapClass::SocketObject),
            unsolicited_reports: AdmittedMap::new(HeapClass::SocketObject),
        }
    }
}

static MLD_MULTICAST_TABLE: Mutex<MldMulticastTable> = Mutex::new(MldMulticastTable::new());

/// Allocation-free check whether `(net_ns_id, ifindex)` still refers to the
/// exact link instance identified by `expected_gen` (compatible with lock
/// order `MLD_MULTICAST_TABLE -> virtual_registry.read()`, since deletion
/// always drops virtual registry locks before invoking `mld::purge_ifindex`).
#[inline]
fn ifindex_gen_live_for_mld(net_ns_id: u64, ifindex: u32, expected_gen: u64) -> bool {
    crate::ifindex_link_generation(net_ns_id, ifindex) == Some(expected_gen)
}

/// Allocation-free check whether `ifindex` is valid for MLD timer/state
/// updates in `net_ns_id`.
#[inline]
fn ifindex_live_for_mld(net_ns_id: u64, ifindex: u32) -> bool {
    crate::ifindex_link_generation(net_ns_id, ifindex).is_some()
}

/// Atomically validate that an unsolicited MLD state-change announcement
/// (`is_leave`) still matches both the original link instance `link_gen` and
/// the current authoritative membership state for `(net_ns_id, ifindex, group)`,
/// and arm its RFC 3810 §6.1 Robustness Variable retransmissions under the same lock.
///
/// Returns `false` if the link was retired/recycled or a newer join/leave
/// transition has already superseded this announcement.
pub fn begin_mld_state_change_announce_gen(
    net_ns_id: u64,
    ifindex: u32,
    link_gen: u64,
    group: Ipv6Addr,
    is_leave: bool,
    now_ms: u64,
) -> bool {
    let mut tbl = MLD_MULTICAST_TABLE.lock();
    if !ifindex_gen_live_for_mld(net_ns_id, ifindex, link_gen) {
        return false;
    }
    let member_key = (net_ns_id, group.to_u128(), ifindex);
    let is_member = tbl.entries.contains_key(&member_key);
    if (is_leave && is_member) || (!is_leave && !is_member) {
        return false;
    }
    let remaining = MLD_ROBUSTNESS_VARIABLE.saturating_sub(1);
    if remaining > 0 {
        let due_ms = now_ms.saturating_add(MLD_UNSOLICITED_REPORT_INTERVAL_MS);
        let key = (net_ns_id, ifindex, group.to_u128());
        if let Some(slot) = tbl.unsolicited_reports.get_mut(&key) {
            *slot = (due_ms, is_leave, remaining, link_gen);
        } else if tbl.unsolicited_reports.len() < MAX_PENDING_MLD_REPORTS
            && tbl.unsolicited_reports.ensure_capacity_for(1).is_ok()
        {
            let _ = tbl
                .unsolicited_reports
                .insert_unique_reserved(key, (due_ms, is_leave, remaining, link_gen));
        }
    }
    true
}

/// Compatibility wrapper using the current link generation of `(net_ns_id, ifindex)`.
pub fn begin_mld_state_change_announce(
    net_ns_id: u64,
    ifindex: u32,
    group: Ipv6Addr,
    is_leave: bool,
    now_ms: u64,
) -> bool {
    let Some(link_gen) = crate::ifindex_link_generation(net_ns_id, ifindex) else {
        return false;
    };
    begin_mld_state_change_announce_gen(net_ns_id, ifindex, link_gen, group, is_leave, now_ms)
}

/// Returns `true` iff `(link_gen, is_leave)` still matches both the original
/// link instance and the current authoritative membership state for
/// `(net_ns_id, ifindex, group)`.
pub fn mld_state_change_still_current_gen(
    net_ns_id: u64,
    ifindex: u32,
    link_gen: u64,
    group: Ipv6Addr,
    is_leave: bool,
) -> bool {
    let tbl = MLD_MULTICAST_TABLE.lock();
    if !ifindex_gen_live_for_mld(net_ns_id, ifindex, link_gen) {
        return false;
    }
    let is_member = tbl
        .entries
        .contains_key(&(net_ns_id, group.to_u128(), ifindex));
    if is_leave {
        !is_member
    } else {
        is_member
    }
}

/// Compatibility wrapper using the current link generation of `(net_ns_id, ifindex)`.
pub fn mld_state_change_still_current(
    net_ns_id: u64,
    ifindex: u32,
    group: Ipv6Addr,
    is_leave: bool,
) -> bool {
    let Some(link_gen) = crate::ifindex_link_generation(net_ns_id, ifindex) else {
        return false;
    };
    mld_state_change_still_current_gen(net_ns_id, ifindex, link_gen, group, is_leave)
}

/// Drain up to `out.len()` due unsolicited MLD state-change retransmissions,
/// discarding any entry superseded by a newer join/leave transition or retired
/// link generation, and rescheduling any entry whose remaining count is > 1.
pub fn drain_due_mld_state_changes(now_ms: u64, out: &mut [PendingMldStateChange]) -> usize {
    let mut tbl = MLD_MULTICAST_TABLE.lock();
    let MldMulticastTable {
        entries,
        unsolicited_reports,
        ..
    } = &mut *tbl;
    if unsolicited_reports.is_empty() || out.is_empty() {
        return 0;
    }
    // Discard any pending state-change retransmission superseded by a newer
    // join/leave or belonging to a retired/recycled link generation.
    unsolicited_reports.retain(|k, (_, is_leave, _, link_gen)| {
        if !ifindex_gen_live_for_mld(k.0, k.1, *link_gen) {
            return false;
        }
        let is_member = entries.contains_key(&(k.0, k.2, k.1));
        !((*is_leave && is_member) || (!*is_leave && !is_member))
    });
    let mut emitted = 0usize;
    let mut due_keys = [((0u64, 0u32, 0u128), false, 0u8, 0u64); 16];
    let cap = out.len().min(due_keys.len());
    for (&k, &(due_ms, is_leave, remaining, link_gen)) in unsolicited_reports.iter() {
        if due_ms <= now_ms {
            out[emitted] = PendingMldStateChange {
                net_ns_id: k.0,
                ifindex: k.1,
                link_gen,
                group: Ipv6Addr::from_u128(k.2),
                is_leave,
            };
            due_keys[emitted] = (k, is_leave, remaining, link_gen);
            emitted += 1;
            if emitted >= cap {
                break;
            }
        }
    }
    for &(key, is_leave, remaining, link_gen) in due_keys.iter().take(emitted) {
        if remaining > 1 {
            if let Some(slot) = unsolicited_reports.get_mut(&key) {
                *slot = (
                    now_ms.saturating_add(MLD_UNSOLICITED_REPORT_INTERVAL_MS),
                    is_leave,
                    remaining - 1,
                    link_gen,
                );
            }
        } else {
            let _ = unsolicited_reports.remove(&key);
        }
    }
    emitted
}

/// Schedule (or coalesce to the earlier deadline) a delayed MLD Query reply for
/// `(net_ns_id, ifindex, group)` within its advertised Maximum Response Delay
/// (RFC 3810 §6.2 / §6.3) so burst queries are answered rather than discarded.
pub fn schedule_mld_query_reply(
    net_ns_id: u64,
    ifindex: u32,
    group: Ipv6Addr,
    due_ms: u64,
    is_v2: bool,
    sources: &[Ipv6Addr],
) -> bool {
    let mut tbl = MLD_MULTICAST_TABLE.lock();
    let Some(link_gen) = crate::ifindex_link_generation(net_ns_id, ifindex) else {
        return false;
    };
    let key = (net_ns_id, ifindex, group.to_u128());
    let whole_group = group.is_unspecified() || sources.is_empty() || !is_v2;
    if let Some(entry) = tbl.pending_reports.get_mut(&key) {
        if entry.link_gen != link_gen {
            entry.due_ms = due_ms;
            entry.link_gen = link_gen;
            entry.is_v2 = is_v2;
            entry.report_whole_group = whole_group;
            entry.sources.clear();
            if !whole_group {
                for &src in sources.iter().take(MLD_V2_MAX_QUERY_SOURCES) {
                    if !entry.sources.iter().any(|&s| s == src)
                        && entry.sources.try_push(src).is_err()
                    {
                        break;
                    }
                }
            }
            return true;
        }
        if due_ms < entry.due_ms {
            entry.due_ms = due_ms;
        }
        entry.is_v2 &= is_v2;
        if whole_group || !entry.is_v2 {
            entry.report_whole_group = true;
            entry.sources.clear();
        } else if !entry.report_whole_group {
            for &src in sources {
                if entry.sources.len() >= MLD_V2_MAX_QUERY_SOURCES {
                    break;
                }
                if !entry.sources.iter().any(|&s| s == src) {
                    let _ = entry.sources.try_push(src);
                }
            }
        }
        return true;
    }
    // Enforce per-namespace isolation so one namespace filling its 256 group
    // timers cannot displace other namespaces' delayed reports.
    let ns_pending = tbl
        .pending_reports
        .iter()
        .filter(|(k, _)| k.0 == net_ns_id)
        .count();
    if ns_pending >= MAX_PENDING_MLD_REPORTS_PER_NS
        || tbl.pending_reports.len() >= MAX_PENDING_MLD_REPORTS
    {
        return false;
    }
    if tbl.pending_reports.ensure_capacity_for(1).is_err() {
        return false;
    }
    let mut stored_sources = AdmittedVec::new(HeapClass::SocketPayload);
    if !whole_group {
        for &src in sources.iter().take(MLD_V2_MAX_QUERY_SOURCES) {
            if !stored_sources.iter().any(|&s| s == src) && stored_sources.try_push(src).is_err() {
                break;
            }
        }
    }
    let _ = tbl.pending_reports.insert_unique_reserved(
        key,
        PendingMldReportState {
            due_ms,
            link_gen,
            is_v2,
            report_whole_group: whole_group,
            sources: stored_sources,
        },
    );
    true
}

/// Cancel any pending delayed MLDv1 report for `(net_ns_id, ifindex, group)` when
/// another listener's valid MLDv1 Report for `group` is heard on the same link
/// (RFC 2710 §5 duplicate report suppression).
pub fn cancel_pending_mld_v1_report(net_ns_id: u64, ifindex: u32, group: Ipv6Addr) {
    let mut tbl = MLD_MULTICAST_TABLE.lock();
    let key = (net_ns_id, ifindex, group.to_u128());
    let should_remove = tbl.pending_reports.get(&key).is_some_and(|state| {
        !state.is_v2 || tbl.v1_compat_until.contains_key(&(net_ns_id, ifindex))
    });
    if should_remove {
        let _ = tbl.pending_reports.remove(&key);
    }
}

/// Drain the next due delayed MLD Query reply whose `due_ms <= now_ms`.
/// Returning one entry at a time keeps kernel stack usage O(1) while letting
/// callers drain every due reply within a single timer sweep.
pub fn drain_next_due_mld_report(now_ms: u64) -> Option<PendingMldReport> {
    let mut tbl = MLD_MULTICAST_TABLE.lock();
    loop {
        let due_key = tbl
            .pending_reports
            .iter()
            .find(|(_, state)| state.due_ms <= now_ms)
            .map(|(&k, _)| k)?;
        let state = tbl.pending_reports.remove(&due_key)?;
        if !ifindex_gen_live_for_mld(due_key.0, due_key.1, state.link_gen) {
            continue;
        }
        return Some(PendingMldReport {
            net_ns_id: due_key.0,
            ifindex: due_key.1,
            link_gen: state.link_gen,
            group: Ipv6Addr::from_u128(due_key.2),
            is_v2: state.is_v2,
            sources: if state.report_whole_group {
                AdmittedVec::new(HeapClass::SocketPayload)
            } else {
                state.sources
            },
        });
    }
}

/// Per-`(net_ns_id, ifindex, group)` rate limiter for immediate short-MRD MLD Query
/// responses (max 4/sec per distinct group so distinct joined groups with short
/// deadlines never starve one another while duplicate queries for the same group
/// stay rate-limited).
pub fn allow_mld_query_reply(net_ns_id: u64, ifindex: u32, group: Ipv6Addr, now_ms: u64) -> bool {
    let mut tbl = MLD_MULTICAST_TABLE.lock();
    if !ifindex_live_for_mld(net_ns_id, ifindex) {
        return false;
    }
    let key = (net_ns_id, ifindex, group.to_u128());
    if let Some((win_start, count)) = tbl.query_rl.get_mut(&key) {
        if now_ms.saturating_sub(*win_start) >= 1000 {
            *win_start = now_ms;
            *count = 1;
            return true;
        }
        if *count < MLD_QUERY_RL_MAX_PER_SEC {
            *count += 1;
            return true;
        }
        return false;
    }
    // Enforce per-namespace share and root reserve (#457 net-filter-l2l3-14) so a
    // single namespace flooding distinct multicast group queries cannot exhaust
    // the table for unrelated namespaces or root.
    if net_ns_id != 0 {
        let mut ns_count = tbl
            .query_rl
            .range((net_ns_id, 0, 0)..=(net_ns_id, u32::MAX, u128::MAX))
            .count();
        if ns_count >= MAX_MLD_QUERY_RL_PER_NS {
            let expired = tbl.query_rl.retain_range(
                (net_ns_id, 0, 0)..=(net_ns_id, u32::MAX, u128::MAX),
                |_, (win_start, _)| now_ms.saturating_sub(*win_start) < 1000,
            );
            ns_count = ns_count.saturating_sub(expired);
        }
        if ns_count >= MAX_MLD_QUERY_RL_PER_NS {
            return false;
        }
        let non_root_cap = MAX_MLD_QUERY_RL_ENTRIES.saturating_sub(MLD_QUERY_RL_ROOT_RESERVE);
        let root_count = tbl
            .query_rl
            .range((0, 0, 0)..=(0, u32::MAX, u128::MAX))
            .count();
        if tbl.query_rl.len().saturating_sub(root_count) >= non_root_cap {
            tbl.query_rl
                .retain(|_, (win_start, _)| now_ms.saturating_sub(*win_start) < 1000);
            let root_count_after = tbl
                .query_rl
                .range((0, 0, 0)..=(0, u32::MAX, u128::MAX))
                .count();
            if tbl.query_rl.len().saturating_sub(root_count_after) >= non_root_cap {
                return false;
            }
        }
    }
    if tbl.query_rl.len() >= MAX_MLD_QUERY_RL_ENTRIES {
        tbl.query_rl
            .retain(|_, (win_start, _)| now_ms.saturating_sub(*win_start) < 1000);
    }
    if tbl.query_rl.len() >= MAX_MLD_QUERY_RL_ENTRIES {
        if net_ns_id == 0 {
            // Reclaim the oldest non-root bucket so root is never starved by tenants.
            let victim = tbl
                .query_rl
                .range((1, 0, 0)..=(u64::MAX, u32::MAX, u128::MAX))
                .min_by_key(|(_, &(win_start, _))| win_start)
                .map(|(&k, _)| k);
            if let Some(v) = victim {
                tbl.query_rl.remove(&v);
            } else {
                return false;
            }
        } else {
            return false;
        }
    }
    if tbl.query_rl.ensure_capacity_for(1).is_err() {
        return false;
    }
    let _ = tbl.query_rl.insert_unique_reserved(key, (now_ms, 1));
    true
}

/// Record observation of an MLDv1 Query on `(net_ns_id, ifindex)` at `now_ms`,
/// activating RFC 3810 §8.2.1 MLDv1 compatibility mode for that interface.
pub fn note_mld_v1_querier(net_ns_id: u64, ifindex: u32, now_ms: u64) {
    let expiry = now_ms.saturating_add(MLD_V1_COMPAT_TIMEOUT_MS);
    let mut tbl = MLD_MULTICAST_TABLE.lock();
    if !ifindex_live_for_mld(net_ns_id, ifindex) {
        return;
    }
    let key = (net_ns_id, ifindex);
    if let Some(cur) = tbl.v1_compat_until.get_mut(&key) {
        *cur = (*cur).max(expiry);
        return;
    }
    if tbl.v1_compat_until.len() >= MAX_MLD_COMPAT_ENTRIES {
        tbl.v1_compat_until.retain(|_, until| *until > now_ms);
    }
    if tbl.v1_compat_until.len() < MAX_MLD_COMPAT_ENTRIES
        && tbl.v1_compat_until.ensure_capacity_for(1).is_ok()
    {
        let _ = tbl.v1_compat_until.insert_unique_reserved(key, expiry);
    }
}

/// Returns `true` if `(net_ns_id, ifindex)` is currently in RFC 3810 §8 MLDv1 compatibility mode.
pub fn is_mld_v1_compat(net_ns_id: u64, ifindex: u32, now_ms: u64) -> bool {
    let tbl = MLD_MULTICAST_TABLE.lock();
    let active = tbl
        .v1_compat_until
        .get(&(net_ns_id, ifindex))
        .is_some_and(|&until| now_ms < until);
    active
}

/// Join an IPv6 multicast group in `net_ns_id` on `ifindex`.
///
/// Returns `Ok(true)` when this is the first host membership for
/// `(net_ns_id, group, ifindex)` (caller should emit an unsolicited MLD Report),
/// or `Ok(false)` when incrementing an existing membership refcount.
pub fn join_group_v6(
    net_ns_id: u64,
    group: Ipv6Addr,
    ifindex: u32,
) -> Result<bool, MldMulticastError> {
    if !group.is_multicast() {
        return Err(MldMulticastError::InvalidGroup);
    }
    let key = (net_ns_id, group.to_u128(), ifindex);
    let mut tbl = MLD_MULTICAST_TABLE.lock();
    if let Some(refcnt) = tbl.entries.get_mut(&key) {
        *refcnt = refcnt.saturating_add(1);
        return Ok(false);
    }
    let ns_count = tbl
        .entries
        .range((net_ns_id, 0, 0)..=(net_ns_id, u128::MAX, u32::MAX))
        .count();
    if ns_count >= MAX_IPV6_MULTICAST_GROUPS_PER_NS {
        return Err(MldMulticastError::NoMemory);
    }
    tbl.entries
        .ensure_capacity_for(1)
        .map_err(|_| MldMulticastError::NoMemory)?;
    let _ = tbl.entries.insert_unique_reserved(key, 1);
    // Cancel any superseded pending LEAVE retransmission under the same lock.
    let _ = tbl
        .unsolicited_reports
        .remove(&(net_ns_id, ifindex, group.to_u128()));
    Ok(true)
}

/// Leave an IPv6 multicast group in `net_ns_id` on `ifindex`.
///
/// Returns `true` when the last host membership for `(net_ns_id, group, ifindex)`
/// was removed (caller should emit an MLDv1 Done message).
pub fn leave_group_v6(net_ns_id: u64, group: Ipv6Addr, ifindex: u32) -> bool {
    let key = (net_ns_id, group.to_u128(), ifindex);
    let mut tbl = MLD_MULTICAST_TABLE.lock();
    let should_remove = match tbl.entries.get_mut(&key) {
        Some(refcnt) => {
            if *refcnt > 1 {
                *refcnt -= 1;
                false
            } else {
                true
            }
        }
        None => return false,
    };
    if should_remove {
        let _ = tbl.entries.remove(&key);
        // Cancel any superseded pending JOIN retransmission under the same lock.
        let _ = tbl
            .unsolicited_reports
            .remove(&(net_ns_id, ifindex, group.to_u128()));
        true
    } else {
        false
    }
}

/// Check if `(net_ns_id, ifindex)` has an active membership for `group` (or `ff02::1` All-Nodes).
pub fn is_member_v6(net_ns_id: u64, ifindex: u32, group: Ipv6Addr) -> bool {
    if !group.is_multicast() {
        return false;
    }
    if group == Ipv6Addr::ALL_NODES_LINK_LOCAL {
        return true;
    }
    let g_u128 = group.to_u128();
    let tbl = MLD_MULTICAST_TABLE.lock();
    tbl.entries.contains_key(&(net_ns_id, g_u128, ifindex))
}

/// Check if `(net_ns_id, ifindex)` has an explicit reportable membership for `group`
/// (excludes `ff02::1` All-Nodes and interface-local `ff01::/16` per RFC 2710 §5 / RFC 3810 §6).
pub fn is_explicit_member_v6(net_ns_id: u64, ifindex: u32, group: Ipv6Addr) -> bool {
    if !group.is_multicast() || group == Ipv6Addr::ALL_NODES_LINK_LOCAL || (group.0[1] & 0x0f) <= 1
    {
        return false;
    }
    let g_u128 = group.to_u128();
    let tbl = MLD_MULTICAST_TABLE.lock();
    tbl.entries.contains_key(&(net_ns_id, g_u128, ifindex))
}

/// Snapshot a page of reportable IPv6 multicast groups for `(net_ns_id, ifindex)` starting at
/// `skip` into `out` without allocating (excludes `ff02::1` and interface-local `ff01::/16`).
///
/// Returns `(written, has_more)` so callers can report all up to `MAX_IPV6_MULTICAST_GROUPS_PER_NS`
/// groups across multiple MLDv2 or MLDv1 packets without truncation.
pub fn joined_groups_v6_for_ns_if(
    net_ns_id: u64,
    ifindex: u32,
    skip: usize,
    out: &mut [Ipv6Addr],
) -> (usize, bool) {
    let tbl = MLD_MULTICAST_TABLE.lock();
    let mut seen = 0usize;
    let mut count = 0usize;
    let mut has_more = false;
    for (k, _) in tbl
        .entries
        .range((net_ns_id, 0, 0)..=(net_ns_id, u128::MAX, u32::MAX))
    {
        if k.2 != ifindex {
            continue;
        }
        let addr = Ipv6Addr::from_u128(k.1);
        if addr == Ipv6Addr::ALL_NODES_LINK_LOCAL || (addr.0[1] & 0x0f) <= 1 {
            continue;
        }
        if seen < skip {
            seen += 1;
            continue;
        }
        if count >= out.len() {
            has_more = true;
            break;
        }
        out[count] = addr;
        count += 1;
        seen += 1;
    }
    (count, has_more)
}

/// Remove all IPv6 multicast memberships and MLD timer/rate-limiter entries
/// bound to `(net_ns_id, ifindex)` when that interface is deleted or leaves
/// `net_ns_id`.
pub fn purge_ifindex(net_ns_id: u64, ifindex: u32) {
    if ifindex == 0 {
        return;
    }
    let mut tbl = MLD_MULTICAST_TABLE.lock();
    tbl.entries
        .retain(|k, _| !(k.0 == net_ns_id && k.2 == ifindex));
    tbl.v1_compat_until
        .retain(|k, _| !(k.0 == net_ns_id && k.1 == ifindex));
    tbl.query_rl
        .retain(|k, _| !(k.0 == net_ns_id && k.1 == ifindex));
    tbl.pending_reports
        .retain(|k, _| !(k.0 == net_ns_id && k.1 == ifindex));
    tbl.unsolicited_reports
        .retain(|k, _| !(k.0 == net_ns_id && k.1 == ifindex));
}

/// Remove all IPv6 multicast memberships and MLD compatibility timers owned by `net_ns_id`.
pub fn cleanup_namespace_v6(net_ns_id: u64) {
    let retired_query_rl = {
        let mut tbl = MLD_MULTICAST_TABLE.lock();
        tbl.entries.retain(|k, _| k.0 != net_ns_id);
        tbl.v1_compat_until.retain(|k, _| k.0 != net_ns_id);
        tbl.query_rl.retain(|k, _| k.0 != net_ns_id);
        tbl.pending_reports.retain(|k, _| k.0 != net_ns_id);
        tbl.unsolicited_reports.retain(|k, _| k.0 != net_ns_id);
        if tbl.query_rl.is_empty() {
            Some(core::mem::replace(
                &mut tbl.query_rl,
                AdmittedMap::new(HeapClass::SocketObject),
            ))
        } else {
            None
        }
    };
    drop(retired_query_rl);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mld_v1_and_v2_wire_roundtrip() {
        mm::publish_heap_budgets();
        let src = Ipv6Addr([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        let group = Ipv6Addr([0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x12, 0x34]);

        let mac = ipv6_multicast_mac(group);
        assert_eq!(mac, EthAddr([0x33, 0x33, 0x00, 0x00, 0x12, 0x34]));

        let rep = build_mld_v1_report(src, group);
        assert_eq!(
            parse_mld(src, group, &rep),
            Ok(MldMessage::V1Report { group })
        );

        let done = build_mld_v1_done(src, group);
        assert_eq!(
            parse_mld(src, Ipv6Addr::ALL_ROUTERS_LINK_LOCAL, &done),
            Ok(MldMessage::V1Done { group })
        );

        let mut bad = rep;
        bad[23] ^= 0xff;
        assert_eq!(parse_mld(src, group, &bad), Err(MldError::BadChecksum));

        let g2 = Ipv6Addr([0xff, 0x05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x56, 0x78]);
        let v2 = build_mld_v2_report(src, &[group, g2], MLDV2_MODE_IS_EXCLUDE)
            .expect("admitted MLDv2 report");
        assert_eq!(
            parse_mld(src, IPV6_ALL_MLD_V2_ROUTERS, v2.as_slice()),
            Ok(MldMessage::V2Report {
                num_records: 2,
                first_group: Some(group),
            })
        );
    }

    #[test]
    fn mld_membership_refcount_and_ns_cleanup() {
        mm::publish_heap_budgets();
        let ns = 88_202;
        let group = Ipv6Addr([0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xaa, 0xbb]);
        let group2 = Ipv6Addr([0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xaa, 0xbc]);

        assert!(!is_member_v6(ns, 1, group));
        assert!(is_member_v6(ns, 1, Ipv6Addr::ALL_NODES_LINK_LOCAL));
        assert!(!is_explicit_member_v6(
            ns,
            1,
            Ipv6Addr::ALL_NODES_LINK_LOCAL
        ));
        assert_eq!(
            join_group_v6(ns, Ipv6Addr::LOOPBACK, 1),
            Err(MldMulticastError::InvalidGroup)
        );

        // Interface-scoped membership isolation: joined on ifindex 1 != joined on ifindex 2.
        assert_eq!(join_group_v6(ns, group, 1), Ok(true));
        assert!(is_member_v6(ns, 1, group));
        assert!(is_explicit_member_v6(ns, 1, group));
        assert!(!is_member_v6(ns, 2, group));
        assert!(!is_explicit_member_v6(ns, 2, group));
        assert_eq!(join_group_v6(ns, group, 1), Ok(false));
        assert!(!leave_group_v6(ns, group, 1));
        assert!(is_member_v6(ns, 1, group));
        assert!(leave_group_v6(ns, group, 1));
        assert!(!is_member_v6(ns, 1, group));

        // Pagination across multiple groups on ifindex 2.
        assert_eq!(join_group_v6(ns, group, 2), Ok(true));
        assert_eq!(join_group_v6(ns, group2, 2), Ok(true));
        let mut page1 = [Ipv6Addr::UNSPECIFIED; 1];
        assert_eq!(joined_groups_v6_for_ns_if(ns, 2, 0, &mut page1), (1, true));
        let mut page2 = [Ipv6Addr::UNSPECIFIED; 1];
        assert_eq!(joined_groups_v6_for_ns_if(ns, 2, 1, &mut page2), (1, false));
        assert_ne!(page1[0], page2[0]);

        // MLDv1 compatibility mode is interface-scoped and expires cleanly.
        assert!(!is_mld_v1_compat(ns, 2, 1_000));
        note_mld_v1_querier(ns, 2, 1_000);
        assert!(is_mld_v1_compat(ns, 2, 50_000));
        assert!(!is_mld_v1_compat(ns, 1, 50_000));
        assert!(!is_mld_v1_compat(ns, 2, 1_000 + MLD_V1_COMPAT_TIMEOUT_MS));

        cleanup_namespace_v6(ns);
        assert!(!is_member_v6(ns, 2, group));
        assert!(!is_mld_v1_compat(ns, 2, 50_000));
    }

    #[test]
    fn mld_query_rate_limiter_isolates_namespaces_and_preserves_root() {
        let _ct_serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns_noisy = 88_457_101;
        let ns_victim = 88_457_102;
        let now_ms = 50_000;
        let mk_group = |idx: u16| {
            let b = idx.to_be_bytes();
            Ipv6Addr([0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b[0], b[1]])
        };

        // Flood distinct groups in `ns_noisy` beyond per-namespace share.
        let mut admitted_noisy = 0usize;
        for i in 1..=(MAX_MLD_QUERY_RL_PER_NS as u16 + 20) {
            if allow_mld_query_reply(ns_noisy, 1, mk_group(i), now_ms) {
                admitted_noisy += 1;
            }
        }
        assert_eq!(
            admitted_noisy, MAX_MLD_QUERY_RL_PER_NS,
            "noisy tenant must be capped at its per-namespace share"
        );

        // Unrelated tenant namespace and root namespace must still be admitted.
        assert!(
            allow_mld_query_reply(ns_victim, 1, mk_group(0x9001), now_ms),
            "unrelated namespace must not be starved by noisy tenant"
        );
        assert!(
            allow_mld_query_reply(0, 1, mk_group(0x9002), now_ms),
            "root namespace must remain admitted under tenant flood"
        );

        cleanup_namespace_v6(ns_noisy);
        cleanup_namespace_v6(ns_victim);
        let retired_query_rl = {
            let mut tbl = MLD_MULTICAST_TABLE.lock();
            tbl.query_rl.remove(&(0, 1, mk_group(0x9002).to_u128()));
            if tbl.query_rl.is_empty() {
                Some(core::mem::replace(
                    &mut tbl.query_rl,
                    AdmittedMap::new(HeapClass::SocketObject),
                ))
            } else {
                None
            }
        };
        drop(retired_query_rl);
    }

    #[test]
    fn mld_query_rl_expiry_recovery_non_root_cap_and_root_reserve_eviction() {
        let _ct_serial = crate::conntrack::GLOBAL_CONNTRACK_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        MLD_MULTICAST_TABLE.lock().query_rl.clear();

        let mk_group = |idx: u16| {
            let b = idx.to_be_bytes();
            Ipv6Addr([0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b[0], b[1]])
        };

        // 1. Per-namespace `retain_range` recovery after advancing `now_ms += 1000`.
        let ns_recover = 88_457_201;
        let t0 = 100_000u64;
        for i in 1..=(MAX_MLD_QUERY_RL_PER_NS as u16) {
            assert!(allow_mld_query_reply(ns_recover, 1, mk_group(i), t0));
        }
        assert!(
            !allow_mld_query_reply(ns_recover, 1, mk_group(200), t0 + 999),
            "buckets must remain capped before 1000ms window elapses"
        );
        let t1 = t0 + 1_000;
        for i in 200..(200 + MAX_MLD_QUERY_RL_PER_NS as u16) {
            assert!(
                allow_mld_query_reply(ns_recover, 1, mk_group(i), t1),
                "retain_range must recover all expired per-ns buckets at now_ms += 1000"
            );
        }
        assert!(
            !allow_mld_query_reply(ns_recover, 1, mk_group(400), t1),
            "per-ns cap must re-engage after filling refreshed window"
        );
        cleanup_namespace_v6(ns_recover);

        // 2. Saturate 15 non-root namespaces (15 * 64 = 960 = non_root_cap).
        let base_ns = 88_457_300u64;
        let t_base = 200_000u64;
        let oldest_group = mk_group(1);
        let oldest_key = (base_ns, 1u32, oldest_group.to_u128());
        let mut admitted_non_root = 0usize;
        for ns_idx in 0..15u64 {
            let ns = base_ns + ns_idx;
            for g in 1..=(MAX_MLD_QUERY_RL_PER_NS as u16) {
                let ts = if ns_idx == 0 && g == 1 {
                    t_base
                } else {
                    t_base + 100 + ns_idx
                };
                assert!(allow_mld_query_reply(ns, 1, mk_group(g), ts));
                admitted_non_root += 1;
            }
        }
        assert_eq!(
            admitted_non_root,
            MAX_MLD_QUERY_RL_ENTRIES - MLD_QUERY_RL_ROOT_RESERVE
        );

        // 16th non-root namespace is rejected while `non_root_cap` is full.
        let t_now = t_base + 500;
        assert!(
            !allow_mld_query_reply(base_ns + 15, 1, mk_group(1), t_now),
            "16th non-root namespace must be rejected once non_root_cap (960) is saturated"
        );

        // Root (`ns=0`) admits all `MLD_QUERY_RL_ROOT_RESERVE` (64) buckets without eviction.
        for g in 1..=(MLD_QUERY_RL_ROOT_RESERVE as u16) {
            assert!(
                allow_mld_query_reply(0, 1, mk_group(g), t_now),
                "root must be admitted into MLD_QUERY_RL_ROOT_RESERVE slot {g}"
            );
        }
        {
            let tbl = MLD_MULTICAST_TABLE.lock();
            assert_eq!(tbl.query_rl.len(), MAX_MLD_QUERY_RL_ENTRIES);
            assert!(tbl.query_rl.contains_key(&oldest_key));
        }

        // Admitting a 65th root bucket past 1024 evicts the oldest non-root bucket.
        let root_extra = mk_group((MLD_QUERY_RL_ROOT_RESERVE as u16) + 1);
        assert!(
            allow_mld_query_reply(0, 1, root_extra, t_now),
            "root must admit past 1024 by evicting the oldest non-root bucket"
        );
        {
            let tbl = MLD_MULTICAST_TABLE.lock();
            assert_eq!(tbl.query_rl.len(), MAX_MLD_QUERY_RL_ENTRIES);
            assert!(
                !tbl.query_rl.contains_key(&oldest_key),
                "oldest non-root bucket must be evicted when root exceeds 1024"
            );
            assert!(tbl
                .query_rl
                .contains_key(&(base_ns + 1, 1, mk_group(1).to_u128())));
            assert!(tbl.query_rl.contains_key(&(0, 1, root_extra.to_u128())));
        }

        for ns_idx in 0..16u64 {
            cleanup_namespace_v6(base_ns + ns_idx);
        }
        let retired_query_rl = {
            let mut tbl = MLD_MULTICAST_TABLE.lock();
            tbl.query_rl.retain(|k, _| k.0 != 0);
            if tbl.query_rl.is_empty() {
                Some(core::mem::replace(
                    &mut tbl.query_rl,
                    AdmittedMap::new(HeapClass::SocketObject),
                ))
            } else {
                None
            }
        };
        drop(retired_query_rl);
    }
}
