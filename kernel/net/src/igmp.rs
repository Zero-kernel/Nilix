//! IGMPv2/v3 (RFC 2236 / RFC 3376) and IPv4 Multicast Group Management
//!
//! Provides:
//! - IGMPv2/v3 wire parsing and serialization with RFC 1071 Internet checksums
//! - Per-namespace admitted multicast group membership table with reference counts
//! - RFC 1112 IPv4 multicast MAC mapping (`01:00:5e:xx:xx:xx`)

use spin::Mutex;

use crate::admitted::{AdmittedMap, WirePacket};
use crate::ipv4::{compute_checksum, Ipv4Addr};
use mm::HeapClass;

// ============================================================================
// IGMP Wire Constants (RFC 2236 / RFC 3376)
// ============================================================================

/// IPv4 protocol number for IGMP.
pub const IGMP_PROTO: u8 = 2;

/// IGMP Membership Query (v1/v2/v3).
pub const IGMP_MEMBERSHIP_QUERY: u8 = 0x11;

/// IGMPv1 Membership Report.
pub const IGMP_V1_MEMBERSHIP_REPORT: u8 = 0x12;

/// IGMPv2 Membership Report.
pub const IGMP_V2_MEMBERSHIP_REPORT: u8 = 0x16;

/// IGMPv2 Leave Group.
pub const IGMP_V2_LEAVE_GROUP: u8 = 0x17;

/// IGMPv3 Membership Report.
pub const IGMP_V3_MEMBERSHIP_REPORT: u8 = 0x22;

/// IGMPv3 Group Record Type: MODE_IS_INCLUDE.
pub const IGMPV3_MODE_IS_INCLUDE: u8 = 1;

/// IGMPv3 Group Record Type: MODE_IS_EXCLUDE (joined all sources).
pub const IGMPV3_MODE_IS_EXCLUDE: u8 = 2;

/// IGMPv3 Group Record Type: CHANGE_TO_INCLUDE_MODE (leave group).
pub const IGMPV3_CHANGE_TO_INCLUDE: u8 = 3;

/// IGMPv3 Group Record Type: CHANGE_TO_EXCLUDE_MODE (join group).
pub const IGMPV3_CHANGE_TO_EXCLUDE: u8 = 4;

/// Minimum length of an IGMPv1/v2 message in bytes.
pub const IGMP_V2_LEN: usize = 8;

/// Minimum length of an IGMPv3 Membership Query in bytes.
pub const IGMP_V3_QUERY_MIN_LEN: usize = 12;

/// Minimum length of an IGMPv3 Membership Report header in bytes.
pub const IGMP_V3_REPORT_HEADER_LEN: usize = 8;

/// Maximum distinct `(group, ifindex)` multicast memberships per namespace.
pub const MAX_MULTICAST_GROUPS_PER_NS: usize = 256;

/// Maximum multicast groups a single socket may join (`IP_MAX_MEMBERSHIPS`).
pub const IP_MAX_MEMBERSHIPS: usize = 20;

/// Default IPv4 multicast TTL (RFC 1112 §6.1: link-local scope unless raised).
pub const DEFAULT_IP_MULTICAST_TTL: u8 = 1;

// ============================================================================
// IGMP Errors & Parsed Message Types
// ============================================================================

/// IGMP parsing or serialization error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IgmpError {
    /// Packet shorter than minimum header size.
    Truncated,
    /// Invalid RFC 1071 Internet checksum.
    BadChecksum,
    /// Unsupported IGMP message type.
    UnsupportedType(u8),
    /// Allocation or admission failure.
    NoMemory,
}

/// Multicast membership management error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MulticastError {
    /// Address is not in the IPv4 multicast range (`224.0.0.0/4`).
    InvalidGroup,
    /// Namespace multicast group table is full or heap admission failed.
    NoMemory,
}

/// Parsed IGMPv2/v3 message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IgmpMessage {
    /// Membership Query (group `0.0.0.0` = General Query, non-zero = Group-Specific).
    MembershipQuery {
        max_resp_code: u8,
        group: Ipv4Addr,
        is_v3: bool,
    },
    /// IGMPv1/v2 Membership Report for a single group.
    V2Report { group: Ipv4Addr },
    /// IGMPv2 Leave Group for a single group.
    V2Leave { group: Ipv4Addr },
    /// IGMPv3 Membership Report containing one or more group records.
    V3Report {
        num_records: u16,
        first_group: Option<Ipv4Addr>,
    },
}

// ============================================================================
// Wire Parser & Serializers
// ============================================================================

/// Parse and verify an incoming IGMPv2/v3 payload.
pub fn parse_igmp(data: &[u8]) -> Result<IgmpMessage, IgmpError> {
    if data.len() < IGMP_V2_LEN {
        return Err(IgmpError::Truncated);
    }
    if compute_checksum(data, data.len()) != 0 {
        return Err(IgmpError::BadChecksum);
    }

    let msg_type = data[0];
    let max_resp_code = data[1];
    let group = Ipv4Addr([data[4], data[5], data[6], data[7]]);

    match msg_type {
        IGMP_MEMBERSHIP_QUERY => {
            let is_v3 = data.len() >= IGMP_V3_QUERY_MIN_LEN;
            Ok(IgmpMessage::MembershipQuery {
                max_resp_code,
                group,
                is_v3,
            })
        }
        IGMP_V1_MEMBERSHIP_REPORT | IGMP_V2_MEMBERSHIP_REPORT => {
            Ok(IgmpMessage::V2Report { group })
        }
        IGMP_V2_LEAVE_GROUP => Ok(IgmpMessage::V2Leave { group }),
        IGMP_V3_MEMBERSHIP_REPORT => {
            let num_records = u16::from_be_bytes([data[6], data[7]]);
            let first_group = if num_records > 0 && data.len() >= IGMP_V3_REPORT_HEADER_LEN + 8 {
                Some(Ipv4Addr([data[12], data[13], data[14], data[15]]))
            } else {
                None
            };
            Ok(IgmpMessage::V3Report {
                num_records,
                first_group,
            })
        }
        other => Err(IgmpError::UnsupportedType(other)),
    }
}

/// Serialize an 8-byte IGMPv2 Membership Report (type `0x16`).
pub fn build_igmp_v2_report(group: Ipv4Addr) -> [u8; IGMP_V2_LEN] {
    let mut buf = [0u8; IGMP_V2_LEN];
    buf[0] = IGMP_V2_MEMBERSHIP_REPORT;
    buf[1] = 0;
    buf[4..8].copy_from_slice(&group.0);
    let csum = compute_checksum(&buf, buf.len());
    buf[2..4].copy_from_slice(&csum.to_be_bytes());
    buf
}

/// Serialize an 8-byte IGMPv2 Leave Group message (type `0x17`).
pub fn build_igmp_v2_leave(group: Ipv4Addr) -> [u8; IGMP_V2_LEN] {
    let mut buf = [0u8; IGMP_V2_LEN];
    buf[0] = IGMP_V2_LEAVE_GROUP;
    buf[1] = 0;
    buf[4..8].copy_from_slice(&group.0);
    let csum = compute_checksum(&buf, buf.len());
    buf[2..4].copy_from_slice(&csum.to_be_bytes());
    buf
}

/// Serialize an IGMPv3 Membership Report (type `0x22`) into an admitted `WirePacket`.
pub fn build_igmp_v3_report(groups: &[Ipv4Addr], record_type: u8) -> Result<WirePacket, IgmpError> {
    let count = groups.len().min(u16::MAX as usize);
    let total_len = IGMP_V3_REPORT_HEADER_LEN
        .checked_add(count.saturating_mul(8))
        .ok_or(IgmpError::NoMemory)?;
    let mut pkt = WirePacket::try_zeroed(total_len).map_err(|_| IgmpError::NoMemory)?;
    let buf = pkt.as_mut_slice();
    buf[0] = IGMP_V3_MEMBERSHIP_REPORT;
    buf[1] = 0;
    buf[4] = 0;
    buf[5] = 0;
    buf[6..8].copy_from_slice(&(count as u16).to_be_bytes());
    for (idx, group) in groups.iter().take(count).enumerate() {
        let off = IGMP_V3_REPORT_HEADER_LEN + idx * 8;
        buf[off] = record_type;
        buf[off + 1] = 0; // Aux Data Len
        buf[off + 2] = 0; // Num Sources hi
        buf[off + 3] = 0; // Num Sources lo
        buf[off + 4..off + 8].copy_from_slice(&group.0);
    }
    let csum = compute_checksum(buf, buf.len());
    buf[2..4].copy_from_slice(&csum.to_be_bytes());
    Ok(pkt)
}

// ============================================================================
// Per-Namespace Multicast Group Membership Table
// ============================================================================

/// Keyed by `(net_ns_id, group_be_u32, ifindex)`.
type MulticastKey = (u64, u32, u32);

struct MulticastTable {
    entries: AdmittedMap<MulticastKey, u32>,
}

impl MulticastTable {
    const fn new() -> Self {
        Self {
            entries: AdmittedMap::new(HeapClass::SocketObject),
        }
    }
}

static MULTICAST_TABLE: Mutex<MulticastTable> = Mutex::new(MulticastTable::new());

/// Join an IPv4 multicast group in `net_ns_id` on `ifindex` (0 = default/any).
///
/// Returns `Ok(true)` when this is the first host membership for `(net_ns_id, group, ifindex)`
/// (indicating an unsolicited IGMP Membership Report should be emitted), or `Ok(false)`
/// when the refcount was incremented on an existing membership.
pub fn join_group(net_ns_id: u64, group: Ipv4Addr, ifindex: u32) -> Result<bool, MulticastError> {
    if !group.is_multicast() {
        return Err(MulticastError::InvalidGroup);
    }
    let key = (net_ns_id, u32::from_be_bytes(group.0), ifindex);
    let mut tbl = MULTICAST_TABLE.lock();
    if let Some(refcnt) = tbl.entries.get_mut(&key) {
        *refcnt = refcnt.saturating_add(1);
        return Ok(false);
    }
    let ns_count = tbl
        .entries
        .range((net_ns_id, 0, 0)..=(net_ns_id, u32::MAX, u32::MAX))
        .count();
    if ns_count >= MAX_MULTICAST_GROUPS_PER_NS {
        return Err(MulticastError::NoMemory);
    }
    tbl.entries
        .ensure_capacity_for(1)
        .map_err(|_| MulticastError::NoMemory)?;
    let _ = tbl.entries.insert_unique_reserved(key, 1);
    Ok(true)
}

/// Leave an IPv4 multicast group in `net_ns_id` on `ifindex`.
///
/// Returns `true` when the last host membership for `(net_ns_id, group, ifindex)`
/// was removed (indicating an IGMPv2 Leave Group message should be emitted).
pub fn leave_group(net_ns_id: u64, group: Ipv4Addr, ifindex: u32) -> bool {
    let key = (net_ns_id, u32::from_be_bytes(group.0), ifindex);
    let mut tbl = MULTICAST_TABLE.lock();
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
        true
    } else {
        false
    }
}

/// Check if `net_ns_id` has an active membership for `group` (or `224.0.0.1` All-Hosts).
pub fn is_member(net_ns_id: u64, group: Ipv4Addr) -> bool {
    if !group.is_multicast() {
        return false;
    }
    if group == Ipv4Addr::ALL_HOSTS_MULTICAST {
        return true;
    }
    let group_be = u32::from_be_bytes(group.0);
    let tbl = MULTICAST_TABLE.lock();
    let found = tbl
        .entries
        .range((net_ns_id, group_be, 0)..=(net_ns_id, group_be, u32::MAX))
        .next()
        .is_some();
    found
}

/// Check if `net_ns_id` has an explicit membership for `group` (excludes
/// implicit `224.0.0.1` All-Hosts per RFC 2236 §6 / RFC 3376 §5.2, which MUST
/// never be reported in IGMP Membership Reports).
pub fn is_explicit_member(net_ns_id: u64, group: Ipv4Addr) -> bool {
    if !group.is_multicast() || group == Ipv4Addr::ALL_HOSTS_MULTICAST {
        return false;
    }
    let group_be = u32::from_be_bytes(group.0);
    let tbl = MULTICAST_TABLE.lock();
    let found = tbl
        .entries
        .range((net_ns_id, group_be, 0)..=(net_ns_id, group_be, u32::MAX))
        .next()
        .is_some();
    found
}

/// Snapshot distinct reportable multicast groups for `net_ns_id` into `out`
/// without allocating (always excludes `224.0.0.1` per RFC 2236 §6 / RFC 3376 §5.2).
pub fn joined_groups_for_ns(net_ns_id: u64, out: &mut [Ipv4Addr]) -> usize {
    let tbl = MULTICAST_TABLE.lock();
    let mut count = 0usize;
    for (k, _) in tbl
        .entries
        .range((net_ns_id, 0, 0)..=(net_ns_id, u32::MAX, u32::MAX))
    {
        let addr = Ipv4Addr(k.1.to_be_bytes());
        if addr == Ipv4Addr::ALL_HOSTS_MULTICAST {
            continue;
        }
        if !out[..count].contains(&addr) {
            if count >= out.len() {
                break;
            }
            out[count] = addr;
            count += 1;
        }
    }
    count
}

/// Remove all IPv4 multicast memberships bound to `(net_ns_id, ifindex)` when
/// that interface is deleted or leaves `net_ns_id`.
pub fn purge_ifindex(net_ns_id: u64, ifindex: u32) {
    if ifindex == 0 {
        return;
    }
    let mut tbl = MULTICAST_TABLE.lock();
    tbl.entries
        .retain(|k, _| !(k.0 == net_ns_id && k.2 == ifindex));
}

/// Remove all multicast memberships owned by `net_ns_id` during namespace teardown.
pub fn cleanup_namespace(net_ns_id: u64) {
    let mut tbl = MULTICAST_TABLE.lock();
    tbl.entries.retain(|k, _| k.0 != net_ns_id);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn igmp_v2_and_v3_wire_roundtrip() {
        let group = Ipv4Addr::new(239, 1, 2, 3);
        let rep = build_igmp_v2_report(group);
        assert_eq!(parse_igmp(&rep), Ok(IgmpMessage::V2Report { group }));

        let leave = build_igmp_v2_leave(group);
        assert_eq!(parse_igmp(&leave), Ok(IgmpMessage::V2Leave { group }));

        // Corrupt checksum must be rejected
        let mut bad = rep;
        bad[7] ^= 0xff;
        assert_eq!(parse_igmp(&bad), Err(IgmpError::BadChecksum));

        // IGMPv3 multi-group report roundtrip
        let g2 = Ipv4Addr::new(239, 10, 20, 30);
        let v3 = build_igmp_v3_report(&[group, g2], IGMPV3_CHANGE_TO_EXCLUDE)
            .expect("admitted v3 report");
        assert_eq!(
            parse_igmp(v3.as_slice()),
            Ok(IgmpMessage::V3Report {
                num_records: 2,
                first_group: Some(group),
            })
        );
    }

    #[test]
    fn multicast_membership_refcount_and_ns_cleanup() {
        mm::publish_heap_budgets();
        let ns = 99_101;
        let group = Ipv4Addr::new(239, 42, 0, 1);

        assert!(!is_member(ns, group));
        assert!(is_member(ns, Ipv4Addr::ALL_HOSTS_MULTICAST));
        assert_eq!(
            join_group(ns, Ipv4Addr::new(10, 0, 0, 1), 0),
            Err(MulticastError::InvalidGroup)
        );

        assert_eq!(join_group(ns, group, 0), Ok(true));
        assert!(is_member(ns, group));
        assert_eq!(join_group(ns, group, 0), Ok(false));
        assert!(!leave_group(ns, group, 0));
        assert!(is_member(ns, group));
        assert!(leave_group(ns, group, 0));
        assert!(!is_member(ns, group));

        assert_eq!(join_group(ns, group, 2), Ok(true));
        cleanup_namespace(ns);
        assert!(!is_member(ns, group));
    }
}
