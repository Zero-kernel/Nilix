//! IPv6 (RFC 8200), ICMPv6 (RFC 4443), and NDP (RFC 4861) support for Zero-OS.
//!
//! Provides strict, allocation-free header parsing/serialization, RFC 8200 §8.1
//! upper-layer pseudo-header checksum computation (for ICMPv6, UDP, and TCP),
//! IPv4-mapped dual-stack conversion (`::ffff:a.b.c.d`), EUI-64 link-local address
//! derivation (`fe80::`), ICMPv6 Echo Reply, and NDP Neighbor Solicitation /
//! Neighbor Advertisement wire framing.

#[cfg(test)]
use alloc::vec::Vec;

use crate::ethernet::EthAddr;
use crate::ipv4::Ipv4Addr;

/// Fixed IPv6 header length (RFC 8200 §3).
pub const IPV6_HEADER_LEN: usize = 40;

/// Default IPv6 hop limit.
pub const DEFAULT_IPV6_HOP_LIMIT: u8 = 64;

/// IPv6 Next Header values.
pub const IPV6_NEXT_HOP_BY_HOP: u8 = 0;
pub const IPV6_NEXT_TCP: u8 = 6;
pub const IPV6_NEXT_UDP: u8 = 17;
pub const IPV6_NEXT_ICMPV6: u8 = 58;
pub const IPV6_NEXT_NO_NEXT: u8 = 59;

/// ICMPv6 message types (RFC 4443 / RFC 4861).
pub const ICMPV6_TYPE_DEST_UNREACHABLE: u8 = 1;
pub const ICMPV6_TYPE_PACKET_TOO_BIG: u8 = 2;
pub const ICMPV6_TYPE_TIME_EXCEEDED: u8 = 3;
pub const ICMPV6_TYPE_ECHO_REQUEST: u8 = 128;
pub const ICMPV6_TYPE_ECHO_REPLY: u8 = 129;
pub const ICMPV6_TYPE_NEIGHBOR_SOLICITATION: u8 = 135;
pub const ICMPV6_TYPE_NEIGHBOR_ADVERTISEMENT: u8 = 136;

/// NDP option types (RFC 4861 §4.6).
pub const NDP_OPT_SOURCE_LINK_LAYER: u8 = 1;
pub const NDP_OPT_TARGET_LINK_LAYER: u8 = 2;

/// NDP Neighbor Advertisement flags (RFC 4861 §4.4).
pub const NDP_NA_FLAG_ROUTER: u32 = 0x8000_0000;
pub const NDP_NA_FLAG_SOLICITED: u32 = 0x4000_0000;
pub const NDP_NA_FLAG_OVERRIDE: u32 = 0x2000_0000;

/// 128-bit IPv6 address in network byte order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Ipv6Addr(pub [u8; 16]);

impl Ipv6Addr {
    /// Unspecified address `::`.
    pub const UNSPECIFIED: Self = Self([0; 16]);

    /// Loopback address `::1`.
    pub const LOOPBACK: Self = Self([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);

    /// All-nodes link-local multicast `ff02::1`.
    pub const ALL_NODES_LINK_LOCAL: Self =
        Self([0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);

    /// All-routers link-local multicast `ff02::2`.
    pub const ALL_ROUTERS_LINK_LOCAL: Self =
        Self([0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2]);

    /// Link-local prefix `fe80::`.
    pub const LINK_LOCAL_PREFIX: Self =
        Self([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);

    #[inline]
    pub const fn from_octets(octets: [u8; 16]) -> Self {
        Self(octets)
    }

    #[inline]
    pub const fn octets(&self) -> [u8; 16] {
        self.0
    }

    #[inline]
    pub const fn to_u128(&self) -> u128 {
        u128::from_be_bytes(self.0)
    }

    #[inline]
    pub const fn from_u128(v: u128) -> Self {
        Self(v.to_be_bytes())
    }

    #[inline]
    pub fn is_unspecified(&self) -> bool {
        self.0 == [0u8; 16]
    }

    #[inline]
    pub fn is_loopback(&self) -> bool {
        *self == Self::LOOPBACK
    }

    #[inline]
    pub fn is_multicast(&self) -> bool {
        self.0[0] == 0xff
    }

    #[inline]
    pub fn is_link_local(&self) -> bool {
        self.0[0] == 0xfe && (self.0[1] & 0xc0) == 0x80
    }

    /// True for IPv4-mapped IPv6 addresses (`::ffff:0:0/96`, RFC 4291 §2.5.5.2).
    #[inline]
    pub fn is_ipv4_mapped(&self) -> bool {
        self.0[0..10] == [0; 10] && self.0[10] == 0xff && self.0[11] == 0xff
    }

    /// Construct `::ffff:a.b.c.d` from an IPv4 address.
    #[inline]
    pub const fn from_ipv4_mapped(v4: Ipv4Addr) -> Self {
        let o = v4.0;
        Self([
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, o[0], o[1], o[2], o[3],
        ])
    }

    /// Extract the embedded IPv4 address if this is `::ffff:a.b.c.d`.
    #[inline]
    pub fn to_ipv4_mapped(&self) -> Option<Ipv4Addr> {
        if self.is_ipv4_mapped() {
            Some(Ipv4Addr([self.0[12], self.0[13], self.0[14], self.0[15]]))
        } else {
            None
        }
    }

    /// Derive the RFC 4291 Modified EUI-64 link-local address (`fe80::...`) from a unicast MAC.
    /// Returns `None` if `mac` is zero or multicast.
    pub fn from_eui64(mac: EthAddr) -> Option<Self> {
        if mac.0 == [0u8; 6] || mac.is_multicast() {
            return None;
        }
        let m = mac.0;
        Some(Self([
            0xfe,
            0x80,
            0,
            0,
            0,
            0,
            0,
            0,
            m[0] ^ 0x02,
            m[1],
            m[2],
            0xff,
            0xfe,
            m[3],
            m[4],
            m[5],
        ]))
    }

    /// Compute the RFC 4291 §2.7.1 solicited-node multicast address (`ff02::1:ffXX:XXXX`).
    #[inline]
    pub const fn solicited_node_multicast(&self) -> Self {
        Self([
            0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x01, 0xff, self.0[13], self.0[14], self.0[15],
        ])
    }

    /// Mask this address to the top `prefix_len` bits (`0..=128`).
    #[inline]
    pub const fn mask_prefix(&self, prefix_len: u8) -> Self {
        if prefix_len == 0 {
            return Self::UNSPECIFIED;
        }
        if prefix_len >= 128 {
            return *self;
        }
        let mask = u128::MAX << (128 - prefix_len as u32);
        Self::from_u128(self.to_u128() & mask)
    }

    /// True if `self` falls inside `prefix/prefix_len` (`0..=128`).
    #[inline]
    pub fn matches_prefix(&self, prefix: Self, prefix_len: u8) -> bool {
        if prefix_len > 128 {
            return false;
        }
        self.mask_prefix(prefix_len) == prefix.mask_prefix(prefix_len)
    }
}

/// ICMPv6 Type: Parameter Problem (RFC 4443 §3.4).
pub const ICMPV6_TYPE_PARAM_PROBLEM: u8 = 4;

/// ICMPv6 Parameter Problem Code 2: Unrecognized IPv6 option encountered.
pub const ICMPV6_PARAM_UNRECOGNIZED_OPTION: u8 = 2;

/// Errors encountered while parsing an IPv6 packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ipv6Error {
    Truncated,
    InvalidVersion,
    InvalidPayloadLength,
    MulticastSource,
    InvalidChecksum,
    UnsupportedMessage,
    /// RFC 8200 §4.2 option action `01`: discard silently.
    UnrecognizedOptionDiscard,
    /// RFC 8200 §4.2 option actions `10` / `11`: discard and optionally send
    /// ICMPv6 Parameter Problem Code 2 pointing at `offset` in the IPv6 packet.
    UnrecognizedOptionParamProblem {
        offset: u32,
        send_on_multicast: bool,
    },
}

/// Parsed 40-byte IPv6 header (RFC 8200 §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ipv6Header {
    pub version: u8,
    pub traffic_class: u8,
    pub flow_label: u32,
    pub payload_len: u16,
    pub next_header: u8,
    pub hop_limit: u8,
    pub src: Ipv6Addr,
    pub dst: Ipv6Addr,
}

/// Parse an IPv6 packet and return `(header, payload_slice)`.
///
/// Rejects truncated packets, non-version-6 headers, payload lengths exceeding
/// the input buffer, and multicast source addresses (RFC 4291 §2.7).
pub fn parse_ipv6(data: &[u8]) -> Result<(Ipv6Header, &[u8]), Ipv6Error> {
    if data.len() < IPV6_HEADER_LEN {
        return Err(Ipv6Error::Truncated);
    }
    let ver_tc_fl = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
    let version = ((ver_tc_fl >> 28) & 0x0f) as u8;
    if version != 6 {
        return Err(Ipv6Error::InvalidVersion);
    }
    let traffic_class = ((ver_tc_fl >> 20) & 0xff) as u8;
    let flow_label = ver_tc_fl & 0x000f_ffff;
    let payload_len = u16::from_be_bytes([data[4], data[5]]);
    let next_header = data[6];
    let hop_limit = data[7];

    let mut src_bytes = [0u8; 16];
    src_bytes.copy_from_slice(&data[8..24]);
    let mut dst_bytes = [0u8; 16];
    dst_bytes.copy_from_slice(&data[24..40]);
    let src = Ipv6Addr(src_bytes);
    let dst = Ipv6Addr(dst_bytes);

    if src.is_multicast() {
        return Err(Ipv6Error::MulticastSource);
    }

    let total_len = IPV6_HEADER_LEN + payload_len as usize;
    if total_len > data.len() {
        return Err(Ipv6Error::InvalidPayloadLength);
    }

    let hdr = Ipv6Header {
        version,
        traffic_class,
        flow_label,
        payload_len,
        next_header,
        hop_limit,
        src,
        dst,
    };
    Ok((hdr, &data[IPV6_HEADER_LEN..total_len]))
}

/// Unwrap an IPv6 Hop-by-Hop Options extension header (`next_header == 0`,
/// RFC 8200 §4.3) immediately following the 40-byte base IPv6 header (used by
/// MLDv1/v2 Router Alert frames). Returns `(upper_next_header, upper_payload, has_mld_router_alert)`.
pub fn strip_hop_by_hop_header_with_ra(
    next_header: u8,
    payload: &[u8],
) -> Result<(u8, &[u8], bool), Ipv6Error> {
    if next_header != IPV6_NEXT_HOP_BY_HOP {
        return Ok((next_header, payload, false));
    }
    if payload.len() < 8 {
        return Err(Ipv6Error::Truncated);
    }
    let upper_next = payload[0];
    let ext_len = (usize::from(payload[1]) + 1) * 8;
    if ext_len > payload.len() {
        return Err(Ipv6Error::InvalidPayloadLength);
    }
    // Parse RFC 8200 §4.2 TLV options to verify RFC 2711 Router Alert (type 5, len 2, val 0 = MLD).
    let opts = &payload[2..ext_len];
    let mut i = 0usize;
    let mut has_mld_ra = false;
    while i < opts.len() {
        let opt_type = opts[i];
        if opt_type == 0 {
            // Pad1
            i += 1;
            continue;
        }
        if i + 2 > opts.len() {
            return Err(Ipv6Error::Truncated);
        }
        let opt_len = usize::from(opts[i + 1]);
        let opt_end = i + 2 + opt_len;
        if opt_end > opts.len() {
            return Err(Ipv6Error::InvalidPayloadLength);
        }
        if opt_type == 0x01 {
            // PadN (RFC 8200 §4.2): skip padding option.
        } else if opt_type == 0x05 {
            // RFC 2711 Router Alert option (must carry 2-byte value).
            if opt_len == 2 && opts[i + 2] == 0x00 && opts[i + 3] == 0x00 {
                has_mld_ra = true;
            }
        } else {
            // RFC 8200 §4.2: unrecognized option action is encoded in the two
            // highest-order bits of the Option Type.
            let offset = (IPV6_HEADER_LEN + 2 + i) as u32;
            match opt_type >> 6 {
                0b00 => {
                    // 00: skip over this option and continue processing.
                }
                0b01 => {
                    // 01: discard the packet.
                    return Err(Ipv6Error::UnrecognizedOptionDiscard);
                }
                0b10 => {
                    // 10: discard and send ICMPv6 Parameter Problem Code 2 even for multicast.
                    return Err(Ipv6Error::UnrecognizedOptionParamProblem {
                        offset,
                        send_on_multicast: true,
                    });
                }
                _ => {
                    // 11: discard and send ICMPv6 Parameter Problem Code 2 unless multicast.
                    return Err(Ipv6Error::UnrecognizedOptionParamProblem {
                        offset,
                        send_on_multicast: false,
                    });
                }
            }
        }
        i = opt_end;
    }
    Ok((upper_next, &payload[ext_len..], has_mld_ra))
}

/// Unwrap an IPv6 Hop-by-Hop Options extension header (`next_header == 0`,
/// RFC 8200 §4.3) immediately following the 40-byte base IPv6 header.
pub fn strip_hop_by_hop_header(next_header: u8, payload: &[u8]) -> Result<(u8, &[u8]), Ipv6Error> {
    let (upper_next, upper_payload, _) = strip_hop_by_hop_header_with_ra(next_header, payload)?;
    Ok((upper_next, upper_payload))
}

/// Serialize a 40-byte IPv6 header.
pub fn build_ipv6_header(
    src: Ipv6Addr,
    dst: Ipv6Addr,
    next_header: u8,
    payload_len: u16,
    hop_limit: u8,
    traffic_class: u8,
    flow_label: u32,
) -> [u8; IPV6_HEADER_LEN] {
    let eff_hop = if hop_limit == 0 {
        DEFAULT_IPV6_HOP_LIMIT
    } else {
        hop_limit
    };
    build_ipv6_header_verbatim(
        src,
        dst,
        next_header,
        payload_len,
        eff_hop,
        traffic_class,
        flow_label,
    )
}

/// Build an IPv6 header writing `hop_limit` verbatim (preserving explicit `0`
/// for local delivery of `IPV6_HOPLIMIT = 0` cmsgs).
pub fn build_ipv6_header_verbatim(
    src: Ipv6Addr,
    dst: Ipv6Addr,
    next_header: u8,
    payload_len: u16,
    hop_limit: u8,
    traffic_class: u8,
    flow_label: u32,
) -> [u8; IPV6_HEADER_LEN] {
    let mut out = [0u8; IPV6_HEADER_LEN];
    let ver_tc_fl: u32 = (6u32 << 28) | ((traffic_class as u32) << 20) | (flow_label & 0x000f_ffff);
    out[0..4].copy_from_slice(&ver_tc_fl.to_be_bytes());
    out[4..6].copy_from_slice(&payload_len.to_be_bytes());
    out[6] = next_header;
    out[7] = hop_limit;
    out[8..24].copy_from_slice(&src.0);
    out[24..40].copy_from_slice(&dst.0);
    out
}

/// Compute the RFC 8200 §8.1 upper-layer Internet checksum (TCP, UDP, ICMPv6)
/// over the IPv6 pseudo-header (`src`, `dst`, `upper_len`, `next_header`) + `payload`.
///
/// The caller must zero the checksum field inside `payload` before calling
/// when generating a checksum; when verifying a received packet, a valid
/// packet yields `0`.
pub fn compute_ipv6_upper_checksum(
    src: Ipv6Addr,
    dst: Ipv6Addr,
    next_header: u8,
    payload: &[u8],
) -> u16 {
    // RFC 8200 §8.1 40-byte IPv6 pseudo-header (exact multiple of 8 bytes)
    // routed through the shared 8-byte-chunked one's-complement accumulator.
    let mut pseudo = [0u8; 40];
    pseudo[0..16].copy_from_slice(&src.0);
    pseudo[16..32].copy_from_slice(&dst.0);
    pseudo[32..36].copy_from_slice(&(payload.len() as u32).to_be_bytes());
    pseudo[39] = next_header;
    crate::ipv4::calculate_checksum_with_pseudo(&pseudo, payload)
}

/// Parsed ICMPv6 header (first 4 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Icmpv6Header {
    pub msg_type: u8,
    pub code: u8,
    pub checksum: u16,
}

/// Parse and checksum-verify an ICMPv6 packet.
pub fn parse_icmpv6(
    src: Ipv6Addr,
    dst: Ipv6Addr,
    payload: &[u8],
) -> Result<(Icmpv6Header, &[u8]), Ipv6Error> {
    if payload.len() < 4 {
        return Err(Ipv6Error::Truncated);
    }
    if compute_ipv6_upper_checksum(src, dst, IPV6_NEXT_ICMPV6, payload) != 0 {
        return Err(Ipv6Error::InvalidChecksum);
    }
    let hdr = Icmpv6Header {
        msg_type: payload[0],
        code: payload[1],
        checksum: u16::from_be_bytes([payload[2], payload[3]]),
    };
    Ok((hdr, &payload[4..]))
}

/// Build an ICMPv6 Parameter Problem (Type 4, Code 2) error message (RFC 4443 §3.4)
/// into an aggregate-admitted `WirePacket` (`HeapClass::SocketPayload`), carrying
/// as much of the invoking IPv6 packet as fits within the 1280-byte IPv6 minimum
/// MTU (RFC 4443 §2.4).
pub fn build_icmpv6_param_problem(
    src: Ipv6Addr,
    dst: Ipv6Addr,
    code: u8,
    pointer: u32,
    invoking_packet: &[u8],
) -> Result<crate::admitted::WirePacket, Ipv6Error> {
    // Max ICMPv6 body = 1280 (min IPv6 MTU) - 40 (IPv6 hdr) - 8 (ICMPv6 Param Problem hdr) = 1232.
    let copy_len = invoking_packet.len().min(1232);
    let total_len = 8 + copy_len;
    let mut pkt = crate::admitted::WirePacket::try_zeroed(total_len)
        .map_err(|_| Ipv6Error::InvalidPayloadLength)?;
    let out = pkt.as_mut_slice();
    out[0] = ICMPV6_TYPE_PARAM_PROBLEM;
    out[1] = code;
    out[4..8].copy_from_slice(&pointer.to_be_bytes());
    out[8..8 + copy_len].copy_from_slice(&invoking_packet[..copy_len]);
    let csum = compute_ipv6_upper_checksum(src, dst, IPV6_NEXT_ICMPV6, out);
    out[2..4].copy_from_slice(&csum.to_be_bytes());
    Ok(pkt)
}

/// Build an ICMPv6 Echo Reply payload (RFC 4443 §4.2) for an incoming Echo Request
/// into an aggregate-admitted `WirePacket` (`HeapClass::SocketPayload`), enforcing
/// `ICMP_MAX_ECHO_PAYLOAD` (1472 bytes of echo data + 4-byte id/seq) to bound heap usage.
/// `req_body` is the slice after the 4-byte ICMPv6 header (identifier + seq + data).
pub fn build_icmpv6_echo_reply(
    src: Ipv6Addr,
    dst: Ipv6Addr,
    req_body: &[u8],
) -> Result<crate::admitted::WirePacket, Ipv6Error> {
    const MAX_ECHO_BODY_LEN: usize = 4 + crate::icmp::ICMP_MAX_ECHO_PAYLOAD;
    if req_body.len() < 4 {
        return Err(Ipv6Error::Truncated);
    }
    if req_body.len() > MAX_ECHO_BODY_LEN {
        return Err(Ipv6Error::InvalidPayloadLength);
    }
    let total = 4usize
        .checked_add(req_body.len())
        .ok_or(Ipv6Error::InvalidPayloadLength)?;
    let mut pkt = crate::admitted::WirePacket::try_zeroed(total)
        .map_err(|_| Ipv6Error::InvalidPayloadLength)?;
    let out = pkt.as_mut_slice();
    out[0] = ICMPV6_TYPE_ECHO_REPLY;
    out[4..total].copy_from_slice(req_body);
    let cksum = compute_ipv6_upper_checksum(src, dst, IPV6_NEXT_ICMPV6, out);
    out[2..4].copy_from_slice(&cksum.to_be_bytes());
    Ok(pkt)
}

/// Parse an NDP Neighbor Solicitation body (RFC 4861 §4.3) and return
/// `(target_addr, optional_source_mac)`.
pub fn parse_ndp_neighbor_solicitation(
    body: &[u8],
) -> Result<(Ipv6Addr, Option<EthAddr>), Ipv6Error> {
    // Body after 4-byte ICMPv6 header: 4B reserved + 16B target address = 20B min.
    if body.len() < 20 {
        return Err(Ipv6Error::Truncated);
    }
    let mut target_bytes = [0u8; 16];
    target_bytes.copy_from_slice(&body[4..20]);
    let target = Ipv6Addr(target_bytes);
    if target.is_multicast() {
        return Err(Ipv6Error::UnsupportedMessage);
    }
    let mut src_mac = None;
    let mut off = 20usize;
    while off + 2 <= body.len() {
        let opt_type = body[off];
        let opt_len_units = body[off + 1] as usize;
        if opt_len_units == 0 {
            return Err(Ipv6Error::UnsupportedMessage);
        }
        let opt_bytes = opt_len_units.saturating_mul(8);
        if off + opt_bytes > body.len() {
            return Err(Ipv6Error::Truncated);
        }
        if opt_type == NDP_OPT_SOURCE_LINK_LAYER && opt_bytes >= 8 {
            let mut mac = [0u8; 6];
            mac.copy_from_slice(&body[off + 2..off + 8]);
            src_mac = Some(EthAddr(mac));
        }
        off += opt_bytes;
    }
    Ok((target, src_mac))
}

/// Build an RFC 4861 §4.4 NDP Neighbor Advertisement (32 bytes including Target
/// Link-Layer Address option).
pub fn build_ndp_neighbor_advertisement(
    src: Ipv6Addr,
    dst: Ipv6Addr,
    target: Ipv6Addr,
    target_mac: EthAddr,
    solicited: bool,
) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[0] = ICMPV6_TYPE_NEIGHBOR_ADVERTISEMENT;
    out[1] = 0;
    // bytes 2..4 checksum filled below
    let flags = NDP_NA_FLAG_OVERRIDE | if solicited { NDP_NA_FLAG_SOLICITED } else { 0 };
    out[4..8].copy_from_slice(&flags.to_be_bytes());
    out[8..24].copy_from_slice(&target.0);
    // Option: Target Link-Layer Address (type=2, len=1 unit = 8 bytes, 6-byte MAC)
    out[24] = NDP_OPT_TARGET_LINK_LAYER;
    out[25] = 1;
    out[26..32].copy_from_slice(&target_mac.0);
    let cksum = compute_ipv6_upper_checksum(src, dst, IPV6_NEXT_ICMPV6, &out);
    out[2..4].copy_from_slice(&cksum.to_be_bytes());
    out
}

/// Build an RFC 4861 §4.3 NDP Neighbor Solicitation (32 bytes including Source
/// Link-Layer Address option).
pub fn build_ndp_neighbor_solicitation(
    src: Ipv6Addr,
    dst: Ipv6Addr,
    target: Ipv6Addr,
    src_mac: EthAddr,
) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[0] = ICMPV6_TYPE_NEIGHBOR_SOLICITATION;
    out[1] = 0;
    out[8..24].copy_from_slice(&target.0);
    out[24] = NDP_OPT_SOURCE_LINK_LAYER;
    out[25] = 1;
    out[26..32].copy_from_slice(&src_mac.0);
    let cksum = compute_ipv6_upper_checksum(src, dst, IPV6_NEXT_ICMPV6, &out);
    out[2..4].copy_from_slice(&cksum.to_be_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ipv6_addr_classification_mapped_and_eui64() {
        assert!(Ipv6Addr::UNSPECIFIED.is_unspecified());
        assert!(Ipv6Addr::LOOPBACK.is_loopback());
        assert!(Ipv6Addr::ALL_NODES_LINK_LOCAL.is_multicast());
        assert!(!Ipv6Addr::LOOPBACK.is_multicast());

        let mapped = Ipv6Addr::from_ipv4_mapped(Ipv4Addr([127, 0, 0, 1]));
        assert!(mapped.is_ipv4_mapped());
        assert_eq!(mapped.to_ipv4_mapped(), Some(Ipv4Addr([127, 0, 0, 1])));
        assert_eq!(Ipv6Addr::LOOPBACK.to_ipv4_mapped(), None);

        let ll = Ipv6Addr::from_eui64(EthAddr([0x52, 0x54, 0x00, 0x12, 0x34, 0x56])).unwrap();
        assert!(ll.is_link_local());
        assert_eq!(
            ll.octets(),
            [0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0x50, 0x54, 0x00, 0xff, 0xfe, 0x12, 0x34, 0x56]
        );
        assert_eq!(
            ll.solicited_node_multicast().octets(),
            [0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0xff, 0x12, 0x34, 0x56]
        );
        assert!(Ipv6Addr::from_eui64(EthAddr::ZERO).is_none());
        assert!(Ipv6Addr::from_eui64(EthAddr::BROADCAST).is_none());

        assert!(ll.matches_prefix(Ipv6Addr::LINK_LOCAL_PREFIX, 64));
        assert!(!Ipv6Addr::LOOPBACK.matches_prefix(Ipv6Addr::LINK_LOCAL_PREFIX, 64));
    }

    #[test]
    fn ipv6_header_icmpv6_echo_and_ndp_roundtrip() {
        let src = Ipv6Addr::from_eui64(EthAddr([0x52, 0x54, 0x00, 0x12, 0x34, 0x56])).unwrap();
        let dst = Ipv6Addr::from_eui64(EthAddr([0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc])).unwrap();

        // ICMPv6 Echo Reply checksum verification.
        let echo_reply =
            build_icmpv6_echo_reply(src, dst, &[0x12, 0x34, 0x00, 0x01, b'h', b'i']).unwrap();
        let (icmp_hdr, icmp_body) = parse_icmpv6(src, dst, echo_reply.as_slice()).unwrap();
        assert_eq!(icmp_hdr.msg_type, ICMPV6_TYPE_ECHO_REPLY);
        assert_eq!(icmp_body, &[0x12, 0x34, 0x00, 0x01, b'h', b'i']);

        // IPv6 header serialization & parse.
        let hdr_bytes = build_ipv6_header(
            src,
            dst,
            IPV6_NEXT_ICMPV6,
            echo_reply.len() as u16,
            64,
            0,
            0x12345,
        );
        let mut pkt = Vec::new();
        pkt.extend_from_slice(&hdr_bytes);
        pkt.extend_from_slice(echo_reply.as_slice());
        let (parsed, payload) = parse_ipv6(&pkt).unwrap();
        assert_eq!(parsed.version, 6);
        assert_eq!(parsed.flow_label, 0x12345);
        assert_eq!(parsed.next_header, IPV6_NEXT_ICMPV6);
        assert_eq!(parsed.src, src);
        assert_eq!(parsed.dst, dst);
        assert_eq!(payload, echo_reply.as_slice());

        // Reject multicast source per RFC 4291.
        let bad_hdr = build_ipv6_header(
            Ipv6Addr::ALL_NODES_LINK_LOCAL,
            dst,
            IPV6_NEXT_ICMPV6,
            0,
            64,
            0,
            0,
        );
        assert_eq!(parse_ipv6(&bad_hdr), Err(Ipv6Error::MulticastSource));

        // NDP NS -> parse + NA roundtrip.
        let ns = build_ndp_neighbor_solicitation(
            src,
            dst.solicited_node_multicast(),
            dst,
            EthAddr([0x52, 0x54, 0x00, 0x12, 0x34, 0x56]),
        );
        let (ns_hdr, ns_body) = parse_icmpv6(src, dst.solicited_node_multicast(), &ns).unwrap();
        assert_eq!(ns_hdr.msg_type, ICMPV6_TYPE_NEIGHBOR_SOLICITATION);
        let (target, src_mac) = parse_ndp_neighbor_solicitation(ns_body).unwrap();
        assert_eq!(target, dst);
        assert_eq!(src_mac, Some(EthAddr([0x52, 0x54, 0x00, 0x12, 0x34, 0x56])));

        let na = build_ndp_neighbor_advertisement(
            dst,
            src,
            dst,
            EthAddr([0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc]),
            true,
        );
        let (na_hdr, _) = parse_icmpv6(dst, src, &na).unwrap();
        assert_eq!(na_hdr.msg_type, ICMPV6_TYPE_NEIGHBOR_ADVERTISEMENT);
    }

    fn reference_ipv6_upper_checksum_2byte(
        src: Ipv6Addr,
        dst: Ipv6Addr,
        next_header: u8,
        payload: &[u8],
    ) -> u16 {
        let mut sum: u32 = 0;
        let add_slice = |sum: &mut u32, bytes: &[u8]| {
            let mut i = 0usize;
            while i + 1 < bytes.len() {
                *sum = sum.wrapping_add(u16::from_be_bytes([bytes[i], bytes[i + 1]]) as u32);
                i += 2;
            }
            if i < bytes.len() {
                *sum = sum.wrapping_add(u16::from_be_bytes([bytes[i], 0]) as u32);
            }
        };
        add_slice(&mut sum, &src.0);
        add_slice(&mut sum, &dst.0);
        add_slice(&mut sum, &(payload.len() as u32).to_be_bytes());
        add_slice(&mut sum, &[0, 0, 0, next_header]);
        add_slice(&mut sum, payload);
        while (sum >> 16) != 0 {
            sum = (sum & 0xffff) + (sum >> 16);
        }
        !(sum as u16)
    }

    #[test]
    fn ipv6_upper_checksum_8byte_matches_2byte_reference_across_random_odd_and_ff_inputs() {
        let ff_addr = Ipv6Addr([0xff; 16]);
        let all_ff = alloc::vec![0xffu8; 4097];
        for next_hdr in [IPV6_NEXT_TCP, IPV6_NEXT_UDP, IPV6_NEXT_ICMPV6] {
            for len in [
                0usize, 1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65, 1280, 1499, 4095, 4096, 4097,
            ] {
                let slice = &all_ff[..len];
                assert_eq!(
                    compute_ipv6_upper_checksum(ff_addr, ff_addr, next_hdr, slice),
                    reference_ipv6_upper_checksum_2byte(ff_addr, ff_addr, next_hdr, slice),
                    "all-0xff mismatch proto={next_hdr} len={len}"
                );
            }
        }

        let src = Ipv6Addr::from_eui64(EthAddr([0x52, 0x54, 0x00, 0x12, 0x34, 0x56])).unwrap();
        let dst = Ipv6Addr::from_eui64(EthAddr([0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc])).unwrap();
        let mut rng = 0xD1B5_4A32_D192_ED03u64;
        let mut buf = alloc::vec![0u8; 4100];
        for b in &mut buf {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            *b = rng as u8;
        }
        for len in 0..=130 {
            let off = len % 7;
            let slice = &buf[off..off + len];
            assert_eq!(
                compute_ipv6_upper_checksum(src, dst, IPV6_NEXT_UDP, slice),
                reference_ipv6_upper_checksum_2byte(src, dst, IPV6_NEXT_UDP, slice),
                "small random mismatch at len={len}"
            );
        }
        for case in 0..128 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let len = (rng as usize) % 4096;
            let off = (case % 3) + 1;
            let slice = &buf[off..off + len];
            let proto = match case % 3 {
                0 => IPV6_NEXT_TCP,
                1 => IPV6_NEXT_UDP,
                _ => IPV6_NEXT_ICMPV6,
            };
            assert_eq!(
                compute_ipv6_upper_checksum(src, dst, proto, slice),
                reference_ipv6_upper_checksum_2byte(src, dst, proto, slice),
                "random mismatch case={case} proto={proto} len={len}"
            );
        }
    }
}
