// SPDX-License-Identifier: MIT
//! Software GSO (Generic Segmentation Offload) and GRO (Generic Receive Offload).
//!
//! - **GSO**:
//!   - [`segment_tcp_v4_gso`]: splits an Ethernet + IPv4 + TCP super-frame into
//!     MSS-sized wire frames, updating IPv4 total length, IPv4 ID, IPv4 header
//!     checksum, TCP sequence numbers, PSH/FIN flags (only on final segment),
//!     and TCP pseudo-header checksum.
//!   - [`segment_tcp_v6_gso`]: splits an Ethernet + IPv6 + TCP super-frame into
//!     MSS-sized wire frames, updating IPv6 payload length, TCP sequence numbers,
//!     PSH/FIN flags (only on final segment), and IPv6 TCP pseudo-header checksum.
//!   - [`segment_udp_v4_gso`]: splits an Ethernet + IPv4 + UDP super-frame into
//!     `gso_size`-byte datagrams, updating IPv4 total length, IPv4 ID, IPv4
//!     header checksum, UDP length, and UDP checksum.
//!   - [`segment_udp_v6_gso`]: splits an Ethernet + IPv6 + UDP super-frame into
//!     `gso_size`-byte datagrams, updating IPv6 payload length, UDP length, and
//!     RFC 8200 mandatory IPv6 UDP checksum.
//! - **GRO**:
//!   - [`GroTable`]: NAPI-scoped software TCPv4 / TCPv6 receive coalescer that
//!     merges contiguous in-order same-flow TCP data segments within a single
//!     NAPI poll cycle and flushes on `PSH`/`FIN`, flag/header mismatch,
//!     out-of-order sequence number, size limit, or poll-cycle completion.

use crate::device::TxError;
use crate::ethernet::{ETHERTYPE_IPV4, ETHERTYPE_IPV6, ETH_HEADER_LEN as ETH_HEADER_SIZE};
use crate::ipv4::{compute_checksum, Ipv4Addr, IPV4_HEADER_MIN_LEN};
use crate::ipv6::{Ipv6Addr, IPV6_HEADER_LEN};
use crate::tcp::{
    compute_tcp_checksum, compute_tcp_checksum_v6, verify_tcp_checksum, verify_tcp_checksum_v6,
    TCP_FLAG_ACK, TCP_FLAG_CWR, TCP_FLAG_ECE, TCP_FLAG_FIN, TCP_FLAG_PSH, TCP_FLAG_RST,
    TCP_FLAG_SYN, TCP_FLAG_URG, TCP_HEADER_MIN_LEN, TCP_PROTO,
};
use crate::udp::{compute_udp_checksum, compute_udp_checksum_v6, UDP_HEADER_LEN, UDP_PROTO};

/// Maximum concurrent TCP flows tracked inside a single NAPI [`GroTable`].
pub const GRO_MAX_FLOWS: usize = 8;

/// Maximum coalesced frame size (Ethernet + L3 + L4 + TCP payload) produced by
/// [`GroTable`]. Kept well below `u16::MAX` so IPv4 `total_len` and IPv6
/// `payload_len` never overflow.
pub const GRO_MAX_COALESCED_BYTES: usize = 16_384;

/// Maximum UDP GSO segments permitted per datagram (matches Linux `UDP_MAX_SEGMENTS = 64`).
pub const UDP_GSO_MAX_SEGS: usize = 64;

/// Maximum stack-buffered GSO segment size before falling back to an admitted
/// heap scratch buffer (covers standard 1500B Ethernet frames with zero alloc).
const GSO_STACK_BUF_CAP: usize = 2048;

/// Split a single Ethernet + IPv4 + TCP super-frame into MSS-sized wire frames
/// (each `<= eth + ip + tcp + gso_size`), recomputing IPv4 total length, IPv4
/// identification, IPv4 header checksum, TCP sequence numbers, PSH/FIN flags
/// (preserved only on the final segment per RFC 793 / Linux GSO), and TCP
/// pseudo-header checksum. Returns the number of emitted segments.
pub fn segment_tcp_v4_gso(
    frame: &[u8],
    gso_size: u16,
    emit: &mut dyn FnMut(&[u8]),
) -> Result<usize, TxError> {
    if gso_size == 0 || frame.len() < ETH_HEADER_SIZE + IPV4_HEADER_MIN_LEN + TCP_HEADER_MIN_LEN {
        return Err(TxError::InvalidBuffer);
    }
    if u16::from_be_bytes([frame[12], frame[13]]) != ETHERTYPE_IPV4 {
        return Err(TxError::InvalidBuffer);
    }
    let ip_ihl = usize::from(frame[ETH_HEADER_SIZE] & 0x0f) * 4;
    if ip_ihl < IPV4_HEADER_MIN_LEN || frame.len() < ETH_HEADER_SIZE + ip_ihl + TCP_HEADER_MIN_LEN {
        return Err(TxError::InvalidBuffer);
    }
    if frame[ETH_HEADER_SIZE + 9] != TCP_PROTO {
        return Err(TxError::InvalidBuffer);
    }
    let tcp_off = ETH_HEADER_SIZE + ip_ihl;
    let tcp_hdr_len = usize::from((frame[tcp_off + 12] >> 4) & 0x0f) * 4;
    let hdr_len = tcp_off + tcp_hdr_len;
    if tcp_hdr_len < TCP_HEADER_MIN_LEN || hdr_len > frame.len() {
        return Err(TxError::InvalidBuffer);
    }
    let payload = &frame[hdr_len..];
    let mss = usize::from(gso_size);
    if payload.len() <= mss {
        if frame[tcp_off + 16] != 0 || frame[tcp_off + 17] != 0 {
            emit(frame);
            return Ok(1);
        }
        // Finalize TCP checksum for callers that hand in a zero-checksum
        // coalesced super-segment whose combined payload fits within one MSS.
        let src_ip = Ipv4Addr([
            frame[ETH_HEADER_SIZE + 12],
            frame[ETH_HEADER_SIZE + 13],
            frame[ETH_HEADER_SIZE + 14],
            frame[ETH_HEADER_SIZE + 15],
        ]);
        let dst_ip = Ipv4Addr([
            frame[ETH_HEADER_SIZE + 16],
            frame[ETH_HEADER_SIZE + 17],
            frame[ETH_HEADER_SIZE + 18],
            frame[ETH_HEADER_SIZE + 19],
        ]);
        let mut stack_buf = [0u8; GSO_STACK_BUF_CAP];
        let mut heap_buf = if frame.len() > GSO_STACK_BUF_CAP {
            Some(
                mm::AdmittedVec::try_zeroed(mm::HeapClass::SocketPayload, frame.len())
                    .map_err(|_| TxError::InvalidBuffer)?,
            )
        } else {
            None
        };
        let seg_buf: &mut [u8] = match heap_buf.as_mut() {
            Some(v) => v.as_mut_slice(),
            None => &mut stack_buf[..frame.len()],
        };
        seg_buf.copy_from_slice(frame);
        let tcp_csum = compute_tcp_checksum(src_ip, dst_ip, &seg_buf[tcp_off..]);
        seg_buf[tcp_off + 16..tcp_off + 18].copy_from_slice(&tcp_csum.to_be_bytes());
        emit(seg_buf);
        return Ok(1);
    }
    let seg_cap = hdr_len.checked_add(mss).ok_or(TxError::InvalidBuffer)?;
    if ip_ihl + tcp_hdr_len + mss > usize::from(u16::MAX) {
        return Err(TxError::InvalidBuffer);
    }

    let base_ip_id = u16::from_be_bytes([frame[ETH_HEADER_SIZE + 4], frame[ETH_HEADER_SIZE + 5]]);
    let src_ip = Ipv4Addr([
        frame[ETH_HEADER_SIZE + 12],
        frame[ETH_HEADER_SIZE + 13],
        frame[ETH_HEADER_SIZE + 14],
        frame[ETH_HEADER_SIZE + 15],
    ]);
    let dst_ip = Ipv4Addr([
        frame[ETH_HEADER_SIZE + 16],
        frame[ETH_HEADER_SIZE + 17],
        frame[ETH_HEADER_SIZE + 18],
        frame[ETH_HEADER_SIZE + 19],
    ]);
    let base_seq = u32::from_be_bytes([
        frame[tcp_off + 4],
        frame[tcp_off + 5],
        frame[tcp_off + 6],
        frame[tcp_off + 7],
    ]);
    let orig_flags = frame[tcp_off + 13];

    let mut stack_buf = [0u8; GSO_STACK_BUF_CAP];
    let mut heap_buf = if seg_cap > GSO_STACK_BUF_CAP {
        Some(
            mm::AdmittedVec::try_zeroed(mm::HeapClass::SocketPayload, seg_cap)
                .map_err(|_| TxError::InvalidBuffer)?,
        )
    } else {
        None
    };
    let seg_buf: &mut [u8] = match heap_buf.as_mut() {
        Some(v) => v.as_mut_slice(),
        None => &mut stack_buf[..seg_cap],
    };

    let mut offset = 0usize;
    let mut seg_idx = 0usize;
    while offset < payload.len() {
        let chunk_len = (payload.len() - offset).min(mss);
        let is_last = offset + chunk_len == payload.len();
        let total_frame_len = hdr_len + chunk_len;
        let ip_total_len = (ip_ihl + tcp_hdr_len + chunk_len) as u16;

        seg_buf[..hdr_len].copy_from_slice(&frame[..hdr_len]);
        seg_buf[hdr_len..total_frame_len].copy_from_slice(&payload[offset..offset + chunk_len]);

        // Update IPv4 total length, identification, and header checksum.
        seg_buf[ETH_HEADER_SIZE + 2..ETH_HEADER_SIZE + 4]
            .copy_from_slice(&ip_total_len.to_be_bytes());
        let ip_id = base_ip_id.wrapping_add(seg_idx as u16);
        seg_buf[ETH_HEADER_SIZE + 4..ETH_HEADER_SIZE + 6].copy_from_slice(&ip_id.to_be_bytes());
        seg_buf[ETH_HEADER_SIZE + 10] = 0;
        seg_buf[ETH_HEADER_SIZE + 11] = 0;
        let ip_csum = compute_checksum(&seg_buf[ETH_HEADER_SIZE..tcp_off], ip_ihl);
        seg_buf[ETH_HEADER_SIZE + 10..ETH_HEADER_SIZE + 12].copy_from_slice(&ip_csum.to_be_bytes());

        // Update TCP sequence number, PSH/FIN flags, and TCP checksum.
        let seg_seq = base_seq.wrapping_add(offset as u32);
        seg_buf[tcp_off + 4..tcp_off + 8].copy_from_slice(&seg_seq.to_be_bytes());
        let seg_flags = if is_last {
            orig_flags
        } else {
            orig_flags & !(TCP_FLAG_FIN | TCP_FLAG_PSH)
        };
        seg_buf[tcp_off + 13] = seg_flags;
        seg_buf[tcp_off + 16] = 0;
        seg_buf[tcp_off + 17] = 0;
        let tcp_csum = compute_tcp_checksum(src_ip, dst_ip, &seg_buf[tcp_off..total_frame_len]);
        seg_buf[tcp_off + 16..tcp_off + 18].copy_from_slice(&tcp_csum.to_be_bytes());

        emit(&seg_buf[..total_frame_len]);
        offset += chunk_len;
        seg_idx += 1;
    }

    Ok(seg_idx)
}

/// Split a single Ethernet + IPv6 + TCP super-frame into MSS-sized wire frames
/// (each `<= eth + ipv6 + tcp + gso_size`), updating IPv6 payload length, TCP
/// sequence numbers, PSH/FIN flags (only on final segment), and IPv6 TCP
/// pseudo-header checksum. Returns the number of emitted segments.
pub fn segment_tcp_v6_gso(
    frame: &[u8],
    gso_size: u16,
    emit: &mut dyn FnMut(&[u8]),
) -> Result<usize, TxError> {
    let tcp_off = ETH_HEADER_SIZE + IPV6_HEADER_LEN;
    if gso_size == 0 || frame.len() < tcp_off + TCP_HEADER_MIN_LEN {
        return Err(TxError::InvalidBuffer);
    }
    if u16::from_be_bytes([frame[12], frame[13]]) != ETHERTYPE_IPV6 {
        return Err(TxError::InvalidBuffer);
    }
    if (frame[ETH_HEADER_SIZE] >> 4) != 6 || frame[ETH_HEADER_SIZE + 6] != TCP_PROTO {
        return Err(TxError::InvalidBuffer);
    }
    let tcp_hdr_len = usize::from((frame[tcp_off + 12] >> 4) & 0x0f) * 4;
    let hdr_len = tcp_off + tcp_hdr_len;
    if tcp_hdr_len < TCP_HEADER_MIN_LEN || hdr_len > frame.len() {
        return Err(TxError::InvalidBuffer);
    }
    let payload = &frame[hdr_len..];
    let mss = usize::from(gso_size);
    if payload.len() <= mss {
        if frame[tcp_off + 16] != 0 || frame[tcp_off + 17] != 0 {
            emit(frame);
            return Ok(1);
        }
        let mut src_bytes = [0u8; 16];
        let mut dst_bytes = [0u8; 16];
        src_bytes.copy_from_slice(&frame[ETH_HEADER_SIZE + 8..ETH_HEADER_SIZE + 24]);
        dst_bytes.copy_from_slice(&frame[ETH_HEADER_SIZE + 24..ETH_HEADER_SIZE + 40]);
        let src_ip = Ipv6Addr(src_bytes);
        let dst_ip = Ipv6Addr(dst_bytes);
        let mut stack_buf = [0u8; GSO_STACK_BUF_CAP];
        let mut heap_buf = if frame.len() > GSO_STACK_BUF_CAP {
            Some(
                mm::AdmittedVec::try_zeroed(mm::HeapClass::SocketPayload, frame.len())
                    .map_err(|_| TxError::InvalidBuffer)?,
            )
        } else {
            None
        };
        let seg_buf: &mut [u8] = match heap_buf.as_mut() {
            Some(v) => v.as_mut_slice(),
            None => &mut stack_buf[..frame.len()],
        };
        seg_buf.copy_from_slice(frame);
        let tcp_csum = compute_tcp_checksum_v6(src_ip, dst_ip, &seg_buf[tcp_off..]);
        seg_buf[tcp_off + 16..tcp_off + 18].copy_from_slice(&tcp_csum.to_be_bytes());
        emit(seg_buf);
        return Ok(1);
    }
    let seg_cap = hdr_len.checked_add(mss).ok_or(TxError::InvalidBuffer)?;
    if tcp_hdr_len + mss > usize::from(u16::MAX) {
        return Err(TxError::InvalidBuffer);
    }

    let mut src_bytes = [0u8; 16];
    let mut dst_bytes = [0u8; 16];
    src_bytes.copy_from_slice(&frame[ETH_HEADER_SIZE + 8..ETH_HEADER_SIZE + 24]);
    dst_bytes.copy_from_slice(&frame[ETH_HEADER_SIZE + 24..ETH_HEADER_SIZE + 40]);
    let src_ip = Ipv6Addr(src_bytes);
    let dst_ip = Ipv6Addr(dst_bytes);
    let base_seq = u32::from_be_bytes([
        frame[tcp_off + 4],
        frame[tcp_off + 5],
        frame[tcp_off + 6],
        frame[tcp_off + 7],
    ]);
    let orig_flags = frame[tcp_off + 13];

    let mut stack_buf = [0u8; GSO_STACK_BUF_CAP];
    let mut heap_buf = if seg_cap > GSO_STACK_BUF_CAP {
        Some(
            mm::AdmittedVec::try_zeroed(mm::HeapClass::SocketPayload, seg_cap)
                .map_err(|_| TxError::InvalidBuffer)?,
        )
    } else {
        None
    };
    let seg_buf: &mut [u8] = match heap_buf.as_mut() {
        Some(v) => v.as_mut_slice(),
        None => &mut stack_buf[..seg_cap],
    };

    let mut offset = 0usize;
    let mut seg_idx = 0usize;
    while offset < payload.len() {
        let chunk_len = (payload.len() - offset).min(mss);
        let is_last = offset + chunk_len == payload.len();
        let total_frame_len = hdr_len + chunk_len;
        let ipv6_payload_len = (tcp_hdr_len + chunk_len) as u16;

        seg_buf[..hdr_len].copy_from_slice(&frame[..hdr_len]);
        seg_buf[hdr_len..total_frame_len].copy_from_slice(&payload[offset..offset + chunk_len]);

        // Update IPv6 payload length.
        seg_buf[ETH_HEADER_SIZE + 4..ETH_HEADER_SIZE + 6]
            .copy_from_slice(&ipv6_payload_len.to_be_bytes());

        // Update TCP sequence number, PSH/FIN flags, and IPv6 TCP checksum.
        let seg_seq = base_seq.wrapping_add(offset as u32);
        seg_buf[tcp_off + 4..tcp_off + 8].copy_from_slice(&seg_seq.to_be_bytes());
        let seg_flags = if is_last {
            orig_flags
        } else {
            orig_flags & !(TCP_FLAG_FIN | TCP_FLAG_PSH)
        };
        seg_buf[tcp_off + 13] = seg_flags;
        seg_buf[tcp_off + 16] = 0;
        seg_buf[tcp_off + 17] = 0;
        let tcp_csum = compute_tcp_checksum_v6(src_ip, dst_ip, &seg_buf[tcp_off..total_frame_len]);
        seg_buf[tcp_off + 16..tcp_off + 18].copy_from_slice(&tcp_csum.to_be_bytes());

        emit(&seg_buf[..total_frame_len]);
        offset += chunk_len;
        seg_idx += 1;
    }

    Ok(seg_idx)
}

/// Split a single Ethernet + IPv4 + UDP super-frame (Linux `UDP_SEGMENT` / UDP GSO)
/// into datagrams of at most `gso_size` payload bytes each, recomputing IPv4
/// total length, IPv4 ID, IPv4 header checksum, UDP length, and UDP checksum.
pub fn segment_udp_v4_gso(
    frame: &[u8],
    gso_size: u16,
    emit: &mut dyn FnMut(&[u8]),
) -> Result<usize, TxError> {
    if gso_size == 0 || frame.len() < ETH_HEADER_SIZE + IPV4_HEADER_MIN_LEN + UDP_HEADER_LEN {
        return Err(TxError::InvalidBuffer);
    }
    if u16::from_be_bytes([frame[12], frame[13]]) != ETHERTYPE_IPV4 {
        return Err(TxError::InvalidBuffer);
    }
    let ip_ihl = usize::from(frame[ETH_HEADER_SIZE] & 0x0f) * 4;
    if ip_ihl < IPV4_HEADER_MIN_LEN || frame.len() < ETH_HEADER_SIZE + ip_ihl + UDP_HEADER_LEN {
        return Err(TxError::InvalidBuffer);
    }
    if frame[ETH_HEADER_SIZE + 9] != UDP_PROTO {
        return Err(TxError::InvalidBuffer);
    }
    let udp_off = ETH_HEADER_SIZE + ip_ihl;
    let hdr_len = udp_off + UDP_HEADER_LEN;
    let payload = &frame[hdr_len..];
    let mss = usize::from(gso_size);
    if payload.len() <= mss {
        emit(frame);
        return Ok(1);
    }
    if payload.len().div_ceil(mss) > UDP_GSO_MAX_SEGS {
        return Err(TxError::InvalidBuffer);
    }
    let seg_cap = hdr_len.checked_add(mss).ok_or(TxError::InvalidBuffer)?;
    if ip_ihl + UDP_HEADER_LEN + mss > usize::from(u16::MAX) {
        return Err(TxError::InvalidBuffer);
    }

    let base_ip_id = u16::from_be_bytes([frame[ETH_HEADER_SIZE + 4], frame[ETH_HEADER_SIZE + 5]]);
    let src_ip = Ipv4Addr([
        frame[ETH_HEADER_SIZE + 12],
        frame[ETH_HEADER_SIZE + 13],
        frame[ETH_HEADER_SIZE + 14],
        frame[ETH_HEADER_SIZE + 15],
    ]);
    let dst_ip = Ipv4Addr([
        frame[ETH_HEADER_SIZE + 16],
        frame[ETH_HEADER_SIZE + 17],
        frame[ETH_HEADER_SIZE + 18],
        frame[ETH_HEADER_SIZE + 19],
    ]);

    let mut stack_buf = [0u8; GSO_STACK_BUF_CAP];
    let mut heap_buf = if seg_cap > GSO_STACK_BUF_CAP {
        Some(
            mm::AdmittedVec::try_zeroed(mm::HeapClass::SocketPayload, seg_cap)
                .map_err(|_| TxError::InvalidBuffer)?,
        )
    } else {
        None
    };
    let seg_buf: &mut [u8] = match heap_buf.as_mut() {
        Some(v) => v.as_mut_slice(),
        None => &mut stack_buf[..seg_cap],
    };

    let mut offset = 0usize;
    let mut seg_idx = 0usize;
    while offset < payload.len() {
        let chunk_len = (payload.len() - offset).min(mss);
        let total_frame_len = hdr_len + chunk_len;
        let ip_total_len = (ip_ihl + UDP_HEADER_LEN + chunk_len) as u16;
        let udp_len = (UDP_HEADER_LEN + chunk_len) as u16;

        seg_buf[..hdr_len].copy_from_slice(&frame[..hdr_len]);
        seg_buf[hdr_len..total_frame_len].copy_from_slice(&payload[offset..offset + chunk_len]);

        // Update IPv4 total length, identification, and header checksum.
        seg_buf[ETH_HEADER_SIZE + 2..ETH_HEADER_SIZE + 4]
            .copy_from_slice(&ip_total_len.to_be_bytes());
        let ip_id = base_ip_id.wrapping_add(seg_idx as u16);
        seg_buf[ETH_HEADER_SIZE + 4..ETH_HEADER_SIZE + 6].copy_from_slice(&ip_id.to_be_bytes());
        seg_buf[ETH_HEADER_SIZE + 10] = 0;
        seg_buf[ETH_HEADER_SIZE + 11] = 0;
        let ip_csum = compute_checksum(&seg_buf[ETH_HEADER_SIZE..udp_off], ip_ihl);
        seg_buf[ETH_HEADER_SIZE + 10..ETH_HEADER_SIZE + 12].copy_from_slice(&ip_csum.to_be_bytes());

        // Update UDP length and checksum (RFC 768: 0 folds to 0xffff for IPv4).
        seg_buf[udp_off + 4..udp_off + 6].copy_from_slice(&udp_len.to_be_bytes());
        seg_buf[udp_off + 6] = 0;
        seg_buf[udp_off + 7] = 0;
        let raw_csum = compute_udp_checksum(src_ip, dst_ip, &seg_buf[udp_off..total_frame_len]);
        let udp_csum = if raw_csum == 0 { 0xffff } else { raw_csum };
        seg_buf[udp_off + 6..udp_off + 8].copy_from_slice(&udp_csum.to_be_bytes());

        emit(&seg_buf[..total_frame_len]);
        offset += chunk_len;
        seg_idx += 1;
    }

    Ok(seg_idx)
}

/// Split a single Ethernet + IPv6 + UDP super-frame (Linux `UDP_SEGMENT` / IPv6 USO)
/// into datagrams of at most `gso_size` payload bytes each, recomputing IPv6
/// payload length, UDP length, and RFC 8200 mandatory IPv6 UDP checksums.
pub fn segment_udp_v6_gso(
    frame: &[u8],
    gso_size: u16,
    emit: &mut dyn FnMut(&[u8]),
) -> Result<usize, TxError> {
    if gso_size == 0 || frame.len() < ETH_HEADER_SIZE + IPV6_HEADER_LEN + UDP_HEADER_LEN {
        return Err(TxError::InvalidBuffer);
    }
    if u16::from_be_bytes([frame[12], frame[13]]) != ETHERTYPE_IPV6 {
        return Err(TxError::InvalidBuffer);
    }
    if (frame[ETH_HEADER_SIZE] >> 4) != 6 || frame[ETH_HEADER_SIZE + 6] != UDP_PROTO {
        return Err(TxError::InvalidBuffer);
    }
    let udp_off = ETH_HEADER_SIZE + IPV6_HEADER_LEN;
    let hdr_len = udp_off + UDP_HEADER_LEN;
    let payload = &frame[hdr_len..];
    let mss = usize::from(gso_size);

    let mut src_bytes = [0u8; 16];
    let mut dst_bytes = [0u8; 16];
    src_bytes.copy_from_slice(&frame[ETH_HEADER_SIZE + 8..ETH_HEADER_SIZE + 24]);
    dst_bytes.copy_from_slice(&frame[ETH_HEADER_SIZE + 24..ETH_HEADER_SIZE + 40]);
    let src_ip = Ipv6Addr(src_bytes);
    let dst_ip = Ipv6Addr(dst_bytes);

    if payload.len() <= mss {
        if UDP_HEADER_LEN + payload.len() > usize::from(u16::MAX) {
            return Err(TxError::InvalidBuffer);
        }
        let mut stack_buf = [0u8; GSO_STACK_BUF_CAP];
        let mut heap_buf = if frame.len() > GSO_STACK_BUF_CAP {
            Some(
                mm::AdmittedVec::try_zeroed(mm::HeapClass::SocketPayload, frame.len())
                    .map_err(|_| TxError::InvalidBuffer)?,
            )
        } else {
            None
        };
        let seg_buf: &mut [u8] = match heap_buf.as_mut() {
            Some(v) => v.as_mut_slice(),
            None => &mut stack_buf[..frame.len()],
        };
        seg_buf.copy_from_slice(frame);
        let udp_len = (UDP_HEADER_LEN + payload.len()) as u16;
        seg_buf[ETH_HEADER_SIZE + 4..ETH_HEADER_SIZE + 6].copy_from_slice(&udp_len.to_be_bytes());
        seg_buf[udp_off + 4..udp_off + 6].copy_from_slice(&udp_len.to_be_bytes());
        seg_buf[udp_off + 6] = 0;
        seg_buf[udp_off + 7] = 0;
        let raw_csum = compute_udp_checksum_v6(src_ip, dst_ip, &seg_buf[udp_off..]);
        let udp_csum = if raw_csum == 0 { 0xffff } else { raw_csum };
        seg_buf[udp_off + 6..udp_off + 8].copy_from_slice(&udp_csum.to_be_bytes());
        emit(seg_buf);
        return Ok(1);
    }

    if payload.len().div_ceil(mss) > UDP_GSO_MAX_SEGS {
        return Err(TxError::InvalidBuffer);
    }
    let seg_cap = hdr_len.checked_add(mss).ok_or(TxError::InvalidBuffer)?;
    if UDP_HEADER_LEN + mss > usize::from(u16::MAX) {
        return Err(TxError::InvalidBuffer);
    }

    let mut stack_buf = [0u8; GSO_STACK_BUF_CAP];
    let mut heap_buf = if seg_cap > GSO_STACK_BUF_CAP {
        Some(
            mm::AdmittedVec::try_zeroed(mm::HeapClass::SocketPayload, seg_cap)
                .map_err(|_| TxError::InvalidBuffer)?,
        )
    } else {
        None
    };
    let seg_buf: &mut [u8] = match heap_buf.as_mut() {
        Some(v) => v.as_mut_slice(),
        None => &mut stack_buf[..seg_cap],
    };

    let mut offset = 0usize;
    let mut seg_idx = 0usize;
    while offset < payload.len() {
        let chunk_len = (payload.len() - offset).min(mss);
        let total_frame_len = hdr_len + chunk_len;
        let udp_len = (UDP_HEADER_LEN + chunk_len) as u16;

        seg_buf[..hdr_len].copy_from_slice(&frame[..hdr_len]);
        seg_buf[hdr_len..total_frame_len].copy_from_slice(&payload[offset..offset + chunk_len]);

        // Update IPv6 payload length.
        seg_buf[ETH_HEADER_SIZE + 4..ETH_HEADER_SIZE + 6].copy_from_slice(&udp_len.to_be_bytes());

        // Update UDP length and mandatory IPv6 UDP checksum (RFC 8200: 0 -> 0xffff).
        seg_buf[udp_off + 4..udp_off + 6].copy_from_slice(&udp_len.to_be_bytes());
        seg_buf[udp_off + 6] = 0;
        seg_buf[udp_off + 7] = 0;
        let raw_csum = compute_udp_checksum_v6(src_ip, dst_ip, &seg_buf[udp_off..total_frame_len]);
        let udp_csum = if raw_csum == 0 { 0xffff } else { raw_csum };
        seg_buf[udp_off + 6..udp_off + 8].copy_from_slice(&udp_csum.to_be_bytes());

        emit(&seg_buf[..total_frame_len]);
        offset += chunk_len;
        seg_idx += 1;
    }

    Ok(seg_idx)
}

// ============================================================================
// Software TCPv4 & TCPv6 GRO (Generic Receive Offload)
// ============================================================================

/// Connection 5-tuple identity used to match held GRO slots so control frames
/// (e.g. RST/FIN) with changed TTL/TOS/MAC still locate and flush held data first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GroFlowId {
    V4 {
        src_ip: Ipv4Addr,
        dst_ip: Ipv4Addr,
        src_port: u16,
        dst_port: u16,
    },
    V6 {
        src_ip: Ipv6Addr,
        dst_ip: Ipv6Addr,
        src_port: u16,
        dst_port: u16,
    },
}

/// Per-segment L2/L3 merge-compatibility attributes checked only when deciding
/// whether an incoming segment may be coalesced into an existing held flow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GroMergeAttrs {
    V4 {
        eth_src: [u8; 6],
        eth_dst: [u8; 6],
        tos: u8,
        ttl: u8,
    },
    V6 {
        eth_src: [u8; 6],
        eth_dst: [u8; 6],
        tc_fl: [u8; 4],
        hop_limit: u8,
    },
}

struct GroFlowSlot {
    flow_id: GroFlowId,
    attrs: GroMergeAttrs,
    /// Full coalesced Ethernet + L3 + L4 + TCP payload buffer (heap-admitted).
    frame: mm::AdmittedVec<u8>,
    /// Offset of the TCP header inside `frame`.
    tcp_off: usize,
    /// Length of the TCP header (including options).
    tcp_hdr_len: usize,
    /// Next expected TCP sequence number (`base_seq + coalesced_payload_len`).
    next_seq: u32,
    /// TCP acknowledgment number of the coalesced packet.
    ack_num: u32,
    /// TCP receive window of the coalesced packet.
    window: u16,
    /// Number of wire segments coalesced into this slot (>= 1).
    seg_count: usize,
}

impl GroFlowSlot {
    /// Finalize IPv4/IPv6 lengths and L3/L4 checksums on `self.frame` before
    /// delivering the coalesced super-frame up the network stack.
    fn finalize_headers(&mut self) {
        if self.seg_count <= 1 {
            return;
        }
        let total_len = self.frame.len();
        let buf = self.frame.as_mut_slice();
        match self.flow_id {
            GroFlowId::V4 { src_ip, dst_ip, .. } => {
                let ip_total_len = (total_len - ETH_HEADER_SIZE) as u16;
                buf[ETH_HEADER_SIZE + 2..ETH_HEADER_SIZE + 4]
                    .copy_from_slice(&ip_total_len.to_be_bytes());
                buf[ETH_HEADER_SIZE + 10] = 0;
                buf[ETH_HEADER_SIZE + 11] = 0;
                let ip_csum =
                    compute_checksum(&buf[ETH_HEADER_SIZE..self.tcp_off], IPV4_HEADER_MIN_LEN);
                buf[ETH_HEADER_SIZE + 10..ETH_HEADER_SIZE + 12]
                    .copy_from_slice(&ip_csum.to_be_bytes());

                buf[self.tcp_off + 16] = 0;
                buf[self.tcp_off + 17] = 0;
                let tcp_csum = compute_tcp_checksum(src_ip, dst_ip, &buf[self.tcp_off..total_len]);
                buf[self.tcp_off + 16..self.tcp_off + 18].copy_from_slice(&tcp_csum.to_be_bytes());
            }
            GroFlowId::V6 { src_ip, dst_ip, .. } => {
                let ipv6_payload_len = (total_len - self.tcp_off) as u16;
                buf[ETH_HEADER_SIZE + 4..ETH_HEADER_SIZE + 6]
                    .copy_from_slice(&ipv6_payload_len.to_be_bytes());

                buf[self.tcp_off + 16] = 0;
                buf[self.tcp_off + 17] = 0;
                let tcp_csum =
                    compute_tcp_checksum_v6(src_ip, dst_ip, &buf[self.tcp_off..total_len]);
                buf[self.tcp_off + 16..self.tcp_off + 18].copy_from_slice(&tcp_csum.to_be_bytes());
            }
        }
    }
}

struct ParsedTcpGro<'a> {
    flow_id: GroFlowId,
    attrs: GroMergeAttrs,
    tcp_off: usize,
    tcp_hdr_len: usize,
    seq: u32,
    ack: u32,
    window: u16,
    flags: u8,
    /// Exact IP-framed slice (`frame[..eth_hdr + ip_total_len]`), trimming any
    /// trailing Ethernet L2 padding bytes before coalescing payloads.
    trimmed_frame: &'a [u8],
    payload: &'a [u8],
}

fn parse_tcp_gro_candidate<'a>(frame: &'a [u8]) -> Option<ParsedTcpGro<'a>> {
    if frame.len() < ETH_HEADER_SIZE + IPV4_HEADER_MIN_LEN + TCP_HEADER_MIN_LEN {
        return None;
    }
    let ethertype = u16::from_be_bytes([frame[12], frame[13]]);
    let mut eth_dst = [0u8; 6];
    let mut eth_src = [0u8; 6];
    eth_dst.copy_from_slice(&frame[0..6]);
    eth_src.copy_from_slice(&frame[6..12]);

    match ethertype {
        ETHERTYPE_IPV4 => {
            let ver_ihl = frame[ETH_HEADER_SIZE];
            if (ver_ihl >> 4) != 4 || (ver_ihl & 0x0f) != 5 {
                return None;
            }
            if frame[ETH_HEADER_SIZE + 9] != TCP_PROTO {
                return None;
            }
            // Reject IP fragments (MF flag or non-zero fragment offset).
            let flags_frag =
                u16::from_be_bytes([frame[ETH_HEADER_SIZE + 6], frame[ETH_HEADER_SIZE + 7]]);
            if (flags_frag & 0x3fff) != 0 {
                return None;
            }
            let ip_total_len = usize::from(u16::from_be_bytes([
                frame[ETH_HEADER_SIZE + 2],
                frame[ETH_HEADER_SIZE + 3],
            ]));
            let trimmed_len = ETH_HEADER_SIZE.checked_add(ip_total_len)?;
            if ip_total_len < IPV4_HEADER_MIN_LEN + TCP_HEADER_MIN_LEN || trimmed_len > frame.len()
            {
                return None;
            }
            let tcp_off = ETH_HEADER_SIZE + IPV4_HEADER_MIN_LEN;
            // Verify IPv4 header checksum before coalescing so corrupt frames
            // bypass GRO and are counted cleanly by normal IPv4 RX validation.
            if compute_checksum(&frame[ETH_HEADER_SIZE..tcp_off], IPV4_HEADER_MIN_LEN) != 0 {
                return None;
            }
            let tcp_hdr_len = usize::from((frame[tcp_off + 12] >> 4) & 0x0f) * 4;
            let hdr_len = tcp_off + tcp_hdr_len;
            if tcp_hdr_len < TCP_HEADER_MIN_LEN || hdr_len > trimmed_len {
                return None;
            }
            let src_ip = Ipv4Addr([
                frame[ETH_HEADER_SIZE + 12],
                frame[ETH_HEADER_SIZE + 13],
                frame[ETH_HEADER_SIZE + 14],
                frame[ETH_HEADER_SIZE + 15],
            ]);
            let dst_ip = Ipv4Addr([
                frame[ETH_HEADER_SIZE + 16],
                frame[ETH_HEADER_SIZE + 17],
                frame[ETH_HEADER_SIZE + 18],
                frame[ETH_HEADER_SIZE + 19],
            ]);
            if !verify_tcp_checksum(src_ip, dst_ip, &frame[tcp_off..trimmed_len]) {
                return None;
            }
            let src_port = u16::from_be_bytes([frame[tcp_off], frame[tcp_off + 1]]);
            let dst_port = u16::from_be_bytes([frame[tcp_off + 2], frame[tcp_off + 3]]);
            let seq = u32::from_be_bytes([
                frame[tcp_off + 4],
                frame[tcp_off + 5],
                frame[tcp_off + 6],
                frame[tcp_off + 7],
            ]);
            let ack = u32::from_be_bytes([
                frame[tcp_off + 8],
                frame[tcp_off + 9],
                frame[tcp_off + 10],
                frame[tcp_off + 11],
            ]);
            let flags = frame[tcp_off + 13];
            let window = u16::from_be_bytes([frame[tcp_off + 14], frame[tcp_off + 15]]);
            Some(ParsedTcpGro {
                flow_id: GroFlowId::V4 {
                    src_ip,
                    dst_ip,
                    src_port,
                    dst_port,
                },
                attrs: GroMergeAttrs::V4 {
                    eth_src,
                    eth_dst,
                    tos: frame[ETH_HEADER_SIZE + 1],
                    ttl: frame[ETH_HEADER_SIZE + 8],
                },
                tcp_off,
                tcp_hdr_len,
                seq,
                ack,
                window,
                flags,
                trimmed_frame: &frame[..trimmed_len],
                payload: &frame[hdr_len..trimmed_len],
            })
        }
        ETHERTYPE_IPV6 => {
            let tcp_off = ETH_HEADER_SIZE + IPV6_HEADER_LEN;
            if frame.len() < tcp_off + TCP_HEADER_MIN_LEN {
                return None;
            }
            if (frame[ETH_HEADER_SIZE] >> 4) != 6 || frame[ETH_HEADER_SIZE + 6] != TCP_PROTO {
                return None;
            }
            let payload_len = usize::from(u16::from_be_bytes([
                frame[ETH_HEADER_SIZE + 4],
                frame[ETH_HEADER_SIZE + 5],
            ]));
            let trimmed_len = tcp_off.checked_add(payload_len)?;
            if payload_len < TCP_HEADER_MIN_LEN || trimmed_len > frame.len() {
                return None;
            }
            let tcp_hdr_len = usize::from((frame[tcp_off + 12] >> 4) & 0x0f) * 4;
            let hdr_len = tcp_off + tcp_hdr_len;
            if tcp_hdr_len < TCP_HEADER_MIN_LEN || hdr_len > trimmed_len {
                return None;
            }
            let mut src_bytes = [0u8; 16];
            let mut dst_bytes = [0u8; 16];
            let mut tc_fl = [0u8; 4];
            tc_fl.copy_from_slice(&frame[ETH_HEADER_SIZE..ETH_HEADER_SIZE + 4]);
            src_bytes.copy_from_slice(&frame[ETH_HEADER_SIZE + 8..ETH_HEADER_SIZE + 24]);
            dst_bytes.copy_from_slice(&frame[ETH_HEADER_SIZE + 24..ETH_HEADER_SIZE + 40]);
            let src_ip = Ipv6Addr(src_bytes);
            let dst_ip = Ipv6Addr(dst_bytes);
            if !verify_tcp_checksum_v6(src_ip, dst_ip, &frame[tcp_off..trimmed_len]) {
                return None;
            }
            let src_port = u16::from_be_bytes([frame[tcp_off], frame[tcp_off + 1]]);
            let dst_port = u16::from_be_bytes([frame[tcp_off + 2], frame[tcp_off + 3]]);
            let seq = u32::from_be_bytes([
                frame[tcp_off + 4],
                frame[tcp_off + 5],
                frame[tcp_off + 6],
                frame[tcp_off + 7],
            ]);
            let ack = u32::from_be_bytes([
                frame[tcp_off + 8],
                frame[tcp_off + 9],
                frame[tcp_off + 10],
                frame[tcp_off + 11],
            ]);
            let flags = frame[tcp_off + 13];
            let window = u16::from_be_bytes([frame[tcp_off + 14], frame[tcp_off + 15]]);
            Some(ParsedTcpGro {
                flow_id: GroFlowId::V6 {
                    src_ip,
                    dst_ip,
                    src_port,
                    dst_port,
                },
                attrs: GroMergeAttrs::V6 {
                    eth_src,
                    eth_dst,
                    tc_fl,
                    hop_limit: frame[ETH_HEADER_SIZE + 7],
                },
                tcp_off,
                tcp_hdr_len,
                seq,
                ack,
                window,
                flags,
                trimmed_frame: &frame[..trimmed_len],
                payload: &frame[hdr_len..trimmed_len],
            })
        }
        _ => None,
    }
}

/// NAPI-scoped software TCPv4 / TCPv6 GRO coalescing table.
///
/// Created per NAPI poll pass on the stack (~compact metadata; packet buffers
/// are heap-admitted via `mm::AdmittedVec`). Every held flow MUST be flushed
/// via [`Self::flush_all`] at the end of the NAPI poll pass.
pub struct GroTable {
    slots: [Option<GroFlowSlot>; GRO_MAX_FLOWS],
    max_coalesced_bytes: usize,
    merged_segments: usize,
}

impl GroTable {
    /// Create a new empty GRO table with the default `GRO_MAX_COALESCED_BYTES` cap.
    pub const fn new() -> Self {
        Self::with_max_bytes(GRO_MAX_COALESCED_BYTES)
    }

    /// Create a new empty GRO table with an explicit maximum coalesced frame size
    /// (clamped so IPv4/IPv6 16-bit length headers can never overflow).
    pub const fn with_max_bytes(max_coalesced_bytes: usize) -> Self {
        const MAX_WIRE_FRAME: usize = ETH_HEADER_SIZE + u16::MAX as usize;
        let clamped = if max_coalesced_bytes > MAX_WIRE_FRAME {
            MAX_WIRE_FRAME
        } else {
            max_coalesced_bytes
        };
        Self {
            slots: [const { None }; GRO_MAX_FLOWS],
            max_coalesced_bytes: clamped,
            merged_segments: 0,
        }
    }

    /// Total extra wire segments absorbed into coalesced super-frames during
    /// this NAPI cycle (`wire_frames_in - delivered_frames_out`).
    #[inline]
    pub const fn merged_segments(&self) -> usize {
        self.merged_segments
    }

    /// Ingest one received Ethernet frame into GRO, invoking `deliver(frame, seg_count)`
    /// for any completed/flushed frame(s) in strict arrival order.
    ///
    /// - Non-TCP frames, corrupt frames, frames with disallowed control flags,
    ///   or zero-payload pure ACKs are delivered immediately (flushing any
    ///   matching held flow first to guarantee strict per-flow ordering).
    /// - Eligible contiguous in-order TCP data segments are coalesced into a
    ///   held slot and flushed on `PSH`/`FIN`, size cap, eviction, or
    ///   [`Self::flush_all`].
    pub fn receive<F>(&mut self, frame: &[u8], mut deliver: F)
    where
        F: FnMut(&[u8], usize),
    {
        const DISALLOWED_FLAGS: u8 =
            TCP_FLAG_SYN | TCP_FLAG_RST | TCP_FLAG_URG | TCP_FLAG_CWR | TCP_FLAG_ECE;

        let Some(cand) = parse_tcp_gro_candidate(frame) else {
            // Preserve strict arrival ordering if an unparseable/fragmented/corrupt
            // frame arrives mid-burst while a flow is held in GRO.
            self.flush_all(&mut deliver);
            deliver(frame, 1);
            return;
        };

        // Find any existing held flow slot matching this connection's 5-tuple
        // identity (L2/TTL/TOS differences are checked below so a RST/FIN with a
        // different TTL still flushes held data before being delivered).
        let match_idx = self
            .slots
            .iter()
            .position(|s| s.as_ref().is_some_and(|slot| slot.flow_id == cand.flow_id));

        let eligible = !cand.payload.is_empty() && (cand.flags & DISALLOWED_FLAGS) == 0;
        let flush_on_push_or_fin = (cand.flags & (TCP_FLAG_PSH | TCP_FLAG_FIN)) != 0;

        if let Some(idx) = match_idx {
            let can_append = eligible
                && self.slots[idx].as_ref().is_some_and(|slot| {
                    slot.attrs == cand.attrs
                        && slot.tcp_hdr_len == cand.tcp_hdr_len
                        && slot.next_seq == cand.seq
                        && slot.ack_num == cand.ack
                        && slot.window == cand.window
                        && (slot.frame.as_slice()[slot.tcp_off + 13] & TCP_FLAG_ACK)
                            == (cand.flags & TCP_FLAG_ACK)
                        && slot.frame.len().saturating_add(cand.payload.len())
                            <= self.max_coalesced_bytes
                        && slot.frame.as_slice()
                            [slot.tcp_off + TCP_HEADER_MIN_LEN..slot.tcp_off + slot.tcp_hdr_len]
                            == cand.trimmed_frame
                                [cand.tcp_off + TCP_HEADER_MIN_LEN..cand.tcp_off + cand.tcp_hdr_len]
                });

            if can_append {
                let mut appended = false;
                if let Some(slot) = self.slots[idx].as_mut() {
                    if slot.frame.try_reserve(cand.payload.len()).is_ok() {
                        let orig_len = slot.frame.len();
                        let mut ok = true;
                        for &b in cand.payload {
                            if slot.frame.try_push(b).is_err() {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            slot.frame.as_mut_slice()[slot.tcp_off + 13] |=
                                cand.flags & (TCP_FLAG_PSH | TCP_FLAG_FIN);
                            slot.next_seq = slot.next_seq.wrapping_add(cand.payload.len() as u32);
                            slot.seg_count += 1;
                            self.merged_segments += 1;
                            appended = true;
                        } else {
                            while slot.frame.len() > orig_len {
                                let _ = slot.frame.pop();
                            }
                        }
                    }
                }
                if appended {
                    let should_flush = flush_on_push_or_fin
                        || self.slots[idx]
                            .as_ref()
                            .is_some_and(|s| s.frame.len() >= self.max_coalesced_bytes);
                    if should_flush {
                        if let Some(mut slot) = self.slots[idx].take() {
                            slot.finalize_headers();
                            deliver(slot.frame.as_slice(), slot.seg_count);
                        }
                    }
                    return;
                }
            }

            // Cannot append (flag/seq/window/options mismatch, size cap, or OOM):
            // flush held flow FIRST to preserve strict in-order TCP delivery!
            if let Some(mut slot) = self.slots[idx].take() {
                slot.finalize_headers();
                deliver(slot.frame.as_slice(), slot.seg_count);
            }
        }

        // If this packet is not eligible to start a new held flow (or already
        // carries PSH/FIN), deliver it immediately with zero extra buffering.
        if !eligible || flush_on_push_or_fin || cand.trimmed_frame.len() >= self.max_coalesced_bytes
        {
            deliver(frame, 1);
            return;
        }

        // Hold this eligible segment in a free slot (evicting slot 0 if full).
        let target_idx = match self.slots.iter().position(|s| s.is_none()) {
            Some(free) => free,
            None => {
                if let Some(mut evicted) = self.slots[0].take() {
                    evicted.finalize_headers();
                    deliver(evicted.frame.as_slice(), evicted.seg_count);
                }
                0
            }
        };

        let mut buf = mm::AdmittedVec::new(mm::HeapClass::SocketPayload);
        if buf.try_reserve(cand.trimmed_frame.len()).is_err() {
            deliver(frame, 1);
            return;
        }
        for &b in cand.trimmed_frame {
            if buf.try_push(b).is_err() {
                deliver(frame, 1);
                return;
            }
        }
        self.slots[target_idx] = Some(GroFlowSlot {
            flow_id: cand.flow_id,
            attrs: cand.attrs,
            frame: buf,
            tcp_off: cand.tcp_off,
            tcp_hdr_len: cand.tcp_hdr_len,
            next_seq: cand.seq.wrapping_add(cand.payload.len() as u32),
            ack_num: cand.ack,
            window: cand.window,
            seg_count: 1,
        });
    }

    /// Flush all held GRO flows at the end of a NAPI poll cycle.
    pub fn flush_all<F>(&mut self, mut deliver: F)
    where
        F: FnMut(&[u8], usize),
    {
        for slot_opt in &mut self.slots {
            if let Some(mut slot) = slot_opt.take() {
                slot.finalize_headers();
                deliver(slot.frame.as_slice(), slot.seg_count);
            }
        }
    }

    /// Clear any held flow slots and reset the merged-segment counter so the
    /// table can be reused across devices/polls without stack reallocation.
    pub fn reset(&mut self) {
        for slot_opt in &mut self.slots {
            let _ = slot_opt.take();
        }
        self.merged_segments = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tcp::TCP_FLAG_ACK;
    use alloc::vec::Vec;

    fn build_tcp_v4_frame(
        src_ip: Ipv4Addr,
        dst_ip: Ipv4Addr,
        src_port: u16,
        dst_port: u16,
        seq: u32,
        ack: u32,
        flags: u8,
        payload: &[u8],
    ) -> Vec<u8> {
        let ip_len = IPV4_HEADER_MIN_LEN + TCP_HEADER_MIN_LEN + payload.len();
        let mut frame = alloc::vec![0u8; ETH_HEADER_SIZE + ip_len];
        frame[0..6].copy_from_slice(&[0x52, 0x54, 0x00, 0x12, 0x34, 0x56]);
        frame[6..12].copy_from_slice(&[0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc]);
        frame[12..14].copy_from_slice(&ETHERTYPE_IPV4.to_be_bytes());
        frame[14] = 0x45;
        frame[16..18].copy_from_slice(&(ip_len as u16).to_be_bytes());
        frame[18..20].copy_from_slice(&0x1234u16.to_be_bytes());
        frame[22] = 64;
        frame[23] = TCP_PROTO;
        frame[26..30].copy_from_slice(&src_ip.0);
        frame[30..34].copy_from_slice(&dst_ip.0);
        let ip_csum = compute_checksum(&frame[14..34], 20);
        frame[24..26].copy_from_slice(&ip_csum.to_be_bytes());

        let tcp_off = 34;
        frame[tcp_off..tcp_off + 2].copy_from_slice(&src_port.to_be_bytes());
        frame[tcp_off + 2..tcp_off + 4].copy_from_slice(&dst_port.to_be_bytes());
        frame[tcp_off + 4..tcp_off + 8].copy_from_slice(&seq.to_be_bytes());
        frame[tcp_off + 8..tcp_off + 12].copy_from_slice(&ack.to_be_bytes());
        frame[tcp_off + 12] = 5 << 4;
        frame[tcp_off + 13] = flags;
        frame[tcp_off + 14..tcp_off + 16].copy_from_slice(&65535u16.to_be_bytes());
        frame[tcp_off + 20..].copy_from_slice(payload);
        let tcp_csum = compute_tcp_checksum(src_ip, dst_ip, &frame[tcp_off..]);
        frame[tcp_off + 16..tcp_off + 18].copy_from_slice(&tcp_csum.to_be_bytes());
        frame
    }

    fn build_tcp_v6_frame(
        src_ip: Ipv6Addr,
        dst_ip: Ipv6Addr,
        src_port: u16,
        dst_port: u16,
        seq: u32,
        ack: u32,
        flags: u8,
        payload: &[u8],
    ) -> Vec<u8> {
        let tcp_len = TCP_HEADER_MIN_LEN + payload.len();
        let tcp_off = ETH_HEADER_SIZE + IPV6_HEADER_LEN;
        let mut frame = alloc::vec![0u8; tcp_off + tcp_len];
        frame[0..6].copy_from_slice(&[0x52, 0x54, 0x00, 0x12, 0x34, 0x56]);
        frame[6..12].copy_from_slice(&[0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc]);
        frame[12..14].copy_from_slice(&ETHERTYPE_IPV6.to_be_bytes());
        frame[14] = 0x60;
        frame[18..20].copy_from_slice(&(tcp_len as u16).to_be_bytes());
        frame[20] = TCP_PROTO;
        frame[21] = 64;
        frame[22..38].copy_from_slice(&src_ip.0);
        frame[38..54].copy_from_slice(&dst_ip.0);

        frame[tcp_off..tcp_off + 2].copy_from_slice(&src_port.to_be_bytes());
        frame[tcp_off + 2..tcp_off + 4].copy_from_slice(&dst_port.to_be_bytes());
        frame[tcp_off + 4..tcp_off + 8].copy_from_slice(&seq.to_be_bytes());
        frame[tcp_off + 8..tcp_off + 12].copy_from_slice(&ack.to_be_bytes());
        frame[tcp_off + 12] = 5 << 4;
        frame[tcp_off + 13] = flags;
        frame[tcp_off + 14..tcp_off + 16].copy_from_slice(&65535u16.to_be_bytes());
        frame[tcp_off + 20..].copy_from_slice(payload);
        let tcp_csum = compute_tcp_checksum_v6(src_ip, dst_ip, &frame[tcp_off..]);
        frame[tcp_off + 16..tcp_off + 18].copy_from_slice(&tcp_csum.to_be_bytes());
        frame
    }

    #[test]
    fn tcp_v4_gso_and_gro_roundtrip_coalesces_with_valid_checksums() {
        mm::publish_heap_budgets();
        let src = Ipv4Addr([10, 0, 2, 2]);
        let dst = Ipv4Addr([10, 0, 2, 15]);
        let payload: Vec<u8> = (0..1000u32).map(|i| (i & 0xff) as u8).collect();
        let super_frame = build_tcp_v4_frame(
            src,
            dst,
            443,
            50000,
            1000,
            1,
            TCP_FLAG_ACK | TCP_FLAG_PSH,
            &payload,
        );

        let mut wire_segs: Vec<Vec<u8>> = Vec::new();
        let count = segment_tcp_v4_gso(&super_frame, 250, &mut |seg| wire_segs.push(seg.to_vec()))
            .expect("tcpv4 gso");
        assert_eq!(count, 4);
        // Only the final segment carries PSH.
        assert_eq!(wire_segs[0][34 + 13] & TCP_FLAG_PSH, 0);
        assert_ne!(wire_segs[3][34 + 13] & TCP_FLAG_PSH, 0);

        // Feed all 4 wire segments into GRO: PSH on the 4th segment flushes 1 super-frame.
        let mut gro = GroTable::new();
        let mut delivered: Vec<(Vec<u8>, usize)> = Vec::new();
        for seg in &wire_segs {
            gro.receive(seg, |f, n| delivered.push((f.to_vec(), n)));
        }
        gro.flush_all(|f, n| delivered.push((f.to_vec(), n)));

        assert_eq!(delivered.len(), 1);
        assert_eq!(delivered[0].1, 4);
        assert_eq!(gro.merged_segments(), 3);
        let coalesced = &delivered[0].0;
        assert_eq!(&coalesced[54..], payload.as_slice());
        assert_eq!(compute_checksum(&coalesced[14..34], 20), 0);
        assert!(verify_tcp_checksum(src, dst, &coalesced[34..]));
    }

    #[test]
    fn tcp_v6_gso_and_gro_roundtrip_coalesces_with_valid_checksums() {
        mm::publish_heap_budgets();
        let src = Ipv6Addr([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        let dst = Ipv6Addr([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2]);
        let payload: Vec<u8> = (0..750u32).map(|i| ((i * 7) & 0xff) as u8).collect();
        let super_frame =
            build_tcp_v6_frame(src, dst, 8080, 51000, 4000, 99, TCP_FLAG_ACK, &payload);

        let mut wire_segs: Vec<Vec<u8>> = Vec::new();
        let count = segment_tcp_v6_gso(&super_frame, 250, &mut |seg| wire_segs.push(seg.to_vec()))
            .expect("tcpv6 gso");
        assert_eq!(count, 3);

        let mut gro = GroTable::new();
        let mut delivered: Vec<(Vec<u8>, usize)> = Vec::new();
        for seg in &wire_segs {
            gro.receive(seg, |f, n| delivered.push((f.to_vec(), n)));
        }
        // None had PSH/FIN, so still held until flush_all.
        assert_eq!(delivered.len(), 0);
        gro.flush_all(|f, n| delivered.push((f.to_vec(), n)));

        assert_eq!(delivered.len(), 1);
        assert_eq!(delivered[0].1, 3);
        assert_eq!(gro.merged_segments(), 2);
        let coalesced = &delivered[0].0;
        assert_eq!(&coalesced[74..], payload.as_slice());
        assert!(verify_tcp_checksum_v6(src, dst, &coalesced[54..]));
    }

    #[test]
    fn udp_v4_gso_segments_and_gro_preserves_out_of_order_flush() {
        mm::publish_heap_budgets();
        let src = Ipv4Addr([10, 0, 2, 15]);
        let dst = Ipv4Addr([10, 0, 2, 2]);
        // 1. UDPv4 GSO: 500 bytes split by 200-byte gso_size -> 3 datagrams (200, 200, 100).
        let payload: Vec<u8> = (0..500u32).map(|i| (i & 0xff) as u8).collect();
        let ip_len = IPV4_HEADER_MIN_LEN + UDP_HEADER_LEN + payload.len();
        let mut udp_frame = alloc::vec![0u8; ETH_HEADER_SIZE + ip_len];
        udp_frame[12..14].copy_from_slice(&ETHERTYPE_IPV4.to_be_bytes());
        udp_frame[14] = 0x45;
        udp_frame[16..18].copy_from_slice(&(ip_len as u16).to_be_bytes());
        udp_frame[22] = 64;
        udp_frame[23] = UDP_PROTO;
        udp_frame[26..30].copy_from_slice(&src.0);
        udp_frame[30..34].copy_from_slice(&dst.0);
        udp_frame[34..36].copy_from_slice(&4000u16.to_be_bytes());
        udp_frame[36..38].copy_from_slice(&5000u16.to_be_bytes());
        udp_frame[38..40].copy_from_slice(&((UDP_HEADER_LEN + payload.len()) as u16).to_be_bytes());
        udp_frame[42..].copy_from_slice(&payload);

        let mut udp_segs: Vec<Vec<u8>> = Vec::new();
        let n = segment_udp_v4_gso(&udp_frame, 200, &mut |s| udp_segs.push(s.to_vec()))
            .expect("udpv4 gso");
        assert_eq!(n, 3);
        assert_eq!(udp_segs[0].len(), 42 + 200);
        assert_eq!(udp_segs[1].len(), 42 + 200);
        assert_eq!(udp_segs[2].len(), 42 + 100);
        for seg in &udp_segs {
            assert_eq!(compute_checksum(&seg[14..34], 20), 0);
            assert!(crate::udp::verify_udp_checksum(src, dst, &seg[34..]));
        }

        // 2. GRO out-of-order segment flushes held segment FIRST to preserve order.
        let s1 = build_tcp_v4_frame(src, dst, 1234, 80, 100, 1, TCP_FLAG_ACK, b"hello");
        let s_gap = build_tcp_v4_frame(src, dst, 1234, 80, 200, 1, TCP_FLAG_ACK, b"world");
        let mut gro = GroTable::new();
        let mut out: Vec<Vec<u8>> = Vec::new();
        gro.receive(&s1, |f, _| out.push(f.to_vec()));
        assert_eq!(out.len(), 0);
        gro.receive(&s_gap, |f, _| out.push(f.to_vec()));
        // `s1` flushed immediately before `s_gap` is held!
        assert_eq!(out.len(), 1);
        assert_eq!(&out[0][54..], b"hello");
        gro.flush_all(|f, _| out.push(f.to_vec()));
        assert_eq!(out.len(), 2);
        assert_eq!(&out[1][54..], b"world");
    }

    #[test]
    fn udp_v6_uso_segments_superframe_and_recomputes_ipv6_checksums() {
        mm::publish_heap_budgets();
        let src = Ipv6Addr([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        let dst = Ipv6Addr([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2]);
        let payload: Vec<u8> = (0..550u32).map(|i| ((i * 5 + 3) & 0xff) as u8).collect();
        let udp_off = ETH_HEADER_SIZE + IPV6_HEADER_LEN;
        let hdr_len = udp_off + UDP_HEADER_LEN;
        let mut frame = alloc::vec![0u8; hdr_len + payload.len()];
        frame[12..14].copy_from_slice(&ETHERTYPE_IPV6.to_be_bytes());
        frame[14] = 0x60;
        let total_udp_len = (UDP_HEADER_LEN + payload.len()) as u16;
        frame[18..20].copy_from_slice(&total_udp_len.to_be_bytes());
        frame[20] = UDP_PROTO;
        frame[21] = 64;
        frame[22..38].copy_from_slice(&src.0);
        frame[38..54].copy_from_slice(&dst.0);
        frame[udp_off..udp_off + 2].copy_from_slice(&6000u16.to_be_bytes());
        frame[udp_off + 2..udp_off + 4].copy_from_slice(&7000u16.to_be_bytes());
        frame[udp_off + 4..udp_off + 6].copy_from_slice(&total_udp_len.to_be_bytes());
        frame[hdr_len..].copy_from_slice(&payload);

        let mut segs: Vec<Vec<u8>> = Vec::new();
        let count =
            segment_udp_v6_gso(&frame, 200, &mut |s| segs.push(s.to_vec())).expect("udpv6 uso");
        assert_eq!(count, 3);
        assert_eq!(segs[0].len(), hdr_len + 200);
        assert_eq!(segs[1].len(), hdr_len + 200);
        assert_eq!(segs[2].len(), hdr_len + 150);
        assert_eq!(&segs[0][hdr_len..], &payload[0..200]);
        assert_eq!(&segs[1][hdr_len..], &payload[200..400]);
        assert_eq!(&segs[2][hdr_len..], &payload[400..550]);
        for (idx, seg) in segs.iter().enumerate() {
            let expected_udp_len = if idx < 2 { 208u16 } else { 158u16 };
            assert_eq!(u16::from_be_bytes([seg[18], seg[19]]), expected_udp_len);
            assert_eq!(
                u16::from_be_bytes([seg[udp_off + 4], seg[udp_off + 5]]),
                expected_udp_len
            );
            assert_ne!(u16::from_be_bytes([seg[udp_off + 6], seg[udp_off + 7]]), 0);
            assert!(crate::udp::verify_udp_checksum_v6(
                src,
                dst,
                &seg[udp_off..]
            ));
        }
    }
}
