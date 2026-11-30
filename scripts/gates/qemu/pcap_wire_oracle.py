#!/usr/bin/env python3
"""Independent PCAP wire oracle for Nilix NET-QUAL (#68).

Parses raw libpcap files captured externally by QEMU (`-object filter-dump`)
and independently validates L2/L3/L4 wire correctness without trusting guest
logs:
  - libpcap header & record framing (fail-closed on truncation or unknown DLT)
  - Ethernet MAC addressing (rejects guest self-MAC egress bug)
  - RFC 791 IPv4 header checksum on every guest-transmitted IPv4 packet
  - RFC 793/9293 TCP checksum (with IPv4 pseudo-header) on every guest TX segment
  - Complete TCP 3-way handshake (SYN -> SYN|ACK -> ACK) with sequence matching
  - Guest-transmitted HTTP response bytes observed on the wire
  - Clean FIN teardown and zero unexpected RSTs on the open server port
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import ipaddress
import json
from pathlib import Path
import struct
import sys
from typing import Any

ETHERTYPE_IPV4 = 0x0800
ETHERTYPE_ARP = 0x0806
IPPROTO_ICMP = 1
IPPROTO_TCP = 6
IPPROTO_UDP = 17

TCP_FIN = 0x01
TCP_SYN = 0x02
TCP_RST = 0x04
TCP_PSH = 0x08
TCP_ACK = 0x10

LINKTYPE_ETHERNET = 1


def ones_complement_checksum(data: bytes) -> int:
    """Compute RFC 1071 16-bit one's complement checksum."""
    if len(data) & 1:
        data = data + b"\x00"
    total = 0
    for i in range(0, len(data), 2):
        total += (data[i] << 8) | data[i + 1]
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return (~total) & 0xFFFF


def verify_ipv4_checksum(header: bytes) -> bool:
    return ones_complement_checksum(header) == 0


def verify_tcp_checksum(src_ip: bytes, dst_ip: bytes, tcp_segment: bytes) -> bool:
    pseudo = struct.pack("!4s4sBBH", src_ip, dst_ip, 0, IPPROTO_TCP, len(tcp_segment))
    return ones_complement_checksum(pseudo + tcp_segment) == 0


def format_mac(raw: bytes) -> str:
    return ":".join(f"{b:02x}" for b in raw)


def read_pcap_frames(pcap_path: Path) -> tuple[list[bytes], list[str]]:
    """Read all Ethernet frames from a libpcap file; fail-closed on corruption."""
    raw = pcap_path.read_bytes()
    errors: list[str] = []
    if len(raw) < 24:
        return [], [f"pcap too short ({len(raw)} bytes < 24-byte global header)"]

    magic = struct.unpack_from("<I", raw, 0)[0]
    if magic in (0xA1B2C3D4, 0xA1B23C4D):
        endian = "<"
    elif magic in (0xD4C3B2A1, 0x4D3CB2A1):
        endian = ">"
    else:
        return [], [f"unsupported pcap magic 0x{magic:08x}"]

    _ver_maj, _ver_min, _thiszone, _sigfigs, _snaplen, network = struct.unpack_from(
        f"{endian}HHiiii", raw, 4
    )
    if (network & 0x0FFFFFFF) != LINKTYPE_ETHERNET:
        return [], [f"unexpected pcap linktype {network} (expected {LINKTYPE_ETHERNET})"]

    frames: list[bytes] = []
    pos = 24
    while pos < len(raw):
        if pos + 16 > len(raw):
            errors.append(f"truncated pcap record header at offset {pos}")
            break
        _ts_sec, _ts_sub, incl_len, orig_len = struct.unpack_from(f"{endian}IIII", raw, pos)
        pos += 16
        if incl_len > orig_len:
            errors.append(f"invalid pcap record incl_len={incl_len} > orig_len={orig_len}")
            break
        if pos + incl_len > len(raw):
            errors.append(f"truncated pcap record payload at offset {pos} (need {incl_len})")
            break
        frames.append(raw[pos : pos + incl_len])
        pos += incl_len

    return frames, errors


@dataclass
class FlowState:
    syn_seq: int | None = None
    synack_seq: int | None = None
    handshake_complete: bool = False
    guest_fin: bool = False
    client_fin: bool = False
    rst_seen: bool = False
    guest_payload_bytes: int = 0
    guest_segments: int = 0
    guest_http_chunks: bytes = b""


@dataclass(frozen=True)
class WireAuditReport:
    ok: bool
    total_frames: int
    ipv4_frames: int
    arp_frames: int
    tcp_segments: int
    guest_tx_frames: int
    guest_tx_tcp_segments: int
    guest_tx_payload_bytes: int
    completed_handshakes: int
    clean_fin_flows: int
    unexpected_rsts: int
    bad_ipv4_checksums: int
    bad_tcp_checksums: int
    self_mac_egress: int
    truncated_frames: int
    http_200_responses_on_wire: int
    closed_port_syns: int
    closed_port_synacks: int
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_pcap(
    pcap_path: Path,
    *,
    guest_ip: str = "10.0.2.15",
    server_port: int = 8080,
    min_handshakes: int = 1,
    min_guest_payload_bytes: int = 1,
    min_http_200: int = 1,
    require_clean_fin: bool = True,
    closed_port: int | None = None,
    expected_gateway_ip: str = "10.0.2.2",
    expected_gateway_mac: str = "52:55:0a:00:02:02",
) -> WireAuditReport:
    """Audit a PCAP capture against strict wire-level TCP/IP invariants."""
    guest_ip_bytes = ipaddress.IPv4Address(guest_ip).packed
    gw_ip_bytes = ipaddress.IPv4Address(expected_gateway_ip).packed

    frames, errors = read_pcap_frames(pcap_path)

    ipv4_frames = 0
    arp_frames = 0
    tcp_segments = 0
    guest_tx_frames = 0
    guest_tx_tcp_segments = 0
    guest_tx_payload_bytes = 0
    bad_ipv4_checksums = 0
    bad_tcp_checksums = 0
    self_mac_egress = 0
    truncated_frames = 0
    closed_port_syns = 0
    closed_port_synacks = 0

    flows: dict[tuple[bytes, int, int], FlowState] = {}

    for idx, frame in enumerate(frames):
        if len(frame) < 14:
            truncated_frames += 1
            errors.append(f"frame {idx}: shorter than 14-byte Ethernet header ({len(frame)}B)")
            continue

        dst_mac = frame[0:6]
        src_mac = frame[6:12]
        ethertype = struct.unpack_from("!H", frame, 12)[0]
        l3 = frame[14:]

        if ethertype == ETHERTYPE_ARP:
            arp_frames += 1
            continue
        if ethertype != ETHERTYPE_IPV4:
            continue

        ipv4_frames += 1
        if len(l3) < 20:
            truncated_frames += 1
            errors.append(f"frame {idx}: truncated IPv4 header ({len(l3)}B)")
            continue

        ver_ihl = l3[0]
        version = ver_ihl >> 4
        ihl = (ver_ihl & 0x0F) * 4
        total_len = struct.unpack_from("!H", l3, 2)[0]
        proto = l3[9]
        src_ip = l3[12:16]
        dst_ip = l3[16:20]

        if version != 4 or ihl < 20 or total_len < ihl or total_len > len(l3):
            truncated_frames += 1
            errors.append(
                f"frame {idx}: malformed IPv4 ver={version} ihl={ihl} total_len={total_len} l3={len(l3)}"
            )
            continue

        is_guest_tx = src_ip == guest_ip_bytes
        if is_guest_tx:
            guest_tx_frames += 1
            if dst_mac == src_mac or dst_mac == b"\x00\x00\x00\x00\x00\x00":
                self_mac_egress += 1
                errors.append(
                    f"frame {idx}: guest TX used invalid dst_mac={format_mac(dst_mac)} "
                    f"(src_mac={format_mac(src_mac)})"
                )
            if dst_ip == gw_ip_bytes and expected_gateway_mac:
                if format_mac(dst_mac) != expected_gateway_mac.lower():
                    errors.append(
                        f"frame {idx}: guest TX to {expected_gateway_ip} had dst_mac="
                        f"{format_mac(dst_mac)}, expected {expected_gateway_mac}"
                    )
            if not verify_ipv4_checksum(l3[:ihl]):
                bad_ipv4_checksums += 1
                errors.append(f"frame {idx}: invalid IPv4 header checksum on guest TX")

        if proto != IPPROTO_TCP:
            continue

        l4 = l3[ihl:total_len]
        if len(l4) < 20:
            truncated_frames += 1
            errors.append(f"frame {idx}: truncated TCP header ({len(l4)}B)")
            continue

        src_port, dst_port, seq, ack, off_flags = struct.unpack_from("!HHIIH", l4, 0)
        data_off = ((off_flags >> 12) & 0x0F) * 4
        flags = off_flags & 0x3F
        if data_off < 20 or data_off > len(l4):
            truncated_frames += 1
            errors.append(f"frame {idx}: invalid TCP data offset {data_off} > {len(l4)}")
            continue

        tcp_segments += 1
        payload = l4[data_off:]

        if is_guest_tx:
            guest_tx_tcp_segments += 1
            if not verify_tcp_checksum(src_ip, dst_ip, l4):
                bad_tcp_checksums += 1
                errors.append(
                    f"frame {idx}: invalid TCP checksum on guest TX "
                    f"{guest_ip}:{src_port} -> {ipaddress.IPv4Address(dst_ip)}:{dst_port}"
                )

        if closed_port is not None:
            if dst_ip == guest_ip_bytes and dst_port == closed_port and (flags & TCP_SYN) and not (flags & TCP_ACK):
                closed_port_syns += 1
            if is_guest_tx and src_port == closed_port and (flags & (TCP_SYN | TCP_ACK)) == (TCP_SYN | TCP_ACK):
                closed_port_synacks += 1

        # Track flows targeting server_port on guest_ip.
        if dst_ip == guest_ip_bytes and dst_port == server_port:
            key = (src_ip, src_port, server_port)
            st = flows.setdefault(key, FlowState())
            if (flags & TCP_SYN) and not (flags & TCP_ACK):
                st.syn_seq = seq
            elif (flags & TCP_ACK) and st.synack_seq is not None:
                if ack == ((st.synack_seq + 1) & 0xFFFFFFFF) or st.handshake_complete:
                    st.handshake_complete = True
            if flags & TCP_FIN:
                st.client_fin = True
            if flags & TCP_RST:
                st.rst_seen = True
        elif is_guest_tx and src_port == server_port:
            key = (dst_ip, dst_port, server_port)
            st = flows.setdefault(key, FlowState())
            st.guest_segments += 1
            if (flags & (TCP_SYN | TCP_ACK)) == (TCP_SYN | TCP_ACK):
                if st.syn_seq is not None and ack == ((st.syn_seq + 1) & 0xFFFFFFFF):
                    st.synack_seq = seq
            if flags & TCP_FIN:
                st.guest_fin = True
            if flags & TCP_RST:
                st.rst_seen = True
            if payload:
                st.guest_payload_bytes += len(payload)
                guest_tx_payload_bytes += len(payload)
                if len(st.guest_http_chunks) < 8192:
                    st.guest_http_chunks += payload[: 8192 - len(st.guest_http_chunks)]

    completed_handshakes = sum(1 for st in flows.values() if st.handshake_complete)
    clean_fin_flows = sum(
        1 for st in flows.values() if st.handshake_complete and (st.guest_fin or st.client_fin)
    )
    unexpected_rsts = sum(1 for st in flows.values() if st.rst_seen)
    http_200 = sum(
        st.guest_http_chunks.count(b"HTTP/1.1 200") + st.guest_http_chunks.count(b"HTTP/1.0 200")
        for st in flows.values()
    )

    if guest_tx_frames == 0:
        errors.append(f"zero guest TX frames observed from {guest_ip}")
    if completed_handshakes < min_handshakes:
        errors.append(
            f"completed TCP handshakes on port {server_port}: {completed_handshakes} < {min_handshakes}"
        )
    if guest_tx_payload_bytes < min_guest_payload_bytes:
        errors.append(
            f"guest TX TCP payload bytes: {guest_tx_payload_bytes} < {min_guest_payload_bytes}"
        )
    if http_200 < min_http_200:
        errors.append(f"HTTP 200 responses observed on wire: {http_200} < {min_http_200}")
    if require_clean_fin and clean_fin_flows < min_handshakes:
        errors.append(f"clean FIN flows: {clean_fin_flows} < {min_handshakes}")
    if unexpected_rsts > 0:
        errors.append(f"unexpected TCP RST on server port {server_port}: {unexpected_rsts} flow(s)")
    if closed_port is not None and closed_port_synacks > 0:
        errors.append(
            f"default-deny violation: closed port {closed_port} emitted {closed_port_synacks} SYN|ACK"
        )

    return WireAuditReport(
        ok=len(errors) == 0,
        total_frames=len(frames),
        ipv4_frames=ipv4_frames,
        arp_frames=arp_frames,
        tcp_segments=tcp_segments,
        guest_tx_frames=guest_tx_frames,
        guest_tx_tcp_segments=guest_tx_tcp_segments,
        guest_tx_payload_bytes=guest_tx_payload_bytes,
        completed_handshakes=completed_handshakes,
        clean_fin_flows=clean_fin_flows,
        unexpected_rsts=unexpected_rsts,
        bad_ipv4_checksums=bad_ipv4_checksums,
        bad_tcp_checksums=bad_tcp_checksums,
        self_mac_egress=self_mac_egress,
        truncated_frames=truncated_frames,
        http_200_responses_on_wire=http_200,
        closed_port_syns=closed_port_syns,
        closed_port_synacks=closed_port_synacks,
        errors=tuple(errors),
    )


def main(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Independent PCAP wire oracle for Nilix NET-QUAL")
    parser.add_argument("pcap", type=Path, help="Path to QEMU filter-dump PCAP file")
    parser.add_argument("--guest-ip", default="10.0.2.15")
    parser.add_argument("--server-port", type=int, default=8080)
    parser.add_argument("--min-handshakes", type=int, default=1)
    parser.add_argument("--min-guest-payload-bytes", type=int, default=1)
    parser.add_argument("--min-http-200", type=int, default=1)
    parser.add_argument("--closed-port", type=int, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    report = audit_pcap(
        args.pcap,
        guest_ip=args.guest_ip,
        server_port=args.server_port,
        min_handshakes=args.min_handshakes,
        min_guest_payload_bytes=args.min_guest_payload_bytes,
        min_http_200=args.min_http_200,
        closed_port=args.closed_port,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        status = "PASS" if report.ok else "FAIL"
        print(
            f"PCAP-WIRE-ORACLE {status} frames={report.total_frames} "
            f"guest_tx={report.guest_tx_frames} tcp_tx={report.guest_tx_tcp_segments} "
            f"handshakes={report.completed_handshakes} fin_flows={report.clean_fin_flows} "
            f"http200={report.http_200_responses_on_wire} payload_bytes={report.guest_tx_payload_bytes} "
            f"bad_ip_csum={report.bad_ipv4_checksums} bad_tcp_csum={report.bad_tcp_checksums} "
            f"self_mac={report.self_mac_egress} rsts={report.unexpected_rsts}"
        )
        for err in report.errors:
            print(f"  ERROR: {err}", file=sys.stderr)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
