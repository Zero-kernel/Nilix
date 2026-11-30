#!/usr/bin/env python3
"""Unit tests for the independent PCAP wire oracle (N4.6, #68)."""
from __future__ import annotations

import ipaddress
import json
from pathlib import Path
import struct
import tempfile
import unittest

from scripts.gates.qemu import pcap_wire_oracle as oracle

GUEST_MAC = bytes.fromhex("525400123456")
GW_MAC = bytes.fromhex("52550a000202")
GUEST_IP = ipaddress.IPv4Address("10.0.2.15").packed
CLIENT_IP = ipaddress.IPv4Address("10.0.2.2").packed


def build_ipv4_tcp_frame(
    *,
    src_mac: bytes,
    dst_mac: bytes,
    src_ip: bytes,
    dst_ip: bytes,
    src_port: int,
    dst_port: int,
    seq: int,
    ack: int,
    flags: int,
    payload: bytes = b"",
    corrupt_ip_csum: bool = False,
    corrupt_tcp_csum: bool = False,
) -> bytes:
    tcp_hdr_no_csum = struct.pack(
        "!HHIIHHHH",
        src_port,
        dst_port,
        seq & 0xFFFFFFFF,
        ack & 0xFFFFFFFF,
        (5 << 12) | (flags & 0x3F),
        65535,
        0,
        0,
    )
    tcp_raw = tcp_hdr_no_csum + payload
    pseudo = struct.pack("!4s4sBBH", src_ip, dst_ip, 0, oracle.IPPROTO_TCP, len(tcp_raw))
    tcp_csum = oracle.ones_complement_checksum(pseudo + tcp_raw)
    if corrupt_tcp_csum:
        tcp_csum ^= 0x00FF
    tcp_seg = tcp_hdr_no_csum[:16] + struct.pack("!H", tcp_csum) + tcp_hdr_no_csum[18:] + payload

    total_len = 20 + len(tcp_seg)
    ip_hdr_no_csum = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        total_len,
        0x1234,
        0x4000,
        64,
        oracle.IPPROTO_TCP,
        0,
        src_ip,
        dst_ip,
    )
    ip_csum = oracle.ones_complement_checksum(ip_hdr_no_csum)
    if corrupt_ip_csum:
        ip_csum ^= 0x00FF
    ip_hdr = ip_hdr_no_csum[:10] + struct.pack("!H", ip_csum) + ip_hdr_no_csum[12:]
    eth_hdr = dst_mac + src_mac + struct.pack("!H", oracle.ETHERTYPE_IPV4)
    return eth_hdr + ip_hdr + tcp_seg


def write_pcap(path: Path, frames: list[bytes], truncate_tail: int = 0) -> None:
    hdr = struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, oracle.LINKTYPE_ETHERNET)
    chunks = [hdr]
    for i, frame in enumerate(frames):
        chunks.append(struct.pack("<IIII", 1700000000 + i, 0, len(frame), len(frame)))
        chunks.append(frame)
    raw = b"".join(chunks)
    if truncate_tail:
        raw = raw[:-truncate_tail]
    path.write_bytes(raw)


def valid_http_session_frames(
    *,
    corrupt_ip_csum: bool = False,
    corrupt_tcp_csum: bool = False,
    guest_tx_dst_mac: bytes = GW_MAC,
    include_synack: bool = True,
    include_fin: bool = True,
    include_rst: bool = False,
    closed_port_synack: bool = False,
) -> list[bytes]:
    cport = 51234
    sport = 8080
    c_seq = 1000
    s_seq = 5000
    req = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n"
    resp = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello"
    frames: list[bytes] = [
        # SYN
        build_ipv4_tcp_frame(
            src_mac=GW_MAC,
            dst_mac=GUEST_MAC,
            src_ip=CLIENT_IP,
            dst_ip=GUEST_IP,
            src_port=cport,
            dst_port=sport,
            seq=c_seq,
            ack=0,
            flags=oracle.TCP_SYN,
        ),
    ]
    if include_synack:
        frames.append(
            # SYN|ACK
            build_ipv4_tcp_frame(
                src_mac=GUEST_MAC,
                dst_mac=guest_tx_dst_mac,
                src_ip=GUEST_IP,
                dst_ip=CLIENT_IP,
                src_port=sport,
                dst_port=cport,
                seq=s_seq,
                ack=c_seq + 1,
                flags=oracle.TCP_SYN | oracle.TCP_ACK,
            )
        )
    frames.append(
        build_ipv4_tcp_frame(
            src_mac=GW_MAC,
            dst_mac=GUEST_MAC,
            src_ip=CLIENT_IP,
            dst_ip=GUEST_IP,
            src_port=cport,
            dst_port=sport,
            seq=c_seq + 1,
            ack=s_seq + 1,
            flags=oracle.TCP_ACK,
        )
    )
    frames.append(
        build_ipv4_tcp_frame(
            src_mac=GW_MAC,
            dst_mac=GUEST_MAC,
            src_ip=CLIENT_IP,
            dst_ip=GUEST_IP,
            src_port=cport,
            dst_port=sport,
            seq=c_seq + 1,
            ack=s_seq + 1,
            flags=oracle.TCP_ACK | oracle.TCP_PSH,
            payload=req,
        )
    )
    frames.append(
        build_ipv4_tcp_frame(
            src_mac=GUEST_MAC,
            dst_mac=guest_tx_dst_mac,
            src_ip=GUEST_IP,
            dst_ip=CLIENT_IP,
            src_port=sport,
            dst_port=cport,
            seq=s_seq + 1,
            ack=c_seq + 1 + len(req),
            flags=oracle.TCP_ACK | oracle.TCP_PSH,
            payload=resp,
            corrupt_ip_csum=corrupt_ip_csum,
            corrupt_tcp_csum=corrupt_tcp_csum,
        )
    )
    if include_fin:
        frames.append(
            build_ipv4_tcp_frame(
                src_mac=GUEST_MAC,
                dst_mac=guest_tx_dst_mac,
                src_ip=GUEST_IP,
                dst_ip=CLIENT_IP,
                src_port=sport,
                dst_port=cport,
                seq=s_seq + 1 + len(resp),
                ack=c_seq + 1 + len(req),
                flags=oracle.TCP_FIN | oracle.TCP_ACK,
            )
        )
    if include_rst:
        frames.append(
            build_ipv4_tcp_frame(
                src_mac=GUEST_MAC,
                dst_mac=guest_tx_dst_mac,
                src_ip=GUEST_IP,
                dst_ip=CLIENT_IP,
                src_port=sport,
                dst_port=cport,
                seq=s_seq + 1 + len(resp),
                ack=c_seq + 1 + len(req),
                flags=oracle.TCP_RST | oracle.TCP_ACK,
            )
        )
    # Closed port SYN probe (port 8081).
    frames.append(
        build_ipv4_tcp_frame(
            src_mac=GW_MAC,
            dst_mac=GUEST_MAC,
            src_ip=CLIENT_IP,
            dst_ip=GUEST_IP,
            src_port=51235,
            dst_port=8081,
            seq=7777,
            ack=0,
            flags=oracle.TCP_SYN,
        )
    )
    if closed_port_synack:
        frames.append(
            build_ipv4_tcp_frame(
                src_mac=GUEST_MAC,
                dst_mac=GW_MAC,
                src_ip=GUEST_IP,
                dst_ip=CLIENT_IP,
                src_port=8081,
                dst_port=51235,
                seq=8888,
                ack=7778,
                flags=oracle.TCP_SYN | oracle.TCP_ACK,
            )
        )
    return frames


class PcapWireOracleTest(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="nilix-pcap-test-")
        self.addCleanup(self._td.cleanup)
        self.pcap = Path(self._td.name) / "test.pcap"

    def test_valid_session_passes(self) -> None:
        write_pcap(self.pcap, valid_http_session_frames())
        rep = oracle.audit_pcap(self.pcap, server_port=8080, closed_port=8081)
        self.assertTrue(rep.ok, rep.errors)
        self.assertEqual(rep.completed_handshakes, 1)
        self.assertEqual(rep.clean_fin_flows, 1)
        self.assertEqual(rep.http_200_responses_on_wire, 1)
        self.assertEqual(rep.bad_ipv4_checksums, 0)
        self.assertEqual(rep.bad_tcp_checksums, 0)
        self.assertEqual(rep.self_mac_egress, 0)
        self.assertEqual(rep.closed_port_syns, 1)
        self.assertEqual(rep.closed_port_synacks, 0)

    def test_corrupt_ipv4_checksum_fails_closed(self) -> None:
        write_pcap(self.pcap, valid_http_session_frames(corrupt_ip_csum=True))
        rep = oracle.audit_pcap(self.pcap, server_port=8080)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.bad_ipv4_checksums, 1)

    def test_corrupt_tcp_checksum_fails_closed(self) -> None:
        write_pcap(self.pcap, valid_http_session_frames(corrupt_tcp_csum=True))
        rep = oracle.audit_pcap(self.pcap, server_port=8080)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.bad_tcp_checksums, 1)

    def test_self_mac_egress_bug_fails_closed(self) -> None:
        write_pcap(self.pcap, valid_http_session_frames(guest_tx_dst_mac=GUEST_MAC))
        rep = oracle.audit_pcap(self.pcap, server_port=8080)
        self.assertFalse(rep.ok)
        self.assertGreater(rep.self_mac_egress, 0)

    def test_missing_synack_fails_closed(self) -> None:
        write_pcap(self.pcap, valid_http_session_frames(include_synack=False))
        rep = oracle.audit_pcap(self.pcap, server_port=8080)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.completed_handshakes, 0)

    def test_unexpected_rst_fails_closed(self) -> None:
        write_pcap(self.pcap, valid_http_session_frames(include_rst=True))
        rep = oracle.audit_pcap(self.pcap, server_port=8080)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.unexpected_rsts, 1)

    def test_closed_port_synack_violation_fails_closed(self) -> None:
        write_pcap(self.pcap, valid_http_session_frames(closed_port_synack=True))
        rep = oracle.audit_pcap(self.pcap, server_port=8080, closed_port=8081)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.closed_port_synacks, 1)

    def test_truncated_pcap_fails_closed(self) -> None:
        write_pcap(self.pcap, valid_http_session_frames(), truncate_tail=7)
        rep = oracle.audit_pcap(self.pcap, server_port=8080)
        self.assertFalse(rep.ok)
        self.assertTrue(any("truncated" in e for e in rep.errors))

    def test_cli_json_and_exit_code(self) -> None:
        write_pcap(self.pcap, valid_http_session_frames())
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = oracle.main([str(self.pcap), "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["ok"])


if __name__ == "__main__":
    unittest.main()
