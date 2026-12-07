#!/usr/bin/env python3
"""N5 (#69) & N6 (#70): unit tests for OCI container & N6 QEMU gate evaluator."""
from __future__ import annotations

import json
import unittest

from scripts.gates.conformance import oci_container_gate as gate


class OciGateEvalTests(unittest.TestCase):
    def _good_log(self) -> str:
        return "\n".join(
            [
                "OCI-MOUNT-OVERLAY-OK",
                "OCI-NAMESPACES-SETNS-OK",
                "OCI-CGROUPV2-OK",
                "OCI-SYSV-IPC-OK",
                "OCI-SECCOMP-TSYNC-OK",
                "OCI-NET-READY",
                "OCI-CONTAINER-NET-OK",
                "N6-PTRACE-OK",
                "N6-AUDIT-LSM-TRACE-BPF-OK",
                "OCI-N5-N6-PROBE-DONE",
                "OCI-GATE-GUEST-OK",
                "Process 1 terminated with exit code 0",
            ]
        )

    def test_oci_config_bundle_schema(self):
        cfg = json.loads(gate.OCI_CONFIG_JSON)
        self.assertEqual(cfg["ociVersion"], "1.0.2")
        self.assertEqual(cfg["hostname"], "nilix-oci-n5")
        ns_types = {entry["type"] for entry in cfg["linux"]["namespaces"]}
        self.assertTrue({"uts", "ipc", "cgroup", "network"}.issubset(ns_types))

    def test_valid_n5_n6_transcript_passes(self):
        ev = gate.evaluate_oci_gate_log(
            self._good_log(),
            "NILIX-OCI-N5-CONTAINER-OK host=nilix-oci-n5\n",
        )
        self.assertTrue(ev.ok, f"unexpected errors: {ev.errors}")
        self.assertEqual(ev.errors, ())

    def test_missing_seccomp_tsync_fails(self):
        bad = self._good_log().replace("OCI-SECCOMP-TSYNC-OK\n", "")
        ev = gate.evaluate_oci_gate_log(bad, "NILIX-OCI-N5-CONTAINER-OK host=nilix-oci-n5\n")
        self.assertFalse(ev.ok)
        self.assertTrue(any("OCI-SECCOMP-TSYNC-OK" in e for e in ev.errors))

    def test_wrong_http_container_response_fails(self):
        ev = gate.evaluate_oci_gate_log(self._good_log(), "HTTP error")
        self.assertFalse(ev.ok)
        self.assertTrue(any("HTTP container response" in e for e in ev.errors))

    def test_probe_error_marker_fails(self):
        bad = self._good_log() + "\nOCI-PROBE-ERROR mount_overlay errno=19\n"
        ev = gate.evaluate_oci_gate_log(bad, "NILIX-OCI-N5-CONTAINER-OK host=nilix-oci-n5\n")
        self.assertFalse(ev.ok)
        self.assertTrue(any("fatal" in e for e in ev.errors))


if __name__ == "__main__":
    unittest.main()
