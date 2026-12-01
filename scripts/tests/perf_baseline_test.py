#!/usr/bin/env python3
"""Unit tests for the N4.6 PERF-BASELINE parser and regression oracle (#68)."""
from __future__ import annotations

import unittest

from scripts.gates.performance import perf_baseline as pb

SAMPLE_BASELINE = {
    "syscall_getpid_ns": 200,
    "ctx_switch_pipe_ns": 10000,
    "page_fault_anon_ns": 5000,
    "mmap_alloc_ops_sec": 100000,
    "vfs_open_close_ops_sec": 50000,
    "epoll_pipe_ns": 8000,
    "unix_stream_mbps": 2000,
    "tcp_loopback_mbps": 1000,
}


class PerfBaselineTest(unittest.TestCase):
    def test_parse_metrics_extracts_all_lines(self) -> None:
        serial = "\n".join(
            f"PERF-METRIC name={k} value={v} unit={pb.METRIC_SPECS[k][1]}"
            for k, v in SAMPLE_BASELINE.items()
        )
        parsed = pb.parse_metrics(serial)
        self.assertEqual({k: v[0] for k, v in parsed.items()}, SAMPLE_BASELINE)

    def test_identical_metrics_pass(self) -> None:
        ev = pb.evaluate_metrics(SAMPLE_BASELINE, SAMPLE_BASELINE, threshold_pct=10.0)
        self.assertTrue(ev.ok, ev.errors)
        self.assertEqual(len(ev.comparisons), len(pb.METRIC_SPECS))
        self.assertTrue(all(c.status == "pass" for c in ev.comparisons))

    def test_latency_regression_fails_closed(self) -> None:
        slower = dict(SAMPLE_BASELINE)
        slower["syscall_getpid_ns"] = 260  # +30% slower
        ev = pb.evaluate_metrics(slower, SAMPLE_BASELINE, threshold_pct=20.0)
        self.assertFalse(ev.ok)
        self.assertTrue(any("syscall_getpid_ns" in e for e in ev.errors))

    def test_throughput_regression_fails_closed(self) -> None:
        slower = dict(SAMPLE_BASELINE)
        slower["tcp_loopback_mbps"] = 700  # -30% throughput
        ev = pb.evaluate_metrics(slower, SAMPLE_BASELINE, threshold_pct=20.0)
        self.assertFalse(ev.ok)
        self.assertTrue(any("tcp_loopback_mbps" in e for e in ev.errors))

    def test_improvement_marked_improved_and_passes(self) -> None:
        faster = dict(SAMPLE_BASELINE)
        faster["syscall_getpid_ns"] = 100  # 50% lower latency
        faster["unix_stream_mbps"] = 3000  # 50% higher throughput
        ev = pb.evaluate_metrics(faster, SAMPLE_BASELINE, threshold_pct=15.0)
        self.assertTrue(ev.ok, ev.errors)
        statuses = {c.name: c.status for c in ev.comparisons}
        self.assertEqual(statuses["syscall_getpid_ns"], "improved")
        self.assertEqual(statuses["unix_stream_mbps"], "improved")

    def test_missing_or_zero_metric_fails_closed(self) -> None:
        partial = dict(SAMPLE_BASELINE)
        del partial["epoll_pipe_ns"]
        ev = pb.evaluate_metrics(partial, SAMPLE_BASELINE, threshold_pct=25.0)
        self.assertFalse(ev.ok)
        self.assertTrue(any("epoll_pipe_ns" in e for e in ev.errors))

        zeroed = dict(SAMPLE_BASELINE)
        zeroed["epoll_pipe_ns"] = 0
        ev2 = pb.evaluate_metrics(zeroed, SAMPLE_BASELINE, threshold_pct=25.0)
        self.assertFalse(ev2.ok)

    def test_hw_profile_and_cpu_model_selection(self) -> None:
        self.assertEqual(pb.resolve_profile_key(accel="kvm", cpus=4, hw_features=False), "kvm_4vcpu")
        self.assertEqual(pb.resolve_profile_key(accel="kvm", cpus=4, hw_features=True), "kvm_4vcpu_hw")
        self.assertEqual(pb.resolve_cpu_model(hw_features=False), pb.CPU_MODEL)
        hw_model = pb.resolve_cpu_model(hw_features=True)
        for feat in ("+pcid", "+invpcid", "+ssse3", "+sse4.1", "+sha-ni", "+erms", "+fsrm"):
            self.assertIn(feat, hw_model)

    def test_host_hw_feature_preflight_fails_closed(self) -> None:
        full = "flags\t\t: fpu pcid invpcid ssse3 sse4_1 sha_ni erms fsrm\n"
        ok, missing = pb.check_host_hw_features(full)
        self.assertTrue(ok)
        self.assertEqual(missing, ())

        partial = "flags\t\t: fpu pcid invpcid erms\n"
        ok2, missing2 = pb.check_host_hw_features(partial)
        self.assertFalse(ok2)
        self.assertEqual(missing2, ("ssse3", "sse4_1", "sha_ni", "fsrm"))


if __name__ == "__main__":
    unittest.main()
