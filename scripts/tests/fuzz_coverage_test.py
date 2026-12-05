import copy
import json
import unittest
from scripts.tools.fuzz_coverage import ROOT, validate_contract, verify_events


class FuzzCoverageTests(unittest.TestCase):
    def setUp(self):
        self.contract = json.loads((ROOT / "fuzz/coverage.json").read_text())

    def test_checked_in_contract(self):
        self.assertEqual(len(validate_contract(ROOT, self.contract)), 10)

    def test_missing_classification_rejected(self):
        del self.contract["targets"]["fuzz_syscall"]
        with self.assertRaises(ValueError):
            validate_contract(ROOT, self.contract)

    def test_model_campaign_rejected(self):
        self.contract["targets"]["fuzz_syscall"]["level"] = "model-only"
        with self.assertRaises(ValueError):
            validate_contract(ROOT, self.contract)

    def test_matrix_drift_rejected(self):
        self.contract["targets"]["fuzz_syscall"]["campaign"] = False
        with self.assertRaises(ValueError):
            validate_contract(ROOT, self.contract)

    def test_real_pass_required(self):
        events = [{"type": "test", "event": "ok", "name": "required"},
                  {"type": "suite", "event": "ok", "passed": 1, "failed": 0}]
        encode = lambda seq: "\n".join(map(json.dumps, seq))
        self.assertEqual(verify_events(encode(events), {"required"}), ["required"])
        for bad in [[], events[:1], events[1:], events + events, events[:-1],
                    [{"type": "suite", "event": "ok", "passed": 0, "failed": 0}]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify_events(encode(bad), {"required"})
        for verdict in ["ignored", "failed"]:
            bad = copy.deepcopy(events)
            bad[0]["event"] = verdict
            with self.assertRaises(ValueError):
                verify_events(encode(bad), {"required"})
