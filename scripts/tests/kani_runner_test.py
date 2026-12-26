"""Fail-closed controls for proof evidence (does not substitute for real Kani)."""
import argparse
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('kani_run', Path(__file__).resolve().parents[2] / 'tools/kani_proofs/run.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def output(end='SUCCESSFUL', failed=False):
    return ('Checking harness cap::proofs::rule...\n'
            + ('Failed Checks: assertion\n' if failed else '')
            + f'VERIFICATION:- {end}\nVerification Time: 0.1s\n')


class EvidenceControls(unittest.TestCase):
    def test_positive_and_counterexample(self):
        self.assertEqual(runner.parse(output())['cap::rule'][0], 'proven')
        self.assertEqual(runner.parse(output('FAILED', True))['cap::rule'][0], 'failed')

    def test_corrupt_missing_and_duplicate_terminal(self):
        for text in [output('FAILED'), output(failed=True), output() * 2,
                     output() + 'VERIFICATION:- SUCCESSFUL\n',
                     output().replace('VERIFICATION:- SUCCESSFUL\n', ''),
                     'Checking harness cap::proofs::rule...\nFailed Checks: assertion\n']:
            self.assertNotIn(runner.parse(text)['cap::rule'][0], ('proven', 'failed'))

    def test_threaded_and_vacuous(self):
        text = '\n'.join('Thread 2: ' + line for line in output().splitlines())
        self.assertEqual(runner.parse(text)['cap::rule'][0], 'proven')
        text = output() + ' ** 0 of 1 cover properties satisfied\n'
        self.assertEqual(runner.parse(text)['cap::rule'][0], 'vacuous')
        self.assertEqual(runner.parse(output() + 'CBMC timed out\n')['cap::rule'][0], 'timed out')

    def test_mutations_require_passing_baseline_and_counterexample_exit(self):
        contract = {'mutations': [{'file': 'x', 'from': 'a', 'to': 'b',
                                  'caught_by': 'cap::rule', 'bug': 'control'}]}
        args = argparse.Namespace(rule=[], jobs=1, target_dir=Path('/tmp/kani-controls'))
        with patch.object(runner, 'prove', return_value=(False, {})), patch.object(runner, 'kani') as kani:
            self.assertFalse(runner.mutate(contract, args)[0])
            kani.assert_not_called()
        for code, text, expected in [(1, output('FAILED', True), True),
                                     (0, output('FAILED', True), False),
                                     (137, output('FAILED', True), False),
                                     (1, output('FAILED'), False),
                                     (0, output(), False)]:
            with patch.object(runner, 'prove', return_value=(True, {})), patch.object(runner, 'kani', return_value=(code, text)):
                self.assertEqual(runner.mutate(contract, args)[0], expected)
