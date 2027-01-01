import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from scripts.ci.ci_report import EXPECTED_JOBS, aggregate, fuzz_report, planned_jobs, report


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def receipt(self, name, status, accepted=False):
        path = self.root / name / 'run-one'
        path.mkdir(parents=True)
        (path / 'result.json').write_text(json.dumps({
            'status': status, 'command_status': status, 'qualified_accepted': accepted,
            'elapsed_seconds': 2.5, 'error': None}))
        return path

    def test_qualified_cases_are_not_reported_as_passing(self):
        path = self.receipt('runtime', 3, True)
        (path / 'guest.counts.json').write_text(json.dumps({'details': {'cases': [
            {'suite': 'RUNTIME', 'name': 'good', 'status': 'pass', 'owner': 'test::Good', 'reason': ''},
            {'suite': 'RUNTIME', 'name': 'pending', 'status': 'deferred', 'owner': 'test::Pending',
             'reason': 'requires <device> | unavailable'},
        ]}}))
        text = report(self.root)
        self.assertIn('| runtime | QUALIFIED | 3 |', text)
        self.assertIn('| RUNTIME | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |', text)
        self.assertIn('requires &lt;device&gt; &#124; unavailable', text)
        cases = ET.parse(self.root / 'gates.junit.xml').findall('.//testcase')
        self.assertEqual(len(cases), 3)
        self.assertIsNotNone(cases[0].find('skipped'))
        self.assertIsNotNone(cases[2].find('skipped'))

    def test_failed_and_declared_scope_cases_are_counted(self):
        path = self.receipt('strict-runtime', 1)
        (path / 'guest.counts.json').write_text(json.dumps({'details': {'cases': [
            {'suite': 'RUNTIME', 'name': 'broken', 'status': 'failed', 'owner': 'test::Broken', 'reason': 'bad'},
            {'suite': 'RUNTIME', 'name': 'smp', 'status': 'not_applicable', 'scope': 'needs_cpus:2',
             'owner': 'test::Smp', 'reason': 'needs 2 online CPUs; 1 online'},
            {'suite': 'SECURITY', 'name': 'spectre', 'status': 'out_of_scope', 'scope': 'out_of_scope:N6',
             'owner': 'test::Spectre', 'reason': 'N6'},
        ]}}))
        text = report(self.root)
        self.assertIn('| RUNTIME | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 |', text)
        self.assertIn('| SECURITY | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |', text)
        cases = {case.get('name'): case for case in ET.parse(self.root / 'gates.junit.xml').findall('.//testcase')}
        self.assertIsNotNone(cases['broken'].find('failure'))
        self.assertIsNotNone(cases['smp'].find('skipped'))
        self.assertIsNotNone(cases['spectre'].find('skipped'))

    def test_process_failure_overrides_successful_test_records(self):
        self.receipt('runtime', 1)
        self.receipt('missing-evidence', 2)
        self.receipt('build', 0)
        text = report(self.root)
        self.assertIn('| runtime | FAIL | 1 |', text)
        self.assertIn('| missing-evidence | INCOMPLETE | 2 |', text)
        self.assertEqual(len(ET.parse(self.root / 'gates.junit.xml').findall('.//failure')), 2)

    def test_every_required_job_must_succeed(self):
        for state in ('failure', 'cancelled', 'skipped', 'unknown'):
            with self.subTest(state=state):
                text, status = aggregate({'build': {'result': 'success'}, 'runtime': {'result': state}})
                self.assertEqual(status, 1)
                self.assertIn(state, text)
        self.assertEqual(aggregate({'build': {'result': 'success'}})[1], 1)
        self.assertEqual(aggregate({job: {'result': 'success'} for job in EXPECTED_JOBS['ci']})[1], 0)
        with self.assertRaises(ValueError):
            aggregate({})

    def test_only_jobs_outside_the_plan_may_be_skipped(self):
        docs_only = {job: {'result': 'skipped'} for job in EXPECTED_JOBS['ci']}
        docs_only.update(changes={'result': 'success'}, license={'result': 'success'})
        text, status = aggregate(docs_only, {'license'})
        self.assertEqual(status, 0)
        self.assertIn('not needed for this change', text)
        # A selected job that is skipped (or fails) still blocks the check.
        for state in ('skipped', 'failure', 'cancelled'):
            with self.subTest(state=state):
                self.assertEqual(aggregate({**docs_only, 'build': {'result': state}},
                                           {'license', 'build'})[1], 1)
        # The selector itself must succeed, and an unplanned job must not run.
        self.assertEqual(aggregate({**docs_only, 'changes': {'result': 'failure'}}, {'license'})[1], 1)
        self.assertEqual(aggregate({**docs_only, 'build': {'result': 'failure'}}, {'license'})[1], 1)

    def test_a_missing_or_malformed_plan_is_rejected(self):
        self.assertEqual(planned_jobs('["license", "build"]'), {'license', 'build'})
        for raw in ('', '[]', '{}', '["license", "extra"]', '["license", "license"]', '["build"]', '["license", 3]', 'license'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                planned_jobs(raw)

    def test_complete_job_registry_is_required_even_for_skipped_jobs(self):
        for workflow, jobs in EXPECTED_JOBS.items():
            complete = {job: {'result': 'success'} for job in jobs}
            self.assertEqual(aggregate(complete, workflow=workflow)[1], 0)
            for missing in jobs:
                partial = complete.copy()
                del partial[missing]
                if partial:
                    text, status = aggregate(partial, workflow=workflow)
                    self.assertEqual(status, 1)
                    self.assertIn('missing job result', text)
            extra = {**complete, 'extra': {'result': 'skipped'}}
            self.assertEqual(aggregate(extra, workflow=workflow)[1], 1)
        selected = {job: {'result': 'skipped'} for job in EXPECTED_JOBS['ci']}
        selected.update(changes={'result': 'success'}, license={'result': 'success'})
        self.assertEqual(aggregate(selected, {'license', 'unknown'})[1], 1)
        del selected['runtime']
        self.assertEqual(aggregate(selected, {'license'})[1], 1)
        self.assertEqual(aggregate(selected, {'license', 'runtime'})[1], 1)

    def test_rust_test_names_and_failures_reach_junit(self):
        suites = self.root / 'suites'
        suites.mkdir()
        (suites / 'hosted-summary.tsv').write_text('mm\t1\t0\n')
        (suites / 'mm.log').write_text('test alloc::works ... ok\ntest failed::case ... FAILED\n')
        report(self.root)
        tree = ET.parse(suites / 'hosted.junit.xml')
        self.assertEqual([item.get('name') for item in tree.findall('.//testcase')],
                         ['alloc::works', 'failed::case'])
        self.assertEqual(len(tree.findall('.//failure')), 1)

    def test_rust_json_test_events_reach_junit_and_auxiliary_logs_are_ignored(self):
        suites = self.root / 'suites'
        suites.mkdir()
        (suites / 'hosted-summary.tsv').write_text('audit\t1\t0\n')
        (suites / 'audit.build.log').write_text('test bogus::build ... ok\n')
        (suites / 'audit.all.log').write_text('audit::ok_case: test\n')
        (suites / 'audit.selected.log').write_text('audit::ok_case: test\n')
        (suites / 'audit.log').write_text('\n'.join(map(json.dumps, [
            {'type': 'suite', 'event': 'started', 'test_count': 3},
            {'type': 'test', 'event': 'started', 'name': 'audit::ok_case'},
            {'type': 'test', 'event': 'ok', 'name': 'audit::ok_case'},
            {'type': 'test', 'event': 'started', 'name': 'audit::fail_case'},
            {'type': 'test', 'event': 'failed', 'name': 'audit::fail_case'},
            {'type': 'test', 'event': 'started', 'name': 'audit::skip_case'},
            {'type': 'test', 'event': 'ignored', 'name': 'audit::skip_case'},
            {'type': 'suite', 'event': 'failed', 'passed': 1, 'failed': 1, 'ignored': 1},
        ])) + '\n')
        report(self.root)
        tree = ET.parse(suites / 'hosted.junit.xml')
        self.assertEqual([item.get('name') for item in tree.findall('.//testcase')],
                         ['audit::ok_case', 'audit::fail_case', 'audit::skip_case'])
        self.assertEqual(len(tree.findall('.//failure')), 1)
        self.assertEqual(len(tree.findall('.//skipped')), 1)

    def test_guest_retry_events_are_visible_in_report(self):
        self.receipt('boot', 0)
        (self.root / 'retry.log').write_text(
            'CI-RETRY gate=boot attempt=1/2 status=2 action=retry\n'
            'CI-RETRY gate=boot attempt=2/2 status=0 action=recovered\n')
        text = report(self.root)
        self.assertIn('### Guest retry events', text)
        self.assertIn('attempt=1/2 status=2 action=retry', text)
        self.assertIn('attempt=2/2 status=0 action=recovered', text)

    def test_fuzz_report_rejects_missing_duplicate_or_malformed_public_results(self):
        needs = {job: {'result': 'success'} for job in EXPECTED_JOBS['fuzz']}
        valid = 'Schema: nilix-fuzz-result-v1\nStatus: completed\nCandidate-Count: 2\n'
        first = self.root / 'one'
        first.mkdir()
        path = first / 'fuzz-result.txt'
        self.assertEqual(fuzz_report(self.root, 1, needs)[1], 1)
        path.write_text(valid)
        text, status = fuzz_report(self.root, 1, needs)
        self.assertEqual(status, 0)
        self.assertIn('2 opaque candidate(s)', text)
        for invalid in (valid + 'private reproducer\n', valid.replace('completed', 'incomplete'),
                        valid.replace('2', '-1'), valid + valid):
            path.write_text(invalid)
            text, status = fuzz_report(self.root, 1, needs)
            self.assertEqual(status, 1)
            self.assertNotIn('private reproducer', text)
        path.write_text(valid)
        second = self.root / 'two'
        second.mkdir()
        (second / 'fuzz-result.txt').write_text(valid)
        self.assertEqual(fuzz_report(self.root, 1, needs)[1], 1)


if __name__ == '__main__':
    unittest.main()
