#!/usr/bin/env python3
"""Render retained gate outcomes without changing their qualification policy."""
import argparse
from collections import Counter
import html
import json
import os
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET


# The aggregate job uses python -I and a trusted checkout. Load the registry
# next to this script even when the script directory is absent from sys.path.
if __package__:
    from .select_jobs import ALL_JOBS, ALWAYS
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from select_jobs import ALL_JOBS, ALWAYS

EXPECTED_JOBS = {
    'ci': frozenset(('changes', *ALL_JOBS)),
    'extended': frozenset({'lane'}),
    'fuzz': frozenset({'fuzz-tools-test', 'cargo-fuzz-targets', 'candidate-reporting'}),
}


# gate_log.py case statuses, in table order; the last three are STRICT-Q
# declared scope (scripts/ci/strict_scope.txt).
CASE_STATUSES = ('pass', 'warning', 'deferred', 'skipped', 'failed', 'not_applicable', 'out_of_scope', 'covered')


def cell(value):
    return html.escape(str(value)).replace('|', '&#124;').replace('\n', '<br>')


def parse_rust_test_log(content):
    """Parse libtest JSONL verdict events, falling back to plain-text output."""
    json_cases = []
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped.startswith('{'):
            continue
        try:
            event = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict) or event.get('type') != 'test':
            continue
        name = event.get('name')
        status = event.get('event')
        if not isinstance(name, str) or status not in ('ok', 'failed', 'ignored'):
            continue
        json_cases.append((name, 'FAILED' if status == 'failed' else status))
    if json_cases:
        return json_cases
    return re.findall(r'^test (.+?) \.\.\. (ok|FAILED|ignored)\s*$', content, re.M)


def report(root):
    lines = ['## Test results', '', '| Gate | Outcome | Exit | Seconds |',
             '| --- | --- | ---: | ---: |']
    junit = ET.Element('testsuites')
    details = []
    for path in sorted(root.rglob('result.json')):
        # Only record_gate's process receipts define job outcomes. Other result
        # schemas (device, mitigation, etc.) remain linked evidence, not passes.
        data = json.loads(path.read_text(encoding='utf8'))
        if 'command_status' not in data:
            continue
        name = data.get('name') or str(path.parent.parent.relative_to(root))
        status = data['status']
        outcome = ('PASS' if status == 0 else 'QUALIFIED' if data.get('qualified_accepted')
                   else 'INCOMPLETE' if status == 2 else 'FAIL')
        lines.append(f'| {cell(name)} | {outcome} | {status} | {data["elapsed_seconds"]:.1f} |')
        suite = ET.SubElement(junit, 'testsuite', name=name)
        case = ET.SubElement(suite, 'testcase', name='gate process',
                             time=str(data['elapsed_seconds']))
        if outcome == 'QUALIFIED':
            ET.SubElement(case, 'skipped', message='Qualified; strict acceptance remains open')
        elif status != 0:
            ET.SubElement(case, 'failure', message=data.get('error') or f'Gate exited {status}')
        for counts in sorted(path.parent.rglob('*.counts.json')):
            evidence = json.loads(counts.read_text(encoding='utf8'))
            cases = evidence.get('details', {}).get('cases', [])
            if not cases:
                continue
            details.extend(['', f'### {cell(name)}: executed and deferred cases', '',
                          '| Suite | Pass | Warning | Deferred | Skipped | Fail | Not applicable | Out of scope | Covered |',
                          '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'])
            for suite_name in sorted({row['suite'] for row in cases}):
                totals = Counter(row['status'] for row in cases if row['suite'] == suite_name)
                details.append('| ' + cell(suite_name) + ' | ' + ' | '.join(
                    str(totals[key]) for key in CASE_STATUSES) + ' |')
            for row in cases:
                item = ET.SubElement(suite, 'testcase', name=row['name'], classname=row['owner'])
                if row['status'] == 'failed':
                    ET.SubElement(item, 'failure', message=row['reason'])
                elif row['status'] != 'pass':
                    ET.SubElement(item, 'skipped', message=f'{row["status"]}: {row["reason"]}')
            details.extend(['', '<details><summary>Checks requiring follow-up</summary>', '',
                          '| Case | Outcome | Owner | Reason |', '| --- | --- | --- | --- |'])
            for row in cases:
                if row['status'] != 'pass':
                    details.append('| ' + ' | '.join(cell(row[k]) for k in ('name', 'status', 'owner', 'reason')) + ' |')
            details.extend(['', '</details>', ''])
    lines.extend(details)
    for suite in junit:
        suite.set('tests', str(len(suite)))
        suite.set('failures', str(sum(item.find('failure') is not None for item in suite)))
        suite.set('skipped', str(sum(item.find('skipped') is not None for item in suite)))
    ET.indent(junit)
    ET.ElementTree(junit).write(root / 'gates.junit.xml', encoding='utf-8', xml_declaration=True)
    # pytest emits native test-case JUnit. Keep it separate from the process gate.
    for path in sorted(root.glob('python.junit.xml')):
        suites = ET.parse(path).getroot()
        totals = {key: sum(int(suite.get(key, 0)) for suite in suites)
                  for key in ('tests', 'failures', 'errors', 'skipped')}
        lines.extend(['', 'Python tests: ' + ', '.join(f'{key}={value}' for key, value in totals.items()) + '.'])
    coverage = root / 'coverage.json'
    if coverage.exists():
        totals = json.loads(coverage.read_text())['totals']
        lines.extend(['', f'Python host harness coverage: **{totals["percent_covered"]:.1f}%** '
                      f'({totals["covered_lines"]}/{totals["num_statements"]} lines). '
                      'This does not measure kernel instruction coverage. Download coverage HTML for missing paths.'])
    for path in sorted(root.rglob('hosted-summary.tsv')):
        lines.extend(['', '### Hosted suites', '', '| Suite | Passed | Filtered |', '| --- | ---: | ---: |'])
        lines.extend('| ' + ' | '.join(cell(item) for item in row.split('\t')) + ' |'
                     for row in path.read_text().splitlines())
        rust = ET.Element('testsuites')
        for log in sorted(path.parent.glob('*.log')):
            if log.name.endswith(('.build.log', '.all.log', '.selected.log')):
                continue
            content = re.sub(r'\x1b\[[0-9;]*m', '', log.read_text(encoding='utf8', errors='replace'))
            cases = parse_rust_test_log(content)
            if not cases:
                continue
            suite = ET.SubElement(rust, 'testsuite', name=log.stem, tests=str(len(cases)),
                                  failures=str(sum(state == 'FAILED' for _, state in cases)),
                                  skipped=str(sum(state == 'ignored' for _, state in cases)))
            for name, state in cases:
                item = ET.SubElement(suite, 'testcase', name=name, classname=log.stem)
                if state != 'ok':
                    ET.SubElement(item, 'failure' if state == 'FAILED' else 'skipped', message=state)
        ET.indent(rust)
        ET.ElementTree(rust).write(path.parent / 'hosted.junit.xml', encoding='utf-8', xml_declaration=True)
    retry_log = root / 'retry.log'
    if retry_log.exists():
        lines.extend(['', '### Guest retry events', '', '```text',
                      retry_log.read_text(encoding='utf8', errors='replace').rstrip(), '```'])
    lines.extend(['', 'Raw status, commands, source identities and logs are retained in the job artifact.', ''])
    return '\n'.join(lines)


def aggregate(needs, planned=None, *, workflow="ci"):
    """Summarize job results. `planned` lists the jobs the change selected
    (scripts/ci/select_jobs.py); a job outside it must be skipped, not run."""
    if not isinstance(needs, dict) or not needs:
        raise ValueError('required job results are missing')
    lines = ['## CI overview', '', '| Required group | Result |', '| --- | --- |']
    expected = EXPECTED_JOBS[workflow]
    failed = False
    if planned is not None:
        if workflow != 'ci' or not set(ALWAYS) <= set(planned) <= set(ALL_JOBS):
            lines.append('| Selector | Invalid job plan |')
            failed = True
    for name in sorted(expected | needs.keys()):
        if name not in needs or name not in expected:
            problem = 'missing' if name not in needs else 'unexpected'
            lines.append(f'| {cell(name)} | {problem} job result |')
            failed = True
            continue
        value = needs[name]
        result = value.get('result') if isinstance(value, dict) else None
        if planned is None or name == 'changes' or name in planned:
            # No skipped/cancelled prerequisite can satisfy the stable required check.
            failed |= result != 'success'
            shown = result
        else:
            failed |= result != 'skipped'
            shown = 'not needed for this change' if result == 'skipped' else f'{result} (unplanned)'
        lines.append(f'| {cell(name)} | {cell(shown)} |')
    return '\n'.join(lines) + '\n', int(failed)


def planned_jobs(raw):
    """Parse the selector's JSON job list; a malformed plan is an error."""
    jobs = json.loads(raw)
    if not isinstance(jobs, list) or not jobs or not all(isinstance(job, str) for job in jobs):
        raise ValueError(f'invalid job plan: {raw!r}')
    if len(set(jobs)) != len(jobs) or not set(ALWAYS) <= set(jobs) <= set(ALL_JOBS):
        raise ValueError(f'invalid job plan: {raw!r}')
    return set(jobs)


def fuzz_report(root, expected, needs):
    text, status = aggregate(needs, workflow="fuzz")
    files = list(root.rglob('fuzz-result.txt'))
    candidates = 0
    if expected < 1 or len(files) != expected:
        status = 1
    for path in files:
        match = re.fullmatch(r'Schema: nilix-fuzz-result-v1\nStatus: completed\nCandidate-Count: ([0-9]{1,10})\n',
                             path.read_text(encoding='utf8'))
        if not match:
            status = 1
        else:
            candidates += int(match[1])
    text += f'\nPublic result manifests: {len(files)}/{expected}; '
    text += 'INCOMPLETE.\n' if status else f'complete; {candidates} opaque candidate(s).\n'
    text += '\nRaw fuzzer output, findings and corpora are never included in this report.\n'
    return text, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifacts', type=Path, nargs='?')
    parser.add_argument('--aggregate', action='store_true')
    parser.add_argument('--workflow', choices=('ci', 'extended'), default='ci')
    parser.add_argument('--fuzz', action='store_true')
    parser.add_argument('--expected-manifests', type=int, default=11)
    args = parser.parse_args()
    status = 0
    if args.fuzz:
        if args.artifacts is None:
            parser.error('public artifact directory is required')
        args.artifacts.mkdir(parents=True, exist_ok=True)
        text, status = fuzz_report(args.artifacts, args.expected_manifests, json.loads(os.environ['CI_JOB_RESULTS']))
        (args.artifacts / 'summary.md').write_text(text, encoding='utf8')
    elif args.aggregate:
        planned = os.environ.get('CI_PLANNED_JOBS')
        try:
            planned = None if planned is None else planned_jobs(planned)
            text, status = aggregate(json.loads(os.environ['CI_JOB_RESULTS']), planned,
                                     workflow=args.workflow)
        except ValueError as exc:
            text, status = f'Invalid CI results or job selection: {cell(exc)}', 1
    else:
        if args.artifacts is None:
            parser.error('artifacts directory is required')
        args.artifacts.mkdir(parents=True, exist_ok=True)
        text = report(args.artifacts)
        (args.artifacts / 'summary.md').write_text(text, encoding='utf8')
    print(text)
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf8') as stream:
            stream.write(text)
    return status


if __name__ == '__main__':
    raise SystemExit(main())
