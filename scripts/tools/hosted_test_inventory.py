#!/usr/bin/env python3
"""Enumerate libtest binaries, verify executed identities, and compare exact base inventories.

The Bash gate still owns the hosted-safe suite definitions. We read only literal
suite declarations from the base script (including the pre-inventory format);
we never source that script or execute its test bodies for baseline discovery.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile


TOOLCHAIN = '+nightly-2025-12-08'
GATE = Path('scripts/tools/hosted_subcrate_tests.sh')
RETIREMENTS = Path('scripts/tools/hosted_test_retirements.json')
BASELINE_STATUS = 'hosted-baseline-status.json'
SUITE_INVENTORY_DIR = 'hosted-suites'
PROFILES = ('debug', 'release')


class InventoryError(ValueError):
    pass


def command(args, cwd, env=None, log=None):
    result = subprocess.run(args, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    if log is not None:
        log.write_text(result.stdout + result.stderr)
    if result.returncode:
        raise InventoryError(f'{shlex.join(map(str, args))} exited {result.returncode}\n'
                             f'{result.stdout[-4000:]}{result.stderr[-4000:]}')
    return result.stdout


def suite_specs(script):
    """Parse only top-level literal run_suite/run_standalone_rust_suite calls."""
    specs = {}
    for line in script.replace('\\\n', ' ').splitlines():
        # Accept indentation and tabs; Bash accepts both. Never let a literal
        # invocation disappear from the baseline just because it was indented.
        if not re.match(r'^\s*run_(?:suite|standalone_rust_suite)\s+', line):
            continue
        kind, name, *args = shlex.split(line, comments=True)
        if name in specs or not re.fullmatch(r'[a-z0-9-]+', name):
            raise InventoryError(f'invalid or duplicate suite {name}')
        # Compatibility for the first migration from the numeric gate.
        if len(args) >= 2 and all(x.isdecimal() for x in args[:2]):
            args = args[2:]
        if not args:
            raise InventoryError(f'empty suite {name}')
        specs[name] = (kind, args)
    if not specs:
        raise InventoryError('no base hosted suite declarations found')
    return specs


def split_cargo(args):
    if '--' in args:
        i = args.index('--')
        cargo, filters = args[:i], args[i + 1:]
    else:
        cargo, filters = args, []
    # The current policy uses name-substring filters and --nocapture only.
    # Never accept options capable of overriding enumeration, skipping tests,
    # changing the test format, or disabling default parallelism.
    invalid = [arg for arg in filters if arg.startswith('-') and arg != '--nocapture']
    if invalid:
        raise InventoryError(f'unsupported hosted test filter options: {invalid}')
    return cargo, [arg for arg in filters if arg != '--nocapture'], filters


def parse_list(output):
    names = set()
    summary = None
    for line in output.splitlines():
        if not line.strip():
            continue
        if summary is not None:
            raise InventoryError(f'unexpected output after list summary: {line!r}')
        if line.endswith(': test'):
            name = line[:-6]
            if not name or name in names:
                raise InventoryError(f'invalid or duplicate test name: {name!r}')
            names.add(name)
        elif re.fullmatch(r'\d+ tests?, \d+ benchmarks?', line):
            summary = tuple(map(int, re.findall(r'\d+', line)))
        else:
            raise InventoryError(f'unexpected libtest list output: {line!r}')
    if summary is None or summary != (len(names), 0):
        raise InventoryError(f'missing or mismatched list summary: {summary}')
    if not names:
        raise InventoryError('zero tests discovered')
    return names


def parse_execution(output, selected, total):
    started = set()
    passed = set()
    suite_started = False
    suite_finished = False
    for line in output.splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if suite_finished:
            raise InventoryError('unexpected event after suite completion')
        kind, status = event.get('type'), event.get('event')
        if kind == 'suite' and status == 'started':
            if suite_started or event.get('test_count') != len(selected):
                raise InventoryError('suite start count does not match inventory')
            suite_started = True
        elif kind == 'test' and suite_started:
            name = event.get('name')
            if name not in selected:
                raise InventoryError(f'unexpected test execution: {name}')
            if status == 'started' and name not in started:
                started.add(name)
            elif status == 'ok' and name in started and name not in passed:
                passed.add(name)
            elif status == 'timeout' and name in started and name not in passed:
                # libtest reports a slow test as timeout before its final verdict.
                continue
            else:
                raise InventoryError(f'unexpected test event: {event}')
        elif kind == 'suite' and status == 'ok' and suite_started:
            expected = dict(passed=len(selected), failed=0, ignored=0, measured=0,
                            filtered_out=total - len(selected))
            if any(event.get(key) != value for key, value in expected.items()):
                raise InventoryError(f'suite verdict differs from inventory: {event}; expected {expected}')
            suite_finished = True
        else:
            raise InventoryError(f'unexpected libtest event: {event}')
    if not suite_finished or started != selected or passed != selected:
        raise InventoryError(f'incomplete execution: missing starts {sorted(selected-started)}, '
                             f'missing passes {sorted(selected-passed)}')
    return passed


def compile_suite(root, target, logs, profile, name, kind, args, *, inventory_only=False):
    # Base discovery never executes test bodies. Share its *private* Cargo
    # build directory across suites so common dependency artifacts are reused.
    # Cargo still resolves each suite's exact features/profile/target and we
    # inspect its own emitted test executable. Candidate runs keep their
    # existing per-suite isolation, and no base artifact reaches the candidate.
    build_target = target / ('cargo-shared' if inventory_only else name)
    env = dict(os.environ, CARGO_TARGET_DIR=str(build_target))
    if env.get('RUST_TEST_THREADS'):
        raise InventoryError('RUST_TEST_THREADS must not be set for hosted tests')
    # Never let an inherited RUST_TEST_NOCAPTURE mix raw test stdout into libtest's JSON stream.
    env.pop('RUST_TEST_NOCAPTURE', None)
    flags = ['--release'] if profile == 'release' else []
    if kind == 'run_standalone_rust_suite':
        if len(args) != 2:
            raise InventoryError(f'invalid standalone suite {name}')
        source_dir, source_file = args
        cwd = root / source_dir
        binary = target / name / name
        binary.parent.mkdir(parents=True, exist_ok=True)
        # This is the independent RuntimeTest source-discovery oracle, not the
        # number of libtest functions in this suite. Preserve its existing gate.
        env['NILIX_TEST_TOTAL'] = '85'
        command(['rustc', TOOLCHAIN, '--edition=2021', *(['-O'] if flags else []),
                 '--test', source_file, '-o', str(binary)], cwd, env, logs / f'{name}.build.log')
        return binary, cwd, env, [], []
    cargo, filters, run_filters = split_cargo(args)
    if '--manifest-path' not in cargo:
        raise InventoryError(f'missing manifest in {name}')
    manifest = root / cargo[cargo.index('--manifest-path') + 1]
    output = command(['cargo', TOOLCHAIN, 'test', *flags, '--no-run',
                      '--message-format=json', *cargo], root, env, logs / f'{name}.build.log')
    executables = []
    for line in output.splitlines():
        if not line.startswith('{'):
            continue
        artifact = json.loads(line)
        if (artifact.get('reason') == 'compiler-artifact' and
                artifact.get('profile', {}).get('test') is True and artifact.get('executable')):
            if Path(artifact.get('manifest_path', '')).resolve() != manifest.resolve():
                raise InventoryError(f'{name}: unexpected test artifact {artifact.get("manifest_path")}')
            executables.append(Path(artifact['executable']))
    if len(executables) != 1:
        raise InventoryError(f'{name}: expected one test executable, got {executables}')
    # Cargo runs the test from the package root. Hosted targets are native
    # x86_64 Linux test binaries; no target runner is used by this gate.
    return executables[0], manifest.parent, env, filters, run_filters


def collect_suite(root, target, logs, profile, name, kind, args, execute, state_dir=None):
    print(f'=== hosted sub-crate: {name} ({profile}; {"run" if execute else "inventory only"}) ===',
          flush=True)
    binary, cwd, env, filters, run_filters = compile_suite(
        root, target, logs, profile, name, kind, args, inventory_only=not execute)
    total = parse_list(command([str(binary), '--list'], cwd, env, logs / f'{name}.all.log'))
    selected = parse_list(command([str(binary), '--list', *filters], cwd, env,
                                  logs / f'{name}.selected.log'))
    expected = {n for n in total if not filters or any(f in n for f in filters)}
    if selected != expected:
        raise InventoryError(f'{name}: harness selection differs from declared filters')
    record = {'all': sorted(total), 'selected': sorted(selected)}
    suite_dir = (logs / SUITE_INVENTORY_DIR) if state_dir is None else state_dir
    suite_dir.mkdir(parents=True, exist_ok=True)
    state_record = {**record, 'kind': kind, 'args': list(args)}
    (suite_dir / f'{name}.inventory.json').write_text(json.dumps(state_record, indent=2) + '\n')
    if execute:
        # --nocapture permits arbitrary stdout mixed into JSON; it was only
        # used for diagnostic printing by crypto. Capture that output in the
        # JSON log using --show-output instead (never exclude tests).
        run_filters = ['--show-output' if f == '--nocapture' else f for f in run_filters]
        output = command([str(binary), '-Z', 'unstable-options', '--format=json', *run_filters],
                         cwd, env, logs / f'{name}.log')
        passed = parse_execution(output, selected, len(total))
        record['passed'] = sorted(passed)
        state_record['passed'] = record['passed']
        (suite_dir / f'{name}.inventory.json').write_text(json.dumps(state_record, indent=2) + '\n')
        with (logs / 'hosted-summary.tsv').open('a') as stream:
            stream.write(f'{name}\t{len(passed)}\t{len(total)-len(selected)}\n')
        print(f'OK: {name} matched {len(passed)} passed; {len(total)-len(selected)} filtered out.',
              flush=True)
    return record


def read_current_inventory(logs, specs, state_dir=None):
    """Require a bijection between the declared, executed, and reported suites."""
    expected = set(specs)
    suite_dir = (logs / SUITE_INVENTORY_DIR) if state_dir is None else state_dir
    observed = ({path.name.removesuffix('.inventory.json')
                 for path in suite_dir.glob('*.inventory.json')}
                if suite_dir.exists() else set())
    if observed != expected:
        raise InventoryError(f'suite inventory set differs: missing {sorted(expected-observed)}, '
                             f'unexpected {sorted(observed-expected)}')
    raw = {name: json.loads((suite_dir / f'{name}.inventory.json').read_text())
           for name in specs}
    rows = {}
    for line in (logs / 'hosted-summary.tsv').read_text().splitlines():
        fields = line.split('\t')
        if len(fields) != 3 or fields[0] in rows or not all(x.isdecimal() for x in fields[1:]):
            raise InventoryError(f'invalid or duplicate hosted summary row: {line!r}')
        rows[fields[0]] = tuple(map(int, fields[1:]))
    if set(rows) != expected:
        raise InventoryError('hosted summary suite set differs from declarations')
    current = {}
    for name, value in raw.items():
        declared_kind, declared_args = specs[name]
        if value.get('kind') != declared_kind or value.get('args') != list(declared_args):
            raise InventoryError(
                f'{name}: executed invocation ({value.get("kind")}, {value.get("args")}) '
                f'differs from literal declaration ({declared_kind}, {declared_args}); '
                'avoid shell expansion in suite declarations')
        all_names = value['all']
        selected = value['selected']
        if (not selected or len(set(all_names)) != len(all_names) or
                len(set(selected)) != len(selected) or not set(selected) <= set(all_names) or
                value.get('passed') != selected):
            raise InventoryError(f'{name}: no complete passing execution inventory')
        if rows[name] != (len(selected), len(all_names) - len(selected)):
            raise InventoryError(f'{name}: hosted summary differs from execution inventory')
        current[name] = {'all': all_names, 'selected': selected, 'passed': value['passed']}
    return current


def parse_retirement_key(key):
    if not isinstance(key, str):
        return None
    parts = key.split('::', 2)
    if len(parts) == 3 and parts[0] in PROFILES and parts[1] and parts[2]:
        return parts[0], f'{parts[1]}::{parts[2]}'
    parts2 = key.split('::', 1)
    if len(parts2) == 2 and parts2[0] and parts2[1] and parts2[0] not in PROFILES:
        return None, key
    return None


def retirements_for_profile(retirements, profile):
    scoped = {}
    for key, reason in retirements.items():
        parsed = parse_retirement_key(key)
        if parsed is None:
            raise InventoryError(f'invalid retirement key: {key!r}')
        scope, identity = parsed
        if scope is not None and scope != profile:
            continue
        if identity in scoped:
            raise InventoryError(f'duplicate retirement for {identity}')
        scoped[identity] = reason
    return scoped


def read_retirements(root):
    path = root / RETIREMENTS
    if not path.exists():
        return {}
    entries = json.loads(path.read_text())
    if not isinstance(entries, dict) or not all(
        parse_retirement_key(key) is not None and isinstance(reason, str) and reason.strip()
        for key, reason in entries.items()
    ):
        raise InventoryError(
            'retirements must map exact [debug::|release::]suite::test identities to nonempty reasons')
    return entries


def compare(base, current, retirements, profile=None):
    scoped = retirements if profile is None else retirements_for_profile(retirements, profile)
    missing = set()
    for suite, old in base.items():
        new = current.get(suite, {'all': [], 'selected': []})
        # A formerly selected test becoming filtered is also a regression.
        missing.update(f'{suite}::{name}' for name in
                       (set(old['all']) - set(new['all'])) |
                       (set(old['selected']) - set(new['selected'])))
    if missing - scoped.keys():
        raise InventoryError('hosted test inventory regressed:\n  ' +
                             '\n  '.join(sorted(missing - scoped.keys())))
    if scoped.keys() - missing:
        raise InventoryError('new retirement must name an actually missing baseline test: ' +
                             ', '.join(sorted(scoped.keys() - missing)))
    return sorted(missing)


def ci_base_ref():
    event = os.environ.get('GITHUB_EVENT_NAME', '')
    if event not in ('pull_request', 'push'):
        return os.environ.get('HOSTED_TEST_BASE_REF') or None
    path = os.environ.get('GITHUB_EVENT_PATH')
    if not path:
        raise InventoryError('CI event payload required for exact base inventory')
    payload = json.loads(Path(path).read_text())
    ref = payload['pull_request']['base']['sha'] if event == 'pull_request' else payload['before']
    if not re.fullmatch(r'[0-9a-f]{40}', ref) or ref == '0' * 40:
        raise InventoryError(f'invalid CI baseline commit: {ref}')
    return ref


def outside_repo_tempdir(root):
    """Create a temp directory outside `root` so Cargo never inherits candidate config."""
    root_resolved = root.resolve()
    for candidate in (Path(tempfile.gettempdir()), Path('/tmp')):
        if not candidate.exists():
            continue
        resolved = candidate.resolve()
        if resolved != root_resolved and root_resolved not in resolved.parents:
            return tempfile.TemporaryDirectory(prefix='nilix-hosted-base-', dir=resolved)
    return tempfile.TemporaryDirectory(prefix='nilix-hosted-base-')


def baseline(root, target, logs, profile, ref):
    # Resolve a local ref, otherwise fetch only the exact event SHA.
    if subprocess.run(['git', 'cat-file', '-e', f'{ref}^{{commit}}'], cwd=root,
                      capture_output=True).returncode:
        if not re.fullmatch(r'[0-9a-f]{40}', ref):
            raise InventoryError(f'unknown baseline ref: {ref}')
        command(['git', 'fetch', '--no-tags', '--depth=1', 'origin', ref], root)
    sha = command(['git', 'rev-parse', '--verify', f'{ref}^{{commit}}'], root).strip()
    print(f'Hosted inventory baseline: {sha}', flush=True)
    base_logs = logs / 'baseline'
    base_logs.mkdir(parents=True, exist_ok=True)
    with outside_repo_tempdir(root) as tmp:
        worktree = Path(tmp) / 'checkout'
        command(['git', 'worktree', 'add', '--detach', str(worktree), sha], root)
        try:
            specs = suite_specs((worktree / GATE).read_text())
            inventory = {name: collect_suite(worktree, Path(tmp) / 'target', base_logs,
                                             profile, name, kind, args, False)
                         for name, (kind, args) in specs.items()}
            retirement = read_retirements(worktree)
        finally:
            command(['git', 'worktree', 'remove', '--force', str(worktree)], root)
    data = {'revision': sha, 'profile': profile, 'suites': inventory,
            'retirements': retirement}
    (logs / 'hosted-baseline.json').write_text(json.dumps(data, indent=2) + '\n')
    return data



def discover_baseline(root, target, logs, profile):
    """Record discovery separately from candidate evidence; never waive failure."""
    status = {'profile': profile, 'requested_ref': None}
    try:
        ref = ci_base_ref()
        status['requested_ref'] = ref
        if ref:
            data = baseline(root, target, logs, profile, ref)
            status.update(status='complete', revision=data['revision'])
        else:
            status['status'] = 'not_requested'
            print('No baseline requested; local/dispatch discovery and execution checks remain strict.')
    except (InventoryError, OSError, ValueError, KeyError, TypeError) as exc:
        status.update(status='failed', error=str(exc))
        raise
    finally:
        (logs / BASELINE_STATUS).write_text(json.dumps(status, indent=2) + '\n')


def verify_baseline_status(logs, profile, ref):
    path = logs / BASELINE_STATUS
    if not path.exists():
        if ref:
            raise InventoryError('required baseline discovery status missing')
        return
    status = json.loads(path.read_text())
    if status.get('status') == 'failed':
        raise InventoryError(
            'candidate validation completed, but required baseline discovery failed; '
            'no baseline comparison was performed (review required); see ' + BASELINE_STATUS)
    expected = 'complete' if ref else 'not_requested'
    if (status.get('profile') != profile or status.get('requested_ref') != ref or
            status.get('status') != expected):
        raise InventoryError('baseline discovery status mismatch')
    return status


def current_revision(root, required):
    try:
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as exc:
        if required:
            raise InventoryError(f'git rev-parse HEAD failed: {exc}') from exc
        return None
    if result.returncode == 0:
        return result.stdout.strip()
    if required:
        raise InventoryError(f'git rev-parse HEAD exited {result.returncode}\n'
                             f'{result.stdout[-4000:]}{result.stderr[-4000:]}')
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['baseline', 'suite', 'finish'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--logs', type=Path, required=True)
    parser.add_argument('--state', type=Path)
    parser.add_argument('--profile', choices=['debug', 'release'], required=True)
    parser.add_argument('--name')
    parser.add_argument('--kind', choices=['run_suite', 'run_standalone_rust_suite'])
    opts, args = parser.parse_known_args()
    if args[:1] == ['--']:
        args = args[1:]
    root, target, logs = (p.resolve() for p in (opts.root, opts.target, opts.logs))
    state_dir = opts.state.resolve() if opts.state is not None else (logs / SUITE_INVENTORY_DIR)
    target.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    try:
        if opts.action == 'baseline':
            discover_baseline(root, target, logs, opts.profile)
        elif opts.action == 'suite':
            collect_suite(root, target, logs, opts.profile, opts.name, opts.kind, args, True,
                          state_dir=state_dir)
        else:
            specs = suite_specs((root / GATE).read_text())
            current = read_current_inventory(logs, specs, state_dir=state_dir)
            base_path = logs / 'hosted-baseline.json'
            # Write the candidate receipt before parsing/requiring baseline evidence;
            # a malformed event or failed base discovery cannot erase successful tests.
            require_git = (base_path.exists() or
                           os.environ.get('GITHUB_EVENT_NAME') in ('pull_request', 'push') or
                           bool(os.environ.get('HOSTED_TEST_BASE_REF')))
            new_retirements = read_retirements(root)
            data = {'revision': current_revision(root, require_git),
                    'profile': opts.profile, 'suites': current, 'retirements': new_retirements}
            (logs / 'hosted-inventory.json').write_text(json.dumps(data, indent=2) + '\n')
            ref = ci_base_ref()
            status = verify_baseline_status(logs, opts.profile, ref)
            if base_path.exists():
                base = json.loads(base_path.read_text())
                if not status or status.get('revision') != base['revision']:
                    raise InventoryError('baseline discovery revision mismatch')
                if not ref or base['revision'] != command(
                        ['git', 'rev-parse', '--verify', f'{ref}^{{commit}}'], root).strip():
                    raise InventoryError('baseline revision mismatch')
                if base['profile'] != opts.profile:
                    raise InventoryError('baseline profile mismatch')
                # Apply only newly introduced exact-name retirements. An old
                # entry cannot silently authorize a future regression again.
                added = {key: value for key, value in new_retirements.items()
                         if key not in base['retirements']}
                retired = compare(base['suites'], current, added, opts.profile)
                print(f'Baseline {base["revision"]} verified; explicitly retired: {retired}')
            elif ref:
                raise InventoryError('required baseline missing')
    except (InventoryError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
