"""Fail-closed checks for hosted libtest inventory and regression policy."""
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path
import tempfile
import sys
import textwrap
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location(
    'hosted_test_inventory', Path(__file__).resolve().parents[1] / 'tools' / 'hosted_test_inventory.py')
inventory = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(inventory)


def events(names, filtered=0):
    return [
        {'type': 'suite', 'event': 'started', 'test_count': len(names)},
        *({'type': 'test', 'event': 'started', 'name': n} for n in names),
        *({'type': 'test', 'event': 'ok', 'name': n} for n in names),
        {'type': 'suite', 'event': 'ok', 'passed': len(names), 'failed': 0,
         'ignored': 0, 'measured': 0, 'filtered_out': filtered},
    ]


def jsonl(records):
    return '\n'.join(map(json.dumps, records))


def record(all_names, selected=None):
    return {'all': all_names, 'selected': all_names if selected is None else selected}


class InventoryTests(unittest.TestCase):
    def test_legacy_and_new_declarations_are_equivalent(self):
        old = ('run_suite ipc 45 17 \\\n'
               '    --manifest-path kernel/ipc/Cargo.toml --lib --locked -- robust_ futex_\n'
               'run_standalone_rust_suite census 3 0 kernel tests/census.rs\n')
        new = old.replace('45 17 ', '').replace('3 0 ', '')
        self.assertEqual(inventory.suite_specs(old), inventory.suite_specs(new))
        self.assertEqual(inventory.suite_specs(new), inventory.suite_specs(
            new.replace('run_suite ', '    run_suite\t').replace(
                'run_standalone_rust_suite ', '\trun_standalone_rust_suite\t')))
        kind, args = inventory.suite_specs(new)['ipc']
        self.assertEqual(kind, 'run_suite')
        self.assertEqual(inventory.split_cargo(args)[1], ['robust_', 'futex_'])
        commented = (
            'run_suite ipc --manifest-path kernel/ipc/Cargo.toml --lib --locked -- robust_ # inline note\n'
            'run_standalone_rust_suite census kernel tests/census.rs # source census\n'
        )
        self.assertEqual(inventory.suite_specs(commented)['census'],
                         ('run_standalone_rust_suite', ['kernel', 'tests/census.rs']))
        self.assertEqual(inventory.split_cargo(inventory.suite_specs(commented)['ipc'][1])[1],
                         ['robust_'])

    def test_script_suites_have_unique_names_and_valid_filters(self):
        script = Path(__file__).resolve().parents[1] / 'tools' / 'hosted_subcrate_tests.sh'
        specs = inventory.suite_specs(script.read_text())
        self.assertIn('ipc-robust-futex', specs)
        self.assertIn('kernel-coverage', specs)
        for kind, args in specs.values():
            if kind == 'run_suite':
                inventory.split_cargo(args)

    def test_discovery_must_be_nonempty_and_unique(self):
        self.assertEqual(inventory.parse_list('mod::a: test\nmod::b: test\n\n2 tests, 0 benchmarks\n'),
                         {'mod::a', 'mod::b'})
        for malformed in ('', '0 tests, 0 benchmarks', 'a: test\n', 'a: test\na: test\n2 tests, 0 benchmarks',
                          'a: test\n2 tests, 0 benchmarks', 'a: benchmark\n0 tests, 1 benchmark',
                          'a: test\nnot a list entry', 'a: test\n1 test, 0 benchmarks\nb: test'):
            with self.subTest(malformed=malformed), self.assertRaises(inventory.InventoryError):
                inventory.parse_list(malformed)

    def test_exact_names_and_counts_pass(self):
        self.assertEqual(inventory.parse_execution(jsonl(events(['a', 'b'], 1)), {'a', 'b'}, 3),
                         {'a', 'b'})

    def test_missing_duplicate_unknown_skip_bad_count_and_truncation_fail(self):
        good = events(['a', 'b'], 1)
        variants = [
            good[:-1],
            good[:-2] + good[-1:],
            good[:4] + [{'type': 'test', 'event': 'ignored', 'name': 'b'}] + good[-1:],
            good[:4] + [{'type': 'test', 'event': 'ok', 'name': 'c'}] + good[-1:],
            good[:4] + good[3:4] + good[-1:],
            good[:-1] + [{**good[-1], 'filtered_out': 0}],
            good + good[-1:],
            [{**good[0], 'test_count': 0}] + good[1:],
        ]
        for bad in variants:
            with self.subTest(bad=bad), self.assertRaises(inventory.InventoryError):
                inventory.parse_execution(jsonl(bad), {'a', 'b'}, 3)

    def test_new_tests_auto_align_but_removal_and_filter_regression_fail(self):
        base = {'ipc': record(['a', 'b', 'unsafe'], ['a', 'b'])}
        self.assertEqual(inventory.compare(base, {'ipc': record(['a', 'b', 'c', 'unsafe'],
                                                                ['a', 'b', 'c'])}, {}), [])
        for changed in ({}, {'ipc': record(['a', 'c', 'unsafe'], ['a', 'c'])},
                        {'ipc': record(['a', 'b', 'unsafe'], ['a'])}):
            with self.subTest(changed=changed), self.assertRaises(inventory.InventoryError):
                inventory.compare(base, changed, {})
        self.assertEqual(inventory.compare(base, {'ipc': record(['a', 'unsafe'], ['a'])},
                                           {'ipc::b': 'reviewed retirement'}), ['ipc::b'])
        with self.assertRaises(inventory.InventoryError):
            inventory.compare(base, base, {'ipc::b': 'unnecessary waiver'})
        # Profile-scoped retirements apply only to the named profile.
        debug_base = {'audit': record(['a', 'debug_only'])}
        release_base = {'audit': record(['a'])}
        scoped = {'debug::audit::debug_only': 'retired debug-only assertion'}
        self.assertEqual(
            inventory.compare(debug_base, {'audit': record(['a'])}, scoped, 'debug'),
            ['audit::debug_only'])
        self.assertEqual(
            inventory.compare(release_base, {'audit': record(['a'])}, scoped, 'release'),
            [])
        with self.assertRaises(inventory.InventoryError):
            inventory.compare(debug_base, debug_base, scoped, 'debug')

    def test_ci_baseline_is_exact_event_base_and_missing_payload_fails(self):
        sha = 'a' * 40
        with tempfile.TemporaryDirectory() as tmp:
            payload = Path(tmp) / 'event.json'
            payload.write_text(json.dumps({'pull_request': {'base': {'sha': sha}}}))
            with patch.dict(os.environ, {'GITHUB_EVENT_NAME': 'pull_request',
                                         'GITHUB_EVENT_PATH': str(payload),
                                         'HOSTED_TEST_BASE_REF': 'wrong-local-ref'}, clear=True):
                self.assertEqual(inventory.ci_base_ref(), sha)
            with patch.dict(os.environ, {'GITHUB_EVENT_NAME': 'pull_request'}, clear=True):
                with self.assertRaises(inventory.InventoryError):
                    inventory.ci_base_ref()

    def test_compile_once_list_and_run_same_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / 'fake'
            with patch.object(inventory, 'compile_suite',
                              return_value=(binary, root, {}, ['safe_'], ['safe_'])) as compile_, \
                 patch.object(inventory, 'command', side_effect=[
                     'safe_a: test\nunsafe: test\n\n2 tests, 0 benchmarks\n',
                     'safe_a: test\n\n1 test, 0 benchmarks\n', jsonl(events(['safe_a'], 1)),
                 ]) as run:
                data = inventory.collect_suite(root, root, root, 'debug', 'ipc',
                                               'run_suite', [], True)
            compile_.assert_called_once()
            self.assertEqual(data['passed'], ['safe_a'])
            self.assertEqual([call.args[0][0] for call in run.call_args_list], [str(binary)] * 3)
            self.assertEqual((root / 'hosted-summary.tsv').read_text(), 'ipc\t1\t1\n')

    @unittest.skipUnless(shutil.which('git'), 'git required for baseline worktree')
    def test_baseline_reads_original_policy_and_cleans_worktree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gate = root / inventory.GATE
            gate.parent.mkdir(parents=True)
            gate.write_text('run_suite ipc 1 2 --manifest-path ipc/Cargo.toml --lib --locked -- old_\n')
            def git(*args):
                return subprocess.check_output(['git', *args], cwd=root, text=True).strip()
            git('init', '-q')
            git('add', '.')
            git('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                'commit', '-qm', 'base')
            base = git('rev-parse', 'HEAD')
            gate.write_text(gate.read_text().replace('old_', 'new_'))
            target, logs = root / 'target', root / 'logs'
            target.mkdir()
            logs.mkdir()
            with patch.object(inventory, 'collect_suite',
                              return_value=record(['old_a'])) as collect:
                observed = inventory.baseline(root, target, logs, 'release', base)
            args = collect.call_args.args
            self.assertEqual(args[-2][-1], 'old_')
            self.assertFalse(args[-1])  # never execute the baseline.
            self.assertFalse(args[0].exists())
            # Baseline worktree must live strictly outside the candidate repo so
            # Cargo never inherits candidate `.cargo/config.toml`.
            self.assertNotIn(root.resolve(), args[0].resolve().parents)
            self.assertEqual(observed['revision'], base)
            self.assertEqual(observed['profile'], 'release')
            self.assertEqual(json.loads((logs / 'hosted-baseline.json').read_text()), observed)

    def test_declared_executed_and_reported_suite_sets_must_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp)
            suite_dir = logs / inventory.SUITE_INVENTORY_DIR
            suite_dir.mkdir()
            spec_args = ['--manifest-path', 'a/Cargo.toml', '--lib', '--', 'safe_']
            specs = {'a': ('run_suite', spec_args)}
            (suite_dir / 'a.inventory.json').write_text(json.dumps({
                **record(['safe', 'unsafe'], ['safe']),
                'passed': ['safe'],
                'kind': 'run_suite',
                'args': spec_args,
            }))
            # Unrelated inventory files at the caller-provided log root are ignored.
            (logs / 'unrelated.inventory.json').write_text('{"keep": true}')
            summary = logs / 'hosted-summary.tsv'
            summary.write_text('a\t1\t1\n')
            self.assertEqual(set(inventory.read_current_inventory(logs, specs)), {'a'})
            # Shell expansion (e.g. brace expansion) causing literal vs executed args to differ fails closed.
            brace_specs = {'a': ('run_suite', ['--manifest-path', 'a/Cargo.toml', '--lib', '--', 'pipe_{a,b}_'])}
            with self.assertRaises(inventory.InventoryError):
                inventory.read_current_inventory(logs, brace_specs)
            for wrong in ('a\t1\t1\na\t1\t1\n', 'a\t1\t0\n', '', 'b\t1\t1\n'):
                summary.write_text(wrong)
                with self.subTest(wrong=wrong), self.assertRaises(inventory.InventoryError):
                    inventory.read_current_inventory(logs, specs)
            summary.write_text('a\t1\t1\n')
            (suite_dir / 'extra.inventory.json').write_text('{}')
            with self.assertRaises(inventory.InventoryError):
                inventory.read_current_inventory(logs, specs)

    def test_finish_succeeds_without_git_when_no_baseline_requested(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'src'
            logs = Path(tmp) / 'logs'
            target = Path(tmp) / 'target'
            gate = root / inventory.GATE
            gate.parent.mkdir(parents=True)
            gate.write_text('run_suite ipc --manifest-path ipc/Cargo.toml --lib --locked\n')
            suite_dir = logs / inventory.SUITE_INVENTORY_DIR
            suite_dir.mkdir(parents=True)
            (suite_dir / 'ipc.inventory.json').write_text(json.dumps({
                **record(['a'], ['a']),
                'passed': ['a'],
                'kind': 'run_suite',
                'args': ['--manifest-path', 'ipc/Cargo.toml', '--lib', '--locked'],
            }))
            (logs / 'hosted-summary.tsv').write_text('ipc\t1\t0\n')
            with patch.dict(os.environ, {'GIT_CEILING_DIRECTORIES': str(root.parent)}, clear=True):
                with patch.object(inventory.sys, 'argv', [
                    'hosted_test_inventory.py', 'finish',
                    '--root', str(root), '--target', str(target),
                    '--logs', str(logs), '--profile', 'debug',
                ]):
                    self.assertEqual(inventory.main(), 0)
                written = json.loads((logs / 'hosted-inventory.json').read_text())
                self.assertIsNone(written['revision'])
                self.assertEqual(set(written['suites']), {'ipc'})
                # Baseline-required mode still fails closed without Git metadata.
                with self.assertRaises(inventory.InventoryError):
                    inventory.current_revision(root, required=True)

    @unittest.skipUnless(shutil.which('git') and shutil.which('bash'), 'git and bash required')
    def test_gate_runs_candidate_after_broken_exact_base_and_fails_closed(self):
        # Real gate entrypoint and inventory implementation with a synthetic
        # Cargo/libtest adapter. No Rust toolchain or kernel behavior assumed.
        with tempfile.TemporaryDirectory() as tmp:
            top = Path(tmp)
            root, bin_dir, logs = top / 'repo', top / 'bin', top / 'logs'
            gate = root / inventory.GATE
            gate.parent.mkdir(parents=True)
            bin_dir.mkdir()
            production = Path(__file__).resolve().parents[1] / 'tools'
            shell = (production / gate.name).read_text()
            header, _ = shell.split('\nrun_suite audit ', 1)
            _, footer = shell.rsplit('\ninventory finish\n', 1)
            gate.write_text(header + '\nexport PATH="$FIXTURE_BIN:$PATH"\nrun_suite fixture --manifest-path Cargo.toml --lib --locked\n'
                            'run_check fixture-check --manifest-path Cargo.toml --tests --locked\n'
                            'inventory finish\n' + footer)
            shutil.copyfile(production / 'hosted_test_inventory.py',
                            gate.parent / 'hosted_test_inventory.py')
            (root / 'Cargo.toml').write_text('[package]\nname = "fixture"\n')
            binary = bin_dir / 'fixture'
            binary.write_text('#!' + sys.executable + '\n' + textwrap.dedent("""
                import json, sys
                if '--list' in sys.argv:
                    print('tests::one: test\\n\\n1 test, 0 benchmarks')
                else:
                    for event in [
                        dict(type='suite', event='started', test_count=1),
                        dict(type='test', event='started', name='tests::one'),
                        dict(type='test', event='ok', name='tests::one'),
                        dict(type='suite', event='ok', passed=1, failed=0, ignored=0,
                             measured=0, filtered_out=0),
                    ]:
                        print(json.dumps(event))
                """))
            binary.chmod(0o755)
            cargo = bin_dir / 'cargo'
            cargo.write_text('#!' + sys.executable + '\n' + textwrap.dedent("""
                import json, os, pathlib, shutil, sys
                cwd = pathlib.Path.cwd()
                if (cwd / 'broken').exists():
                    print('simulated base compiler failure', file=sys.stderr)
                    sys.exit(42)
                if '--no-run' in sys.argv:
                    exe = pathlib.Path(os.environ['CARGO_TARGET_DIR']) / 'fixture'
                    exe.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(os.environ['FIXTURE_BINARY'], exe)
                    exe.chmod(0o755)
                    print(json.dumps(dict(reason='compiler-artifact', profile=dict(test=True),
                                          manifest_path=str(cwd / 'Cargo.toml'), executable=str(exe))))
                elif 'check' in sys.argv:
                    print('fixture compile check passed')
                else:
                    sys.exit(43)
                """))
            cargo.chmod(0o755)

            def git(*args):
                return subprocess.check_output(['git', *args], cwd=root, text=True).strip()

            git('init', '-q')
            (root / 'broken').touch()
            git('add', '.')
            git('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                'commit', '-qm', 'broken baseline')
            broken = git('rev-parse', 'HEAD')
            (root / 'broken').unlink()
            git('add', '-u')
            git('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                'commit', '-qm', 'repair')
            healthy = git('rev-parse', 'HEAD')
            event = top / 'event.json'

            for trigger in ('pull_request', 'push'):
                for profile in inventory.PROFILES:
                    for base, should_pass in ((healthy, True), (broken, False)):
                        self._check_recovery_fixture(root, gate, bin_dir, logs, top, binary,
                                                     event, trigger, profile, base, healthy,
                                                     should_pass)

    def _check_recovery_fixture(self, root, gate, bin_dir, logs, top, binary,
                                event, trigger, profile, base, healthy, should_pass):
        with self.subTest(trigger=trigger, profile=profile, base=base):
            event.write_text(json.dumps({'pull_request': {'base': {'sha': base}}}
                                        if trigger == 'pull_request' else {'before': base}))
            env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ['PATH'],
                       FIXTURE_BINARY=str(binary), FIXTURE_BIN=str(bin_dir), HOSTED_TEST_LOG_DIR=str(logs),
                       HOSTED_SUBCRATE_TARGET_DIR=str(top / 'target'),
                       HOSTED_TEST_PROFILE=profile, GITHUB_EVENT_NAME=trigger,
                       GITHUB_EVENT_PATH=str(event), HOSTED_TEST_BASE_REF=healthy)
            env.pop('RUST_TEST_THREADS', None)
            result = subprocess.run(['bash', str(gate)], cwd=root, env=env,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode == 0, should_pass,
                             result.stdout + result.stderr)
            self.assertEqual('CI gate passed' in result.stdout, should_pass)
            self.assertIn('fixture compile check passed', result.stdout)
            status = json.loads((logs / inventory.BASELINE_STATUS).read_text())
            self.assertEqual(status['requested_ref'], base)
            self.assertEqual(status['profile'], profile)
            self.assertEqual(status['status'], 'complete' if should_pass else 'failed')
            candidate = json.loads((logs / 'hosted-inventory.json').read_text())
            self.assertEqual(candidate['revision'], healthy)
            self.assertEqual(candidate['suites']['fixture']['passed'], ['tests::one'])
            self.assertEqual((logs / 'hosted-baseline.json').exists(), should_pass)
            if not should_pass:
                self.assertIn('simulated base compiler failure', status['error'])
                self.assertIn('no baseline comparison was performed', result.stderr)

    def test_baseline_status_must_match_event_ref_and_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp)
            ref = 'a' * 40
            with self.assertRaises(inventory.InventoryError):
                inventory.verify_baseline_status(logs, 'debug', ref)
            status_file = logs / inventory.BASELINE_STATUS
            valid = dict(status='complete', profile='debug', requested_ref=ref, revision=ref)
            for invalid in (dict(valid, status='failed'), dict(valid, status='not_requested'),
                            dict(valid, profile='release'), dict(valid, requested_ref='b' * 40)):
                status_file.write_text(json.dumps(invalid))
                with self.assertRaises(inventory.InventoryError):
                    inventory.verify_baseline_status(logs, 'debug', ref)
            status_file.write_text(json.dumps(valid))
            self.assertEqual(inventory.verify_baseline_status(logs, 'debug', ref), valid)

    def test_base_cargo_shares_only_private_build_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / 'Cargo.toml'
            artifact = json.dumps({'reason': 'compiler-artifact', 'profile': {'test': True},
                                   'manifest_path': str(manifest), 'executable': str(root / 'binary')})
            with patch.dict(os.environ, {'RUST_TEST_NOCAPTURE': '1'}), \
                 patch.object(inventory, 'command', return_value=artifact) as run:
                for base in (True, False):
                    _, _, env, _, _ = inventory.compile_suite(
                        root, root / 'target', root, 'debug', 'a',
                        'run_suite', ['--manifest-path', 'Cargo.toml', '--lib'],
                        inventory_only=base)
                    self.assertNotIn('RUST_TEST_NOCAPTURE', env)
            self.assertEqual(run.call_args_list[0].args[2]['CARGO_TARGET_DIR'],
                             str(root / 'target' / 'cargo-shared'))
            self.assertEqual(run.call_args_list[1].args[2]['CARGO_TARGET_DIR'],
                             str(root / 'target' / 'a'))

    def test_filters_cannot_override_harness_policy(self):
        for flag in ('--ignored', '--skip', '--test-threads=1', '--format=terse', '--list'):
            with self.subTest(flag=flag), self.assertRaises(inventory.InventoryError):
                inventory.split_cargo(['--lib', '--', flag])

    def test_parse_runtime_test_discovery_validates_strictly(self):
        stdout = (
            'cargo:warning=Total: 2 tests\n'
            'cargo:rustc-env=NILIX_TEST_TOTAL=2\n'
            'cargo:rustc-env=NILIX_TEST_IMPLEMENTED=2\n'
        )
        manifest = textwrap.dedent("""
            // @generated by kernel/build.rs; do not edit.
            pub const DISCOVERED_RUNTIME_TEST_NAMES: &[&str] = &[
                "beta_test",
                "alpha_test",
            ];
            pub const DISCOVERED_RUNTIME_TEST_COUNT: usize = 2;
        """)
        self.assertEqual(
            inventory.parse_runtime_test_discovery(stdout, manifest),
            (2, ['alpha_test', 'beta_test']),
        )
        bad_cases = [
            ('missing total', '', manifest),
            ('duplicate total', stdout + 'cargo:rustc-env=NILIX_TEST_TOTAL=2\n', manifest),
            ('zero total', 'cargo:rustc-env=NILIX_TEST_TOTAL=0\n',
             manifest.replace('= 2;', '= 0;')),
            ('count mismatch', 'cargo:rustc-env=NILIX_TEST_TOTAL=3\n', manifest),
            ('manifest count mismatch', stdout, manifest.replace('= 2;', '= 3;')),
            ('duplicate name', stdout, manifest.replace('"alpha_test"', '"beta_test"')),
            ('empty name', stdout, manifest.replace('"alpha_test"', '""')),
            ('control char name', stdout, manifest.replace('"alpha_test"', '"alpha\\ntest"')),
            ('unterminated array', stdout, manifest.replace('];\n', '')),
            ('malformed entry', stdout, manifest.replace('"alpha_test",', '"alpha_test"')),
            ('missing manifest count', stdout,
             manifest.replace('pub const DISCOVERED_RUNTIME_TEST_COUNT: usize = 2;', '')),
        ]
        for label, bad_stdout, bad_manifest in bad_cases:
            with self.subTest(case=label), self.assertRaises(inventory.InventoryError):
                inventory.parse_runtime_test_discovery(bad_stdout, bad_manifest)

    def test_runtime_test_inventory_auto_aligns_additions_and_blocks_removals(self):
        base = {
            'kernel-coverage': {
                **record(['enforce_p0']),
                'runtime_tests': ['alpha_test', 'beta_test'],
            }
        }
        # Adding a new RuntimeTest passes automatically without hardcoded count bumps.
        added = {
            'kernel-coverage': {
                **record(['enforce_p0']),
                'runtime_tests': ['alpha_test', 'beta_test', 'gamma_test'],
            }
        }
        self.assertEqual(inventory.compare(base, added, {}), [])
        # Removing a RuntimeTest or dropping runtime_tests fails closed.
        for changed in (
            {'kernel-coverage': {**record(['enforce_p0']), 'runtime_tests': ['alpha_test']}},
            {'kernel-coverage': record(['enforce_p0'])},
            {},
        ):
            with self.subTest(changed=changed), self.assertRaises(inventory.InventoryError):
                inventory.compare(base, changed, {})
        # Explicit retirement key allows an intentional RuntimeTest retirement.
        removed = {'kernel-coverage': {**record(['enforce_p0']), 'runtime_tests': ['alpha_test']}}
        self.assertEqual(
            inventory.compare(
                base, removed, {'kernel-coverage::runtime::beta_test': 'retired runtime test'}),
            ['kernel-coverage::runtime::beta_test'],
        )
        # Profile-scoped retirement works too.
        self.assertEqual(
            inventory.compare(
                base, removed,
                {'debug::kernel-coverage::runtime::beta_test': 'debug retirement'}, 'debug'),
            ['kernel-coverage::runtime::beta_test'],
        )
        with self.assertRaises(inventory.InventoryError):
            inventory.compare(
                base, base, {'kernel-coverage::runtime::beta_test': 'unnecessary waiver'})

    def test_read_current_inventory_requires_runtime_tests_for_kernel_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp)
            suite_dir = logs / inventory.SUITE_INVENTORY_DIR
            suite_dir.mkdir()
            specs = {
                'kernel-coverage': ('run_standalone_rust_suite', ['kernel', 'tests/test_coverage.rs']),
            }
            (logs / 'hosted-summary.tsv').write_text('kernel-coverage\t1\t0\n')
            inv_path = suite_dir / 'kernel-coverage.inventory.json'
            base_payload = {
                **record(['enforce_p0']),
                'passed': ['enforce_p0'],
                'kind': 'run_standalone_rust_suite',
                'args': ['kernel', 'tests/test_coverage.rs'],
            }
            # Missing runtime_tests fails closed.
            inv_path.write_text(json.dumps(base_payload))
            with self.assertRaises(inventory.InventoryError):
                inventory.read_current_inventory(logs, specs)
            # Valid runtime_tests succeeds and is preserved sorted.
            inv_path.write_text(json.dumps({**base_payload, 'runtime_tests': ['b', 'a']}))
            current = inventory.read_current_inventory(logs, specs)
            self.assertEqual(current['kernel-coverage']['runtime_tests'], ['a', 'b'])

    def test_compile_suite_injects_dynamic_nilix_test_total_only_for_kernel_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {'NILIX_TEST_TOTAL': '999'}), \
                 patch.object(inventory, 'discover_runtime_tests',
                              return_value=(87, ['t1', 't2'])) as discover, \
                 patch.object(inventory, 'command', return_value='') as run:
                _, _, cov_env, _, _ = inventory.compile_suite(
                    root, root / 'target', root, 'debug', 'kernel-coverage',
                    'run_standalone_rust_suite', ['kernel', 'tests/test_coverage.rs'],
                    inventory_only=False)
                _, _, other_env, _, _ = inventory.compile_suite(
                    root, root / 'target', root, 'debug', 'lsm-hook-census',
                    'run_standalone_rust_suite', ['kernel', 'tests/lsm_hook_census.rs'],
                    inventory_only=False)
            discover.assert_called_once()
            self.assertEqual(cov_env['NILIX_TEST_TOTAL'], '87')
            self.assertNotIn('NILIX_TEST_TOTAL', other_env)
            self.assertEqual(len(run.call_args_list), 2)

    @unittest.skipUnless(shutil.which('rustc'), 'rustc required for real kernel/build.rs discovery')
    def test_discover_runtime_tests_runs_real_kernel_build_script(self):
        repo_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            total, names = inventory.discover_runtime_tests(
                repo_root / 'kernel', tmp_path / 'build', tmp_path)
            self.assertGreater(total, 0)
            self.assertEqual(total, len(names))
            self.assertIn('heap_owner_workflow', names)


if __name__ == '__main__':
    unittest.main()
