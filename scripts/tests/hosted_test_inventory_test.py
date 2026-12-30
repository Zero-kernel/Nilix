"""Fail-closed checks for hosted libtest inventory and regression policy."""
import hashlib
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


def _has_pinned_rustc():
    if not shutil.which('rustc'):
        return False
    try:
        res = subprocess.run(
            ['rustc', inventory.TOOLCHAIN, '--version'],
            env={**os.environ, 'RUSTUP_AUTO_INSTALL': '0'},
            capture_output=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return res.returncode == 0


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
        self.assertEqual(
            specs['kernel-coverage'],
            ('run_standalone_rust_suite', ['kernel', 'tests/test_coverage.rs']),
        )
        for name, (kind, args) in specs.items():
            inventory.is_kernel_coverage_suite(name, kind, args)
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
                observed, digest = inventory.baseline(root, target, logs, 'release', base)
            args = collect.call_args.args
            self.assertEqual(args[-2][-1], 'old_')
            self.assertFalse(args[-1])  # never execute the baseline.
            self.assertFalse(args[0].exists())
            # Baseline worktree must live strictly outside the candidate repo so
            # Cargo never inherits candidate `.cargo/config.toml`.
            self.assertNotIn(root.resolve(), args[0].resolve().parents)
            self.assertEqual(observed['revision'], base)
            self.assertEqual(observed['profile'], 'release')
            raw = (logs / 'hosted-baseline.json').read_bytes()
            self.assertEqual(json.loads(raw.decode('utf-8')), observed)
            self.assertEqual(digest, hashlib.sha256(raw).hexdigest())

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
            marker = '\ninventory baseline || baseline_rc=$?\n'
            self.assertEqual(header.count(marker), 1)
            header = header.replace(
                marker,
                '\nexport PATH="$FIXTURE_BIN:$PATH"' + marker,
                1,
            )
            _, footer = shell.rsplit('\ninventory finish\n', 1)
            gate.write_text(header + '\nrun_suite fixture --manifest-path Cargo.toml --lib --locked\n'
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
            valid = dict(status='complete', profile='debug', requested_ref=ref, revision=ref,
                         baseline_sha256='0' * 64)
            for invalid in (dict(valid, status='failed'), dict(valid, status='not_requested'),
                            dict(valid, profile='release'), dict(valid, requested_ref='b' * 40),
                            dict(valid, baseline_sha256='not-a-digest'),
                            {k: v for k, v in valid.items() if k != 'baseline_sha256'}):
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
        manifest = textwrap.dedent("""\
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
        # Rust `{:?}` unicode scalar escapes `\u{...}` are decoded accurately.
        unicode_manifest = manifest.replace('"alpha_test"', r'"e\u{301}_test"')
        self.assertEqual(
            inventory.parse_runtime_test_discovery(stdout, unicode_manifest),
            (2, ['beta_test', 'e\u0301_test']),
        )
        # Descriptor descriptions mentioning reserved constant names are allowed.
        descriptor_manifest = (
            manifest +
            'pub static DISCOVERED_TEST_REGISTRY: &[TestDescriptor] = &[\n'
            '    TestDescriptor::new("alpha_test", "AlphaTest", TestCategory::Memory, '
            'TestPriority::P0, TestStatus::Implemented, '
            '"Checks DISCOVERED_RUNTIME_TEST_COUNT and DISCOVERED_RUNTIME_TEST_NAMES"),\n'
            '];\n'
        )
        self.assertEqual(
            inventory.parse_runtime_test_discovery(stdout, descriptor_manifest),
            (2, ['alpha_test', 'beta_test']),
        )
        bad_cases = [
            ('missing total', '', manifest),
            ('duplicate total', stdout + 'cargo:rustc-env=NILIX_TEST_TOTAL=2\n', manifest),
            ('duplicate modern cargo:: total', stdout + 'cargo::rustc-env=NILIX_TEST_TOTAL=2\n', manifest),
            ('fullwidth digit total', 'cargo:rustc-env=NILIX_TEST_TOTAL=1\uff12\n', manifest),
            ('fullwidth digit manifest count', stdout, manifest.replace('= 2;', '= 1\uff12;')),
            ('zero total', 'cargo:rustc-env=NILIX_TEST_TOTAL=0\n',
             manifest.replace('= 2;', '= 0;')),
            ('count mismatch', 'cargo:rustc-env=NILIX_TEST_TOTAL=3\n', manifest),
            ('manifest count mismatch', stdout, manifest.replace('= 2;', '= 3;')),
            ('duplicate name', stdout, manifest.replace('"alpha_test"', '"beta_test"')),
            ('empty name', stdout, manifest.replace('"alpha_test"', '""')),
            ('control char name', stdout, manifest.replace('"alpha_test"', r'"alpha\ntest"')),
            ('c1 control char name', stdout, manifest.replace('"alpha_test"', r'"a\u{85}b"')),
            ('nul escape name', stdout, manifest.replace('"alpha_test"', r'"alpha\0test"')),
            ('json-only unicode escape rejected', stdout, manifest.replace('"alpha_test"', r'"a\u0062"')),
            ('surrogate escape rejected', stdout, manifest.replace('"alpha_test"', r'"a\u{d800}"')),
            ('unicode line separator in manifest', stdout, manifest.replace('\n', '\u2028')),
            ('standalone cr in manifest', stdout, manifest.replace('\n', '\r')),
            ('standalone cr in stdout', stdout.replace('\n', '\r'), manifest),
            ('unterminated array', stdout, manifest.replace('];\n', '')),
            ('malformed entry', stdout, manifest.replace('"alpha_test",', '"alpha_test"')),
            ('missing manifest count', stdout,
             manifest.replace('pub const DISCOVERED_RUNTIME_TEST_COUNT: usize = 2;', '')),
            ('block-commented fake declaration', stdout,
             '/*\n' + manifest + '*/\n' + manifest),
            ('duplicate declaration after count', stdout,
             manifest + 'pub const DISCOVERED_RUNTIME_TEST_COUNT: usize = 2;\n'),
            ('alternate-formatted trailing names declaration', stdout,
             manifest + 'const DISCOVERED_RUNTIME_TEST_NAMES: &\'_ [&\'_ str] = &["new"];\n'),
        ]
        for label, bad_stdout, bad_manifest in bad_cases:
            with self.subTest(case=label), self.assertRaises(inventory.InventoryError):
                inventory.parse_runtime_test_discovery(bad_stdout, bad_manifest)

    def test_kernel_coverage_reserved_name_requires_standalone_kind_and_target(self):
        self.assertTrue(inventory.is_kernel_coverage_suite(
            'kernel-coverage', 'run_standalone_rust_suite', ['kernel', 'tests/test_coverage.rs']))
        for bad_kind, bad_args in (
            ('run_suite', ['--manifest-path', 'kernel/Cargo.toml', '--lib']),
            ('run_standalone_rust_suite', ['kernel', 'tests/other.rs']),
            ('run_standalone_rust_suite', ['other', 'tests/test_coverage.rs']),
        ):
            with self.subTest(kind=bad_kind, args=bad_args), \
                 self.assertRaises(inventory.InventoryError):
                inventory.is_kernel_coverage_suite('kernel-coverage', bad_kind, bad_args)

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
        # Removing a RuntimeTest, dropping runtime_tests, or removing the suite fails closed.
        for changed in (
            {'kernel-coverage': {**record(['enforce_p0']), 'runtime_tests': ['alpha_test']}},
            {'kernel-coverage': record(['enforce_p0'])},
            {},
        ):
            with self.subTest(changed=changed), self.assertRaises(inventory.InventoryError):
                inventory.compare(base, changed, {})
        # Missing baseline runtime_tests on kernel-coverage fails closed even if libtests match.
        incomplete_base = {'kernel-coverage': record(['enforce_p0'])}
        with self.assertRaises(inventory.InventoryError):
            inventory.compare(incomplete_base, added, {})
        # A libtest using the reserved `runtime::` prefix cannot collide with runtime retirements.
        colliding_base = {
            'kernel-coverage': {
                **record(['enforce_p0', 'runtime::beta_test']),
                'runtime_tests': ['alpha_test', 'beta_test'],
            }
        }
        colliding_cand = {
            'kernel-coverage': {
                **record(['enforce_p0']),
                'runtime_tests': ['alpha_test'],
            }
        }
        with self.assertRaises(inventory.InventoryError):
            inventory.compare(
                colliding_base, colliding_cand,
                {'kernel-coverage::runtime::beta_test': 'cannot retire both'})
        # Inconsistent baseline `selected` (not a subset of `all`) fails closed too.
        malformed_sel_base = {
            'kernel-coverage': {
                'all': ['enforce_p0'],
                'selected': ['enforce_p0', 'runtime::beta_test'],
                'runtime_tests': ['alpha_test', 'beta_test'],
            }
        }
        with self.assertRaises(inventory.InventoryError):
            inventory.compare(
                malformed_sel_base, colliding_cand,
                {'kernel-coverage::runtime::beta_test': 'cannot retire both'})
        # Explicit retirement key allows an intentional RuntimeTest retirement.
        removed = {'kernel-coverage': {**record(['enforce_p0']), 'runtime_tests': ['alpha_test']}}
        self.assertEqual(
            inventory.compare(
                base, removed, {'kernel-coverage::runtime::beta_test': 'retired runtime test'}),
            ['kernel-coverage::runtime::beta_test'],
        )
        # Debug-scoped and release-scoped retirements apply strictly to their named profile.
        self.assertEqual(
            inventory.compare(
                base, removed,
                {'debug::kernel-coverage::runtime::beta_test': 'debug retirement'}, 'debug'),
            ['kernel-coverage::runtime::beta_test'],
        )
        self.assertEqual(
            inventory.compare(
                base, removed,
                {'release::kernel-coverage::runtime::beta_test': 'release retirement'}, 'release'),
            ['kernel-coverage::runtime::beta_test'],
        )
        with self.assertRaises(inventory.InventoryError):
            inventory.compare(
                base, removed,
                {'debug::kernel-coverage::runtime::beta_test': 'debug only'}, 'release')
        with self.assertRaises(inventory.InventoryError):
            inventory.compare(
                base, removed,
                {
                    'kernel-coverage::runtime::beta_test': 'unscoped',
                    'release::kernel-coverage::runtime::beta_test': 'duplicate scoped',
                },
                'release')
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
                'lsm-hook-census': ('run_standalone_rust_suite', ['kernel', 'tests/lsm_hook_census.rs']),
            }
            (logs / 'hosted-summary.tsv').write_text('kernel-coverage\t1\t0\nlsm-hook-census\t1\t0\n')
            cov_path = suite_dir / 'kernel-coverage.inventory.json'
            lsm_path = suite_dir / 'lsm-hook-census.inventory.json'
            cov_payload = {
                **record(['enforce_p0']),
                'passed': ['enforce_p0'],
                'kind': 'run_standalone_rust_suite',
                'args': ['kernel', 'tests/test_coverage.rs'],
            }
            lsm_payload = {
                **record(['check_hooks']),
                'passed': ['check_hooks'],
                'kind': 'run_standalone_rust_suite',
                'args': ['kernel', 'tests/lsm_hook_census.rs'],
            }
            lsm_path.write_text(json.dumps(lsm_payload))
            # Missing runtime_tests on kernel-coverage fails closed.
            cov_path.write_text(json.dumps(cov_payload))
            with self.assertRaises(inventory.InventoryError):
                inventory.read_current_inventory(logs, specs)
            # Valid runtime_tests succeeds and is preserved sorted.
            cov_path.write_text(json.dumps({**cov_payload, 'runtime_tests': ['b', 'a']}))
            current = inventory.read_current_inventory(logs, specs)
            self.assertEqual(current['kernel-coverage']['runtime_tests'], ['a', 'b'])
            # Reserved `runtime::` prefix in kernel-coverage libtest fails closed.
            cov_path.write_text(json.dumps({
                **cov_payload,
                **record(['runtime::bad']),
                'passed': ['runtime::bad'],
                'runtime_tests': ['a'],
            }))
            with self.assertRaises(inventory.InventoryError):
                inventory.read_current_inventory(logs, specs)
            # Unexpected runtime_tests on unrelated standalone suite fails closed.
            cov_path.write_text(json.dumps({**cov_payload, 'runtime_tests': ['a']}))
            lsm_path.write_text(json.dumps({**lsm_payload, 'runtime_tests': ['a']}))
            with self.assertRaises(inventory.InventoryError):
                inventory.read_current_inventory(logs, specs)

    def test_compile_suite_injects_dynamic_nilix_test_total_only_for_kernel_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for inv_only, discovered in (
                (True, (2, ['t1', 't2'])),
                (False, (3, ['t1', 't2', 't3'])),
            ):
                with self.subTest(inventory_only=inv_only, total=discovered[0]), \
                     patch.dict(os.environ, {'NILIX_TEST_TOTAL': '999'}), \
                     patch.object(inventory, 'discover_runtime_tests',
                                  return_value=discovered) as discover, \
                     patch.object(inventory, 'command', return_value='') as run:
                    _, _, cov_env, _, _ = inventory.compile_suite(
                        root, root / 'target', root, 'debug', 'kernel-coverage',
                        'run_standalone_rust_suite', ['kernel', 'tests/test_coverage.rs'],
                        inventory_only=inv_only)
                    _, _, other_env, _, _ = inventory.compile_suite(
                        root, root / 'target', root, 'debug', 'lsm-hook-census',
                        'run_standalone_rust_suite', ['kernel', 'tests/lsm_hook_census.rs'],
                        inventory_only=inv_only)
                discover.assert_called_once()
                self.assertEqual(cov_env['NILIX_TEST_TOTAL'], str(discovered[0]))
                self.assertNotIn('NILIX_TEST_TOTAL', other_env)
                self.assertEqual(len(run.call_args_list), 2)

    @unittest.skipUnless(shutil.which('git') and shutil.which('bash'), 'git and bash required')
    def test_runtime_test_gate_lifecycle_replacement_broken_base_and_missing_baseline_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            top = Path(tmp)
            root, bin_dir = top / 'repo', top / 'bin'
            gate = root / inventory.GATE
            gate.parent.mkdir(parents=True)
            bin_dir.mkdir()
            production = Path(__file__).resolve().parents[1] / 'tools'
            shell = (production / gate.name).read_text()
            header, _ = shell.split('\nrun_suite audit ', 1)
            marker = '\ninventory baseline || baseline_rc=$?\n'
            self.assertEqual(header.count(marker), 1)
            header = header.replace(
                marker,
                '\nexport PATH="$FIXTURE_BIN:$PATH"' + marker,
                1,
            )
            _, footer = shell.rsplit('\ninventory finish\n', 1)
            gate.write_text(
                header + '\nrun_standalone_rust_suite kernel-coverage kernel tests/test_coverage.rs\n'
                'inventory finish\n' + footer
            )
            shutil.copyfile(production / 'hosted_test_inventory.py',
                            gate.parent / 'hosted_test_inventory.py')
            kernel_dir = root / 'kernel'
            (kernel_dir / 'tests').mkdir(parents=True)
            (kernel_dir / 'tests' / 'test_coverage.rs').write_text('// fixture\n')
            (kernel_dir / 'build.rs').write_text(json.dumps(['alpha_test', 'beta_test']))

            rustc = bin_dir / 'rustc'
            rustc.write_text('#!' + sys.executable + '\n' + textwrap.dedent("""
                import json, os, pathlib, sys
                args = sys.argv[1:]
                out_path = pathlib.Path(args[args.index('-o') + 1])
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if '--test' in args:
                    total = os.environ.get('NILIX_TEST_TOTAL')
                    tests_file = pathlib.Path.cwd() / 'build.rs'
                    names = json.loads(tests_file.read_text())
                    out_path.write_text('#!' + sys.executable + '\\n' + f'''
                import json, sys
                if '--list' in sys.argv:
                    print('test_coverage_tests::enforce_minimum_p0_coverage: test\\\\n\\\\n1 test, 0 benchmarks')
                else:
                    assert {total!r} == str({len(names)}), "total mismatch"
                    for ev in [
                        dict(type='suite', event='started', test_count=1),
                        dict(type='test', event='started', name='test_coverage_tests::enforce_minimum_p0_coverage'),
                        dict(type='test', event='ok', name='test_coverage_tests::enforce_minimum_p0_coverage'),
                        dict(type='suite', event='ok', passed=1, failed=0, ignored=0, measured=0, filtered_out=0),
                    ]:
                        print(json.dumps(ev))
                '''.lstrip())
                    out_path.chmod(0o755)
                else:
                    src = pathlib.Path(args[-3])
                    mode = src.read_text()
                    out_path.write_text('#!' + sys.executable + '\\n' + f'''
                import json, os, pathlib, sys
                mode = {mode!r}
                if mode == 'BROKEN':
                    print('simulated build.rs failure', file=sys.stderr)
                    sys.exit(17)
                if mode == 'MISSING_MANIFEST':
                    print('cargo:rustc-env=NILIX_TEST_TOTAL=1')
                    sys.exit(0)
                names = json.loads(mode)
                print(f'cargo:rustc-env=NILIX_TEST_TOTAL={{len(names)}}')
                manifest = pathlib.Path(os.environ['OUT_DIR']) / 'test_registry_validation.rs'
                lines = [
                    '// @generated by kernel/build.rs; do not edit.',
                    'pub const DISCOVERED_RUNTIME_TEST_NAMES: &[&str] = &[',
                    *[f'    {{json.dumps(n)}},' for n in names],
                    '];',
                    f'pub const DISCOVERED_RUNTIME_TEST_COUNT: usize = {{len(names)}};',
                ]
                manifest.write_text(chr(10).join(lines) + chr(10))
                '''.lstrip())
                    out_path.chmod(0o755)
            """))
            rustc.chmod(0o755)

            def git(*args):
                return subprocess.check_output(['git', *args], cwd=root, text=True).strip()

            git('init', '-q')
            git('add', '.')
            git('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                'commit', '-qm', 'base with alpha+beta')
            base_sha = git('rev-parse', 'HEAD')

            (kernel_dir / 'build.rs').write_text('BROKEN')
            git('add', '.')
            git('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                'commit', '-qm', 'broken build.rs')
            broken_sha = git('rev-parse', 'HEAD')

            (kernel_dir / 'build.rs').write_text('MISSING_MANIFEST')
            git('add', '.')
            git('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                'commit', '-qm', 'missing manifest build.rs')
            missing_manifest_sha = git('rev-parse', 'HEAD')

            # Equal-count replacement: beta_test replaced by gamma_test (count stays 2).
            (kernel_dir / 'build.rs').write_text(json.dumps(['alpha_test', 'gamma_test']))
            git('add', '.')
            git('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                'commit', '-qm', 'replace beta with gamma')
            replaced_sha = git('rev-parse', 'HEAD')

            # Addition: alpha_test + beta_test + gamma_test (count grows 2 -> 3).
            (kernel_dir / 'build.rs').write_text(json.dumps(['alpha_test', 'beta_test', 'gamma_test']))
            git('add', '.')
            git('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                'commit', '-qm', 'add gamma')
            added_sha = git('rev-parse', 'HEAD')

            event = top / 'event.json'
            for profile in inventory.PROFILES:
                # 1. Addition passes automatically with zero hardcoded count changes.
                logs = top / f'logs-add-{profile}'
                event.write_text(json.dumps({'pull_request': {'base': {'sha': base_sha}}}))
                env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ['PATH'],
                           FIXTURE_BIN=str(bin_dir), HOSTED_TEST_LOG_DIR=str(logs),
                           HOSTED_SUBCRATE_TARGET_DIR=str(top / f'target-add-{profile}'),
                           HOSTED_TEST_PROFILE=profile, GITHUB_EVENT_NAME='pull_request',
                           GITHUB_EVENT_PATH=str(event))
                env.pop('RUST_TEST_THREADS', None)
                res = subprocess.run(['bash', str(gate)], cwd=root, env=env,
                                     capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                cand_inv = json.loads((logs / 'hosted-inventory.json').read_text())
                base_inv = json.loads((logs / 'hosted-baseline.json').read_text())
                self.assertEqual(base_inv['suites']['kernel-coverage']['runtime_tests'],
                                 ['alpha_test', 'beta_test'])
                self.assertEqual(cand_inv['suites']['kernel-coverage']['runtime_tests'],
                                 ['alpha_test', 'beta_test', 'gamma_test'])

                # 2. Broken base build.rs and missing manifest both preserve candidate evidence and fail closed.
                for label, bad_sha, trigger in (
                    ('broken', broken_sha, 'pull_request'),
                    ('missing-manifest', missing_manifest_sha, 'push'),
                ):
                    logs_bad = top / f'logs-{label}-{profile}'
                    event.write_text(json.dumps(
                        {'pull_request': {'base': {'sha': bad_sha}}}
                        if trigger == 'pull_request' else {'before': bad_sha}
                    ))
                    env_bad = dict(env, GITHUB_EVENT_NAME=trigger,
                                   HOSTED_TEST_LOG_DIR=str(logs_bad),
                                   HOSTED_SUBCRATE_TARGET_DIR=str(top / f'target-{label}-{profile}'))
                    res_bad = subprocess.run(['bash', str(gate)], cwd=root, env=env_bad,
                                             capture_output=True, text=True)
                    self.assertNotEqual(res_bad.returncode, 0)
                    self.assertIn('no baseline comparison was performed', res_bad.stderr)
                    bad_cand = json.loads((logs_bad / 'hosted-inventory.json').read_text())
                    self.assertEqual(bad_cand['suites']['kernel-coverage']['runtime_tests'],
                                     ['alpha_test', 'beta_test', 'gamma_test'])

                # 3. Equal-count replacement fails closed at finish (even though count is 2 == 2).
                git('checkout', '-q', replaced_sha)
                try:
                    logs_rep = top / f'logs-rep-{profile}'
                    event.write_text(json.dumps({'pull_request': {'base': {'sha': base_sha}}}))
                    env_rep = dict(env, HOSTED_TEST_LOG_DIR=str(logs_rep),
                                   HOSTED_SUBCRATE_TARGET_DIR=str(top / f'target-rep-{profile}'))
                    res_rep = subprocess.run(['bash', str(gate)], cwd=root, env=env_rep,
                                             capture_output=True, text=True)
                    self.assertNotEqual(res_rep.returncode, 0)
                    self.assertIn('kernel-coverage::runtime::beta_test', res_rep.stderr)

                    # 4. Tampered baseline evidence (missing runtime_tests, truncated runtime_tests,
                    #    or deleted entire kernel-coverage suite) fails finish closed (even if status
                    #    digest is forged for missing field/suite).
                    original_base_bytes = (logs_rep / 'hosted-baseline.json').read_bytes()
                    original_status_bytes = (logs_rep / inventory.BASELINE_STATUS).read_bytes()
                    state_dir = top / f'state-corrupt-{profile}'
                    state_dir.mkdir(parents=True, exist_ok=True)
                    (state_dir / 'kernel-coverage.inventory.json').write_text(json.dumps({
                        **record(['test_coverage_tests::enforce_minimum_p0_coverage']),
                        'passed': ['test_coverage_tests::enforce_minimum_p0_coverage'],
                        'runtime_tests': ['alpha_test', 'gamma_test'],
                        'kind': 'run_standalone_rust_suite',
                        'args': ['kernel', 'tests/test_coverage.rs'],
                    }))
                    # 4a. Truncating hosted-baseline.json without updating status digest fails on digest mismatch.
                    truncated = json.loads(original_base_bytes.decode('utf-8'))
                    truncated['suites']['kernel-coverage']['runtime_tests'] = ['alpha_test']
                    (logs_rep / 'hosted-baseline.json').write_text(json.dumps(truncated))
                    res_trunc = subprocess.run(
                        [sys.executable, str(gate.parent / 'hosted_test_inventory.py'), 'finish',
                         '--root', str(root), '--target', str(top / f'target-rep-{profile}'),
                         '--logs', str(logs_rep), '--state', str(state_dir),
                         '--profile', profile],
                        cwd=root, env=env_rep, capture_output=True, text=True,
                    )
                    self.assertNotEqual(res_trunc.returncode, 0)
                    self.assertIn('baseline inventory digest mismatch', res_trunc.stderr)
                    # 4b. Even with a re-signed status digest, omitting runtime_tests fails closed.
                    missing_field = json.loads(original_base_bytes.decode('utf-8'))
                    del missing_field['suites']['kernel-coverage']['runtime_tests']
                    mf_bytes = json.dumps(missing_field).encode('utf-8')
                    (logs_rep / 'hosted-baseline.json').write_bytes(mf_bytes)
                    mf_status = json.loads(original_status_bytes.decode('utf-8'))
                    mf_status['baseline_sha256'] = hashlib.sha256(mf_bytes).hexdigest()
                    (logs_rep / inventory.BASELINE_STATUS).write_text(json.dumps(mf_status))
                    res_mf = subprocess.run(
                        [sys.executable, str(gate.parent / 'hosted_test_inventory.py'), 'finish',
                         '--root', str(root), '--target', str(top / f'target-rep-{profile}'),
                         '--logs', str(logs_rep), '--state', str(state_dir),
                         '--profile', profile],
                        cwd=root, env=env_rep, capture_output=True, text=True,
                    )
                    self.assertNotEqual(res_mf.returncode, 0)
                    self.assertIn('baseline missing runtime_tests inventory', res_mf.stderr)
                    # 4c. Even with a re-signed status digest, deleting the entire suite fails closed.
                    deleted_suite = json.loads(original_base_bytes.decode('utf-8'))
                    del deleted_suite['suites']['kernel-coverage']
                    ds_bytes = json.dumps(deleted_suite).encode('utf-8')
                    (logs_rep / 'hosted-baseline.json').write_bytes(ds_bytes)
                    ds_status = json.loads(original_status_bytes.decode('utf-8'))
                    ds_status['baseline_sha256'] = hashlib.sha256(ds_bytes).hexdigest()
                    (logs_rep / inventory.BASELINE_STATUS).write_text(json.dumps(ds_status))
                    res_ds = subprocess.run(
                        [sys.executable, str(gate.parent / 'hosted_test_inventory.py'), 'finish',
                         '--root', str(root), '--target', str(top / f'target-rep-{profile}'),
                         '--logs', str(logs_rep), '--state', str(state_dir),
                         '--profile', profile],
                        cwd=root, env=env_rep, capture_output=True, text=True,
                    )
                    self.assertNotEqual(res_ds.returncode, 0)
                    self.assertIn('baseline suite set differs from baseline declarations', res_ds.stderr)
                finally:
                    git('checkout', '-q', added_sha)

    @unittest.skipUnless(_has_pinned_rustc(), f'rustc {inventory.TOOLCHAIN} required for real kernel/build.rs discovery')
    def test_discover_runtime_tests_runs_real_kernel_build_script(self):
        repo_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            total, names = inventory.discover_runtime_tests(repo_root / 'kernel', tmp_path)
            self.assertGreater(total, 0)
            self.assertEqual(total, len(names))
            self.assertIn('heap_owner_workflow', names)


if __name__ == '__main__':
    unittest.main()
