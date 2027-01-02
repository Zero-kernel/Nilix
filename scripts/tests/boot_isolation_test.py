"""Interactive launches, variant publication and blocked hardware gates."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class LaunchTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.tmp = self.root / 'runs'
        self.tmp.mkdir()
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        self.env = dict(os.environ, TMPDIR=str(self.tmp), PATH=f'{self.bin}:{os.environ["PATH"]}',
                        BLOCK_DISK='disk-ext2.img', PERSISTENT_DISK='')
        (self.root / 'scripts/tools').mkdir(parents=True)
        for name in ('esp_run_copy.sh', 'run_qemu.sh'):
            shutil.copy(ROOT / 'scripts/tools' / name, self.root / 'scripts/tools')
        shutil.copy(ROOT / 'Makefile', self.root)
        self.esp = self.root / 'esp'
        (self.esp / 'EFI/BOOT').mkdir(parents=True)
        (self.esp / 'EFI/BOOT/BOOTX64.EFI').write_bytes(b'boot')
        (self.esp / 'kernel.elf').write_bytes(b'kernel')
        (self.esp / 'NvVars').write_bytes(b'old')
        self.seed = self.root / 'disk-ext2.img'
        self.seed.write_text('source')
        self.stub('make', r'''
[[ "$2" == -C && "$3" == "$TMPDIR"/nilix-run.* && "$6" == ensure-ext3-image ]]
printf '+prepared' >> "$3/disk-ext2.img"
exit "${PREP_STATUS:-0}"
''')
        self.stub('vm', r'''
esp=${2#*fat:rw:}
[[ -d "$esp" && ! -e "$esp/NvVars" ]]
[[ $(cat "$esp/kernel.elf") == kernel && $(cat "$esp/EFI/BOOT/BOOTX64.EFI") == boot ]]
printf 'guest' > "$esp/kernel.elf"
if [[ "${3:-}" == -drive ]]; then
    disk=${4#*file=}
    disk=${disk%%,*}
    [[ $(cat "$disk") == *+prepared ]]
    printf '+guest' >> "$disk"
fi
echo "$esp" >> launched
exit "${VM_STATUS:-0}"
''')

    def stub(self, name, body):
        path = self.bin / name
        path.write_text('#!/bin/bash\nset -eu\n' + body)
        path.chmod(0o755)

    def command(self, *args, **env):
        return subprocess.run(args, cwd=self.root, env=dict(self.env, **env),
                              text=True, capture_output=True, timeout=10)

    def launch(self, **env):
        return self.command('bash', 'scripts/tools/run_qemu.sh', 'esp', '--block', 'vm', **env)

    def test_concurrent_esp_copies_are_independent_and_drop_nvvars(self):
        def copy(_):
            result = self.command('sh', 'scripts/tools/esp_run_copy.sh', 'esp')
            self.assertEqual(result.returncode, 0, result.stderr)
            return Path(result.stdout.strip())
        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.map(copy, range(2))
        self.assertNotEqual(first, second)
        self.assertFalse((first / 'NvVars').exists())
        shutil.rmtree(first)
        self.assertEqual((second / 'kernel.elf').read_bytes(), b'kernel')
        self.assertEqual((self.esp / 'NvVars').read_bytes(), b'old')

    def test_copy_or_allocation_failure_never_launches_or_returns_a_path(self):
        for name, body in [('cp', 'exit 7'), ('cp', 'exit 0'), ('mktemp', 'exit 4')]:
            with self.subTest(name=name, body=body):
                self.stub(name, body)
                copy = self.command('sh', 'scripts/tools/esp_run_copy.sh', 'esp')
                self.assertNotEqual(copy.returncode, 0)
                self.assertEqual(copy.stdout, '')
                self.assertNotEqual(self.launch().returncode, 0)
                self.assertFalse((self.root / 'launched').exists())
                self.assertEqual(list(self.tmp.iterdir()), [])
                (self.bin / name).unlink()

    def test_missing_or_empty_payload_is_blocked(self):
        kernel = self.esp / 'kernel.elf'
        kernel.write_bytes(b'')
        self.assertNotEqual(self.launch().returncode, 0)
        kernel.unlink()
        self.assertNotEqual(self.launch().returncode, 0)
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_interactive_targets_prepare_private_disk_and_cleanup(self):
        for target in ('run-blk', 'run-blk-serial', 'run-smp', 'run-smp-debug'):
            with self.subTest(target=target):
                result = self.command(shutil.which('make'), '-o', 'build', target,
                                      'QEMU=vm', 'OVMF_PATH=firmware', 'QEMU_CPU_PROFILE=baseline')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.seed.read_text(), 'source')
                self.assertEqual((self.esp / 'kernel.elf').read_bytes(), b'kernel')
                self.assertEqual(list(self.tmp.iterdir()), [])
        self.assertEqual(len(set((self.root / 'launched').read_text().splitlines())), 4)

    def test_cleanup_on_prep_failure_and_qemu_error(self):
        self.assertEqual(self.launch(PREP_STATUS='6').returncode, 6)
        self.assertFalse((self.root / 'launched').exists())
        self.assertEqual(self.launch(VM_STATUS='7').returncode, 7)
        self.assertEqual(list(self.tmp.iterdir()), [])
        self.assertEqual(self.seed.read_text(), 'source')

    def test_persistence_is_explicit_and_cannot_alias_fixture(self):
        user = self.root / 'my disk'
        user.write_text('mine')
        self.assertEqual(self.launch(BLOCK_DISK=str(user)).returncode, 0)
        self.assertEqual(user.read_text(), 'mine')
        self.assertEqual(self.launch(PERSISTENT_DISK=str(user)).returncode, 0)
        self.assertEqual(user.read_text(), 'mine+prepared+guest')
        alias = self.root / 'alias'
        alias.symlink_to(self.seed)
        self.assertNotEqual(self.launch(PERSISTENT_DISK=str(alias)).returncode, 0)
        self.assertEqual(self.seed.read_text(), 'source')
        self.assertEqual(list(self.tmp.iterdir()), [])


class BuildTests(unittest.TestCase):
    def test_variant_consumers_use_matching_cargo_output_and_esp(self):
        cases = [
            ('run-shell', 'shell', []), ('run-shell-gui', 'shell', []),
            ('run-clone-test', 'clone', []), ('run-syscall-test', 'syscall', []),
            ('test-ring3-mm', 'syscall', []), ('run-musl-test', 'musl', []),
            ('run-syscall-test', 'syscall-focused', ['NILIX_ST_K2_FINAL_OWNER_FOCUSED=1']),
            ('run', 'features-retpoline+ci_fault_diagnostics', ['KERNEL_FEATURES=retpoline,ci_fault_diagnostics']),
        ]
        for target, variant, args in cases:
            with self.subTest(target=target, variant=variant):
                plan = subprocess.check_output(['make', '-n', target, *args], cwd=ROOT, text=True)
                base = 'kernel-target/' + variant
                self.assertIn(base + '/x86_64-unknown-none/release/kernel', plan)
                self.assertIn(base + '/esp/kernel.elf', plan)
                self.assertIn('.sh "' + base + '/esp"', plan)
                self.assertNotIn('"esp/kernel.elf"', plan)
                self.assertNotIn('kernel/src/syscall_test.elf', plan)

    def test_melting_is_always_blocked_without_an_instrumented_workload(self):
        for args in (['bash', 'scripts/gates/performance/melting_test.sh'],
                     ['bash', 'scripts/gates/performance/melting_test.sh', '--non-interactive'],
                     ['make', 'test-melting']):
            result = subprocess.run(args, cwd=ROOT, env=dict(os.environ, VIRTUAL_ENV='fixture'),
                                    stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=3)
            self.assertEqual(result.returncode, 2)
            self.assertIn('BLOCKED', result.stderr)
            self.assertNotIn('PASS', result.stdout)
