"""Drive the actual oracle with a complete single-CPU serial fixture."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

BOOT = Path(__file__).resolve().parents[1] / 'gates/boot'


class Ring3Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.runs = self.root / 'temporary logs'
        self.runs.mkdir()
        boot = self.root / 'scripts/gates/boot'
        ci = self.root / 'scripts/ci'
        boot.mkdir(parents=True)
        ci.mkdir()
        self.gate = boot / 'ring3_mm_oracle.sh'
        shutil.copyfile(BOOT / self.gate.name, self.gate)
        shutil.copy(BOOT / 'shared_final_owner_oracle.py', boot)
        (boot / 'kernel_test.sh').write_text(r'''
set -eu
[[ $KERNEL_TEST_RING3_MM == 1 && $KERNEL_TEST_COMPLETION_PROFILE == ring3 ]]
[[ $KERNEL_TEST_TRACE_DEFAULT == phased && $KERNEL_TEST_KEEP_LOGS == 1 ]]
run=$(mktemp -d "$TMPDIR/kernel.XXXXXXXX")
ser="$run/serial"
mkdir "$ser.inputs"
cp "$FIXTURE" "$ser"
echo 0 > "$ser.qemu.status"
if [[ "$STATUS" == 1 ]]; then echo "  invalid termination evidence"; fi
echo "KERNEL-TEST ARTIFACTS: serial=$ser intlog=$run/int timeoutlog=$run/to counts=$run/counts"
exit "$STATUS"
''')
        (ci / 'qemu_run.sh').write_text('''
verify_gate_termination() { [[ "$TERMINATION" == ok && "$qemu_status" == 0 ]]; }
qemu_trace_policy() { echo phased; }
''')
        (ci / 'qemu_trace.py').write_text('import os, sys\nsys.exit(int(os.environ["TRACE"]))\n')
        # Keep every leg present when testing that mechanical failures dominate.
        program = self.gate.read_text()
        contract = program.split("<<'LEGS'\n", 1)[1].split("\nLEGS", 1)[0]
        lines = ['[PASS] ' + leg for leg in contract.splitlines()]
        lines.extend(re.findall(r'grep -Fq "(\[PASS\] [^"]+on single CPU[^"]*)"', program))
        lines.extend([
            'TD-USERCOPY-1: runtime nofault bindings verified',
            'ST-K2-FINAL-OWNER PASS variant=process iterations=200 mode=sequential',
            'ST-K2-FINAL-OWNER PASS variant=nonlast-thread iterations=200',
            'ST-K2-PRIVATE-ROLLBACK PASS site=mmap cycles=3',
            'ST-K2-PRIVATE-ROLLBACK PASS site=mremap cycles=3',
            'ST-K2-FORCED-BUSY-USERCOPY-IF0',
            'ST-K2-LAST-REGION-RELEASE PASS: refs=0 frames=1 charge=0',
            '[PF ENTRY] err=0x0000000000000006',
            '[PASS] shared-anon cgroup ownership across migration',
            'R192-RES-2 populate site=mmap pages=16387 holds=257 max_pages_per_hold=64 '
            'result=enomem pruned=1 survivors=0 leaked=0',
        ])
        for site in ('brk', 'mmap', 'mprotect', 'mremap'):
            lines.append(f'R192-RES-2 populate site={site} pages=16387 holds=257 max_pages_per_hold=64 '
                         'result=ok pruned=0 survivors=0 leaked=0 starved=1')
        lines.extend([
            'R192-RES-2a mremap relocation pages=128 staged=1 used=1 returned=0 holds=4 '
            'max_pages=64 max_hold_tsc=300 cycles_per_ms=300 max_hold_us~=1000 result=ok',
            '  Results: 90 passed, 0 failed',
            'Process 1 terminated with exit code 0',
        ])
        self.serial = '\n'.join(lines) + '\n'

    def check_gate(self, expected, serial=None, **overrides):
        fixture = self.root / 'fixture'
        fixture.write_text(self.serial if serial is None else serial)
        env = dict(os.environ, TMPDIR=str(self.runs), FIXTURE=str(fixture), KERNEL_TEST_CPUS='1',
                   STATUS='0', TERMINATION='ok', TRACE='0', KEEP_LOGS='0', RING3_MM_MIN_RELOC_PAGES='1')
        env.update(overrides)
        result = subprocess.run(['bash', self.gate], env=env, cwd=self.root, capture_output=True,
                                text=True, timeout=15)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        if expected:
            self.assertNotIn('RING3-MM OK', result.stdout)
        if env['STATUS'] == '1':
            self.assertIn('invalid termination evidence', result.stdout)
        if env['KEEP_LOGS'] == '0':
            self.assertNotIn('KERNEL-TEST ARTIFACTS:', result.stdout)
            self.assertEqual(list(self.runs.iterdir()), [])

    def test_valid_guest_preserves_harness_status_and_cleanup(self):
        for status, expected in [(0, 0), (1, 1), (2, 2), (3, 3), (127, 1)]:
            with self.subTest(status=status):
                self.check_gate(expected, STATUS=str(status))

    def test_rejects_failed_termination_missing_trace_and_late_fatal(self):
        self.check_gate(1, TERMINATION='invalid')
        self.check_gate(1, TRACE='1')
        self.check_gate(2, TRACE='2')
        self.check_gate(1, self.serial + 'KERNEL PANIC\n')

    def test_positive_relocation_and_hold_minima(self):
        for pages, holds in [('0', '0'), ('0', '4'), ('128', '3'), ('1' * 22, '4'), ('08', '4')]:
            with self.subTest(pages=pages, holds=holds):
                self.check_gate(1, self.serial.replace('pages=128', 'pages=' + pages)
                                .replace('holds=4 ', 'holds=' + holds + ' '))
        for floor in ('0', '-1', '129', 'invalid'):
            self.check_gate(1, RING3_MM_MIN_RELOC_PAGES=floor)

    def test_explicit_keep_retains_only_owned_artifacts(self):
        self.check_gate(1, STATUS='1', KEEP_LOGS='1')
        owned, = self.runs.iterdir()
        self.assertTrue((owned / 'boot.log').is_file())
        self.assertEqual(len(list(owned.glob('kernel.*/serial.inputs'))), 1)
