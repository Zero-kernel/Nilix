"""KCOV evidence must survive a full post-QEMU scan."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from scripts.ci.gate_log import check_kcov_interrupt_trace

GATE = Path(__file__).resolve().parents[1] / 'gates/qemu/fuzz_runner_test.sh'
VECTOR = '  1: v=20 e=0000 i=0 cpl=0 IP=0008:ffffffff80000100\n'
RESET = 'CPU Reset (CPU 0)\n'
SERIAL = '''[KCOV] Coverage infrastructure initialized
/ nilix# NILIX_KCOV_E2E_BEGIN version=1
NILIX_KCOV_E2E_SEQ name=A iteration=1 ops=2 count=5 popcount=5 hash=0123456789abcdef
NILIX_KCOV_E2E_DISABLED count=5 popcount=5 hash=0123456789abcdef stable=1
NILIX_KCOV_E2E_RESET count=0 popcount=0
NILIX_KCOV_E2E_SEQ name=B iteration=1 ops=2 count=3 popcount=3 hash=9876543210abcdef
NILIX_KCOV_E2E_DIFF value=1
NILIX_KCOV_E2E_SEQ name=A iteration=2 ops=2 count=5 popcount=5 hash=0123456789abcdef
NILIX_KCOV_E2E_REPEAT name=A stable=1
NILIX_KCOV_E2E_FINAL_RESET count=0 popcount=0
NILIX_KCOV_E2E_PASS
'''


class KcovTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        (self.work / 'kernel.elf').write_bytes(b'kernel')
        self.qemu = self.work / 'fake-qemu'
        self.qemu.write_text(r'''#!/bin/bash
set -eu
while [[ $# -gt 0 ]]; do
    case "$1" in
        -D) trace=$2; shift ;;
        -serial) serial=${2#file:}; shift ;;
    esac
    shift
done
printf '%s' "$TRACE" > "$trace"
case "$MODE" in
    missing) rm "$trace" ;;
    unreadable) chmod 000 "$trace" ;;
esac
printf '%s' "$SERIAL" > "$serial"
exec sleep 12
''')
        self.qemu.chmod(0o755)
        grep = self.work / 'grep'
        grep.write_text(r'''#!/bin/bash
if [[ $MODE == live-error && $1 == -aq ]]; then exit 2; fi
if [[ $MODE == bad-count && $1 == -ac ]]; then echo nonsense; exit 0; fi
if [[ $MODE == grep-error && $1 == -a ]]; then exit 2; fi
exec "$REAL_GREP" "$@"
''')
        grep.chmod(0o755)

    def run_gate(self, expected, trace=RESET * 2 + VECTOR, serial=SERIAL, mode='normal'):
        env = dict(os.environ, PATH=f'{self.work}:{os.environ["PATH"]}', REAL_GREP=shutil.which('grep'),
                   TMPDIR=str(self.work), OVMF_PATH=str(self.qemu), QEMU=str(self.qemu), MODE=mode,
                   KERNEL_TEST_TIMEOUT='5', KCOV_KEEP_LOGS='0', TRACE=trace, SERIAL=serial)
        result = subprocess.run(['bash', GATE, self.work], env=env, text=True,
                                capture_output=True, timeout=10)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        self.assertNotIn('integer expression expected', result.stderr)
        self.assertEqual('KCOV-E2E PASS:' in result.stdout, expected == 0)
        self.assertFalse(list(self.work.glob('tmp.*')))

    def test_exact_serial_and_startup_resets(self):
        self.run_gate(0, serial=SERIAL.replace('\n', '\r\n'))

    def test_file_and_scan_failures_dominate_guest_success(self):
        for mode in ('missing', 'unreadable', 'bad-count', 'grep-error', 'live-error'):
            with self.subTest(mode=mode):
                self.run_gate(1, mode=mode)
        self.run_gate(1, trace='')
        self.run_gate(1, trace=VECTOR.rstrip())
        self.run_gate(1, trace=VECTOR + RESET)
        self.run_gate(1, trace=VECTOR + VECTOR.replace('v=20', 'v=0d'))

    def test_missing_duplicate_and_oversized_counts_fail(self):
        self.run_gate(1, serial=SERIAL.replace('NILIX_KCOV_E2E_DIFF value=1\n', ''))
        self.run_gate(1, serial=SERIAL + 'NILIX_KCOV_E2E_PASS\n')
        self.run_gate(1, serial=SERIAL.replace('count=5', 'count=' + '9' * 30))

    def test_shared_exception_classes_and_bounded_reset_window(self):
        path = self.work / 'trace'
        for trace in (RESET, RESET * 3 + VECTOR, RESET.replace('CPU 0', 'CPU 1') + VECTOR,
                      VECTOR + 'cpu_reset\n', VECTOR + 'Triple fault\n',
                      VECTOR + 'v=0e e=0011\n', VECTOR + 'truncated', VECTOR + '\x00\n',
                      *(VECTOR.replace('v=20', 'v=' + v) for v in ['06', '08', '0d', '0e'])):
            with self.subTest(trace=trace):
                path.write_text(trace)
                with self.assertRaises(ValueError):
                    check_kcov_interrupt_trace(path)
        path.write_text(RESET + VECTOR.replace('cpl=0', 'cpl=3').replace('v=20', 'v=0e'))
        check_kcov_interrupt_trace(path)
