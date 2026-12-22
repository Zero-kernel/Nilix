"""Keep the baseline QEMU CPU model consistent and check the full v3 profile.

The v3 model extends the baseline, so both exercise the same Nilix CPU features.
The PR CI runtime group's two other boots add RDPID (with MOVBE, which QEMU 8.2's
TCG needs before it decodes RDPID) and remove RDTSCP.
"""
import os
from pathlib import Path
import re
import shlex
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]
STANDARD = 'qemu64,+smep,+smap,+umip,+rdrand,+rdtscp'
V3_FILE = 'scripts/ci/qemu-x86-64-v3.cpu'
# TCG needs XSAVEOPT alongside XSAVE to enable CR4.OSXSAVE (QEMU #4750).
V3 = STANDARD + ',+sse3,+ssse3,+sse4.1,+sse4.2,+popcnt,+cx16,+lahf-lm' \
                ',+xsave,+xsaveopt,+avx,+avx2,+bmi1,+bmi2,+f16c,+fma,+abm,+movbe'
MODEL = re.compile(r'qemu64(?:,[+-][a-z0-9_.]+(?:-[a-z0-9_.]+)*)+')

# Each launcher that names the model, and how many times.
LAUNCHERS = {
    '.github/ISSUE_TEMPLATE/bug_report.yml': 1,
    '.github/workflows/release-iso.yml': 2,
    'Makefile': 1,
    'scripts/gates/boot/boot_check.sh': 1,
    'scripts/gates/boot/boot_rollback_gate.py': 1,
    'scripts/gates/boot/extended_smp_test.sh': 1,
    'scripts/gates/boot/kernel_rolling_gate.py': 1,
    'scripts/gates/boot/kernel_test.sh': 1,
    'scripts/gates/boot/musl_check.sh': 1,
    'scripts/gates/boot/phase3_runtime_check.sh': 1,
    'scripts/gates/boot/smp_test.sh': 1,
    'scripts/gates/boot/smp_test_4core.sh': 1,
    'scripts/gates/conformance/busybox_gate.py': 1,
    'scripts/gates/conformance/conformance_gate.py': 1,
    'scripts/gates/conformance/dynamic_gate.py': 1,
    'scripts/gates/conformance/gcc_gate.py': 1,
    'scripts/gates/conformance/iso_cdrom_gate.py': 1,
    'scripts/gates/conformance/iso_install_gate.py': 1,
    'scripts/gates/conformance/iso_live_gate.py': 1,
    'scripts/gates/conformance/nginx_gate.py': 1,
    'scripts/gates/conformance/oci_container_gate.py': 1,
    'scripts/gates/conformance/tcc_gate.py': 1,
    'scripts/gates/conformance/userspace_rootfs_gate.py': 1,
    'scripts/gates/performance/perf_baseline.py': 1,
    'scripts/gates/qemu/fuzz_runner_test.sh': 1,
    'scripts/gates/qemu/iommu_device_probe.py': 1,
    'scripts/gates/qemu/iommu_failure_probe.py': 1,
    'scripts/gates/qemu/iommu_q35_check.sh': 1,
    'scripts/gates/qemu/mitigation_check.py': 1,
    'scripts/gates/qemu/shared_fault_reentry_probe.py': 1,
    'scripts/gates/qemu/trace_phase_probe.py': 1,
    'scripts/gates/stress/stress_test.sh': 1,
    'scripts/iso/build_release_images.py': 1,
    'scripts/iso/smoke_boot_release_iso.py': 1,
}

# Models other than the standard one, where they are deliberate.
OTHER_MODELS = {
    V3_FILE: {V3},
    'userspace/nilix-syz-fuzzer/src/executor.rs': {V3},
    # The runtime group's RDPID and LAPIC-path boots. The RDPID boot also needs
    # +movbe: QEMU 8.2's TCG tests MOVBE's CPUID bit before it decodes RDPID.
    'scripts/ci/entrypoint.sh': {STANDARD + ',+rdpid,+movbe', STANDARD.replace('+rdtscp', '-rdtscp')},
    'scripts/tests/ci_entry_test.py': set(),
    # A unit test of the probe's command line, with a model of its own.
    'scripts/tests/mitigation_check_test.py': {'qemu64,+smep,+smap'},
}

SEARCHED = ('Makefile', '.github', 'scripts', 'userspace/nilix-syz-fuzzer/src')


def models_in(path):
    return MODEL.findall((ROOT / path).read_text(encoding='utf-8'))


def searched_files():
    for entry in SEARCHED:
        base = ROOT / entry
        paths = [base] if base.is_file() else sorted(p for p in base.rglob('*') if p.is_file())
        for path in paths:
            try:
                text = path.read_text(encoding='utf-8')
            except (UnicodeDecodeError, OSError):
                continue
            if 'qemu64' in text:
                yield path.relative_to(ROOT).as_posix()


class CpuModelTest(unittest.TestCase):
    def test_interactive_cpu_selection(self):
        env = os.environ.copy()
        env.pop('QEMU_CPU_PROFILE', None)
        for profile, expected in ((None, V3 + ',enforce'), ('x86-64-v3', V3 + ',enforce'),
                                  ('baseline', STANDARD), ('unknown', None)):
            with self.subTest(profile=profile):
                args = ['make', '-n', '-o', 'build', 'run']
                if profile:
                    args.append(f'QEMU_CPU_PROFILE={profile}')
                result = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True)
                if expected is None:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('QEMU_CPU_PROFILE', result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    command = shlex.split(result.stdout)
                    self.assertEqual(command[command.index('-cpu') + 1], expected)

    def test_v3_is_complete_and_cannot_silently_drop_features(self):
        self.assertEqual((ROOT / V3_FILE).read_text().strip(), V3 + ',enforce')

    def test_syz_executor_matches_v3_and_baseline_profiles(self):
        path = 'userspace/nilix-syz-fuzzer/src/executor.rs'
        text = (ROOT / path).read_text(encoding='utf-8')
        self.assertEqual(models_in(path), [STANDARD, V3])
        self.assertIn(f'"{V3},enforce"', text)

    def test_every_launcher_uses_the_standard_model(self):
        for path, count in LAUNCHERS.items():
            with self.subTest(path=path):
                self.assertEqual(models_in(path), [STANDARD] * count)

    def test_no_other_file_names_another_model(self):
        for path in searched_files():
            if path == 'scripts/tests/cpu_model_test.py':
                continue
            with self.subTest(path=path):
                allowed = {STANDARD} | OTHER_MODELS.get(path, set())
                found = set(models_in(path))
                self.assertLessEqual(found, allowed)
                if path not in LAUNCHERS and path not in OTHER_MODELS:
                    self.assertEqual(found, set(), 'a new launcher must be listed in LAUNCHERS')

    def test_the_runtime_group_boots_rdpid_and_the_lapic_path(self):
        self.assertEqual(set(models_in('scripts/ci/entrypoint.sh')),
                         OTHER_MODELS['scripts/ci/entrypoint.sh'])


if __name__ == '__main__':
    unittest.main()
