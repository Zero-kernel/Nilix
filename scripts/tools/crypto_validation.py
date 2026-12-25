#!/usr/bin/env python3
"""Independent SHA-256 oracle and same-build hosted timing evidence.

No network dependencies, no cross-runner regression threshold, no claim of
constant-time proof or guest SIMD/interrupt coverage.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {'status': 'failed', 'algorithm': 'SHA-256', 'compiler_flags': ['--edition=2021', '-O'],
              'host': platform.platform(), 'oracle': 'Python hashlib.sha256', 'cases': 0,
              'scope': 'hosted correctness and timings; no constant-time or guest SIMD claim'}
    try:
        report['rustc'] = subprocess.check_output(['rustc', '-Vv'], text=True)
        cpu = Path('/proc/cpuinfo')
        report['cpuinfo'] = cpu.read_text().split('\n\n')[0] if cpu.exists() else platform.processor()
        with tempfile.TemporaryDirectory(prefix='nilix-crypto-') as tmp:
            tmp = Path(tmp)
            lib = tmp / 'libcrypto.rlib'
            binary = tmp / 'probe'
            for command in [
                ['rustc', '--edition=2021', '-O', '--crate-name', 'crypto', '--crate-type', 'rlib',
                 str(ROOT / 'kernel/crypto/lib.rs'), '-o', str(lib)],
                ['rustc', '--edition=2021', '-O', str(ROOT / 'tools/crypto_validation/probe.rs'),
                 '--extern', f'crypto={lib}', '-o', str(binary)],
            ]:
                subprocess.run(command, check=True, timeout=120)
            rng = random.Random(0x5eed)
            lengths = [0, 1, 16, 55, 56, 63, 64, 65, 119, 120, 127, 128, 129, 4095, 4096, 4097, 16384]
            lengths += [rng.randrange(16385) for _ in range(64)]
            cases = []
            for size in lengths:
                data = bytes(rng.randrange(256) for _ in range(size))
                for chunk in [1, 31, 64, 127, 4096, 32768]:
                    cases.append((f'{chunk} {data.hex()}', hashlib.sha256(data).hexdigest()))
            result = subprocess.run([str(binary)], input='\n'.join(c[0] for c in cases) + '\n',
                                    text=True, capture_output=True, check=True, timeout=120,
                                    env={**os.environ, 'NILIX_CRYPTO_BENCH': '1'})
            if result.stdout.splitlines() != [c[1] for c in cases]:
                raise ValueError('independent SHA-256 differential mismatch or missing result')
            timings = {}
            for line in result.stderr.splitlines():
                if line.startswith('BENCH '):
                    _, size, ns = line.split()
                    if size in timings or int(ns) <= 0:
                        raise ValueError('invalid timing evidence')
                    timings[size] = {'median_ns_per_digest': int(ns), 'samples': 9, 'iterations': 1000}
            if set(timings) != set(map(str, [0, 16, 55, 56, 64, 128, 1024, 16384])):
                raise ValueError('missing timing evidence')
            report.update(status='passed', cases=len(cases), timings=timings)
    finally:
        args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
