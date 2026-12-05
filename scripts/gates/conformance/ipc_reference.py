#!/usr/bin/env python3
"""Require the shared IPC/signal probe to execute on Linux, not merely exit zero."""
import subprocess
import sys

EXPECTED = ["MUSL-IPC-LIFETIME-OK pipes=64 futex=32 faults=128 blocked=24", "MUSL-SIGNAL-FRAME-OK rounds=16 forged=4"]


def verify(output, status):
    if status != 0 or output.splitlines() != EXPECTED:
        raise RuntimeError("missing, failed, duplicate or reordered Linux IPC/signal evidence")


def main():
    result = subprocess.run([sys.argv[1]], text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=90)
    print(result.stdout, end="")
    verify(result.stdout, result.returncode)


if __name__ == "__main__":
    main()
