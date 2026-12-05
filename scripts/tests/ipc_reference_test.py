import unittest
from scripts.gates.conformance.ipc_reference import EXPECTED, verify


class IpcReferenceTests(unittest.TestCase):
    def test_complete(self):
        verify("\n".join(EXPECTED) + "\n", 0)

    def test_zero_exit_is_not_enough(self):
        for lines in [[], EXPECTED[:1], EXPECTED[::-1], EXPECTED * 2,
                      EXPECTED + ["MUSL-IPC-LIFETIME-FAIL stage=injected"],
                      [EXPECTED[0] + " altered", EXPECTED[1]]]:
            with self.subTest(lines=lines), self.assertRaises(RuntimeError):
                verify("\n".join(lines) + "\n", 0)

    def test_failure_overrides_markers(self):
        with self.assertRaises(RuntimeError):
            verify("\n".join(EXPECTED) + "\n", 1)
