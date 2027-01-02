"""Module and function scope regressions for the ABI layout gate."""

import unittest

from scripts.tools import abi_layout_oracle as oracle


class ConstScopeTest(unittest.TestCase):
    def test_reference_and_transitive_lookups_ignore_process_shadow(self):
        texts = {
            "process": "const FXSAVE_SIZE: usize = 832;\nconst SIGINFO_SIZE: usize = 0;",
            "signal_frame": (
                "const FXSAVE_SIZE: usize = 1024;\nconst SIGINFO_SIZE: usize = 128;\n"
                "const FRAME_SIZE: usize = SIGINFO_SIZE + FXSAVE_SIZE;"
            ),
        }
        for name, value in (("FRAME_SIZE", 1152), ("FXSAVE_SIZE", 1024), ("SIGINFO_SIZE", 128)):
            src = oracle.CONST_REFS[name]["src"]
            self.assertEqual(oracle.eval_const(name, texts, {}, src=src), value)
        with self.assertRaisesRegex(oracle.SourceDriftError, "ambiguous"):
            oracle.eval_const("FXSAVE_SIZE", texts, {})

    def test_missing_or_duplicate_dependency_fails_closed(self):
        for decl in ("", "// const N: u64 = 3;", "const N: u64 = 2;\nconst N: u64 = 3;"):
            texts = {"other": "const N: u64 = 1;", "mine": "const A: u64 = N;\n" + decl}
            with self.assertRaises(oracle.SourceDriftError):
                oracle.eval_const("A", texts, {}, src="mine")

    def test_both_local_sigaction_sizes_are_checked(self):
        ref = oracle.CONST_REFS["SIGACTION_BYTES"]
        texts = oracle._read_sources()
        src = ref["src"]
        texts[src] = texts[src].replace("const SIGACTION_BYTES: usize = 32;",
                                        "const SIGACTION_BYTES: usize = 40;", 1)
        with self.assertRaisesRegex(oracle.SourceDriftError, "ambiguous"):
            oracle.eval_const("SIGACTION_BYTES", texts, {}, src=src)
        self.assertEqual([
            oracle.eval_const("SIGACTION_BYTES", texts, {}, src=src, function=fn)
            for fn in ref["functions"]
        ], [40, 32])
