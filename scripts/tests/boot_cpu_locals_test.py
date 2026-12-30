"""Check BSP and AP initialization calls that compile away when hooks are empty."""
from pathlib import Path
import unittest

from scripts.tests.strict_scope_test import rust_tokens


KERNEL = Path(__file__).resolve().parents[2] / "kernel"


def function_body(path, name):
    """Match nested blocks while ignoring comments, literals and formatting."""
    tokens = [token for token, _ in rust_tokens((KERNEL / path).read_text(encoding="utf-8"))]
    for index, token in enumerate(tokens):
        if token == name and tokens[index - 1] == "fn":
            start = tokens.index("{", index) + 1
            depth = 1
            for end in range(start, len(tokens)):
                if tokens[end] == "{":
                    depth += 1
                elif tokens[end] == "}":
                    depth -= 1
                    if depth == 0:
                        return "".join(tokens[start:end])
    raise AssertionError(f"Missing or unclosed function {name} in {path}")


class BootCpuLocalsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bsp = function_body("src/main.rs", "kernel_main")
        cls.ap = function_body("arch/smp.rs", "ap_rust_entry")

    def test_boot_paths_skip_compatibility_hooks(self):
        for cpu, body in (("BSP", self.bsp), ("AP", self.ap)):
            for hook in ("force_init_irq_cpu_locals", "force_init_usercopy_locals",
                         "force_init_per_cpu_counters", "force_init_current_pid"):
                with self.subTest(cpu=cpu, hook=hook):
                    self.assertEqual(body.count(hook + "("), 0)

    def test_bsp_initializes_scheduler_and_rcu_before_starting_aps(self):
        for hook in ("force_init_resched_locals()", "force_init_rcu_locals()"):
            with self.subTest(hook=hook):
                self.assertEqual(self.bsp.count(hook), 1)
                self.assertLess(self.bsp.index("arch::init_bsp("), self.bsp.index(hook))
                self.assertLess(self.bsp.index(hook), self.bsp.index("arch::start_aps("))

    def test_ap_initializes_scheduler_before_enabling_interrupts(self):
        hook = "force_init_resched_locals()"
        self.assertEqual(self.ap.count(hook), 1)
        self.assertLess(self.ap.index("cpu_local::init_ap("), self.ap.index(hook))
        self.assertLess(self.ap.index(hook), self.ap.index("interrupts::enable()"))

    def test_trace_accounting_keeps_its_gate_without_warming_static_counters(self):
        self.assertLess(self.bsp.index("trace::init()"), self.bsp.index("COUNTERS_READY.store(true,"))
        handler = function_body("src/main.rs", "alloc_error_handler")
        self.assertLess(handler.index("COUNTERS_READY.load("),
                        handler.index("increment_counter(TraceCounter::AllocFailures,1)"))
        self.assertEqual(self.bsp.count("increment_counter(TraceCounter::Custom0,0)"), 0)


if __name__ == "__main__":
    unittest.main()
