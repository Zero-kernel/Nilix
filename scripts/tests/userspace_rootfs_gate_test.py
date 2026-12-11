"""Unit tests for the Nilix hybrid userspace FHS rootfs QEMU gate."""
import unittest

from scripts.gates.conformance.userspace_rootfs_gate import evaluate_boot_log


GOOD_LOG = """
[nilix-init] starting (pid=1)
NILIX-INIT-READY
PONG
pid=1
2 service(s)
network\toneshot\texited\tpid=-\texit=0\trestarts=0
heartbeat\tsimple\trunning\tpid=4\texit=-\trestarts=0
HYBRID-INIT-IPC-OK
lo       UP,RUNNING addr=127.0.0.1       netmask=255.0.0.0       mtu=65536
eth0     UP,RUNNING addr=10.0.2.15       netmask=255.255.255.0   mtu=1500
HYBRID-NET-STATUS-OK
HYBRID-DYN-C-OK
MUSL-DYN-HELLO-OK tag=direct host=nilix sys=Zero-OS pid=12
MUSL-DYN-HELLO-OK tag=oci-container host=nilix-oci-demo sys=Zero-OS pid=15
HYBRID-OCI-RUN-OK
HYBRID-USERSPACE-GATE-SCRIPT-OK
NILIX-INIT-SHUTDOWN-OK
Process 1 exited with code 0
"""


class UserspaceRootfsGateTest(unittest.TestCase):
    def test_accepts_complete_hybrid_boot(self):
        ev = evaluate_boot_log(GOOD_LOG)
        self.assertTrue(ev.ok, ev.errors)

    def test_rejects_missing_oci_marker(self):
        broken = GOOD_LOG.replace("HYBRID-OCI-RUN-OK", "")
        ev = evaluate_boot_log(broken)
        self.assertFalse(ev.ok)
        self.assertTrue(any("HYBRID-OCI-RUN-OK" in e for e in ev.errors))

    def test_rejects_kernel_panic(self):
        ev = evaluate_boot_log(GOOD_LOG + "\nKERNEL PANIC: boom\n")
        self.assertFalse(ev.ok)
        self.assertTrue(any("fatal marker" in e for e in ev.errors))

    def test_rejects_nonzero_pid1_exit(self):
        ev = evaluate_boot_log(GOOD_LOG.replace("code 0", "code 1"))
        self.assertFalse(ev.ok)


if __name__ == "__main__":
    unittest.main()
