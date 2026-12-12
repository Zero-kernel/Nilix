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
--- heartbeat-before-stop ---
running
name: heartbeat
description: Lightweight supervised heartbeat daemon demonstrating nilix-init lifecycle
type: simple
state: running
pid: 4
--- heartbeat-after-stop ---
stopped
name: heartbeat
description: Lightweight supervised heartbeat daemon demonstrating nilix-init lifecycle
type: simple
state: stopped
pid: -
--- heartbeat-after-start ---
running
name: heartbeat
description: Lightweight supervised heartbeat daemon demonstrating nilix-init lifecycle
type: simple
state: running
pid: 9
HYBRID-INIT-IPC-OK
lo       UP,RUNNING addr=127.0.0.1       netmask=255.0.0.0       mtu=65536
eth0     UP,RUNNING addr=10.0.2.15       netmask=255.255.255.0   mtu=1500
HYBRID-NET-STATUS-OK
REDIRECTED: MUSL-DYN-HELLO-OK tag=hybrid-rootfs host=nilix sys=Zero-OS cgroup=/ pid=11
HYBRID-DYN-C-OK
PIPED: MUSL-DYN-HELLO-OK tag=pipe-check host=nilix sys=Zero-OS cgroup=/ pid=12
MUSL-DYN-HELLO-OK tag=direct host=nilix sys=Zero-OS cgroup=/ pid=13
[nilix-run] cgroup_host_view=/nilix-oci-demo pid=15
MUSL-DYN-HELLO-OK tag=oci-container host=nilix-oci-demo sys=Zero-OS cgroup=/ pid=15
HYBRID-OCI-RUN-OK
HYBRID-USERSPACE-GATE-SCRIPT-OK
NILIX-INIT-SHUTDOWN-OK
Process 1 terminated with exit code 0
CI-EXIT pid=1 code=0 stage=teardown-complete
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

    def test_rejects_missing_teardown_complete_marker(self):
        broken = GOOD_LOG.replace("CI-EXIT pid=1 code=0 stage=teardown-complete", "")
        ev = evaluate_boot_log(broken)
        self.assertFalse(ev.ok)
        self.assertTrue(any("teardown-complete" in e for e in ev.errors))

    def test_rejects_unavailable_eth0(self):
        broken = GOOD_LOG.replace(
            "eth0     UP,RUNNING addr=10.0.2.15       netmask=255.255.255.0   mtu=1500",
            "eth0     UNAVAILABLE (No such device)",
        )
        ev = evaluate_boot_log(broken)
        self.assertFalse(ev.ok)
        self.assertTrue(any("eth0" in e for e in ev.errors))

    def test_rejects_missing_lo_up_status(self):
        broken = GOOD_LOG.replace(
            "lo       UP,RUNNING addr=127.0.0.1       netmask=255.0.0.0       mtu=65536",
            "lo       DOWN addr=-",
        )
        ev = evaluate_boot_log(broken)
        self.assertFalse(ev.ok)
        self.assertTrue(any("lo UP,RUNNING" in e for e in ev.errors))

    def test_rejects_missing_oci_cgroup_membership(self):
        broken_host = GOOD_LOG.replace("[nilix-run] cgroup_host_view=/nilix-oci-demo pid=15", "")
        ev_host = evaluate_boot_log(broken_host)
        self.assertFalse(ev_host.ok)
        self.assertTrue(any("host-view" in e for e in ev_host.errors))

        broken_ctr = GOOD_LOG.replace("tag=oci-container host=nilix-oci-demo sys=Zero-OS cgroup=/ ", "tag=oci-container host=nilix-oci-demo sys=Zero-OS cgroup=/nilix-oci-demo ")
        ev_ctr = evaluate_boot_log(broken_ctr)
        self.assertFalse(ev_ctr.ok)
        self.assertTrue(any("container-view" in e for e in ev_ctr.errors))

    def test_rejects_kernel_panic(self):
        ev = evaluate_boot_log(GOOD_LOG + "\nKERNEL PANIC: boom\n")
        self.assertFalse(ev.ok)
        self.assertTrue(any("fatal marker" in e for e in ev.errors))

    def test_rejects_nonzero_pid1_exit(self):
        ev = evaluate_boot_log(GOOD_LOG.replace("exit code 0", "exit code 1"))
        self.assertFalse(ev.ok)

    def test_rejects_missing_redirected_probe_output(self):
        broken = GOOD_LOG.replace("REDIRECTED: MUSL-DYN-HELLO-OK tag=hybrid-rootfs", "REDIRECTED: ")
        ev = evaluate_boot_log(broken)
        self.assertFalse(ev.ok)
        self.assertTrue(any("hybrid-rootfs" in e for e in ev.errors))

    def test_rejects_missing_piped_probe_output(self):
        broken = GOOD_LOG.replace("PIPED: MUSL-DYN-HELLO-OK tag=pipe-check", "PIPED: ")
        ev = evaluate_boot_log(broken)
        self.assertFalse(ev.ok)
        self.assertTrue(any("pipe-check" in e for e in ev.errors))

    def test_rejects_failed_or_missing_heartbeat_restart_transitions(self):
        desc = "description: Lightweight supervised heartbeat daemon demonstrating nilix-init lifecycle"
        # Missing stopped observation after stop must fail.
        no_stop = GOOD_LOG.replace(
            f"--- heartbeat-after-stop ---\nstopped\nname: heartbeat\n{desc}\ntype: simple\nstate: stopped\npid: -",
            f"--- heartbeat-after-stop ---\nrunning\nname: heartbeat\n{desc}\ntype: simple\nstate: running\npid: 4",
        )
        ev1 = evaluate_boot_log(no_stop)
        self.assertFalse(ev1.ok)
        self.assertTrue(any("stopped heartbeat" in e for e in ev1.errors))

        # Replacement exiting immediately (state=failed) must fail.
        failed_restart = GOOD_LOG.replace(
            f"--- heartbeat-after-start ---\nrunning\nname: heartbeat\n{desc}\ntype: simple\nstate: running\npid: 9",
            f"--- heartbeat-after-start ---\nfailed\nname: heartbeat\n{desc}\ntype: simple\nstate: failed\npid: -",
        )
        ev2 = evaluate_boot_log(failed_restart)
        self.assertFalse(ev2.ok)
        self.assertTrue(any("running heartbeat status after start" in e for e in ev2.errors))

        # Unchanged PID after stop+start must fail.
        same_pid = GOOD_LOG.replace(
            f"--- heartbeat-after-start ---\nrunning\nname: heartbeat\n{desc}\ntype: simple\nstate: running\npid: 9",
            f"--- heartbeat-after-start ---\nrunning\nname: heartbeat\n{desc}\ntype: simple\nstate: running\npid: 4",
        )
        ev3 = evaluate_boot_log(same_pid)
        self.assertFalse(ev3.ok)
        self.assertTrue(any("replacement PID" in e for e in ev3.errors))

    def test_selfhost_profile_markers(self):
        tcc_extra = (
            "\nbusybox-FOUND-42\nBUSYBOX-CLI-OK\n"
            "SELFHOST-C-OK mode=tcc-dyn sum=100 pid=19 sys=Zero-OS\n"
            "SELFHOST-C-OK mode=tcc-run sum=100 pid=20 sys=Zero-OS\n"
            "MAKE-C-OK fib10=55\nSELFHOST-TCC-SUITE-OK\n"
        )
        gcc_extra = (
            "GCC-SELFHOST-OK mode=gcc-O2-dyn fact10=3628800 pid=26 sys=Zero-OS\n"
            "GCC-SELFHOST-OK mode=gcc-O2-static fact10=3628800 pid=32 sys=Zero-OS\n"
            "GCC-MAKE-AR-OK sq12=144\nSELFHOST-GCC-SUITE-OK\n"
        )
        rust_extra = (
            "RUSTC-SELFHOST-OK sum_sq=55 pid=40\n"
            "CARGO-SELFHOST-OK sum10=55 pid=50\n"
            "SELFHOST-RUST-SUITE-OK\n"
        )
        self.assertFalse(evaluate_boot_log(GOOD_LOG, profile="tcc").ok)
        self.assertTrue(evaluate_boot_log(GOOD_LOG + tcc_extra, profile="tcc").ok)
        self.assertFalse(evaluate_boot_log(GOOD_LOG + tcc_extra, profile="gcc").ok)
        self.assertTrue(evaluate_boot_log(GOOD_LOG + tcc_extra + gcc_extra, profile="gcc").ok)
        self.assertFalse(evaluate_boot_log(GOOD_LOG + tcc_extra + gcc_extra, profile="rust").ok)
        self.assertTrue(
            evaluate_boot_log(GOOD_LOG + tcc_extra + gcc_extra + rust_extra, profile="rust").ok
        )


if __name__ == "__main__":
    unittest.main()
