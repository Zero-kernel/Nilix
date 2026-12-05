# Drained TCP receive backing retained across close

## Evidence and scope

A hosted reproduction using the production loopback fast-send, receive and close
paths filled and drained a 256 KiB receive window before retaining each closing
TCB. With the 1 MiB hosted SocketPayload budget, committed bytes after successive
rounds were 262160, 524320 and 786480; round 4 returned `SocketError::NoMemory`.
Draining clears the queue length but retains its admitted Vec capacity. Closing
retains the TCB for FIN/ACK/TIME_WAIT processing, so that allocation can outlive
all userspace reads. Receiver scheduling changes the peak retained capacity.

This establishes a resource-retention failure mechanism, not definitive attribution
of the old performance run 47495529254: that run only recorded sender exit 4,
without errno. Existing sender/receiver errno logging remains necessary. Unread
queues, later incoming packets, and send/retransmission buffers are outside this
narrow fix; legitimate aggregate admission failures are not converted to retries.

## Fix

At finalized close (after pre-close userspace operations finish), detach an empty
receive queue's backing under the TCB lock and drop it outside the lock, before
allocating FIN work. Preserve unread data, the transport state, retransmission
state, namespace budget configuration and all admission limits. Live connections
continue reusing receive capacity.

## Regression and replay

- `tcp_loopback_close_releases_receive_backing` sends and checks actual payloads
  over paired production TCBs for 8 rounds. It stages FIN_WAIT2 to isolate timer
  delay without sending packets into the global test stack, keeps the closing
  sockets alive, and asserts zero retained receive capacity after close. Its
  32 KiB window avoids exhausting the shared ledger in parallel test runs.
- Removing only the close fix makes the test fail on round 0: retained capacity
  32768, expected 0. Restoring it passes all 159 hosted net tests.
- The queue test checks partial unread data is preserved, detached ownership
  retains the old allocation until dropped, and the empty queue remains usable.
- After the eight performance metrics, the guest executes 12 additional real
  fork/connect/write/read/close rounds, 512 KiB each. A receiver delay encourages
  window filling; byte patterns validate order/content. This is scheduling stress,
  not a deterministic reproduction of the historical guest failure. The existing
  QEMU timeout bounds hangs. Measurements exclude these extra rounds.
- The host parser requires exactly one matching replay receipt before benchmark
  completion. Missing, malformed or duplicated receipts fail the gate.

Run hosted regressions:

```sh
cargo +nightly-2025-12-08 test -p net --features mm/host_harness \
  --target x86_64-unknown-linux-gnu --lib --locked
python -m unittest scripts.tests.perf_baseline_test
```

Run the actual kernel replay with the existing performance gate:

```sh
make test-perf PERF_BASELINE_ARGS=--measure-only
```

Local validation: 159 hosted network tests and 21 performance parser tests passed;
GCC `-Wall -Wextra -Werror` build and Linux execution produced all eight metrics,
`TCP-REPLAY-OK rounds=12 bytes=6291456`, and benchmark success. Linux execution
validates the workload only; PR CI provides the Nilix guest evidence.
