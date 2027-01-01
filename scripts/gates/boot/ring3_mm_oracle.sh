#!/bin/bash
# Ring-3 memory-management oracle gate.
#
# Boots the `syscall_test` guest (built by `make build-syscall-test`) and checks
# the Ring-3 verdict: every expected [PASS] line is present, `Results: N passed,
# 0 failed`, and PID 1 exits 0.
#
# This workload deliberately faults user guard pages. The harness admits
# only those user-mode records and retains all mechanical, input-integrity,
# termination, kernel-fault and interrupt checks. The guest verdict below
# independently requires the intended outcomes of the MM legs.
#
# Exit: 0 = oracle passed, 1 = failed, 2 = blocked, 3 = qualified (migration skipped).
#
# The R192-RES-2a large-memory lane runs this gate as
# `KERNEL_TEST_MEM=3G RING3_MM_MIN_RELOC_PAGES=131072 make test-ring3-mm`, so the
# guest's large relocation must move at least 512 MiB (section 7).
set -u

ROOT="$(dirname "$(dirname "$(dirname "$(dirname "$(realpath "${BASH_SOURCE[0]:-$0}")")")")")"
ESP="${1:-$ROOT/kernel-target/syscall/esp}"
case "$ESP" in /*) ;; *) ESP="$ROOT/$ESP" ;; esac

# Terminal fault outcomes only. Deliberately omits `[PF ENTRY]`; see above.
FATAL='KERNEL PANIC|panicked at|PANIC:|\[(PAGE FAULT|DOUBLE FAULT|GPF|#UD|FATAL)\]|triple fault'

# Only the outer caller decides whether to retain this run. Nested inputs
# and receipts are all under a directory we own, including on early exits.
artifact_dir=$(mktemp -d "${TMPDIR:-/tmp}/nilix-syscall.XXXXXXXX") || exit 2
[[ -n "$artifact_dir" && -d "$artifact_dir" ]] || exit 2
keep_logs="${KEEP_LOGS:-${KERNEL_TEST_KEEP_LOGS:-0}}"
cleanup() {
    if [[ "$keep_logs" == 1 ]]; then
        echo "RING3-MM ARTIFACTS: $artifact_dir"
    else
        rm -rf -- "$artifact_dir"
    fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
BOOT_LOG="$artifact_dir/boot.log"
export TMPDIR="$artifact_dir"

# The MM gate uses phased tracing. A full-trace override remains valid.
KERNEL_TEST_RING3_MM=1 \
KERNEL_TEST_TRACE_DEFAULT=phased KERNEL_TEST_COMPLETION_PROFILE=ring3 KERNEL_TEST_KEEP_LOGS=1 \
    bash "$ROOT/scripts/gates/boot/kernel_test.sh" "$ESP" > "$BOOT_LOG" 2>&1
boot_status=$?
# Print the harness verdict and its specific reasons before cleaning up.
sed -e '/^--- serial tail ---/,$d' -e '/^KERNEL-TEST ARTIFACTS:/d' \
    -e 's/^/  boot-harness: /' "$BOOT_LOG"
serial="$(sed -n 's/^KERNEL-TEST ARTIFACTS: serial=\(.*\) intlog=.*/\1/p' "$BOOT_LOG" | tail -1)"
case "$boot_status" in
    0|3) ;;
    2) echo "RING3-MM BLOCKED: boot harness incomplete"; exit 2 ;;
    *)
        if [[ "$serial" == "$artifact_dir/"* && -s "$serial" ]]; then
            grep -aE '^\[FAIL\]|^  Results:' "$serial" | tail -20
        fi
        echo "RING3-MM FAIL: boot harness failed (status $boot_status)"
        exit 1 ;;
esac

if [[ "$serial" != "$artifact_dir/"* || ! -s "$serial" ]]; then
    echo "RING3-MM BLOCKED: boot harness did not report a serial artifact"
    exit 2
fi

fail=0
report_fail() {
    echo "RING3-MM FAIL: $1"
    fail=1
}

# Bind the supervisor and trace receipts to the serial evidence being checked.
# shellcheck source=scripts/ci/qemu_run.sh
source "$ROOT/scripts/ci/qemu_run.sh"
ser="$serial"
timeoutlog="$(sed -n 's/.* timeoutlog=\(.*\) counts=.*/\1/p' "$BOOT_LOG" | tail -1)"
qemu_status="$(cat "$ser.qemu.status" 2>/dev/null || echo 125)"
if ! verify_gate_termination; then
    report_fail "missing or invalid QEMU termination evidence"
fi
trace_policy="$(qemu_trace_policy phased)" || exit 2
python3 "$ROOT/scripts/ci/qemu_trace.py" verify --policy "$trace_policy" --default phased \
    --receipt "$ser.trace.json" --serial "$ser" | sed 's/^/  /'
trace_status=${PIPESTATUS[0]}
if [ "$trace_status" -ne 0 ] && [ "$trace_status" -ne 2 ]; then
    report_fail "interrupt-trace receipt does not match the serial log"
fi

# 1. No terminal fault outcome anywhere in the serial.
if grep -Eq "$FATAL" "$serial"; then
    report_fail "terminal fault marker in serial"
fi

if [[ -n "${KERNEL_TEST_DISK:-}" ]] && ! grep -Fq '[PASS] EXT2-MUT namespace, open unlink and concurrent truncate' "$serial"; then
    report_fail "missing Ext2 namespace/concurrent-truncate syscall leg"
fi

# 2. Every leg printed its PASS line. The list is the contract: a leg that stops
#    running (or is renamed) must fail the gate rather than silently disappear.
while IFS= read -r leg; do
    [ -z "$leg" ] && continue
    if ! grep -Fq "[PASS] $leg" "$serial"; then
        report_fail "missing oracle leg: $leg"
    fi
done <<'LEGS'
R192 identity map: user address spaces carry none; the low 4 GiB faults, maps and grows like free memory; user buffers still copy
mremap grow-in-place + shrink
mremap MREMAP_MAYMOVE relocation
mremap fail-closed shape matrix
mremap on a PROT_NONE reservation
mremap charge symmetry
MAP_SHARED|MAP_ANONYMOUS fork visibility + mremap boundary
shared-anon cross-page usercopy first touch
shared-anon PTE-only preflight accepts lazy buffer
lazy shared buffers pass the getrandom, pipe2, fstat, rt_sigprocmask and futex preflights; read-only, PROT_NONE and unmapped buffers stay EFAULT
the syscall preflight maps frames a fork child filled and keeps the words in front of the buffers
shared-anon adjacent private PT lifetime
waitid argument contract, WNOWAIT survival, EFAULT-before-reap, P_ALL
durability syscalls decide by descriptor kind and validate ranges
root-init adopts an orphaned grandchild and can reap it
selective wait reaps only its target across sibling and nested zombies
fork refused by pids.max leaves no child, task charge or reapable zombie
user stack guard page faults while the lazy region above it grows
CLONE_CHILD_CLEARTID clears a .bss tid word at exit
tkill and tgkill reach exactly the named task
a spinner killed at a timer interrupt is reaped while another spinner runs
thread groups share identity and files, exit as one and are reaped once
a group whose leader exited is reported when its last thread exits beside a spinner
exec from a thread group ends the other members: from the leader, and from a non-leader while the leader waits, spins or sleeps
a thread group shares its children: any thread waits for them and a dying thread hands them on
procfs lists group leaders and /proc/<pid>/task members with Tgid and Threads
futex requeue moves a sleeping sibling and bitset ops keep the Linux contract
futex WAKE_OP, requeue, partial bitsets and CLONE_VM keys match Linux
futex PI: user-space CAS fast path, kernel take-over and EDEADLK/EPERM/ESRCH contracts
futex PI: UNLOCK_PI hands the lock to the oldest waiter as tid|FUTEX_WAITERS; TRYLOCK_PI is EAGAIN while it is held
futex PI: a dead robust owner leaves OWNER_DIED and its waiter inherits the lock
futex PI: CMP_REQUEUE_PI wakes one waiter as owner and requeues one that is later handed the lock
futex PI: LOCK_PI and UNLOCK_PI update a copy-on-write word after a fork
futex PI: a handler signal does not end LOCK_PI, which returns 0 owning the lock
futex PI: a dead non-robust owner hands the lock to its waiter with OWNER_DIED
futex PI: a word naming a task of another address space is EPERM for LOCK_PI and CMP_REQUEUE_PI; a CLONE_VM owner still attaches
/proc/schedstat reports per-CPU switches and migrations and the RCU backlog
LSM denial and missing-subject arms fail closed at exec, kill, get_robust_list, mmap, mprotect and fstat
mmap: an unusable hint is placed elsewhere, MAP_FIXED_NOREPLACE maps exactly or refuses without replacing, MAP_FIXED replaces safely
R192-RES-2: 64 MiB brk, mmap, mprotect and mremap populate in bounded holds; an injected failure rolls back to the baseline charge
mremap relocation keeps the moved frames: relocated data survives a 32 MiB allocation
mremap relocation of the largest mapping that fits moves every page in one hold, its page tables staged before it
KPTI: ring 3 uses mappings in fresh 512 GiB slots made by mmap, mprotect and a shared first touch; the kernel and a fork child see them
heap quotas: oversized read refused, local isolation survives, fork shares the UID ceiling
brk COW shrink flushes retained leaves before returning
shared-anon final release and non-last-thread accounting return exactly every round
private rollback beside a shared-fault page table: exact ENOMEM and memory.current
console input belongs exclusively to the configured owner
futex bucket TOCTOU: concurrent wait/wake/requeue across rotating words loses no wakeups
pipe read wakes with EINTR on SIGUSR1 delivery and remains usable afterward
signal delivery interrupts blocked nanosleep and futex_wait with EINTR and runs handler
namespace teardown storm: unshare CLONE_NEWPID init SIGKILL cascades to stopped and running members across waves
brk VA reservation TOCTOU: concurrent CLONE_VM brk and MAP_FIXED_NOREPLACE never overlap
context switch RIP/RFLAGS: concurrent threads preserve Ring-3 CS/SS, callee registers and flags across yields and preemptions
TLS isolation: concurrent threads preserve distinct FS_BASE and GS_BASE across context switches
syscall_active isolation: interleaved blocking syscalls on one CPU never leak EBUSY
FPU IRQ isolation: concurrent SSE XMM0-XMM7 state stays bit-exact across timer preemptions
N2.8 loopback UDP/TCP echo, getsockname/getpeername, and RST/SO_ERROR
N2.8 setsockopt/getsockopt round-trip, bounds, and negative checks
N2.8 sendmsg/recvmsg scatter-gather, MSG_TRUNC, UDP control errors, and multi-iovec readv
N2.5 pgid/sid, controlling terminal ioctls, kill(-pgid), wait4/waitid stop & continue
N2.1 >256 KiB exec image, >1 MiB PT_LOAD segment, and 1024 fd ceiling
N2.4 set*id, supplementary groups, capget/capset, and privilege drop
N2.7 /dev/urandom, /dev/tty, /proc/mounts, getrusage, times, sysinfo, priority, and getcpu
N2.3 dirfd/*at family, fchdir, truncate, setattr/chmod/chown/utimensat, hard links, statx, statfs, and FIFOs
N3.2a MAP_FIXED replacement, madvise(MADV_DONTNEED), and mlock/mlockall
N3.2b MAP_PRIVATE file-backed mmap, tail-zeroing, CoW isolation, MAP_FIXED overlay, and SIGBUS
N3.2c MAP_SHARED file mmap, msync(2), fork visibility, and Page Cache coherence
N3.3 ET_DYN PIE, PT_INTERP handoff, AT_BASE/AT_ENTRY/AT_PHDR, and ELF RELRO mprotect
N3.4 userspace ASLR (stack/PIE/PT_INTERP/vDSO/mmap) and vDSO (clock_gettime/gettimeofday/time/getcpu)
N3.5 XSAVE/XSAVEOPT state, AT_HWCAP, and signal fpstate sanitization
N3.6 voluntary kernel preemption (cond_resched) and bounded-chunk MM loops
N4.1 AF_UNIX (stream/dgram/seqpacket, pathname & abstract), socketpair, SO_PEERCRED, and SCM_RIGHTS
N4.2 unified wait-key, epoll* (LT/ET/ONESHOT/RDHUP/EXCLUSIVE/nested), and event-driven poll/select
N4.3 eventfd/eventfd2, timerfd_*, and signalfd/signalfd4 with unified WaitKey + epoll/poll
N4.4 memfd_create+seals, membarrier, rseq, and clone3
N4.5 interface config ioctls, route table, higher net budgets, and AF_INET6/dual-stack
LEGS

# 3. No leg reported a failure, and the suite ran to completion.
if [ "$(grep -cFx 'TD-USERCOPY-1: runtime nofault bindings verified' "$serial" || true)" -ne 1 ]; then
    report_fail "missing or duplicate runtime no-fault binding check"
fi
if [ "${KERNEL_TEST_CPUS:-1}" -gt 1 ]; then
    if ! grep -Fq "[PASS] COW replacement keeps a sibling's cold read present and the fork child's frame private" "$serial"; then
        report_fail "missing deterministic shared-COW sibling read oracle"
    fi
    if grep -Fq '[SKIP] COW sibling cold read:' "$serial"; then
        report_fail "shared-COW sibling read oracle skipped on SMP"
    fi
    if ! grep -Fq "[PASS] rapid signal delivery during cross-CPU task migration preserves registers and handler state" "$serial"; then
        report_fail "missing cross-CPU rapid signal migration oracle"
    fi
    if grep -Fq '[SKIP] rapid signal migration:' "$serial"; then
        report_fail "cross-CPU rapid signal migration oracle skipped on SMP"
    fi
    if ! grep -Fq "[PASS] CPU affinity enforcement: sched_setaffinity pins execution strictly to each online CPU and rejects invalid masks" "$serial"; then
        report_fail "missing SMP CPU affinity enforcement oracle"
    fi
    if ! grep -Fq "[PASS] process migration safety: forced cross-CPU hops preserve per-CPU state, FS/GS TLS and PID identity" "$serial"; then
        report_fail "missing SMP process migration safety oracle"
    fi
    if ! grep -Fq "[PASS] scheduler load balancing: unpinned runnable workers distribute across multiple online CPUs" "$serial"; then
        report_fail "missing SMP scheduler load balancing oracle"
    fi
    if ! grep -Fq "[PASS] SMP work stealing safety: concurrent unpinned task waves preserve per-task TLS and identity across CPUs" "$serial"; then
        report_fail "missing SMP work stealing safety oracle"
    fi
    # A page-table holder paused before its munmap shootdown got
    # its acknowledgement from a sibling's IF=0 Busy shared fault, in every one
    # of the fixture's NILIX_ST_K2_REMOTE_REPS rounds, reported once.
    if ! grep -Fq "[PASS] a page-table holder paused before its munmap shootdown is acknowledged by a sibling's IF=0 shared-fault Busy drain" "$serial"; then
        report_fail "missing ST-K2-P2 remote page-table holder oracle"
    fi
    if grep -Fq '[SKIP] shared-fault remote holder:' "$serial"; then
        report_fail "ST-K2-P2 remote page-table holder oracle skipped on SMP"
    fi
    remote_reps="${NILIX_ST_K2_REMOTE_REPS:-1}"
    if [ "$(grep -c 'ST-K2-REMOTE-HOLDER-ACK' "$serial" || true)" -ne 1 ] \
        || [ "$(grep -cx "ST-K2-REMOTE-HOLDER-ACK PASS reps=$remote_reps" "$serial" || true)" -ne 1 ]; then
        report_fail "expected exactly one 'ST-K2-REMOTE-HOLDER-ACK PASS reps=$remote_reps' marker"
    fi
    # The rollback that prunes a shared-fault table while a sibling
    # unmaps the shared page needs a second CPU.
    if [ "$(grep -cx 'ST-K2-PRIVATE-ROLLBACK PASS site=mmap-concurrent cycles=3' "$serial" || true)" -ne 1 ]; then
        report_fail "expected exactly one concurrent private-rollback marker on SMP"
    fi
else
    if ! grep -Fq "[PASS] rapid signal delivery on single CPU preserves registers and handler state" "$serial"; then
        report_fail "missing single-CPU rapid signal canary oracle"
    fi
    if ! grep -Fq "[PASS] CPU affinity enforcement on single CPU: pins to CPU 0 and rejects invalid masks" "$serial"; then
        report_fail "missing single-CPU affinity enforcement canary oracle"
    fi
    if ! grep -Fq "[PASS] process migration safety on single CPU: state and TLS stay intact across affinity refreshes" "$serial"; then
        report_fail "missing single-CPU process migration canary oracle"
    fi
    if ! grep -Fq "[PASS] scheduler load balancing on single CPU: runnable workers complete fairly on CPU 0" "$serial"; then
        report_fail "missing single-CPU scheduler load balancing canary oracle"
    fi
    if ! grep -Fq "[PASS] SMP work stealing safety on single CPU: concurrent task waves preserve per-task TLS and identity" "$serial"; then
        report_fail "missing single-CPU work stealing canary oracle"
    fi
fi
# PR86-1: SMP must witness actual final release, not exit-before-waitid.
if ! python3 "$ROOT/scripts/gates/boot/shared_final_owner_oracle.py" "$serial" \
    --cpus "${KERNEL_TEST_CPUS:-1}" --iterations "${NILIX_ST_K2_FINAL_OWNER_ITERS:-200}"; then
    report_fail "shared final-release/accounting oracle"
fi
# Exact ENOMEM and memory.current for both sequential sites.
for site in mmap mremap; do
    if [ "$(grep -cx "ST-K2-PRIVATE-ROLLBACK PASS site=$site cycles=3" "$serial" || true)" -ne 1 ]; then
        report_fail "expected exactly one 'ST-K2-PRIVATE-ROLLBACK PASS site=$site cycles=3' marker"
    fi
done
if grep -Eq '^\[FAIL\]' "$serial"; then
    report_fail "the guest reported a failing leg"
fi
# LEAD-KPTI-PML4-1: the mirror resyncs a KPTI user root that diverged from its
# kernel root and says so; on a correct kernel that never happens (a ring-3
# fault that built tables in the user root only would show up here).
if grep -q 'KPTI user root .* diverged' "$serial"; then
    report_fail "a KPTI user root diverged from its kernel root"
fi
if ! grep -Eq '^  Results: [0-9]+ passed, 0 failed$' "$serial"; then
    report_fail "missing or non-zero 'Results: N passed, 0 failed' summary"
fi
if ! grep -Eq '^Process 1 terminated with exit code 0$' "$serial"; then
    report_fail "PID 1 did not exit 0"
fi

# 4. ST-K2-P2a: the syscall preflight resolves a lazy shared buffer. Exactly
# one PASS (getrandom returned the full page) and no leftover SKIP from the
# pre-repair probe, so a duplicated or reverted probe cannot go unnoticed.
preflight_skip=$(grep -cF '[SKIP] shared-anon PTE-only preflight' "$serial" || true)
preflight_pass=$(grep -cF '[PASS] shared-anon PTE-only preflight accepts lazy buffer' "$serial" || true)
if [ "$preflight_pass" -ne 1 ] || [ "$preflight_skip" -ne 0 ]; then
    report_fail "expected exactly one lazy-buffer preflight PASS and no SKIP, saw pass=$preflight_pass skip=$preflight_skip"
fi

# 5. Force exactly one shared Busy return from a guarded usercopy fault. This
# proves the saved-IF=0 retry path ran; it does not claim remote CPU contention.
forced_busy=$(grep -cF 'ST-K2-FORCED-BUSY-USERCOPY-IF0' "$serial" || true)
if [ "$forced_busy" -ne 1 ]; then
    report_fail "expected exactly one forced Busy/saved-IF=0 usercopy oracle marker, saw $forced_busy"
fi
if [ "$(grep -cFx 'ST-K2-LAST-REGION-RELEASE PASS: refs=0 frames=1 charge=0' "$serial" || true)" -ne 1 ]; then
    report_fail "missing or duplicate exact last-region-release oracle"
fi

# 6. R192-RES-2: every eager population site ran in page-table holds of at most
# 64 pages (each 64 MiB population reports its largest hold), the boot-armed
# injected failure rolled back with no surviving table, the retry that stages
# no spare tables took them through the starvation path, and no population
# leaked a data frame. Markers are matched
# unanchored: guest output can share their line.
for site in brk mmap mprotect mremap; do
    if ! grep -Eq "R192-RES-2 populate site=$site pages=[0-9]+ holds=[0-9]+ max_pages_per_hold=64 result=ok " "$serial"; then
        report_fail "missing R192-RES-2 bounded-population marker for $site"
    fi
done
injected=$(grep -cE 'R192-RES-2 populate site=mmap pages=16387 holds=[0-9]+ max_pages_per_hold=64 result=enomem pruned=[0-9]+ survivors=0([^0-9]|$)' "$serial" || true)
if [ "$injected" -ne 1 ]; then
    report_fail "expected exactly one injected population rollback with survivors=0, saw $injected"
fi
starved=$(grep -cE 'R192-RES-2 populate site=mmap pages=16387 holds=[0-9]+ max_pages_per_hold=64 result=ok pruned=0 survivors=0 leaked=0 starved=[1-9][0-9]*([^0-9]|$)' "$serial" || true)
if [ "$starved" -ne 1 ]; then
    report_fail "expected exactly one population through the starvation path, saw $starved"
fi
largest=$(grep -oE 'R192-RES-2 populate .*max_pages_per_hold=[0-9]+' "$serial" | sed 's/.*max_pages_per_hold=//' | sort -n | tail -1)
if [ -n "$largest" ] && [ "$largest" -gt 64 ]; then
    report_fail "a population hold touched $largest pages (bound 64)"
fi
# Every data frame a population allocated is mapped on success and freed after
# a rollback: no marker may report a leaked frame (or lack the count).
markers=$(grep -cE 'R192-RES-2 populate ' "$serial" || true)
clean=$(grep -cE 'R192-RES-2 populate .* leaked=0([^0-9]|$)' "$serial" || true)
if [ "$markers" -ne "$clean" ]; then
    report_fail "population markers with a leaked data frame or no leak count: $((markers - clean)) of $markers"
fi

# 7. The pinned userspace fixture still calls this leg "one hold". That
# string identifies the data/charge test only. Require bounded reservation
# and commit holds from the kernel and retain the table accounting checks.
# All page tables are staged before the first batch. Each staged table was used (counted as the
# tables the hold recorded) or given back. The move built at least one table
# per 2 MiB but one: the destination starts a page above the populated
# blocking neighbour, and the grown tail populated before the hold, so the
# PTs of both edge regions can already exist. With RING3_MM_MIN_RELOC_PAGES
# (the large-memory lane) it moved at least that many pages.
reloc=$(grep -oE 'R192-RES-2a mremap relocation pages=[0-9]+ staged=[0-9]+ used=[0-9]+ returned=[0-9]+ holds=[0-9]+ max_pages=[0-9]+ max_hold_tsc=[0-9]+ cycles_per_ms=[0-9]+ max_hold_us~=[0-9]+ result=[a-z]+' "$serial" || true)
reloc_field() { printf '%s\n' "$reloc" | sed -E "s/.* $1=([0-9]+).*/\1/"; }
if [ "$(printf '%s' "$reloc" | grep -c 'result=ok$' || true)" -ne 1 ] || [ "$(printf '%s' "$reloc" | grep -c . || true)" -ne 1 ]; then
    report_fail "expected exactly one R192-RES-2a relocation marker, with result=ok"
else
    reloc_pages=$(reloc_field pages)
    reloc_holds=$(reloc_field holds)
    reloc_max=$(reloc_field max_pages)
    reloc_staged=$(reloc_field staged)
    reloc_used=$(reloc_field used)
    reloc_returned=$(reloc_field returned)
    minimum="${RING3_MM_MIN_RELOC_PAGES-1}"
    # Validate canonical decimal fields before Bash arithmetic (octal and
    # signed overflow must never turn an invalid marker into a passing one).
    if [[ ! "$minimum" =~ ^[1-9][0-9]{0,15}$ ]]; then
        report_fail "RING3_MM_MIN_RELOC_PAGES must be a positive integer"
    elif [[ ! "$reloc_pages" =~ ^[1-9][0-9]{0,15}$ || ! "$reloc_holds" =~ ^[1-9][0-9]{0,15}$ ||
            ! "$reloc_max" =~ ^[1-9][0-9]?$ || ! "$reloc_staged" =~ ^(0|[1-9][0-9]{0,15})$ ||
            ! "$reloc_used" =~ ^(0|[1-9][0-9]{0,15})$ || ! "$reloc_returned" =~ ^(0|[1-9][0-9]{0,15})$ ]]; then
        report_fail "invalid relocation evidence: $reloc"
    elif (( reloc_pages < minimum || reloc_max > 64 || reloc_max > reloc_pages ||
            reloc_holds < 2 * ((reloc_pages + 63) / 64) )); then
        report_fail "unbounded or incomplete mremap batches: pages=$reloc_pages holds=$reloc_holds max_pages=$reloc_max minimum=$minimum"
    elif (( reloc_used + reloc_returned != reloc_staged || reloc_used + 1 < reloc_pages / 512 )); then
        report_fail "R192-RES-2a relocation tables do not add up: pages=$reloc_pages staged=$reloc_staged used=$reloc_used returned=$reloc_returned"
    fi
fi

if [ "$fail" -ne 0 ]; then
    echo "RING3-MM FAIL"
    echo "--- serial tail ---"
    tail -25 "$serial" 2>/dev/null | sed 's/^/    /'
    exit 1
fi

if [ "$trace_status" -ne 0 ]; then
    echo "RING3-MM BLOCKED: missing interrupt-trace receipt"
    exit 2
fi
if grep -Fq '[SKIP] shared-anon migration: requires host-root fixture' "$serial"; then
    echo "RING3-MM QUALIFIED: executed memory legs passed; cgroup migration not executed"
    exit 3
fi
if ! grep -Fq '[PASS] shared-anon cgroup ownership across migration' "$serial"; then
    echo "RING3-MM BLOCKED: missing migration verdict"
    exit 2
fi
if [[ "$boot_status" == 3 ]]; then
    echo "RING3-MM QUALIFIED: memory legs passed with runtime qualifications"
    exit 3
fi
echo "RING3-MM OK: Ring-3 memory-management oracle passed"
exit 0
