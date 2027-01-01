//! Syscall family module: `helpers` (split from monolithic `syscall.rs`, N2.0a).

use super::*;

// ============================================================================
// Stdin 阻塞等待支持
// ============================================================================

pub(super) use alloc::collections::VecDeque;
pub(super) use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering as AtomicOrdering};

/// stdin 等待队列 (`(pid, wait_gen)` tokens matched against `Process::active_stdin_wait_gen`)
///
/// 当 sys_read(fd=0) 没有数据时，进程会被加入此队列并阻塞。
/// 键盘/串口中断通过 wake_stdin_waiters() 唤醒等待者。
pub(super) static STDIN_WAITERS: spin::Mutex<VecDeque<(ProcessId, u64)>> =
    spin::Mutex::new(VecDeque::new());

/// R2 (LEG-2): bound on live entries in each blocking-wait registry
/// (STDIN_WAITERS, SocketWaiters). `SOCKET_WAITERS` lives in `.bss` (zero heap,
/// 512 × 56 B = 28 KiB) and `STDIN_WAITERS` pre-reserves `512 × 16 B = 8 KiB` at
/// boot, comfortably supporting desktop/IDE/browser/runtime workloads with >96
/// concurrently blocked threads without degrading to busy-yield retries.
pub(crate) const WAITER_REGISTRY_MAX_ENTRIES: usize = 512;

/// R2: outcome of `stdin_prepare_to_wait`. Replaces the old `bool` so the
/// registry-full case can decline to publish Blocked (a Blocked publish without a
/// queue entry would be a lost wakeup → hang).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StdinWaitPrepare {
    /// Enqueued (or already present) and Blocked published — proceed to wait.
    Enqueued,
    /// No current process — the caller returns EOF (RISK-1 contract preserved).
    NoProcess,
    /// Registry at capacity for a NEW pid — NOT enqueued, NOT blocked; the caller
    /// busy-retries. Unreachable while resident tasks <= WAITER_REGISTRY_MAX_ENTRIES.
    RegistryFull,
}

/// R2: boot-time pre-reservation of the blocking-wait registries. Builds a
/// `VecDeque` with `WAITER_REGISTRY_MAX_ENTRIES` capacity OUTSIDE the lock, then
/// swaps it in under the lock (swap is allocation-free). After this, `push_back`
/// up to the cap is allocation-free forever — closing both the unledgered-drift
/// residual and the alloc-under-spinlock hard-rule tension for stdin. Boot-only,
/// called once pre-scheduler; failure is a broken-partition condition (fail-closed).
pub fn init_blocking_waiter_registries() -> Result<(), ()> {
    let mut fresh: VecDeque<(ProcessId, u64)> = VecDeque::new();
    fresh
        .try_reserve_exact(WAITER_REGISTRY_MAX_ENTRIES)
        .map_err(|_| ())?;
    let mut guard = STDIN_WAITERS.lock();
    core::mem::swap(&mut *guard, &mut fresh);
    Ok(())
}

/// Deferred stdin wake flag for IRQ handlers.
///
/// Keyboard/serial IRQ handlers must NOT acquire PROCESS_TABLE or Process
/// locks (deterministic deadlock if the interrupted context holds them).
/// Instead, the IRQ handler sets this global flag and the actual wake is
/// drained in process context by `drain_deferred_stdin_wakes()`.
///
/// Global (not per-CPU) because: (a) keyboard IRQ may fire on any CPU,
/// (b) the blocked process may call stdin_finish_wait() on a different CPU,
/// (c) any CPU's reschedule_if_needed() should be able to drain the wake.
const STDIN_WAKE_URING_BIT: u8 = 1 << 0;
const STDIN_WAKE_EPOLL_BIT: u8 = 1 << 1;
const STDIN_WAKE_WAITERS_BIT: u8 = 1 << 2;
const STDIN_WAKE_ALL_BITS: u8 =
    STDIN_WAKE_URING_BIT | STDIN_WAKE_EPOLL_BIT | STDIN_WAKE_WAITERS_BIT;
pub(super) static STDIN_WAKE_PENDING_BITS: AtomicU8 = AtomicU8::new(0);
static STDIN_PENDING_EPOLL_NOTIF: AtomicU64 = AtomicU64::new(0);

/// 准备等待 stdin 输入（第一阶段）
///
/// 在检查缓冲区为空后调用此函数，将当前进程加入等待队列。
/// 必须在持有键盘缓冲区检查的同一临界区内调用，以避免丢失唤醒。
///
/// # Returns
///
/// `Enqueued` on success, `NoProcess` if there is no current process, or
/// `RegistryFull` if the registry is at capacity for a NEW pid (D1-RES R2).
pub(super) fn stdin_prepare_to_wait() -> StdinWaitPrepare {
    let pid = match current_pid() {
        Some(p) => p,
        None => return StdinWaitPrepare::NoProcess,
    };
    let Some(proc_arc) = get_process(pid) else {
        return StdinWaitPrepare::NoProcess;
    };

    let wait_gen = crate::process::alloc_wait_seq();

    // Publish `active_stdin_wait_gen` + `Blocked` BEFORE inserting into
    // `STDIN_WAITERS` (with IF=1, no `PROCESS_TABLE` lock under
    // `without_interrupts`, and `STDIN_WAITERS` kept a strict leaf lock).
    // Nilix kernel mode is non-preemptive, so this CPU cannot be scheduled
    // away before completing the leaf insertion below.
    let should_block = {
        let mut proc = proc_arc.lock();
        if !crate::signal::should_abort_pending_block(&proc) {
            proc.active_stdin_wait_gen
                .store(wait_gen, AtomicOrdering::Release);
            proc.enter_blocked_at(crate::get_ticks());
            true
        } else {
            proc.active_stdin_wait_gen.store(0, AtomicOrdering::Release);
            false
        }
    };

    let enqueued = x86_64::instructions::interrupts::without_interrupts(|| {
        let mut waiters = STDIN_WAITERS.lock();
        if let Some(entry) = waiters.iter_mut().find(|(p, _)| *p == pid) {
            entry.1 = wait_gen;
            return true;
        }
        if waiters.len() >= WAITER_REGISTRY_MAX_ENTRIES {
            debug_assert!(false, "stdin waiter registry full (resident tasks > cap)");
            return false;
        }
        waiters.push_back((pid, wait_gen));
        true
    });

    if !enqueued {
        if should_block {
            let mut proc = proc_arc.lock();
            if proc.active_stdin_wait_gen.load(AtomicOrdering::Relaxed) == wait_gen {
                proc.active_stdin_wait_gen.store(0, AtomicOrdering::Release);
            }
            if matches!(proc.state, ProcessState::Blocked | ProcessState::Ready) {
                proc.enter_running_at(crate::get_ticks());
            }
        }
        return StdinWaitPrepare::RegistryFull;
    }

    StdinWaitPrepare::Enqueued
}

/// Cancel a prepared wait when data arrives on the double-check path.
/// Removes PID from STDIN_WAITERS and clears `active_stdin_wait_gen`.
pub(super) fn stdin_cancel_wait() {
    if let Some(pid) = current_pid() {
        let proc_arc = get_process(pid);
        x86_64::instructions::interrupts::without_interrupts(|| {
            let mut waiters = STDIN_WAITERS.lock();
            waiters.retain(|&(p, _)| p != pid);
        });
        if let Some(proc_arc) = proc_arc {
            let mut proc = proc_arc.lock();
            proc.active_stdin_wait_gen.store(0, AtomicOrdering::Release);
            if matches!(proc.state, ProcessState::Blocked | ProcessState::Ready) {
                proc.enter_running_at(crate::get_ticks());
            }
        }
    }
}

/// 完成等待（第二阶段）
///
/// 在 prepare_to_wait 后调用，实际让出 CPU。
/// 如果没有其他进程可调度，会进入 HLT 循环等待中断唤醒。
pub(super) fn stdin_finish_wait() -> bool {
    // 尝试切换到其他进程
    crate::force_reschedule();

    let Some(pid) = current_pid() else {
        return false;
    };
    let Some(proc_arc) = get_process(pid) else {
        return false;
    };

    // Track whether a pending kill or signal ended the wait.
    let mut aborted_by_kill = false;
    let mut aborted_by_signal = false;

    // 如果 force_reschedule 返回，说明没有其他进程可运行
    // 当前进程已被标记为 Blocked，需要等待中断（键盘/串口）唤醒
    // 进入 HLT 循环，避免忙等消耗 CPU
    loop {
        // Drain deferred stdin wakes before checking state.
        // This handles the case where the system is idle (no other runnable
        // processes) and force_reschedule returned without switching — the
        // only progress path is draining the flag here after HLT returns.
        drain_deferred_stdin_wakes();

        let snapshot = crate::wait_kick::snapshot();

        // Check kill/signal/state with IF=1 using the pre-resolved `proc_arc`
        // (zero `PROCESS_TABLE` or `PCB` locks under `without_interrupts`).
        enum StdinLoopCheck {
            AbortKill,
            AbortSignal,
            Woken,
            Continue,
        }

        let check = {
            let proc = proc_arc.lock();
            if crate::process::wait_abort_locked(&proc) {
                StdinLoopCheck::AbortKill
            } else if crate::signal::should_abort_pending_block(&proc) {
                StdinLoopCheck::AbortSignal
            } else if proc.state != ProcessState::Blocked {
                proc.active_stdin_wait_gen.store(0, AtomicOrdering::Release);
                StdinLoopCheck::Woken
            } else {
                StdinLoopCheck::Continue
            }
        };

        match check {
            StdinLoopCheck::AbortKill => {
                x86_64::instructions::interrupts::without_interrupts(|| {
                    STDIN_WAITERS.lock().retain(|&(p, _)| p != pid);
                });
                let mut proc = proc_arc.lock();
                proc.active_stdin_wait_gen.store(0, AtomicOrdering::Release);
                if matches!(proc.state, ProcessState::Blocked | ProcessState::Ready) {
                    proc.enter_running_at(crate::get_ticks());
                }
                aborted_by_kill = true;
                break;
            }
            StdinLoopCheck::AbortSignal => {
                x86_64::instructions::interrupts::without_interrupts(|| {
                    STDIN_WAITERS.lock().retain(|&(p, _)| p != pid);
                });
                let mut proc = proc_arc.lock();
                proc.active_stdin_wait_gen.store(0, AtomicOrdering::Release);
                if matches!(proc.state, ProcessState::Blocked | ProcessState::Ready) {
                    proc.enter_running_at(crate::get_ticks());
                }
                aborted_by_signal = true;
                break;
            }
            StdinLoopCheck::Woken => break,
            StdinLoopCheck::Continue => {}
        }

        if STDIN_WAKE_PENDING_BITS.load(AtomicOrdering::Acquire) != 0 {
            continue;
        }
        if crate::process::blocked_wait_work_pending() {
            crate::process::run_blocked_wait_drains();
            if cpu_local::current_cpu()
                .need_resched
                .load(AtomicOrdering::Acquire)
                || crate::process::blocked_wait_work_pending()
            {
                crate::force_reschedule();
            }
            continue;
        }
        if cpu_local::current_cpu()
            .need_resched
            .load(AtomicOrdering::Acquire)
        {
            crate::force_reschedule();
            continue;
        }

        // Dekker-ordered halt with cross-CPU IPI wakeup and hardware IRQ exit.
        crate::wait_kick::halt_blocked_wait(snapshot);
        if crate::process::blocked_wait_work_pending() {
            crate::process::run_blocked_wait_drains();
        }
        if cpu_local::current_cpu()
            .need_resched
            .load(AtomicOrdering::Acquire)
            || crate::process::blocked_wait_work_pending()
        {
            crate::force_reschedule();
        }
    }

    if aborted_by_kill {
        return true;
    }
    if aborted_by_signal {
        return !matches!(
            super::ptrace::maybe_handle_ptrace_stop_in_wait(pid),
            super::ptrace::WaitPtraceAction::ContinueWait
        );
    }
    if super::ptrace::has_pending_ptrace_wait_stop(pid) {
        x86_64::instructions::interrupts::without_interrupts(|| {
            STDIN_WAITERS.lock().retain(|&(p, _)| p != pid);
        });
        proc_arc
            .lock()
            .active_stdin_wait_gen
            .store(0, AtomicOrdering::Release);
        match super::ptrace::maybe_handle_ptrace_stop_in_wait(pid) {
            super::ptrace::WaitPtraceAction::AbortToSyscallExit => return true,
            super::ptrace::WaitPtraceAction::ContinueWait
            | super::ptrace::WaitPtraceAction::None => {}
        }
    }

    false
}

#[inline]
fn with_irq_disabled<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::without_interrupts(f)
    }
    #[cfg(not(target_os = "none"))]
    {
        f()
    }
}

/// Wake all currently blocked console stdin waiters after a controlling
/// terminal or foreground process group handoff (`TIOCSCTTY`, `TIOCNOTTY`,
/// `TIOCSPGRP`) so stale waiters re-validate `console_input_allowed()` and
/// vacate the wait queue for the new foreground group.
///
/// Called from syscall context with NO `Process`, `PROCESS_TABLE`, or
/// `STDIN_WAITERS` lock held.
pub(crate) fn wake_all_stdin_waiters_on_handoff() {
    crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::ConsoleStdin);

    let now = crate::get_ticks();
    loop {
        let mut batch = [(0usize, 0u64); 64];
        let mut count = 0usize;
        with_irq_disabled(|| {
            let mut waiters = STDIN_WAITERS.lock();
            while count < batch.len() {
                let Some(entry) = waiters.pop_front() else {
                    break;
                };
                batch[count] = entry;
                count += 1;
            }
        });
        if count == 0 {
            break;
        }
        for &(pid, wait_gen) in &batch[..count] {
            if let Some(proc_arc) = get_process(pid) {
                let mut proc = proc_arc.lock();
                if proc.state == ProcessState::Blocked
                    && proc.active_stdin_wait_gen.load(AtomicOrdering::Relaxed) == wait_gen
                {
                    proc.active_stdin_wait_gen.store(0, AtomicOrdering::Release);
                    proc.enter_ready_at(now);
                }
            }
        }
    }
}

/// 唤醒一个等待 stdin 的进程 (IRQ-safe fast path).
///
/// 由键盘/串口中断处理器调用。
/// No locks acquired — just sets a deferred flag. The actual
/// wake (which requires PROCESS_TABLE + Process locks) is performed by
/// `drain_deferred_stdin_wakes()` in process context.
pub fn wake_stdin_waiters() {
    crate::wait_key::bump_wait_key_epoch_irq(crate::wait_key::WaitKey::ConsoleStdin);
    // Allocate one unified monotonic token from `URING_POLL_SUB_GEN_SEQ` AFTER
    // input publication so derived epoll deduplication and derived `io_uring`
    // publication-time cutoffs share the exact originating IRQ boundary.
    let notif = crate::syscall::uring_security::next_uring_poll_sub_gen();
    STDIN_PENDING_EPOLL_NOTIF.fetch_max(notif, AtomicOrdering::AcqRel);
    STDIN_WAKE_PENDING_BITS.fetch_or(STDIN_WAKE_ALL_BITS, AtomicOrdering::Release);
    crate::scheduler_hook::notify_deferred_work(crate::scheduler_hook::DEFERRED_BIT_STDIN_WAKES);
}

/// Drain deferred stdin wakeups in safe (non-IRQ) process context.
///
/// Called from:
/// - `scheduler_hook::reschedule_if_needed()` on syscall return
/// - `stdin_finish_wait()` HLT loop (handles idle-system case)
///
/// Uses wake_one semantics to avoid thundering herd.
///
/// IRQ-SAFETY FIX: Use try_lock pattern throughout to prevent same-CPU
/// deadlock if process context holds any lock with IRQs enabled, then timer IRQ
/// fires and reaches this drain via reschedule_if_needed(). Matches the proven
/// SOCKET_WAITERS pattern (lines 724-843).
pub fn drain_deferred_stdin_wakes() {
    // Fast path: no wake pending (read-before-swap avoids cross-CPU RMW traffic)
    if STDIN_WAKE_PENDING_BITS.load(AtomicOrdering::Acquire) == 0 {
        return;
    }
    let bits = STDIN_WAKE_PENDING_BITS.swap(0, AtomicOrdering::AcqRel);
    if bits == 0 {
        return;
    }
    let epoll_notif = STDIN_PENDING_EPOLL_NOTIF.load(AtomicOrdering::Acquire);

    // Dispatch direct root `io_uring` `POLL_ADD` subscriptions under an
    // independent completion bit so contention on epoll hub locks or
    // `STDIN_WAITERS` never replays a completed root `io_uring` wake.
    if (bits & STDIN_WAKE_URING_BIT) != 0 {
        crate::wait_key::dispatch_io_uring_root_irq(
            crate::wait_key::WaitKey::ConsoleStdin,
            epoll_notif,
        );
    }

    // Notify event-driven poll/select and epoll watchers of ConsoleStdin
    // using non-blocking try_lock semantics with a stable monotonic
    // `epoll_notif` token so partial contention retries never replay
    // already-delivered epoll subscribers or derived `io_uring` wakes.
    if (bits & STDIN_WAKE_EPOLL_BIT) != 0
        && !crate::wait_key::try_notify_wait_key_no_epoch_dedup(
            crate::wait_key::WaitKey::ConsoleStdin,
            epoll_notif,
        )
    {
        STDIN_WAKE_PENDING_BITS.fetch_or(STDIN_WAKE_EPOLL_BIT, AtomicOrdering::Release);
        crate::scheduler_hook::notify_deferred_work(
            crate::scheduler_hook::DEFERRED_BIT_STDIN_WAKES,
        );
    }

    if (bits & STDIN_WAKE_WAITERS_BIT) == 0 {
        return;
    }

    // Use try_lock instead of blocking lock to avoid IRQ deadlock
    let mut waiters = match STDIN_WAITERS.try_lock() {
        Some(w) => w,
        None => {
            // Contended - re-set ONLY the waiters bit and defer to next reschedule
            STDIN_WAKE_PENDING_BITS.fetch_or(STDIN_WAKE_WAITERS_BIT, AtomicOrdering::Release);
            crate::scheduler_hook::notify_deferred_work(
                crate::scheduler_hook::DEFERRED_BIT_STDIN_WAKES,
            );
            return;
        }
    };

    // 清理已退出的进程并唤醒第一个有效等待者
    while let Some((pid, wait_gen)) = waiters.pop_front() {
        // Use try_get_process to avoid blocking on PROCESS_TABLE
        match crate::process::try_get_process(pid) {
            Some(Some(proc_arc)) => {
                // Use try_lock on PCB to avoid deadlock
                if let Some(mut proc) = proc_arc.try_lock() {
                    if proc.state == ProcessState::Blocked
                        && proc.active_stdin_wait_gen.load(AtomicOrdering::Relaxed) == wait_gen
                    {
                        proc.active_stdin_wait_gen.store(0, AtomicOrdering::Release);
                        proc.enter_ready_at(crate::get_ticks());
                        return; // 只唤醒一个
                    }
                } else {
                    // PCB contended - re-queue and defer ONLY the waiters bit
                    waiters.push_front((pid, wait_gen));
                    STDIN_WAKE_PENDING_BITS
                        .fetch_or(STDIN_WAKE_WAITERS_BIT, AtomicOrdering::Release);
                    crate::scheduler_hook::notify_deferred_work(
                        crate::scheduler_hook::DEFERRED_BIT_STDIN_WAKES,
                    );
                    return;
                }
            }
            Some(None) => {
                // Process gone - continue to next waiter
            }
            None => {
                // PROCESS_TABLE contended - re-queue this PID and defer ONLY the waiters bit
                waiters.push_front((pid, wait_gen));
                STDIN_WAKE_PENDING_BITS.fetch_or(STDIN_WAKE_WAITERS_BIT, AtomicOrdering::Release);
                crate::scheduler_hook::notify_deferred_work(
                    crate::scheduler_hook::DEFERRED_BIT_STDIN_WAKES,
                );
                return;
            }
        }
    }
}

/// no-ops and no process/cap table is touched.
pub fn run_fileops_cap_id_self_test() {
    use crate::process::FileOps;

    // (1) SocketFile MUST override cap_id() with its live CapId (a socket fd
    // always carries the cap allocated at sys_socket/sys_accept).
    let cid = cap::CapId::from_parts(7, 42);
    let sock = SocketFile::new(cid, u64::MAX);
    let desc: &dyn FileOps = &sock;
    assert!(
        desc.cap_id() == Some(cid),
        "U.S3-B: SocketFile must override FileOps::cap_id() with its CapId — \
         a default-None fallback makes every close/exec/exit decrement a no-op \
         (cap slot leak → TableFull DoS)"
    );

    // (2) clone_box is PURE w.r.t. cap accounting (U.S3-A2) and the copy
    // carries the SAME CapId (shared entry, not a fresh allocation) — the
    // explicit call-site bump (U.S3-A3) relies on both.
    let cloned = desc
        .try_clone_box()
        .expect("self-test descriptor clone allocation");
    assert_eq!(cloned.cap_id(), Some(cid));

    // (3) N4.1: UnixSocketFile MUST override cap_id() and clear it on
    // try_clone_detached_for_transfer() for SCM_RIGHTS re-binding.
    let ucid = cap::CapId::from_parts(8, 43);
    let usock = UnixSocketFile::new(ucid, u64::MAX);
    let udesc: &dyn FileOps = &usock;
    assert_eq!(udesc.cap_id(), Some(ucid));
    let udetached = udesc
        .try_clone_detached_for_transfer()
        .expect("self-test unix detached clone");
    assert_eq!(udetached.cap_id(), None);
    udetached.set_cap_id(ucid);
    assert_eq!(udetached.cap_id(), Some(ucid));

    // (4) N4.2: EpollFile MUST override cap_id() and clear it on detached clone.
    let ecid = cap::CapId::from_parts(9, 44);
    let epfile = EpollFile::new(ecid, u64::MAX);
    let edesc: &dyn FileOps = &epfile;
    assert_eq!(edesc.cap_id(), Some(ecid));
    let edetached = edesc
        .try_clone_detached_for_transfer()
        .expect("self-test epoll detached clone");
    assert_eq!(edetached.cap_id(), None);
    edetached.set_cap_id(ecid);
    assert_eq!(edetached.cap_id(), Some(ecid));

    // (5) N4.3: EventFdFile, TimerFdFile, and SignalFdFile MUST override cap_id()
    // and clear it on detached clone for SCM_RIGHTS transfer.
    let ev_cid = cap::CapId::from_parts(10, 45);
    let evfile = EventFdFile::new(ev_cid, u64::MAX);
    let evdesc: &dyn FileOps = &evfile;
    assert_eq!(evdesc.cap_id(), Some(ev_cid));
    let evdet = evdesc
        .try_clone_detached_for_transfer()
        .expect("self-test eventfd detached clone");
    assert_eq!(evdet.cap_id(), None);
    evdet.set_cap_id(ev_cid);
    assert_eq!(evdet.cap_id(), Some(ev_cid));

    let tm_cid = cap::CapId::from_parts(11, 46);
    let tmfile = TimerFdFile::new(tm_cid, u64::MAX);
    let tmdesc: &dyn FileOps = &tmfile;
    assert_eq!(tmdesc.cap_id(), Some(tm_cid));
    let tmdet = tmdesc
        .try_clone_detached_for_transfer()
        .expect("self-test timerfd detached clone");
    assert_eq!(tmdet.cap_id(), None);
    tmdet.set_cap_id(tm_cid);
    assert_eq!(tmdet.cap_id(), Some(tm_cid));

    let sg_cid = cap::CapId::from_parts(12, 47);
    let sgfile = SignalFdFile::new(sg_cid, u64::MAX);
    let sgdesc: &dyn FileOps = &sgfile;
    assert_eq!(sgdesc.cap_id(), Some(sg_cid));
    let sgdet = sgdesc
        .try_clone_detached_for_transfer()
        .expect("self-test signalfd detached clone");
    assert_eq!(sgdet.cap_id(), None);
    sgdet.set_cap_id(sg_cid);
    assert_eq!(sgdet.cap_id(), Some(sg_cid));

    let pf_cid = cap::CapId::from_parts(13, 48);
    let pffile = PidFdFile::new(pf_cid, u64::MAX, 1);
    let pfdesc: &dyn FileOps = &pffile;
    assert_eq!(pfdesc.cap_id(), Some(pf_cid));
    let pfdet = pfdesc
        .try_clone_detached_for_transfer()
        .expect("self-test pidfd detached clone");
    assert_eq!(pfdet.cap_id(), None);
    pfdet.set_cap_id(pf_cid);
    assert_eq!(pfdet.cap_id(), Some(pf_cid));
    assert!(
        cloned.cap_id() == Some(cid),
        "U.S3-A2/A3: a dup/fork copy must reference the SAME CapId; the \
         refcount bump happens at the install site, never inside clone_box"
    );

    // (3) A non-bearing fd kind keeps the default None (namespace fds today;
    // pipe/file fds keep None until U.S2 SLICE-3 wires their caps).
    struct NoCapFile;
    impl FileOps for NoCapFile {
        fn clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
            self.try_clone_box()
        }
        fn try_clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
            crate::process::FileDescriptor::try_new(NoCapFile, mm::HeapClass::CoreProcess)
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
            self
        }
        fn type_name(&self) -> &'static str {
            "NoCapFile"
        }
    }
    let plain: &dyn FileOps = &NoCapFile;
    assert!(
        plain.cap_id().is_none(),
        "U.S3-B: the FileOps::cap_id() default must stay None for \
         non-cap-bearing fd kinds"
    );
}

/// self-test for the open/openat publication transaction.
///
/// The CRITICAL bug was that `sys_open_internal` held `process.lock()` across
/// `FdPublicationReservation::install`, which re-acquired the same non-reentrant
/// mutex — every successful `open(2)` self-deadlocked. The adversarial review of
/// the first repair then found a second defect: a capability allocated and
/// attached before a failing publication was never released.
///
/// Both are structural, so this test asserts the structural invariants rather
/// than trying to reproduce a hang (a real deadlock would wedge the gate instead
/// of failing it):
///
/// 1. A reserved capability slot is INVISIBLE until published — the leak-free
///    half of the two-phase commit. Dropping the reservation must return the
///    reservation rather than strand a live-but-unreferenced capability; if it
///    was the table's sole use, the empty backing is reclaimed.
/// 2. `PreparedCapAllocation::cap_id()` returns exactly the id `install` later
///    publishes. The publication path binds that id into the FileHandle BEFORE
///    the descriptor is installed, so if these ever diverged, every opened file
///    would carry a capability id that addresses a different slot.
/// 3. Reserve→drop→reserve never reuses the complete identity. Empty-table
///    reclamation may change the slot index; monotonic generations ensure a
///    stale id from an abandoned transaction cannot resolve to the next one.
///
/// PURE: operates on a standalone `CapTable`; no process or VFS state is touched.
pub fn run_fd_publication_transaction_self_test() {
    let table = cap::CapTable::new();

    let entry = || {
        cap::CapEntry::new(
            cap::CapObject::RegularFile(cap::RegularFile {
                inode_id: 4242,
                fs_id: 7,
            }),
            cap::CapRights::READ,
        )
    };

    // (1) A reservation that is dropped instead of installed publishes nothing.
    let abandoned_id = {
        let reservation = table
            .prepare_allocation()
            .expect("R186-1 self-test: capability reservation");
        let id = reservation.cap_id();
        assert!(
            table.lookup(id).is_err(),
            "R186-1: a RESERVED capability must not be visible to lookup — if it \
             were, a failed publication would leave a live capability that no \
             file descriptor references (the accounting leak the first repair \
             attempt left behind)"
        );
        id
        // reservation drops here → reservation cancelled; empty backing reclaimed
    };
    assert!(
        table.lookup(abandoned_id).is_err(),
        "R186-1: dropping a prepared capability must cancel it, not publish it"
    );

    // (2) cap_id() must equal the id install() publishes. The open path attaches
    // cap_id() to the FileHandle before publishing, so a mismatch would hand
    // userspace a descriptor pointing at the wrong capability slot.
    let reservation = table
        .prepare_allocation()
        .expect("R186-1 self-test: second capability reservation");
    let predicted = reservation.cap_id();
    let published = reservation.install(entry());
    assert!(
        predicted == published,
        "R186-1: PreparedCapAllocation::cap_id() must be the identity install() \
         publishes; the open path binds it into the FileHandle before publication"
    );
    assert!(
        table.lookup(published).is_ok(),
        "R186-1: an installed capability must be visible to lookup"
    );

    // (3) The abandoned transaction's id must not alias the published one. A
    // sole cancelled reservation reclaims empty backing, so the next slot index
    // is intentionally not part of the public identity contract.
    assert!(
        abandoned_id != published,
        "R186-1: a cancelled reservation must not share an identity with the \
         next publication — generations are consumed at reservation time and \
         are never recycled"
    );
    assert!(
        table.lookup(abandoned_id).is_err(),
        "R186-1: a stale id from a cancelled transaction must not resolve to the \
         capability published by a later transaction"
    );

    table
        .revoke(published)
        .expect("R186-1 self-test: revoke published capability");
}

/// U.S3-SLICE-2: self-test for fork reconciliation of thread-shared cap_table.
///
/// When a CLONE_THREAD thread (sharing its cap_table Arc with siblings) calls
/// fork(), CapSlot::clone copies refcounts VERBATIM including sibling-held
/// references, but the child only gets the forking thread's fds → over-count.
/// The reconcile_refcounts_after_fork method fixes this by counting the child's
/// actual fd references and overwriting each CapEntry.refcount. This test
/// simulates the scenario: create a cap_table with over-counted refcounts,
/// build a child-fd histogram, call reconcile, and assert the corrected counts.
/// PURE: no process/socket state touched (fabricated CapIds + empty CapObjects).
///
/// U.S2-SLICE-3 extensions (CRITICAL-9 + BV-3):
/// - an fd-backed cap with child_fd_count==0 must be REVOKED (slot reclaimed),
///   not parked at refcount=0 forever (the child-local slot-leak class);
/// - the Pipe variant rides the same reconcile as Socket (fd-backed class);
/// - a NON-fd-backed cap (Endpoint) must stay VERBATIM — its refcount is not
///   an fd count, so the fd histogram must neither rewrite nor revoke it.
pub fn run_fork_reconcile_refcount_self_test() {
    // (1) Create a cap_table simulating a CLONE_THREAD parent whose refcounts
    // include sibling-held references. Allocate 3 caps with initial refcount=1
    // each, then manually bump them to simulate: cap A held by 2 threads (parent
    // + sibling), cap B held by 3 threads, cap C held by 1 thread (parent only).
    let parent_table = cap::CapTable::new();
    let cap_a = parent_table
        .allocate(cap::CapEntry::new(
            cap::CapObject::Socket(cap::Socket::new(999, 0)),
            cap::CapRights::READ | cap::CapRights::WRITE,
        ))
        .expect("allocate cap A");
    let cap_b = parent_table
        .allocate(cap::CapEntry::new(
            cap::CapObject::Socket(cap::Socket::new(998, 0)),
            cap::CapRights::READ,
        ))
        .expect("allocate cap B");
    let cap_c = parent_table
        .allocate(cap::CapEntry::new(
            cap::CapObject::Socket(cap::Socket::new(997, 0)),
            cap::CapRights::WRITE,
        ))
        .expect("allocate cap C");
    // U.S2-SLICE-3: cap D = NON-fd-backed (Endpoint) — reconcile must leave it
    // VERBATIM (BV-3 scoping): no refcount rewrite, no revoke.
    let cap_d = parent_table
        .allocate(cap::CapEntry::new(
            cap::CapObject::Endpoint(4242),
            cap::CapRights::READ,
        ))
        .expect("allocate cap D (Endpoint)");
    // U.S2-SLICE-3: cap E = fd-backed Pipe variant, parent/sibling-only (child
    // holds 0 fds) — must be REVOKED by reconcile exactly like a Socket orphan.
    let cap_e = parent_table
        .allocate(cap::CapEntry::new(
            cap::CapObject::Pipe(cap::Pipe {
                pipe_id: 996,
                end_type: cap::PipeEndType::Read,
            }),
            cap::CapRights::READ,
        ))
        .expect("allocate cap E (Pipe)");

    // Simulate sibling-held references: A=2 (parent+1 sibling), B=3 (parent+2
    // siblings), C=1 (parent only). The initial allocate() set refcount=1; bump
    // the shared ones.
    parent_table.increment_refcount(cap_a).expect("bump A");
    parent_table.increment_refcount(cap_b).expect("bump B to 2");
    parent_table.increment_refcount(cap_b).expect("bump B to 3");
    // C stays at 1 (parent-only). D (Endpoint) stays at 1. E (Pipe) stays at 1.

    assert!(
        parent_table.get_refcount(cap_a) == Some(2),
        "pre-fork: cap A should have refcount=2 (parent+sibling)"
    );
    assert!(
        parent_table.get_refcount(cap_b) == Some(3),
        "pre-fork: cap B should have refcount=3 (parent+2 siblings)"
    );
    assert!(
        parent_table.get_refcount(cap_c) == Some(1),
        "pre-fork: cap C should have refcount=1 (parent-only)"
    );

    // (2) Simulate fork: try_clone_for_fork copies the table VERBATIM (refcounts
    // 2/3/1 for A/B/C), but the child only gets the forking thread's fds.
    // Build the child-fd histogram: child holds A once, B once, and does NOT
    // hold C (C was a sibling-only cap in this simulation).
    let mut child_table = parent_table.try_clone_for_fork().expect("fork clone table");

    // Before reconciliation, the child's verbatim-copied refcounts are wrong:
    assert!(
        child_table.get_refcount(cap_a) == Some(2),
        "pre-reconcile: child's cap A refcount is verbatim-copied = 2 (WRONG, child holds 1 fd)"
    );
    assert!(
        child_table.get_refcount(cap_b) == Some(3),
        "pre-reconcile: child's cap B refcount is verbatim-copied = 3 (WRONG, child holds 1 fd)"
    );
    assert!(
        child_table.get_refcount(cap_c) == Some(1),
        "pre-reconcile: child's cap C refcount is verbatim-copied = 1 (WRONG, child holds 0 fds)"
    );

    // Build the child-fd histogram: A→1 fd, B→1 fd, C→0 fds (not in map).
    let child_counts = [(cap_a, 1usize), (cap_b, 1usize)];
    // C and E are omitted (child has no fds carrying them); D is non-fd-backed
    // and never appears in an fd histogram.

    // (3) Call reconcile_refcounts_after_fork to fix the over-counts.
    child_table.reconcile_refcounts_after_fork(&child_counts);

    // After reconciliation, the child's refcounts must match its fd histogram:
    assert!(
        child_table.get_refcount(cap_a) == Some(1),
        "U.S3-SLICE-2: reconciled cap A refcount must equal child's fd count (1, not 2)"
    );
    assert!(
        child_table.get_refcount(cap_b) == Some(1),
        "U.S3-SLICE-2: reconciled cap B refcount must equal child's fd count (1, not 3)"
    );
    // U.S2-SLICE-3 (CRITICAL-9): fd-backed orphans (child_fd_count==0) are
    // REVOKED, not parked at refcount=0 — the CapId must now be invalid.
    assert!(
        child_table.get_refcount(cap_c).is_none(),
        "U.S2-SLICE-3: orphan Socket cap C (0 child fds) must be REVOKED by \
         reconcile — a refcount=0 slot parked forever is the child-local slot \
         leak class (TableFull DoS)"
    );
    assert!(
        child_table.get_refcount(cap_e).is_none(),
        "U.S2-SLICE-3: orphan Pipe cap E (0 child fds) must be REVOKED by \
         reconcile — the Pipe variant rides the same fd-backed class as Socket"
    );
    assert!(
        child_table.lookup(cap_c).is_err() && child_table.lookup(cap_e).is_err(),
        "U.S2-SLICE-3: revoked orphan CapIds must fail lookup in the child \
         (generation guard keeps stale ids invalid)"
    );
    // U.S2-SLICE-3 (BV-3): the NON-fd-backed Endpoint cap must be untouched —
    // neither rewritten to the (absent) histogram count nor revoked.
    assert!(
        child_table.get_refcount(cap_d) == Some(1),
        "U.S2-SLICE-3: non-fd-backed Endpoint cap D must stay VERBATIM \
         (refcount=1) — its refcount is not an fd count (BV-3 scoping)"
    );

    // (4) Verify the parent table is UNCHANGED (fork does NOT touch the parent).
    assert!(
        parent_table.get_refcount(cap_a) == Some(2),
        "post-reconcile: parent cap A refcount must stay 2 (fork reconciles child only)"
    );
    assert!(
        parent_table.get_refcount(cap_b) == Some(3),
        "post-reconcile: parent cap B refcount must stay 3 (fork reconciles child only)"
    );
    assert!(
        parent_table.get_refcount(cap_c) == Some(1),
        "post-reconcile: parent cap C refcount must stay 1 (fork reconciles child only)"
    );
    // U.S2-SLICE-3: the child-side orphan revoke must NOT leak into the parent
    // (separate table object), and the parent's non-fd-backed cap is untouched.
    assert!(
        parent_table.get_refcount(cap_e) == Some(1),
        "post-reconcile: parent Pipe cap E must stay allocated (child revoke is child-local)"
    );
    assert!(
        parent_table.get_refcount(cap_d) == Some(1),
        "post-reconcile: parent Endpoint cap D must stay allocated at refcount=1"
    );
}

/// Baseline combined `argv` + `envp` string budget on 1x (2 MiB) static heaps.
pub(super) const MAX_ARG_TOTAL: usize = 256 * 1024;

/// Linux 7.x `ARG_MAX` ceiling (2 MiB) used on RAM-scaled guests.
pub(super) const MAX_ARG_TOTAL_CEILING: usize = 2 * 1024 * 1024;

/// Runtime RAM-scaled combined `argv` + `envp` byte budget.
///
/// Preserves the 256 KiB baseline at `admission_scale() == 1` (fitting within
/// the 1 MiB `EXEC_TRANSACTION_PEAK_BYTES` transaction cap) and scales up to
/// Linux's 2 MiB `ARG_MAX` on multi-GiB guests.
#[inline]
pub(super) fn runtime_max_arg_total() -> usize {
    MAX_ARG_TOTAL
        .saturating_mul(mm::heap_admission::admission_scale())
        .min(MAX_ARG_TOTAL_CEILING)
}

/// 单个参数最大长度（对齐 Linux `MAX_ARG_STRLEN = PAGE_SIZE * 32 = 128 KiB`）
pub(super) const MAX_ARG_STRLEN: usize = 128 * 1024;

/// 最大单次读写长度（X-2 安全修复：防止内核堆耗尽 DoS）
///
/// 用户可请求任意大小的 count，如果不限制会导致：
/// - 内核尝试分配 GB 级别的 Vec
/// - OOM panic 或堆耗尽
/// - 任意用户进程可 DoS 整个系统
///
/// Preserve the historical 1 MiB per-call contract, while every
/// live buffer is aggregate-admitted below. Per-thread-group total and blocking
/// I/O budgets additionally reject requests that would monopolize the shared
/// pool; a syntactically valid size can therefore return ENOMEM.
pub(super) const MAX_RW_SIZE: usize = {
    let residual = mm::general_residual_bytes();
    if residual < 4096 {
        4096
    } else if residual > 1024 * 1024 {
        1024 * 1024
    } else {
        residual
    }
};

/// A transient Vec whose allocator backing and heap-ledger reservation have one
/// owner. Field declaration order is intentional and guaranteed by Rust: the
/// Vec is deallocated before `_reservation` returns its bytes to admission, so
/// a competing allocation can never be admitted against memory that is still
/// physically live.
pub(super) struct AdmittedVec<T> {
    pub(super) values: Vec<T>,
    pub(super) _reservation: mm::HeapReservation,
}

impl<T> AdmittedVec<T> {
    #[inline]
    pub(super) fn admitted_bytes(&self) -> usize {
        self._reservation.bytes()
    }
}

impl<T> core::ops::Deref for AdmittedVec<T> {
    type Target = Vec<T>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

impl<T> core::ops::DerefMut for AdmittedVec<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.values
    }
}

pub(super) fn try_admitted_vec<T>(
    class: mm::HeapClass,
    capacity: usize,
) -> Result<AdmittedVec<T>, SyscallError> {
    let estimated = mm::vec_charge_bytes::<T>(capacity).map_err(|_| SyscallError::ENOMEM)?;
    let mut reservation =
        mm::try_reserve_heap(class, estimated).map_err(|_| SyscallError::ENOMEM)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| SyscallError::ENOMEM)?;
    let actual = mm::vec_charge_bytes::<T>(values.capacity()).map_err(|_| SyscallError::ENOMEM)?;
    reservation
        .resize(actual)
        .map_err(|_| SyscallError::ENOMEM)?;
    Ok(AdmittedVec {
        values,
        _reservation: reservation,
    })
}

pub(super) fn try_admitted_zeroed_buffer(
    class: mm::HeapClass,
    len: usize,
) -> Result<AdmittedVec<u8>, SyscallError> {
    let mut bytes = try_admitted_vec(class, len)?;
    bytes.resize(len, 0);
    Ok(bytes)
}

#[inline]
pub(super) fn try_admitted_zeroed_io_buffer(len: usize) -> Result<AdmittedVec<u8>, SyscallError> {
    try_admitted_zeroed_buffer(mm::HeapClass::BlockingIo, len)
}

/// Maximum I/O size serviced from a per-call stack scratch buffer instead of
/// Maximum transfer length handled on the 32 KiB per-process kernel stack
/// without allocating an admitted `BlockingIo` heap vector. Kept at 1 KiB
/// (~3.1% of the 32 KiB kernel stack) so deep I/O paths (VFS/ext2/TCP loopback
/// + nested demand page fault + timer IRQ) always retain generous stack headroom.
pub(super) const SMALL_IO_STACK_BUF: usize = 1024;

/// Stack-or-heap scratch buffer for `sys_read`/`sys_write`/`sys_writev_console`.
pub(super) enum IoScratchBuffer {
    Stack {
        buf: core::mem::MaybeUninit<[u8; SMALL_IO_STACK_BUF]>,
        len: usize,
    },
    Heap(AdmittedVec<u8>),
}

impl IoScratchBuffer {
    #[inline]
    pub(super) fn try_zeroed(len: usize) -> Result<Self, SyscallError> {
        if len <= SMALL_IO_STACK_BUF {
            let mut out = Self::Stack {
                buf: core::mem::MaybeUninit::uninit(),
                len,
            };
            if let Self::Stack { ref mut buf, .. } = out {
                // SAFETY: `len <= SMALL_IO_STACK_BUF`; zero-initialize the exact active
                // prefix `[..len]` before exposing it via `as_slice` / `as_mut_slice`.
                unsafe {
                    core::ptr::write_bytes(buf.as_mut_ptr().cast::<u8>(), 0, len);
                }
            }
            Ok(out)
        } else {
            Ok(Self::Heap(try_admitted_zeroed_io_buffer(len)?))
        }
    }

    /// Stage `len` user bytes directly into stack or admitted heap memory without
    /// pre-zeroing the `<= SMALL_IO_STACK_BUF` stack buffer before overwriting it.
    #[inline]
    pub(super) fn try_from_user(src: *const u8, len: usize) -> Result<Self, SyscallError> {
        if len <= SMALL_IO_STACK_BUF {
            let mut out = Self::Stack {
                buf: core::mem::MaybeUninit::uninit(),
                len,
            };
            if let Self::Stack { ref mut buf, .. } = out {
                // SAFETY: `len <= SMALL_IO_STACK_BUF`; `copy_from_user_uninit`
                // initializes every byte in `[..len]` before returning `Ok(())`.
                // lint-repr-c-copy: allow (MaybeUninit<u8> byte slice, zero padding)
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        buf.as_mut_ptr().cast::<core::mem::MaybeUninit<u8>>(),
                        len,
                    )
                };
                crate::usercopy::copy_from_user_uninit(dst, src)
                    .map_err(|_| SyscallError::EFAULT)?;
            }
            Ok(out)
        } else {
            let mut tmp = Self::Heap(try_admitted_zeroed_io_buffer(len)?);
            copy_from_user(tmp.as_mut_slice(), src)?;
            Ok(tmp)
        }
    }

    /// Stage scatter-gather `iovs` totaling `total_req` bytes directly into stack
    /// memory without pre-zeroing when `total_req <= SMALL_IO_STACK_BUF`.
    pub(super) fn try_from_user_iovecs(
        iovs: &[Iovec],
        total_req: usize,
    ) -> Result<Self, SyscallError> {
        if total_req <= SMALL_IO_STACK_BUF {
            let mut out = Self::Stack {
                buf: core::mem::MaybeUninit::uninit(),
                len: total_req,
            };
            if let Self::Stack { ref mut buf, .. } = out {
                // lint-repr-c-copy: allow (MaybeUninit<u8> byte slice, zero padding)
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        buf.as_mut_ptr().cast::<core::mem::MaybeUninit<u8>>(),
                        total_req,
                    )
                };
                let mut off = 0usize;
                for iov in iovs {
                    if off >= total_req {
                        break;
                    }
                    if iov.iov_len == 0 {
                        continue;
                    }
                    let take = iov.iov_len.min(total_req - off);
                    crate::usercopy::copy_from_user_uninit(
                        &mut dst[off..off + take],
                        iov.iov_base as *const u8,
                    )
                    .map_err(|_| SyscallError::EFAULT)?;
                    off += take;
                }
                if off != total_req {
                    return Err(SyscallError::EINVAL);
                }
            }
            Ok(out)
        } else {
            let mut tmp = Self::Heap(try_admitted_zeroed_io_buffer(total_req)?);
            let mut off = 0usize;
            for iov in iovs {
                if off >= total_req {
                    break;
                }
                if iov.iov_len == 0 {
                    continue;
                }
                let take = iov.iov_len.min(total_req - off);
                copy_from_user(
                    &mut tmp.as_mut_slice()[off..off + take],
                    iov.iov_base as *const u8,
                )?;
                off += take;
            }
            Ok(tmp)
        }
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Stack { buf, len } => {
                // SAFETY: `try_zeroed` initialized the exact `[..*len]` prefix.
                // lint-repr-c-copy: allow (u8 byte slice, zero padding)
                unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), *len) }
            }
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    #[inline]
    pub(super) fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Stack { buf, len } => {
                // SAFETY: `try_zeroed` initialized the exact `[..*len]` prefix.
                // lint-repr-c-copy: allow (u8 byte slice, zero padding)
                unsafe { core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), *len) }
            }
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Stack { len, .. } => *len,
            Self::Heap(vec) => vec.len(),
        }
    }
}

/// Linux `struct iov_iter` (`ITER_IOVEC` / `ITER_UBUF`) cursor for streaming
/// scatter-gather usercopy without allocating full-transfer stack scratch buffers.
///
/// Supports O(1) progression (`advance`), rollback (`revert`), and atomic-chunk
/// streaming (`copy_from_iter*` / `copy_to_iter*`) across arbitrary `Iovec`
/// slices while transparently skipping zero-length segments.
#[derive(Clone, Copy)]
pub(super) struct UserIovIter<'a> {
    iovs: &'a [Iovec],
    idx: usize,
    offset: usize,
    remaining: usize,
}

impl<'a> UserIovIter<'a> {
    /// Build a cursor spanning all entries in `iovs`, failing with `EINVAL`
    /// if the total length overflows `isize::MAX` (POSIX `SSIZE_MAX` limit).
    pub(super) fn new(iovs: &'a [Iovec]) -> Result<Self, SyscallError> {
        let mut total = 0usize;
        for entry in iovs {
            total = total
                .checked_add(entry.iov_len)
                .ok_or(SyscallError::EINVAL)?;
            if total > isize::MAX as usize {
                return Err(SyscallError::EINVAL);
            }
        }
        let mut iter = Self {
            iovs,
            idx: 0,
            offset: 0,
            remaining: total,
        };
        iter.skip_empty();
        Ok(iter)
    }

    #[inline]
    pub(super) fn remaining(&self) -> usize {
        self.remaining
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.remaining == 0
    }

    #[inline]
    fn skip_empty(&mut self) {
        while self.idx < self.iovs.len() && self.offset >= self.iovs[self.idx].iov_len {
            self.idx += 1;
            self.offset = 0;
        }
    }

    /// Advance the cursor forward by `n` bytes (mirrors Linux `iov_iter_advance`).
    pub(super) fn advance(&mut self, n: usize) {
        let mut todo = n.min(self.remaining);
        self.remaining -= todo;
        while todo > 0 && self.idx < self.iovs.len() {
            let seg_left = self.iovs[self.idx].iov_len - self.offset;
            if todo < seg_left {
                self.offset += todo;
                return;
            }
            todo -= seg_left;
            self.idx += 1;
            self.offset = 0;
        }
        self.skip_empty();
    }

    /// Rewind the cursor backward by `n` bytes (mirrors Linux `iov_iter_revert`),
    /// clamped to the start of `iovs`.
    pub(super) fn revert(&mut self, mut n: usize) {
        while n > 0 {
            if self.offset > 0 {
                let back = n.min(self.offset);
                self.offset -= back;
                self.remaining += back;
                n -= back;
            } else if self.idx > 0 {
                self.idx -= 1;
                let seg_len = self.iovs[self.idx].iov_len;
                let back = n.min(seg_len);
                self.offset = seg_len - back;
                self.remaining += back;
                n -= back;
            } else {
                break;
            }
        }
        self.skip_empty();
    }

    /// Stream up to `dst.len().min(self.remaining)` bytes from user iovecs into
    /// `dst` using `copy_in`. On error, `self` is left unchanged.
    pub(super) fn copy_from_iter_with<F>(
        &mut self,
        dst: &mut [u8],
        mut copy_in: F,
    ) -> Result<usize, SyscallError>
    where
        F: FnMut(&mut [u8], *const u8) -> Result<(), SyscallError>,
    {
        let target = dst.len().min(self.remaining);
        if target == 0 {
            return Ok(0);
        }
        let mut cursor = *self;
        let mut copied = 0usize;
        while copied < target {
            cursor.skip_empty();
            let seg = &cursor.iovs[cursor.idx];
            let chunk = (seg.iov_len - cursor.offset).min(target - copied);
            let src_addr = (seg.iov_base as usize)
                .checked_add(cursor.offset)
                .ok_or(SyscallError::EFAULT)?;
            let src_ptr = src_addr as *const u8;
            copy_in(&mut dst[copied..copied + chunk], src_ptr)?;
            copied += chunk;
            cursor.advance(chunk);
        }
        *self = cursor;
        Ok(copied)
    }

    /// Stream up to `dst.len().min(self.remaining)` bytes into uninitialized
    /// scratch storage without pre-zeroing. On error, `self` is left unchanged.
    ///
    /// # Safety
    /// Whenever `copy_in(out, src)` returns `Ok(())`, it must have initialized
    /// every byte in `out`.
    pub(super) unsafe fn copy_from_iter_uninit_with<'b, F>(
        &mut self,
        dst: &'b mut [core::mem::MaybeUninit<u8>],
        mut copy_in: F,
    ) -> Result<&'b [u8], SyscallError>
    where
        F: FnMut(&mut [core::mem::MaybeUninit<u8>], *const u8) -> Result<(), SyscallError>,
    {
        let target = dst.len().min(self.remaining);
        if target == 0 {
            return Ok(&[]);
        }
        let mut cursor = *self;
        let mut copied = 0usize;
        while copied < target {
            cursor.skip_empty();
            let seg = &cursor.iovs[cursor.idx];
            let chunk = (seg.iov_len - cursor.offset).min(target - copied);
            let src_addr = (seg.iov_base as usize)
                .checked_add(cursor.offset)
                .ok_or(SyscallError::EFAULT)?;
            let src_ptr = src_addr as *const u8;
            copy_in(&mut dst[copied..copied + chunk], src_ptr)?;
            copied += chunk;
            cursor.advance(chunk);
        }
        *self = cursor;
        // SAFETY: caller guarantees `copy_in` initializes every byte of `out` on `Ok(())`,
        // so `dst[..copied]` is fully initialized.
        // lint-repr-c-copy: allow (initialized u8 byte slice, zero padding)
        Ok(unsafe { core::slice::from_raw_parts(dst.as_ptr().cast::<u8>(), copied) })
    }

    /// Stream up to `src.len().min(self.remaining)` bytes from `src` into user
    /// iovecs using `copy_out`. On error, `self` is left unchanged.
    pub(super) fn copy_to_iter_with<F>(
        &mut self,
        src: &[u8],
        mut copy_out: F,
    ) -> Result<usize, SyscallError>
    where
        F: FnMut(*mut u8, &[u8]) -> Result<(), SyscallError>,
    {
        let target = src.len().min(self.remaining);
        if target == 0 {
            return Ok(0);
        }
        let mut cursor = *self;
        let mut copied = 0usize;
        while copied < target {
            cursor.skip_empty();
            let seg = &cursor.iovs[cursor.idx];
            let chunk = (seg.iov_len - cursor.offset).min(target - copied);
            let dst_addr = (seg.iov_base as usize)
                .checked_add(cursor.offset)
                .ok_or(SyscallError::EFAULT)?;
            let dst_ptr = dst_addr as *mut u8;
            copy_out(dst_ptr, &src[copied..copied + chunk])?;
            copied += chunk;
            cursor.advance(chunk);
        }
        *self = cursor;
        Ok(copied)
    }

    #[inline]
    pub(super) fn copy_from_iter(&mut self, dst: &mut [u8]) -> Result<usize, SyscallError> {
        self.copy_from_iter_with(dst, |out, src| copy_from_user(out, src))
    }

    #[inline]
    pub(super) fn copy_from_iter_uninit<'b>(
        &mut self,
        dst: &'b mut [core::mem::MaybeUninit<u8>],
    ) -> Result<&'b [u8], SyscallError> {
        // SAFETY: `copy_from_user_uninit` initializes every byte of `out` on `Ok(())`.
        unsafe {
            self.copy_from_iter_uninit_with(dst, |out, src| {
                crate::usercopy::copy_from_user_uninit(out, src).map_err(|_| SyscallError::EFAULT)
            })
        }
    }

    #[inline]
    pub(super) fn copy_to_iter(&mut self, src: &[u8]) -> Result<usize, SyscallError> {
        self.copy_to_iter_with(src, |dst, bytes| copy_to_user(dst, bytes))
    }
}

/// executable regression probe: independently live blocking buffers
/// accumulate in the authoritative byte ledger and release exactly, including
/// the deallocation-before-uncharge owner ordering above.
pub fn run_transient_io_admission_self_test() {
    let before = mm::heap_class_snapshot(mm::HeapClass::BlockingIo);

    // Preserve the public 1 MiB read/write contract together with the largest
    // legal iovec descriptor array. Allocator metadata is part of the proof;
    // a nominal 1 MiB class limit would reject the historical maximum.
    let worst_rw = mm::vec_charge_bytes::<u8>(MAX_RW_SIZE).expect("max rw charge");
    let worst_iov = mm::vec_charge_bytes::<Iovec>(IOV_MAX).expect("max iovec charge");
    let worst_transaction = worst_rw
        .checked_add(worst_iov)
        .expect("max I/O transaction charge overflow");
    assert!(
        mm::HeapClass::BlockingIo.limit_bytes() >= worst_transaction,
        "BlockingIo ceiling must preserve the 1 MiB + IOV_MAX contract"
    );

    let first = try_admitted_zeroed_io_buffer(4096).expect("first admitted I/O buffer");
    let first_bytes = first.admitted_bytes();
    let after_first = mm::heap_class_snapshot(mm::HeapClass::BlockingIo);
    assert_eq!(
        after_first.reserved_bytes,
        before.reserved_bytes + first_bytes
    );

    let second =
        try_admitted_vec::<u64>(mm::HeapClass::BlockingIo, 64).expect("second admitted buffer");
    let second_bytes = second.admitted_bytes();
    let after_second = mm::heap_class_snapshot(mm::HeapClass::BlockingIo);
    assert_eq!(
        after_second.reserved_bytes,
        after_first.reserved_bytes + second_bytes
    );

    drop(second);
    assert_eq!(
        mm::heap_class_snapshot(mm::HeapClass::BlockingIo),
        after_first
    );
    drop(first);
    assert_eq!(mm::heap_class_snapshot(mm::HeapClass::BlockingIo), before);
}

#[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
mod io_scratch_buffer_tests {
    use super::*;

    #[test]
    fn small_io_scratch_buffer_uses_stack_without_blocking_io_charge() {
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let before = mm::heap_class_snapshot(mm::HeapClass::BlockingIo);

        let mut small = IoScratchBuffer::try_zeroed(SMALL_IO_STACK_BUF)
            .expect("256-byte scratch buffer must use stack");
        assert_eq!(small.len(), SMALL_IO_STACK_BUF);
        assert!(small.as_slice().iter().all(|&b| b == 0));
        small.as_mut_slice()[0] = 0x5a;
        assert_eq!(small.as_slice()[0], 0x5a);
        assert_eq!(
            mm::heap_class_snapshot(mm::HeapClass::BlockingIo),
            before,
            "stack scratch buffer must consume zero BlockingIo heap admission"
        );
        drop(small);

        let large_len = SMALL_IO_STACK_BUF + 1;
        let large = IoScratchBuffer::try_zeroed(large_len)
            .expect("buffer above stack threshold must use admitted heap");
        assert_eq!(large.len(), large_len);
        assert!(large.as_slice().iter().all(|&b| b == 0));
        let during_large = mm::heap_class_snapshot(mm::HeapClass::BlockingIo);
        assert!(
            during_large.reserved_bytes > before.reserved_bytes,
            "buffer above stack threshold must reserve BlockingIo heap admission"
        );
        drop(large);
        assert_eq!(mm::heap_class_snapshot(mm::HeapClass::BlockingIo), before);
    }

    #[test]
    fn user_iov_iter_streams_advances_and_reverts_across_empty_segments() {
        let mut seg0 = [b'a', b'b', b'c'];
        let mut seg2 = [b'd', b'e', b'f', b'g'];
        let iovs = [
            Iovec {
                iov_base: seg0.as_ptr(),
                iov_len: seg0.len(),
            },
            Iovec {
                iov_base: core::ptr::null(),
                iov_len: 0,
            },
            Iovec {
                iov_base: seg2.as_ptr(),
                iov_len: seg2.len(),
            },
        ];

        let mut iter = UserIovIter::new(&iovs).expect("valid iovecs");
        assert_eq!(iter.remaining(), 7);

        let mut chunk = [0u8; 5];
        let n = iter
            .copy_from_iter_with(&mut chunk, |dst, src| {
                // SAFETY: `src` points into local test arrays above.
                // lint-repr-c-copy: allow (hosted test raw u8 byte copy, zero padding)
                unsafe {
                    core::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len());
                }
                Ok(())
            })
            .expect("stream first 5 bytes");
        assert_eq!(n, 5);
        assert_eq!(&chunk, b"abcde");
        assert_eq!(iter.remaining(), 2);

        // Revert 3 bytes back across the empty middle segment into seg0.
        iter.revert(3);
        assert_eq!(iter.remaining(), 5);
        let mut rest = [0u8; 5];
        let n2 = iter
            .copy_from_iter_with(&mut rest, |dst, src| {
                // lint-repr-c-copy: allow (hosted test raw u8 byte copy, zero padding)
                unsafe {
                    core::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len());
                }
                Ok(())
            })
            .expect("re-read reverted 5 bytes");
        assert_eq!(n2, 5);
        assert_eq!(&rest, b"cdefg");
        assert!(iter.is_empty());

        // Scatter write back into seg0 + seg2 via copy_to_iter_with.
        let mut witer = UserIovIter::new(&iovs).expect("valid write iovecs");
        let written = witer
            .copy_to_iter_with(b"1234567", |dst, src| {
                // lint-repr-c-copy: allow (hosted test raw u8 byte copy, zero padding)
                unsafe {
                    core::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
                }
                Ok(())
            })
            .expect("scatter write");
        assert_eq!(written, 7);
        assert_eq!(&seg0, b"123");
        assert_eq!(&seg2, b"4567");
    }

    #[test]
    fn user_iov_iter_preserves_cursor_on_copy_error_and_rejects_overflow() {
        let overflow = [
            Iovec {
                iov_base: core::ptr::null(),
                iov_len: usize::MAX,
            },
            Iovec {
                iov_base: core::ptr::null(),
                iov_len: 1,
            },
        ];
        assert_eq!(
            UserIovIter::new(&overflow).err(),
            Some(SyscallError::EINVAL)
        );
        let over_ssize = [Iovec {
            iov_base: core::ptr::null(),
            iov_len: (isize::MAX as usize) + 1,
        }];
        assert_eq!(
            UserIovIter::new(&over_ssize).err(),
            Some(SyscallError::EINVAL)
        );

        // Checked arithmetic must reject wrapping user addresses with EFAULT.
        let wrap_iov = [Iovec {
            iov_base: usize::MAX as *const u8,
            iov_len: 4,
        }];
        let mut wrap_iter = UserIovIter::new(&wrap_iov).expect("length valid");
        wrap_iter.advance(1);
        let mut tmp = [0u8; 2];
        assert_eq!(
            wrap_iter.copy_from_iter_with(&mut tmp, |_, _| Ok(())),
            Err(SyscallError::EFAULT)
        );

        let seg = [1u8, 2, 3, 4];
        let iovs = [
            Iovec {
                iov_base: seg.as_ptr(),
                iov_len: 2,
            },
            Iovec {
                iov_base: unsafe { seg.as_ptr().add(2) },
                iov_len: 2,
            },
        ];
        let mut iter = UserIovIter::new(&iovs).expect("valid");
        let mut dst = [0u8; 4];
        let mut calls = 0usize;
        let err = iter.copy_from_iter_with(&mut dst, |out, src| {
            calls += 1;
            if calls == 2 {
                return Err(SyscallError::EFAULT);
            }
            // lint-repr-c-copy: allow (hosted test raw u8 byte copy, zero padding)
            unsafe {
                core::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), out.len());
            }
            Ok(())
        });
        assert_eq!(err, Err(SyscallError::EFAULT));
        // Cursor must remain untouched on mid-chunk EFAULT.
        assert_eq!(iter.remaining(), 4);
    }
}

// ============================================================================
// Syscall 帧访问（供 clone/fork 使用）
// ============================================================================

/// Syscall 帧结构（与 arch::syscall 中的布局一致）
///
/// 表示 syscall_entry_stub 保存到内核栈上的寄存器帧。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SyscallFrame {
    pub rax: u64, // 0x00: 系统调用号 / 返回值
    pub rcx: u64, // 0x08: 用户 RIP (syscall 保存)
    pub rdx: u64, // 0x10: arg2
    pub rbx: u64, // 0x18: callee-saved
    pub rsp: u64, // 0x20: 用户 RSP
    pub rbp: u64, // 0x28: callee-saved
    pub rsi: u64, // 0x30: arg1
    pub rdi: u64, // 0x38: arg0
    pub r8: u64,  // 0x40: arg4
    pub r9: u64,  // 0x48: arg5
    pub r10: u64, // 0x50: arg3
    pub r11: u64, // 0x58: 用户 RFLAGS (syscall 保存)
    pub r12: u64, // 0x60: callee-saved
    pub r13: u64, // 0x68: callee-saved
    pub r14: u64, // 0x70: callee-saved
    pub r15: u64, // 0x78: callee-saved
}

/// 获取当前 syscall 帧的回调类型
///
/// 由 arch 模块注册，用于 clone/fork 读取调用者的寄存器状态
pub type GetSyscallFrameCallback = fn() -> Option<&'static SyscallFrame>;

/// 全局 syscall 帧回调
pub(super) static SYSCALL_FRAME_CALLBACK: spin::Mutex<Option<GetSyscallFrameCallback>> =
    spin::Mutex::new(None);

/// 注册获取 syscall 帧的回调
///
/// 由 arch 模块在初始化时调用
pub fn register_syscall_frame_callback(cb: GetSyscallFrameCallback) {
    *SYSCALL_FRAME_CALLBACK.lock() = Some(cb);
}

/// 获取当前 syscall 帧
///
/// 仅在 syscall 处理期间有效，用于 clone/fork
pub(super) fn get_current_syscall_frame() -> Option<&'static SyscallFrame> {
    if let Some(cb) = *SYSCALL_FRAME_CALLBACK.lock() {
        cb()
    } else {
        None
    }
}

/// Execute a closure with the current syscall frame.
///
/// Prevents the frame reference from escaping the active syscall window.
/// The internal callback still returns `&'static SyscallFrame` for ABI
/// compatibility, but this wrapper ensures callers cannot store the reference.
///
/// # Arguments
///
/// * `f` - Closure receiving `&SyscallFrame`, executed only if a frame is active.
///
/// # Returns
///
/// `Some(R)` with the closure's return value, or `None` if no frame is active.
pub fn with_current_syscall_frame<F, R>(f: F) -> Option<R>
where
    F: FnOnce(&SyscallFrame) -> R,
{
    get_current_syscall_frame().map(f)
}

/// Materialize live hardware FPU/SIMD/XSAVE state into the current task's
/// 64B-aligned syscall-stack FPU slot BEFORE acquiring any PCB lock.
///
/// Must be called with ZERO PCB locks held and interrupts enabled so that if
/// lazy FPU switching has `CR0.TS == 1`, `#NM` (`device_not_available`)
/// can cleanly transfer FPU ownership via `try_lock` without self-contending
/// on the caller's own PCB lock.
#[inline]
pub fn materialize_current_syscall_fpu() {
    #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
    if let Some(frame) = get_current_syscall_frame() {
        let fx_ptr = (frame as *const SyscallFrame as usize + SYSCALL_FRAME_BYTES) as *mut u8;
        // SAFETY: `syscall_entry_stub` reserves 832B (64B-aligned) immediately
        // above `SyscallFrame` on this task's kernel stack; interrupts are
        // enabled and no PCB lock is held so `#NM` can settle `CR0.TS` cleanly.
        unsafe {
            crate::fpu::save_fpu_state_syscall(fx_ptr);
        }
    }
}

/// Lock-free read-only access to both the active `SyscallFrame` and its
/// adjacent 64B-aligned 832-byte FPU/XSAVE area on the kernel stack.
///
/// Callers (`fork`, `clone`) MUST invoke [`materialize_current_syscall_fpu`]
/// before acquiring any PCB lock so `fx` already holds the live user FPU state
/// without executing FPU instructions (which could raise `#NM`) under a lock.
pub fn with_current_syscall_frame_and_fpu<F, R>(f: F) -> Option<R>
where
    F: FnOnce(&SyscallFrame, &[u8; crate::fpu::FPU_STATE_SIZE]) -> R,
{
    let frame = get_current_syscall_frame()?;
    // SAFETY: `arch::syscall::syscall_entry_stub` places the 64B-aligned
    // `FPU_STATE_SIZE`-byte save area immediately above the 128-byte
    // `SyscallFrame` on the current task's kernel stack for the full syscall duration,
    // and the caller already materialized live FPU via `materialize_current_syscall_fpu`.
    let fx = unsafe {
        &*((frame as *const SyscallFrame as usize + SYSCALL_FRAME_BYTES)
            as *const [u8; crate::fpu::FPU_STATE_SIZE])
    };
    Some(f(frame, fx))
}

// ============================================================================
// M0 item 5: MUTABLE syscall-frame access (signal-handler delivery)
// ============================================================================

/// The 512-byte FXSAVE area lives immediately ABOVE the `SyscallFrame` on the
/// kernel stack (the syscall entry stub `fxsave64`s the user FPU there). The frame
/// is exactly `size_of::<SyscallFrame>()` (128) bytes.
pub(super) const SYSCALL_FRAME_BYTES: usize = core::mem::size_of::<SyscallFrame>();

/// Callback (registered by arch): MUTABLE access to the current syscall frame, gated
/// by the owner PID. Returns the raw frame pointer or `None` (fail-closed).
pub type GetSyscallFrameMutCallback = fn(expected_pid: u64) -> Option<*mut SyscallFrame>;
/// Callback (registered by arch): record the PID owning the current frame.
pub type SetFrameOwnerCallback = fn(pid: u64);
/// Callback (registered by arch): read this CPU's raw `(frame_ptr, owner_pid)` binding.
pub type GetFrameBindingCallback = fn() -> (u64, u64);
/// Callback (registered by arch): write this CPU's raw `(frame_ptr, owner_pid)` binding.
pub type SetFrameBindingCallback = fn(frame_ptr: u64, owner_pid: u64);

// LOCK-FREE callback storage. `set_syscall_frame_owner` runs on EVERY syscall entry,
// so a `Mutex` here would be per-syscall global contention under SMP. The callbacks
// are registered exactly once during arch boot init and never change, so `spin::Once`
// (a lock-free atomic-state read after init, no fn-ptr-to-int cast / transmute) fits.
pub(super) static SYSCALL_FRAME_MUT_CALLBACK: spin::Once<GetSyscallFrameMutCallback> =
    spin::Once::new();
pub(super) static SET_FRAME_OWNER_CALLBACK: spin::Once<SetFrameOwnerCallback> = spin::Once::new();
// M0 item 5 (1b-2): raw frame-binding get/set (snapshot at entry, republish on resume).
pub(super) static GET_FRAME_BINDING_CALLBACK: spin::Once<GetFrameBindingCallback> =
    spin::Once::new();
pub(super) static SET_FRAME_BINDING_CALLBACK: spin::Once<SetFrameBindingCallback> =
    spin::Once::new();

/// Register the mutable-frame accessor (arch → kernel_core). Called once at boot.
pub fn register_syscall_frame_mut_callback(cb: GetSyscallFrameMutCallback) {
    SYSCALL_FRAME_MUT_CALLBACK.call_once(|| cb);
}
/// Register the frame-owner setter (arch → kernel_core). Called once at boot.
pub fn register_set_frame_owner_callback(cb: SetFrameOwnerCallback) {
    SET_FRAME_OWNER_CALLBACK.call_once(|| cb);
}
/// Register the raw frame-binding reader (arch → kernel_core). Called once at boot.
pub fn register_get_frame_binding_callback(cb: GetFrameBindingCallback) {
    GET_FRAME_BINDING_CALLBACK.call_once(|| cb);
}
/// Register the raw frame-binding writer (arch → kernel_core). Called once at boot.
pub fn register_set_frame_binding_callback(cb: SetFrameBindingCallback) {
    SET_FRAME_BINDING_CALLBACK.call_once(|| cb);
}

/// Callback (registered by arch) staging this CPU's pending FS/GS bases that
/// the SYSRET epilogue commits to the MSRs. Used by arch_prctl (W3) and exec TLS reset
/// (W4); kernel_core cannot depend on `arch` directly.
pub type StagePendingTlsBasesCallback = fn(fs_base: u64, gs_base: u64);
pub(super) static STAGE_PENDING_TLS_BASES_CALLBACK: spin::Once<StagePendingTlsBasesCallback> =
    spin::Once::new();
/// Register the FS/GS staging writer (arch → kernel_core). Called once at boot.
pub fn register_stage_pending_tls_bases_callback(cb: StagePendingTlsBasesCallback) {
    STAGE_PENDING_TLS_BASES_CALLBACK.call_once(|| cb);
}
/// Stage and commit the running task's FS/GS bases (returns `true` if
/// the arch callback ran and committed the live MSRs; `false` only before arch
/// registers the callback).
#[inline]
pub(crate) fn stage_pending_tls_bases(fs_base: u64, gs_base: u64) -> bool {
    if let Some(&cb) = STAGE_PENDING_TLS_BASES_CALLBACK.get() {
        cb(fs_base, gs_base);
        true
    } else {
        false
    }
}

/// Callback (registered by `arch`) synchronizing the current CPU's hardware
/// debug registers (`DR0..DR3`, `DR6`, `DR7`) with the running task's
/// `Process::active_debug_regs()` on ptrace resume and `execve`.
pub type SyncCurrentDebugRegsCallback = fn(Option<crate::process::ActiveDebugRegs>);
pub(super) static SYNC_CURRENT_DEBUG_REGS_CALLBACK: spin::Once<SyncCurrentDebugRegsCallback> =
    spin::Once::new();
/// Register the per-CPU debug-register sync callback (`arch` -> `kernel_core`).
pub fn register_sync_current_debug_regs_callback(cb: SyncCurrentDebugRegsCallback) {
    SYNC_CURRENT_DEBUG_REGS_CALLBACK.call_once(|| cb);
}
/// Apply (`Some`) or scrub (`None`) the current CPU's hardware debug registers.
#[inline]
pub(crate) fn sync_current_debug_regs(regs: Option<crate::process::ActiveDebugRegs>) {
    if let Some(&cb) = SYNC_CURRENT_DEBUG_REGS_CALLBACK.get() {
        cb(regs);
    }
}

/// M0 item 5 (1b-2): read this CPU's live `(frame_ptr, owner_pid)` binding (or `(0, 0)`
/// if the callback is unregistered). Used to snapshot the binding at syscall entry.
#[inline]
pub fn current_syscall_frame_binding() -> (u64, u64) {
    GET_FRAME_BINDING_CALLBACK.get().map_or((0, 0), |&cb| cb())
}

/// M0 item 5 (1b-2): republish this CPU's `(frame_ptr, owner_pid)` binding from a
/// PCB-saved pair, so the owner-checked mutable accessor yields the live frame after a
/// blocked syscall has resumed (the block zeroed the per-CPU `frame_ptr`).
#[inline]
pub fn publish_syscall_frame_binding(frame_ptr: u64, owner_pid: u64) {
    if let Some(&cb) = SET_FRAME_BINDING_CALLBACK.get() {
        cb(frame_ptr, owner_pid);
    }
}

/// M0 item 5 (1b-2): a frame binding is usable iff the pointer is non-null AND owned by
/// the expected task. Shared by the entry-snapshot gate and the return-tail republish so
/// the two can never diverge.
#[inline]
pub fn is_valid_frame_binding(frame_ptr: u64, owner_pid: u64, expected_pid: ProcessId) -> bool {
    frame_ptr != 0 && owner_pid == expected_pid as u64
}

/// M0 #5 (1b-2) self-test: the frame-binding validity predicate AND the arch
/// get/set-binding callback wiring. The republish path only matters on the
/// blocked-resume return tail — which a green boot / musl gate never exercises — so a
/// silent mis-registration of either callback would be invisible to build/test/boot.
/// This exercises both directions of the predicate and a live per-CPU round-trip,
/// restoring the original binding BEFORE asserting so a failure can never strand a
/// bogus per-CPU `frame_ptr`.
pub fn run_saved_frame_binding_self_test() {
    // Predicate: a null pointer never binds (fail-closed defer); an owner mismatch
    // never binds (no cross-task frame redirect); a non-null pointer owned by the
    // expected task binds.
    assert!(
        !is_valid_frame_binding(0, 7, 7),
        "1b-2: null frame_ptr must not bind"
    );
    assert!(
        !is_valid_frame_binding(0x1000, 8, 7),
        "1b-2: owner mismatch must not bind"
    );
    assert!(
        is_valid_frame_binding(0x1000, 7, 7),
        "1b-2: matching non-null binding must bind"
    );

    // Arch round-trip: the get/set-binding callbacks must be registered and write BOTH
    // fields on this CPU. Snapshot the live binding (0 in the boot self-test context),
    // round-trip a sentinel, then RESTORE — the whole snapshot→sentinel→restore window is
    // held under `without_interrupts` so no IRQ on this CPU can ever observe the sentinel
    // in the live per-CPU slot (defense even though no IRQ path reads `frame_ptr`).
    let (rt_ptr, rt_owner) = x86_64::instructions::interrupts::without_interrupts(|| {
        let (orig_ptr, orig_owner) = current_syscall_frame_binding();
        publish_syscall_frame_binding(0xFACE_F00D, 4242);
        let rt = current_syscall_frame_binding();
        publish_syscall_frame_binding(orig_ptr, orig_owner);
        rt
    });
    assert_eq!(rt_ptr, 0xFACE_F00D, "1b-2: frame_ptr binding round-trip");
    assert_eq!(rt_owner, 4242, "1b-2: frame_owner binding round-trip");
}

/// Record `pid` as the owner of the current syscall frame. Called once at the top of
/// the dispatcher so the mutable accessor can reject a stale cross-task frame.
/// Lock-free (a `spin::Once::get` is an atomic-state load after init).
pub fn set_syscall_frame_owner(pid: ProcessId) {
    if let Some(&cb) = SET_FRAME_OWNER_CALLBACK.get() {
        cb(pid as u64);
    }
}

/// Execute a closure with MUTABLE access to the current syscall frame AND its FPU
/// save area, but ONLY when the frame is live and owned by `expected_pid`.
///
/// **R175 D0-CROSS-1 FIX:** This accessor now reads the frame pointer from the PCB's
/// `saved_frame_ptr`/`saved_frame_owner` fields (task-bound storage) rather than
/// from the per-CPU `SYSCALL_PERCPU[current_cpu_id()]` slot. This eliminates the
/// cross-CPU corruption risk: if the target task migrates to a different CPU, the
/// PCB-stored pointer remains correct, whereas the old per-CPU accessor would index
/// the wrong CPU's slot and potentially corrupt an unrelated task's frame.
///
/// Returns `None` when no valid frame is present (task not in syscall, or frame_owner
/// validation fails), safely deferring signal delivery to the next syscall return.
///
/// The closure receives `(&mut SyscallFrame, &mut [u8; 512] fxsave_area)`.
///
/// # Safety
/// The frame pointer must remain valid for the closure's duration. All call sites
/// are from syscall-return paths where the task is actively executing the syscall.
pub fn with_current_syscall_frame_mut<F, R>(expected_pid: ProcessId, f: F) -> Option<R>
where
    F: FnOnce(&mut SyscallFrame, &mut [u8; crate::fpu::FPU_STATE_SIZE]) -> R,
{
    // Read frame pointer from PCB (task-bound), not per-CPU slot.
    // This requires locking the Process, which all call sites can do safely.
    let proc_arc = crate::process::get_process(expected_pid)?;
    let proc = proc_arc.lock();

    let frame_ptr = proc.saved_frame_ptr;
    let owner = proc.saved_frame_owner;

    // Validate: frame must be live (ptr != 0) and owned by the expected task.
    if frame_ptr == 0 || owner != expected_pid as u64 {
        return None;
    }

    // Drop lock before accessing frame (frame is on kernel stack, stable during syscall).
    drop(proc);

    // SAFETY: We validated `frame_ptr` is non-zero and owned by `expected_pid`.
    // The frame is on the task's kernel stack and remains valid during syscall execution.
    // The 64B-aligned FPU/XSAVE area (832 bytes) sits immediately above the 128-byte frame.
    // Materialize live hardware FPU into the slot before calling `f`, then immediately
    // commit any mutations (e.g. `rt_sigreturn`, `execve`) back to live hardware FPU.
    // Runs with NO PCB lock held and interrupts enabled so R69-2 lazy FPU (`CR0.TS=1`)
    // can settle ownership via `#NM` without blocking or deadlocking.
    #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
    unsafe {
        let frame = &mut *(frame_ptr as *mut SyscallFrame);
        let fx_ptr = (frame_ptr as usize + SYSCALL_FRAME_BYTES) as *mut u8;
        crate::fpu::save_fpu_state_syscall(fx_ptr);
        let fx = &mut *(fx_ptr as *mut [u8; crate::fpu::FPU_STATE_SIZE]);
        let out = f(frame, fx);
        crate::fpu::restore_fpu_state(fx_ptr);
        Some(out)
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
    unsafe {
        let frame = &mut *(frame_ptr as *mut SyscallFrame);
        let fx = &mut *((frame_ptr as usize + SYSCALL_FRAME_BYTES)
            as *mut [u8; crate::fpu::FPU_STATE_SIZE]);
        Some(f(frame, fx))
    }
}

/// Mutate ONLY the general-purpose `SyscallFrame` registers using an already-held
/// `ProcessArc` (no `PROCESS_TABLE.read()`, no `xsave64`, no `xrstor64`).
pub(super) fn with_current_syscall_frame_regs_mut<F, R>(
    expected_pid: ProcessId,
    proc_arc: &ProcessArc,
    f: F,
) -> Option<R>
where
    F: FnOnce(&mut SyscallFrame) -> R,
{
    let frame_ptr = {
        let proc = proc_arc.lock();
        if proc.saved_frame_ptr == 0 || proc.saved_frame_owner != expected_pid as u64 {
            return None;
        }
        proc.saved_frame_ptr
    };
    unsafe {
        let frame = &mut *(frame_ptr as *mut SyscallFrame);
        Some(f(frame))
    }
}

/// Snapshot `SyscallFrame` + live hardware FPU state without issuing a redundant
/// trailing `xrstor64` (read-only FPU capture for signal frame construction).
pub(super) fn with_current_syscall_frame_read_fpu<F, R>(
    expected_pid: ProcessId,
    proc_arc: &ProcessArc,
    f: F,
) -> Option<R>
where
    F: FnOnce(&SyscallFrame, &[u8; crate::fpu::FPU_STATE_SIZE]) -> R,
{
    let frame_ptr = {
        let proc = proc_arc.lock();
        if proc.saved_frame_ptr == 0 || proc.saved_frame_owner != expected_pid as u64 {
            return None;
        }
        proc.saved_frame_ptr
    };
    #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
    unsafe {
        let frame = &*(frame_ptr as *const SyscallFrame);
        let fx_ptr = (frame_ptr as usize + SYSCALL_FRAME_BYTES) as *mut u8;
        crate::fpu::save_fpu_state_syscall(fx_ptr);
        let fx = &*(fx_ptr as *const [u8; crate::fpu::FPU_STATE_SIZE]);
        Some(f(frame, fx))
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
    unsafe {
        let frame = &*(frame_ptr as *const SyscallFrame);
        let fx = &*((frame_ptr as usize + SYSCALL_FRAME_BYTES)
            as *const [u8; crate::fpu::FPU_STATE_SIZE]);
        Some(f(frame, fx))
    }
}

/// Overwrite `SyscallFrame` and the entire 832B FPU/XSAVE area, committing live
/// hardware FPU via `restore_fpu_state` without a throwaway leading `xsave64`.
pub(super) fn with_current_syscall_frame_write_fpu<F, R>(
    expected_pid: ProcessId,
    proc_arc: &ProcessArc,
    f: F,
) -> Option<R>
where
    F: FnOnce(&mut SyscallFrame, &mut [u8; crate::fpu::FPU_STATE_SIZE]) -> R,
{
    let frame_ptr = {
        let proc = proc_arc.lock();
        if proc.saved_frame_ptr == 0 || proc.saved_frame_owner != expected_pid as u64 {
            return None;
        }
        proc.saved_frame_ptr
    };
    #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
    unsafe {
        let frame = &mut *(frame_ptr as *mut SyscallFrame);
        let fx_ptr = (frame_ptr as usize + SYSCALL_FRAME_BYTES) as *mut u8;
        let fx = &mut *(fx_ptr as *mut [u8; crate::fpu::FPU_STATE_SIZE]);
        let out = f(frame, fx);
        crate::fpu::restore_fpu_state(fx_ptr);
        Some(out)
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
    unsafe {
        let frame = &mut *(frame_ptr as *mut SyscallFrame);
        let fx = &mut *((frame_ptr as usize + SYSCALL_FRAME_BYTES)
            as *mut [u8; crate::fpu::FPU_STATE_SIZE]);
        Some(f(frame, fx))
    }
}

/// 管道创建回调类型
///
/// 由 ipc 模块注册：在预留 FD 与能力后、发布描述符前调用 `copyout(read_fd, write_fd)`，
/// 写回失败时直接取消预留，避免发布后再按 FD 号回滚误关并发兄弟线程复用的描述符。
pub type PipeCreateCallback = fn(
    flags: u32,
    copyout: &mut dyn FnMut(i32, i32) -> Result<(), SyscallError>,
    entry_proc: Option<&ProcessArc>,
) -> Result<(i32, i32), SyscallError>;

/// 文件描述符读取回调类型
///
/// 由 ipc 模块注册，处理管道等文件描述符的读取
/// The callback owns source commit ordering. It must copy the produced
/// bytes through `copyout` and advance/dequeue the source only after copyout
/// succeeds. This closes sibling-unmap races that bounds preflight cannot pin.
pub type FdReadCallback = fn(
    i32,
    &mut [u8],
    &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    Option<&ProcessArc>,
) -> Result<usize, SyscallError>;

/// 文件描述符写入回调类型
///
/// 由 ipc 模块注册，处理管道等文件描述符的写入
/// 参数: (fd, buf, entry_proc) -> bytes_written 或错误
pub type FdWriteCallback = fn(i32, &[u8], Option<&ProcessArc>) -> Result<usize, SyscallError>;

/// 文件描述符关闭回调类型
///
/// 由 ipc 模块注册，处理文件描述符的关闭
pub type FdCloseCallback = fn(i32, Option<&ProcessArc>) -> Result<(), SyscallError>;

/// Futex 操作回调类型
///
/// 由 ipc 模块注册。参数: (uaddr, private, request) -> result 或错误。
/// futex parity: `sys_futex` decodes the Linux op word into one
/// [`FutexRequest`] (see the futex section below) and hands it over whole.
pub type FutexCallback = fn(usize, bool, FutexRequest) -> Result<usize, SyscallError>;

/// VFS 打开文件回调类型
///
/// 由 vfs 模块注册，处理文件打开
/// 参数: (path, flags, mode) -> FileOps box 或错误
/// 返回的 FileOps 由 syscall 模块存入 fd_table
#[cfg(feature = "open_fault_probe")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OpenFaultProbe {
    None,
    DescriptorAllocation,
    CapabilityAllocation,
    LsmDenial,
    StaleCredentials,
    Success,
}

pub struct PreparedVfsOpen {
    pub(super) descriptor: FileDescriptor,
    pub(super) finalize: fn(&dyn crate::process::FileOps) -> Result<(), SyscallError>,
    /// Optional verified `(dev, ino, mode)` captured at the end of VFS open so
    /// `publish_prepared_open` can avoid a redundant `descriptor.stat()` call.
    pub(super) cached_stat: Option<(u64, u64, u32)>,
    #[cfg(feature = "open_fault_probe")]
    pub(super) probe: OpenFaultProbe,
}

impl PreparedVfsOpen {
    pub fn new(
        descriptor: FileDescriptor,
        finalize: fn(&dyn crate::process::FileOps) -> Result<(), SyscallError>,
    ) -> Self {
        Self {
            descriptor,
            finalize,
            cached_stat: None,
            #[cfg(feature = "open_fault_probe")]
            probe: OpenFaultProbe::None,
        }
    }

    pub fn with_cached_stat(mut self, dev: u64, ino: u64, mode: u32) -> Self {
        self.cached_stat = Some((dev, ino, mode));
        self
    }

    #[cfg(feature = "open_fault_probe")]
    pub fn with_fault_probe(mut self, probe: OpenFaultProbe) -> Self {
        self.probe = probe;
        self
    }

    pub(super) fn finish_after<Prepared>(
        self,
        preflight: impl FnOnce(&FileDescriptor) -> Result<Prepared, SyscallError>,
    ) -> Result<(FileDescriptor, Prepared), SyscallError> {
        let publication = preflight(&self.descriptor)?;
        (self.finalize)(self.descriptor.as_ref())?;
        Ok((self.descriptor, publication))
    }

    /// Non-truncate fast path: invoke the no-op finalizer before entering the
    /// single publication `Process` lock so credential check, capability
    /// allocation/installation, and FD commit all complete in ONE lock hold.
    pub(super) fn finish_no_truncate(
        self,
    ) -> Result<(FileDescriptor, Option<(u64, u64, u32)>), SyscallError> {
        (self.finalize)(self.descriptor.as_ref())?;
        Ok((self.descriptor, self.cached_stat))
    }
}

/// Single-lock process/fs/namespace snapshot captured in `sys_open_internal`
/// and passed to VFS so `OperationContext` does not re-acquire `Process.lock()`.
pub struct VfsOpenProcessSnapshot {
    pub pid: crate::process::ProcessId,
    pub tgid: crate::process::ProcessId,
    /// `None` when the caller omits the owned `ProcessArc` (e.g., `AT_FDCWD`
    /// open where `revalidate()` only resolves by `pid` on rare `snapshot_seq`
    /// mismatch).
    pub process: Option<crate::process::ProcessArc>,
    /// `None` denotes `ROOT_MNT_NAMESPACE` (avoids bouncing the global root
    /// mount namespace `Arc` refcount on every `open()`).
    pub mount_ns: Option<alloc::sync::Arc<crate::mount_namespace::MountNamespace>>,
    /// `None` denotes `ROOT_USER_NAMESPACE` (avoids bouncing the global root
    /// user namespace `Arc` refcount on every `open()`).
    pub user_ns: Option<alloc::sync::Arc<crate::user_namespace::UserNamespace>>,
    pub landlock_domain: Option<alloc::sync::Arc<crate::syscall::LandlockDomain>>,
    pub fs: crate::fs_context::FsContextState,
    pub umask: u16,
    pub snapshot_seq: u64,
    pub cwd_omitted: bool,
}

pub type VfsOpenCallback = fn(
    &str,
    u32,
    u32,
    &crate::process::CredentialAuthorization,
    Option<VfsOpenProcessSnapshot>,
) -> Result<PreparedVfsOpen, SyscallError>;

/// VFS 打开文件回调类型（带 resolve 标志，用于 openat2）
///
/// 由 vfs 模块注册，处理带 resolve 标志的文件打开
/// 参数: (path, flags, mode, resolve_flags) -> FileOps box 或错误
pub type VfsOpenWithResolveCallback = fn(
    &str,
    u32,
    u32,
    u64,
    &crate::process::CredentialAuthorization,
) -> Result<PreparedVfsOpen, SyscallError>;

/// VFS 获取文件状态回调类型
///
/// 由 vfs 模块注册，处理 stat 系统调用
/// 参数: (path) -> (size, mode, ino, dev, nlink, uid, gid, rdev, atime, mtime, ctime) 或错误
pub type VfsStatCallback = fn(&str) -> Result<VfsStat, SyscallError>;

/// VFS read-whole-file-by-path-for-exec callback.
///
/// Registered by the vfs module. Resolves `path` to ONE inode (following
/// symlinks + per-component +x traverse), rejects directories (EISDIR) and
/// non-regular files (EACCES), runs the LSM `hook_file_open` MAC gate, enforces
/// a DAC permission check requiring BOTH read AND execute (closing the gap where
/// `open()` only checks read), then reads up to `max` bytes from that SAME inode
/// into a `try_reserve`'d Vec, capped incrementally at `max` (E2BIG on overrun).
/// The single resolution feeds the identical bytes to both the LSM hash and
/// `load_elf`, foreclosing the stat-then-open symlink-swap TOCTOU.
///
/// CONTRACT: the caller MUST hold NO Process / PROCESS_TABLE / page-table / COW
/// lock — this callback acquires those internally (LSM `from_current`, DAC euid).
/// Absent (unregistered) => ENOSYS; it never panics.
/// N4: Result returned by `VfsReadFileCallback`: executable image bytes,
/// optional initial symlink-resolved display path (`None` if >4096 bytes),
/// and an opaque pinned VFS handle for `/proc/[pid]/exe`.
pub struct ExecReadResult {
    pub image: crate::elf_loader::ExecImage,
    pub canonical_path: Option<alloc::string::String>,
    pub file_handle: Option<alloc::sync::Arc<dyn crate::fs_context::FsExecFileHandle>>,
}

/// 参数: (path, max_bytes) -> `ExecReadResult` 或错误
pub type VfsReadFileCallback = fn(&str, usize) -> Result<ExecReadResult, SyscallError>;

/// VFS read-whole-file-for-execat callback (`dirfd`, `path`, `follow`, `empty_path`, `max_bytes`).
pub type VfsReadFileAtCallback =
    fn(i32, &str, bool, bool, usize) -> Result<ExecReadResult, SyscallError>;

/// VFS lseek 回调类型
///
/// 由 vfs 模块注册，处理文件 seek 操作
/// 参数: (file_ops_ref, offset, whence) -> 新偏移位置 或错误
/// file_ops_ref 是通过 as_any 获取的引用
pub type VfsLseekCallback = fn(&dyn core::any::Any, i64, i32) -> Result<u64, SyscallError>;

/// VFS 创建文件/目录回调类型
///
/// 由 vfs 模块注册，处理文件和目录创建
/// 参数: (path, mode, is_dir) -> () 或错误
pub type VfsCreateCallback = fn(&str, u32, bool) -> Result<(), SyscallError>;

/// VFS 删除文件/目录回调类型
///
/// 由 vfs 模块注册，处理文件和目录删除。
/// 参数: (path, must_be_dir) -> () 或错误。
/// must_be_dir: None = 任意类型, Some(true) = 必须是目录 (rmdir), Some(false) = 必须不是目录 (unlink)。
pub type VfsUnlinkCallback = fn(&str, Option<bool>) -> Result<(), SyscallError>;

/// VFS 重命名回调类型
///
/// 由 vfs 模块注册；参数: (old_path, new_path, noreplace) -> () 或错误。
/// `noreplace` 来自 renameat2 的 RENAME_NOREPLACE 标志。
pub type VfsRenameCallback = fn(&str, &str, bool) -> Result<(), SyscallError>;

/// VFS 读取目录项回调类型
///
/// 由 vfs 模块注册，处理目录内容读取
/// Added `max_bytes` parameter to enforce kernel-side memory budget.
/// The callback MUST stop collecting entries once the estimated serialized size
/// (header + name + NUL + alignment) exceeds `max_bytes`. This prevents unbounded
/// kernel heap allocation from large directories, which could trigger OOM panic.
/// The VFS callback keeps the shared directory offset uncommitted
/// until this serializer/copyout callback succeeds.
pub type VfsDirCopyout = fn(*mut u8, usize, &[DirEntry]) -> Result<usize, SyscallError>;
pub type VfsReaddirCallback = fn(i32, usize, *mut u8, VfsDirCopyout) -> Result<usize, SyscallError>;

/// VFS 截断文件回调类型
///
/// 由 vfs 模块注册，处理文件截断操作
/// 参数: (fd, length) -> () 或错误
pub type VfsTruncateCallback = fn(i32, u64) -> Result<(), SyscallError>;

/// durability callbacks, registered together by the VFS.
#[derive(Clone, Copy)]
pub(super) struct VfsDurabilityCallbacks {
    pub(super) fsync: fn(i32) -> Result<(), SyscallError>,
    pub(super) fdatasync: fn(i32) -> Result<(), SyscallError>,
    pub(super) sync: fn() -> Result<(), SyscallError>,
    pub(super) syncfs: fn(i32) -> Result<(), SyscallError>,
    pub(super) sync_file_range: fn(i32, i64, i64, u32) -> Result<(), SyscallError>,
}

/// VFS positioned read callback type (pread64).
/// Reads from fd at offset without changing the fd's offset.
pub type VfsPreadCallback = fn(i32, &mut [u8], u64) -> Result<usize, SyscallError>;

/// VFS positioned write callback type (pwrite64).
/// Writes to fd at offset without changing the fd's offset.
pub type VfsPwriteCallback = fn(i32, &[u8], u64) -> Result<usize, SyscallError>;

/// VFS symlink creation callback type.
/// Creates a symbolic link at linkpath pointing to target.
pub type VfsSymlinkCallback = fn(&str, &str) -> Result<(), SyscallError>;

/// VFS readlink callback type.
/// Reads the target path of a symbolic link.
/// Returns the target string (not null-terminated).
pub type VfsReadlinkCallback = fn(&str) -> Result<alloc::string::String, SyscallError>;

/// VFS lstat callback type.
/// Stat the LINK itself (no-follow) — backs lstat / fstatat(AT_SYMLINK_NOFOLLOW).
pub type VfsStatNofollowCallback = fn(&str) -> Result<VfsStat, SyscallError>;

/// Mount namespace materialization callback type.
///
/// Registered by vfs module to force eager materialization of mount tables.
/// This prevents security vulnerabilities where lazy materialization allows
/// parent namespace mounts to leak into child namespaces.
///
/// Parameter: Arc<MountNamespace> to materialize
pub type MountNsMaterializeCallback =
    fn(&alloc::sync::Arc<crate::mount_namespace::MountNamespace>) -> Result<(), SyscallError>;
/// Remove an eagerly materialized table for a namespace that never
/// reached PCB publication. Namespace IDs are globally unique and are the VFS
/// table identity, so rollback cannot target a successor.
pub type MountNsMaterializeRollbackCallback =
    fn(&alloc::sync::Arc<crate::mount_namespace::MountNamespace>);

/// 文件类型枚举(本地定义避免循环依赖)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileType {
    Regular,
    Directory,
    CharDevice,
    BlockDevice,
    Symlink,
    Fifo,
    Socket,
}

/// 目录项结构(本地定义避免循环依赖)
#[derive(Debug, Clone)]
pub struct DirEntry {
    pub name: alloc::string::String,
    pub ino: u64,
    pub file_type: FileType,
    /// filesystem-provided resume cookie for the next readdir call.
    /// Stored in the exact signed Linux ABI domain before serialization.
    pub next_cookie: i64,
}

/// VFS 文件状态信息
///
/// This IS the Linux x86-64 `struct stat` wire layout
/// (arch/x86/include/uapi/asm/stat.h, 144 bytes): dev@0, ino@8, nlink(u64)@16,
/// mode@24, uid@28, gid@32, pad0@36, rdev(u64)@40, size(i64)@48,
/// blksize(i64)@56, blocks(i64)@64, atim@72, mtim@88, ctim@104, unused@120.
/// musl reads these exact offsets — the former 112-byte private layout
/// misparsed under every musl `stat()`/`fstat()` caller (st_mode was read from
/// what the kernel wrote as uid). The layout has ZERO implicit padding:
/// `pad0`/`unused*` are explicit fields, always written as 0
/// (`copy_vfs_stat_to_user` serializes into a zeroed buffer). Enforced by
/// `make abi-check` (Leg-B reference table + Leg-C gcc offsetof cross-check)
/// and the Ring-3 `MUSL-STAT-OK` smoke.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VfsStat {
    pub dev: u64,
    pub ino: u64,
    pub nlink: u64,
    pub mode: u32,
    pub uid: u32,
    pub gid: u32,
    pub pad0: u32,
    pub rdev: u64,
    pub size: i64,
    pub blksize: i64,
    pub blocks: i64,
    pub atime_sec: i64,
    pub atime_nsec: i64,
    pub mtime_sec: i64,
    pub mtime_nsec: i64,
    pub ctime_sec: i64,
    pub ctime_nsec: i64,
    pub unused0: i64,
    pub unused1: i64,
    pub unused2: i64,
}

// Linux x86-64 struct stat is exactly 144 bytes, align 8,
// with no implicit padding (the two former gaps are explicit fields now).
const _: [(); 144] = [(); core::mem::size_of::<VfsStat>()];
const _: [(); 8] = [(); core::mem::align_of::<VfsStat>()];

/// Linux x86_64 `struct statfs` (120 bytes) payload passed across VFS boundary.
#[derive(Debug, Clone, Copy, Default)]
pub struct VfsStatFs {
    pub f_type: i64,
    pub f_bsize: i64,
    pub f_blocks: u64,
    pub f_bfree: u64,
    pub f_bavail: u64,
    pub f_files: u64,
    pub f_ffree: u64,
    pub f_fsid: [i32; 2],
    pub f_namelen: i64,
    pub f_frsize: i64,
    pub f_flags: i64,
}

impl VfsStatFs {
    /// Serialize to Linux x86_64 120-byte `struct statfs` layout (zero padding).
    pub fn to_le_bytes(self) -> [u8; 120] {
        let mut out = [0u8; 120];
        out[0..8].copy_from_slice(&self.f_type.to_le_bytes());
        out[8..16].copy_from_slice(&self.f_bsize.to_le_bytes());
        out[16..24].copy_from_slice(&self.f_blocks.to_le_bytes());
        out[24..32].copy_from_slice(&self.f_bfree.to_le_bytes());
        out[32..40].copy_from_slice(&self.f_bavail.to_le_bytes());
        out[40..48].copy_from_slice(&self.f_files.to_le_bytes());
        out[48..56].copy_from_slice(&self.f_ffree.to_le_bytes());
        out[56..60].copy_from_slice(&self.f_fsid[0].to_le_bytes());
        out[60..64].copy_from_slice(&self.f_fsid[1].to_le_bytes());
        out[64..72].copy_from_slice(&self.f_namelen.to_le_bytes());
        out[72..80].copy_from_slice(&self.f_frsize.to_le_bytes());
        out[80..88].copy_from_slice(&self.f_flags.to_le_bytes());
        // Bytes 88..120: f_spare[4] (zeros).
        out
    }
}

/// Timestamp update specification for `utimensat(2)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VfsUtimeSpec {
    Omit,
    Now,
    Set { sec: i64, nsec: i64 },
}

/// Consolidated VFS callbacks for general `dirfd` `*at` syscalls,
/// `fchdir`, `truncate`, `setattr` (`chmod`/`chown`/`utimensat`), `link`/`linkat`,
/// `mknod`/`mknodat`, `statx`, and `statfs`/`fstatfs`.
#[derive(Clone, Copy)]
pub struct VfsExtendedCallbacks {
    pub open_at: fn(
        i32,
        &str,
        u32,
        u32,
        u64,
        &crate::process::CredentialAuthorization,
    ) -> Result<PreparedVfsOpen, SyscallError>,
    pub stat_at: fn(i32, &str, bool, bool) -> Result<(VfsStat, u64), SyscallError>,
    pub create_at: fn(i32, &str, u32) -> Result<(), SyscallError>,
    pub mknod_at: fn(i32, &str, u32, u64) -> Result<(), SyscallError>,
    pub create_socket_at:
        fn(i32, &str, u32) -> Result<(VfsStat, crate::unix_socket::SocketInodePin), SyscallError>,
    pub unlink_if_ino_at:
        fn(i32, &str, crate::unix_socket::FsSocketKey) -> Result<(), SyscallError>,
    pub resolve_socket_at: fn(i32, &str) -> Result<VfsStat, SyscallError>,
    pub unlink_at: fn(i32, &str, Option<bool>) -> Result<(), SyscallError>,
    pub rename_at: fn(i32, &str, i32, &str, u32) -> Result<(), SyscallError>,
    pub symlink_at: fn(&str, i32, &str) -> Result<(), SyscallError>,
    pub readlink_at: fn(i32, &str) -> Result<alloc::string::String, SyscallError>,
    pub readlink_at_into:
        fn(i32, &str, &mut [u8]) -> Result<Result<usize, alloc::string::String>, SyscallError>,
    pub access_at: fn(i32, &str, i32, i32) -> Result<(), SyscallError>,
    pub fchdir: fn(i32) -> Result<(), SyscallError>,
    pub truncate_path: fn(&str, u64) -> Result<(), SyscallError>,
    pub chmod_at: fn(i32, &str, u32, bool) -> Result<(), SyscallError>,
    pub fchmod: fn(i32, u32) -> Result<(), SyscallError>,
    pub chown_at: fn(i32, &str, u32, u32, bool, bool) -> Result<(), SyscallError>,
    pub fchown: fn(i32, u32, u32) -> Result<(), SyscallError>,
    pub utimens_at:
        fn(i32, Option<&str>, VfsUtimeSpec, VfsUtimeSpec, bool) -> Result<(), SyscallError>,
    pub link_at: fn(i32, &str, i32, &str, bool, bool) -> Result<(), SyscallError>,
    pub statfs: fn(&str) -> Result<VfsStatFs, SyscallError>,
    pub fstatfs: fn(i32) -> Result<VfsStatFs, SyscallError>,
    /// Create an anonymous `memfd_create(2)` regular file descriptor.
    pub create_memfd: fn(
        bool,
        bool,
        &crate::process::CredentialAuthorization,
    ) -> Result<PreparedVfsOpen, SyscallError>,
    /// Create a private, pre-populated, permanently write-sealed read-only anonymous
    /// memfd (`PreparedVfsOpen`) from an IMA-appraised `ExecImage` without exposing a
    /// writable descriptor to any FD table.
    pub create_sealed_script_memfd: fn(
        &crate::elf_loader::ExecImage,
        &crate::process::CredentialAuthorization,
    ) -> Result<PreparedVfsOpen, SyscallError>,
    /// Linux `mount(2)` callback.
    pub mount:
        fn(Option<&str>, &str, Option<&str>, u64, Option<&str>, bool) -> Result<(), SyscallError>,
    /// Linux `umount2(2)` callback.
    pub umount2: fn(&str, u32, bool) -> Result<(), SyscallError>,
}

pub(super) static VFS_EXTENDED_CALLBACKS: spin::Once<VfsExtendedCallbacks> = spin::Once::new();

/// Register N2.3 extended VFS callbacks.
pub fn register_vfs_extended_callbacks(callbacks: VfsExtendedCallbacks) {
    VFS_EXTENDED_CALLBACKS.call_once(|| callbacks);
}

#[inline]
pub(super) fn get_vfs_extended_callbacks() -> Result<&'static VfsExtendedCallbacks, SyscallError> {
    VFS_EXTENDED_CALLBACKS.get().ok_or(SyscallError::ENOSYS)
}

/// Zero-`OperationContext` fast-path callbacks for root-namespace, default-root,
/// empty-groups, permissive-LSM absolute & `dirfd`-relative pathname operations
/// and zero-heap `getcwd`.
pub struct VfsFastAbsCallbacks {
    pub fast_stat_at: fn(
        Option<&crate::process::FileDescriptor>,
        &str,
        bool,
        u32,
        u32,
        u64,
    ) -> Result<Option<(VfsStat, u64)>, SyscallError>,
    pub fast_access_at: fn(
        Option<&crate::process::FileDescriptor>,
        &str,
        i32,
        bool,
        u32,
        u32,
        u32,
        u32,
        u64,
    ) -> Result<Option<()>, SyscallError>,
    pub fast_readlink_at_into: fn(
        Option<&crate::process::FileDescriptor>,
        &str,
        &mut [u8],
        u32,
        u32,
        u64,
    ) -> Result<Option<usize>, SyscallError>,
    pub fast_statfs_abs: fn(&str, u32, u32, u64) -> Result<Option<VfsStatFs>, SyscallError>,
    pub fast_open_rdonly_at:
        fn(
            Option<&crate::process::FileDescriptor>,
            &str,
            u32,
            u32,
            u32,
            u64,
        ) -> Result<Option<(crate::process::FileDescriptor, u64, u64)>, SyscallError>,
    pub fast_open_create_abs: fn(
        &str,
        u32,
        u32,
        u16,
        u32,
        u32,
        u64,
    )
        -> Result<Option<crate::process::FileDescriptor>, SyscallError>,
    pub fast_mkdir_abs: fn(&str, u32, u16, u32, u32, u64) -> Result<Option<()>, SyscallError>,
    pub fast_chmod_abs: fn(&str, u32, bool, u32, u32, u64) -> Result<Option<()>, SyscallError>,
    pub fast_chown_abs: fn(&str, u32, u32, bool, u32, u32, u64) -> Result<Option<()>, SyscallError>,
    pub fast_truncate_abs: fn(&str, u64, u32, u32, u64) -> Result<Option<()>, SyscallError>,
    pub fast_chdir_abs: fn(&str, usize, u32, u32, u64) -> Result<Option<()>, SyscallError>,
    pub fast_utimens_at: fn(
        Option<&crate::process::FileDescriptor>,
        &str,
        VfsUtimeSpec,
        VfsUtimeSpec,
        bool,
        u32,
        u32,
        u64,
    ) -> Result<Option<()>, SyscallError>,
    pub fast_unlink_abs: fn(&str, Option<bool>, u32, u32, u64) -> Result<Option<()>, SyscallError>,
    pub fast_link_abs: fn(&str, &str, bool, u32, u32, u64) -> Result<Option<()>, SyscallError>,
    pub fast_rename_abs: fn(&str, &str, bool, u32, u32, u64) -> Result<Option<()>, SyscallError>,
    pub fast_getcwd_into: fn(&mut [u8]) -> Result<usize, SyscallError>,
}

static VFS_FAST_ABS_CALLBACKS: spin::Once<VfsFastAbsCallbacks> = spin::Once::new();

pub fn register_vfs_fast_abs_callbacks(cb: VfsFastAbsCallbacks) {
    VFS_FAST_ABS_CALLBACKS.call_once(|| cb);
}

#[inline(always)]
pub(super) fn get_vfs_fast_abs_callbacks() -> Option<&'static VfsFastAbsCallbacks> {
    VFS_FAST_ABS_CALLBACKS.get()
}

/// VFS callbacks for `xattr(7)` (16 syscalls) and `inotify`/`fanotify`
/// target inode resolution and fanotify event FD materialization.
pub struct VfsXattrNotifyCallbacks {
    pub setxattr: fn(i32, Option<&str>, i32, &str, &[u8], u32) -> Result<(), SyscallError>,
    pub getxattr:
        fn(i32, Option<&str>, i32, &str, Option<&mut [u8]>) -> Result<usize, SyscallError>,
    pub listxattr: fn(i32, Option<&str>, i32, Option<&mut [u8]>) -> Result<usize, SyscallError>,
    pub removexattr: fn(i32, Option<&str>, i32, &str) -> Result<(), SyscallError>,
    /// Resolve `(dirfd, path, follow, empty_path)` -> `(fs_id, mount_id, ino, is_dir)`.
    pub resolve_watch_target:
        fn(i32, Option<&str>, bool, bool) -> Result<(u64, u64, u64, bool), SyscallError>,
    /// Materialize a read-only non-notifying `FileDescriptor` for a fanotify FD event.
    pub open_fanotify_fd: fn(
        &alloc::sync::Arc<dyn core::any::Any + Send + Sync>,
        u32,
    ) -> Result<crate::process::FileDescriptor, SyscallError>,
}

static VFS_XATTR_NOTIFY_CALLBACKS: spin::Once<VfsXattrNotifyCallbacks> = spin::Once::new();

pub fn register_vfs_xattr_notify_callbacks(cb: VfsXattrNotifyCallbacks) {
    VFS_XATTR_NOTIFY_CALLBACKS.call_once(|| cb);
}

#[inline]
pub(crate) fn get_vfs_xattr_notify_callbacks(
) -> Result<&'static VfsXattrNotifyCallbacks, SyscallError> {
    VFS_XATTR_NOTIFY_CALLBACKS.get().ok_or(SyscallError::ENOSYS)
}

/// VFS callbacks accepting an explicit owning `ProcessArc` so deferred
/// non-SQPOLL `io_uring` chains can run `FTRUNCATE`, `*XATTR`, and pathname
/// `AF_UNIX` `BIND` on behalf of the captured submitter without `current_pid()`.
pub struct VfsProcessContextCallbacks {
    pub truncate: fn(&crate::process::ProcessArc, i32, u64) -> Result<(), SyscallError>,
    pub setxattr: fn(
        &crate::process::ProcessArc,
        i32,
        Option<&str>,
        i32,
        &str,
        &[u8],
        u32,
    ) -> Result<(), SyscallError>,
    pub getxattr: fn(
        &crate::process::ProcessArc,
        i32,
        Option<&str>,
        i32,
        &str,
        Option<&mut [u8]>,
    ) -> Result<usize, SyscallError>,
    pub create_socket_at: fn(
        &crate::process::ProcessArc,
        i32,
        &str,
        u32,
    )
        -> Result<(VfsStat, crate::unix_socket::SocketInodePin), SyscallError>,
    pub unlink_if_ino_at: fn(
        &crate::process::ProcessArc,
        i32,
        &str,
        crate::unix_socket::FsSocketKey,
    ) -> Result<(), SyscallError>,
}

static VFS_PROCESS_CONTEXT_CALLBACKS: spin::Once<VfsProcessContextCallbacks> = spin::Once::new();

pub fn register_vfs_process_context_callbacks(cb: VfsProcessContextCallbacks) {
    VFS_PROCESS_CONTEXT_CALLBACKS.call_once(|| cb);
}

#[inline]
pub(crate) fn get_vfs_process_context_callbacks(
) -> Result<&'static VfsProcessContextCallbacks, SyscallError> {
    VFS_PROCESS_CONTEXT_CALLBACKS
        .get()
        .ok_or(SyscallError::ENOSYS)
}

/// Linux 6.17 `struct file_attr` (24 bytes, `FILE_ATTR_SIZE_VER0`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VfsFileAttr {
    pub fa_xflags: u64,
    pub fa_extsize: u32,
    pub fa_nextents: u32,
    pub fa_projid: u32,
    pub fa_cowextsize: u32,
}

const _: () = assert!(core::mem::size_of::<VfsFileAttr>() == 24);

/// Descriptor references are captured under the caller's FilesTable lock.
/// VFS resolves numeric namespace IDs and validates pins against a live view.
pub enum MountQueryTarget {
    Current,
    Namespace(alloc::sync::Arc<crate::mount_namespace::MountNamespace>),
    NamespaceId(u64),
    File(alloc::sync::Arc<dyn core::any::Any + Send + Sync>),
}

/// VFS callbacks for New Mount API (`mount_setattr`, `statmount`,
/// `listmount`, `open_tree`/`fspick`/`move_mount`), `file_getattr`/`file_setattr`,
/// and `fchroot`.
pub struct VfsModernMountCallbacks {
    pub fchroot: fn(i32) -> Result<(), SyscallError>,
    pub mount_setattr: fn(
        i32,
        Option<&str>,
        u32,
        u64,
        u64,
        u64,
        Option<alloc::sync::Arc<crate::user_namespace::MountIdmap>>,
        bool,
    ) -> Result<(), SyscallError>,
    /// Apply `mount_setattr` attributes (including `MOUNT_ATTR_IDMAP`) to a
    /// detached `MountTreeState` before FD installation (`open_tree_attr`).
    pub apply_mount_tree_attr: fn(
        &alloc::sync::Arc<spin::Mutex<MountTreeState>>,
        u64,
        u64,
        u64,
        Option<alloc::sync::Arc<crate::user_namespace::MountIdmap>>,
        bool,
    ) -> Result<(), SyscallError>,
    pub listmount: fn(&MountQueryTarget, u64, u64, bool, &mut [u64]) -> Result<usize, SyscallError>,
    pub statmount: fn(&MountQueryTarget, u64, u64, &mut [u8]) -> Result<usize, SyscallError>,
    pub file_getattr: fn(i32, Option<&str>, u32) -> Result<VfsFileAttr, SyscallError>,
    pub file_setattr: fn(i32, Option<&str>, u32, &VfsFileAttr) -> Result<(), SyscallError>,
    pub resolve_mount_path:
        fn(i32, Option<&str>, bool, bool) -> Result<mm::AdmittedString, SyscallError>,
    /// Capture a pinned detached mount tree snapshot at `open_tree(OPEN_TREE_CLONE)` time.
    pub clone_mount_tree:
        fn(
            i32,
            Option<&str>,
            bool,
            bool,
            bool,
        ) -> Result<alloc::sync::Arc<dyn core::any::Any + Send + Sync>, SyscallError>,
    /// Attach a pinned detached mount tree onto `(to_dfd, to_path)` with optional attr override.
    pub attach_mount_tree: fn(
        &alloc::sync::Arc<dyn core::any::Any + Send + Sync>,
        i32,
        Option<&str>,
        bool,
        bool,
        Option<(u64, u64)>,
    ) -> Result<(), SyscallError>,
    /// Instantiate and attach a detached `fsmount(432)` descriptor onto `(to_dfd, to_path)`
    /// with optional propagation and idmap attributes.
    pub attach_fsmount: fn(
        &str,
        &str,
        Option<&str>,
        u64,
        Option<u32>,
        Option<alloc::sync::Arc<crate::user_namespace::MountIdmap>>,
        Option<crate::pid_namespace::PidNamespaceArc>,
        i32,
        Option<&str>,
        bool,
        bool,
    ) -> Result<(), SyscallError>,
    /// Move an existing mount (and its subtree) from `(from_dfd, from_path)` to `(to_dfd, to_path)`.
    pub move_mount_at: fn(
        i32,
        Option<&str>,
        bool,
        bool,
        i32,
        Option<&str>,
        bool,
        bool,
    ) -> Result<(), SyscallError>,
    /// Query page-cache residency statistics for an open regular file descriptor.
    pub cachestat: fn(i32, u64, u64) -> Result<(u64, u64, u64, u64, u64), SyscallError>,
    /// Legacy `getdents(78)` (`struct linux_dirent`) directory reader.
    pub readdir_legacy: fn(i32, usize, *mut u8) -> Result<usize, SyscallError>,
    /// Fast-leaf legacy `getdents(78)` using `files_ptr` while keeping the
    /// shared directory offset locked through `copy_to_user_safe_on_cpu`.
    pub readdir_legacy_fast:
        fn(usize, ProcessId, usize, i32, usize, *mut u8) -> Option<Result<usize, SyscallError>>,
    /// Non-blocking Tier-1 `flock(73)` probe (returns `None` only when lock is contended or non-leaf).
    pub try_flock_nonblock: fn(i32, i32) -> Option<Result<(), SyscallError>>,
}

static VFS_MODERN_MOUNT_CALLBACKS: spin::Once<VfsModernMountCallbacks> = spin::Once::new();

pub fn register_vfs_modern_mount_callbacks(cb: VfsModernMountCallbacks) {
    VFS_MODERN_MOUNT_CALLBACKS.call_once(|| cb);
}

#[inline]
pub(crate) fn get_vfs_modern_mount_callbacks(
) -> Result<&'static VfsModernMountCallbacks, SyscallError> {
    VFS_MODERN_MOUNT_CALLBACKS.get().ok_or(SyscallError::ENOSYS)
}

/// Lock-free hot-path syscall callbacks (registered once at boot by `ipc::init`;
/// read via single Acquire load on every pipe/read/write/close syscall).
pub(super) static PIPE_CREATE_CALLBACK: spin::Once<PipeCreateCallback> = spin::Once::new();
pub(super) static FD_READ_CALLBACK: spin::Once<FdReadCallback> = spin::Once::new();
pub(super) static FD_WRITE_CALLBACK: spin::Once<FdWriteCallback> = spin::Once::new();
pub(super) static FD_CLOSE_CALLBACK: spin::Once<FdCloseCallback> = spin::Once::new();
pub(super) static VFS_OPEN_CALLBACK: spin::Once<VfsOpenCallback> = spin::Once::new();
pub(super) static FUTEX_CALLBACK: spin::Once<FutexCallback> = spin::Once::new();
pub(super) static VFS_LSEEK_CALLBACK: spin::Once<VfsLseekCallback> = spin::Once::new();
pub(super) static VFS_DURABILITY_CALLBACKS: spin::Once<VfsDurabilityCallbacks> = spin::Once::new();
pub(super) static VFS_PREAD_CALLBACK: spin::Once<VfsPreadCallback> = spin::Once::new();
pub(super) static VFS_PWRITE_CALLBACK: spin::Once<VfsPwriteCallback> = spin::Once::new();
pub(super) static VFS_FLOCK_CALLBACK: spin::Once<fn(i32, i32) -> Result<(), SyscallError>> =
    spin::Once::new();
pub(super) static VFS_DEVICE_IOCTL_CALLBACK: spin::Once<
    fn(i32, u64, u64) -> Option<SyscallResult>,
> = spin::Once::new();

/// VFS callbacks for POSIX (`F_GETLK`/`F_SETLK`/`F_SETLKW`) and OFD
/// (`F_OFD_GETLK`/`F_OFD_SETLK`/`F_OFD_SETLKW`) byte-range advisory locks.
pub struct VfsPosixLockCallbacks {
    pub fcntl_lock: fn(i32, i32, &mut [u8; 32]) -> Result<bool, SyscallError>,
    pub has_active_process_locks: fn() -> bool,
    pub release_process_inode: fn(u64, u64, u64),
    pub release_process_all: fn(u64),
}

static VFS_POSIX_LOCK_CALLBACKS: spin::Once<VfsPosixLockCallbacks> = spin::Once::new();

/// VFS callbacks for file leases (`F_SETLEASE` / `F_GETLEASE`) and opaque
/// file handles (`name_to_handle_at(303)` / `open_by_handle_at(304)`).
#[derive(Clone, Copy)]
pub struct VfsLeaseHandleCallbacks {
    /// Handle `F_SETLEASE` (1024) or `F_GETLEASE` (1025) on `(fd, cmd, arg)`.
    pub fcntl_lease: fn(i32, i32, i32) -> Result<usize, SyscallError>,
    /// Export `(fs_id, ino, handle_gen, mnt_id)` for `(dfd, path, follow, empty_path, register)`.
    /// When `register == false` (caller buffer smaller than required handle size),
    /// validates the path and returns its identity without inserting into the
    /// handle table.
    pub name_to_handle:
        fn(i32, Option<&str>, bool, bool, bool) -> Result<(u64, u64, u64, i32), SyscallError>,
    /// Reopen an exported `(fs_id, ino, handle_gen)` handle relative to `mount_fd` with `open_flags`.
    pub open_by_handle: fn(
        i32,
        u64,
        u64,
        u64,
        u32,
        &crate::process::CredentialAuthorization,
    ) -> Result<PreparedVfsOpen, SyscallError>,
}

static VFS_LEASE_HANDLE_CALLBACKS: spin::Once<VfsLeaseHandleCallbacks> = spin::Once::new();

pub fn register_vfs_lease_handle_callbacks(callbacks: VfsLeaseHandleCallbacks) {
    VFS_LEASE_HANDLE_CALLBACKS.call_once(|| callbacks);
}

#[inline]
pub(super) fn get_vfs_lease_handle_callbacks(
) -> Result<&'static VfsLeaseHandleCallbacks, SyscallError> {
    VFS_LEASE_HANDLE_CALLBACKS
        .get()
        .ok_or(SyscallError::EOPNOTSUPP)
}
/// VFS callbacks for creating and writing ELF64 core dump files in the dying process's
/// VFS context without touching its FD table.
#[derive(Clone, Copy)]
pub struct VfsCoredumpCallbacks {
    pub open: fn(&str) -> Result<crate::process::FileDescriptor, SyscallError>,
    pub write: fn(&crate::process::FileDescriptor, &[u8]) -> Result<usize, SyscallError>,
    /// Atomically unlink `path` ONLY if the directory entry still resolves to
    /// the same `(fs_id, ino)` as the open coredump descriptor, preventing
    /// removal of an unrelated replacement file if raced with rename/create.
    pub unlink: fn(&str, &crate::process::FileDescriptor) -> Result<(), SyscallError>,
}

static VFS_COREDUMP_CALLBACKS: spin::Once<VfsCoredumpCallbacks> = spin::Once::new();

pub fn register_vfs_coredump_callbacks(cb: VfsCoredumpCallbacks) {
    VFS_COREDUMP_CALLBACKS.call_once(|| cb);
}

#[inline]
pub(crate) fn get_vfs_coredump_callbacks() -> Option<VfsCoredumpCallbacks> {
    VFS_COREDUMP_CALLBACKS.get().copied()
}

/// VFS callbacks for `bpffs` object pinning (`BPF_OBJ_PIN` / `BPF_OBJ_GET`)
/// and resolving a cgroup2 directory FD to its `cgroup_id` (`BPF_PROG_ATTACH` / `BPF_LINK_CREATE`).
#[derive(Clone, Copy)]
pub struct VfsBpfCallbacks {
    pub pin_obj:
        fn(&str, alloc::sync::Arc<dyn core::any::Any + Send + Sync>) -> Result<(), SyscallError>,
    pub get_obj: fn(
        &str,
        bool,
        bool,
    )
        -> Result<alloc::sync::Arc<dyn core::any::Any + Send + Sync>, SyscallError>,
    pub cgroup_id_from_fd: fn(i32) -> Result<u64, SyscallError>,
}

static VFS_BPF_CALLBACKS: spin::Once<VfsBpfCallbacks> = spin::Once::new();

pub fn register_vfs_bpf_callbacks(cb: VfsBpfCallbacks) {
    VFS_BPF_CALLBACKS.call_once(|| cb);
}

#[inline]
pub(crate) fn get_vfs_bpf_callbacks() -> Result<VfsBpfCallbacks, SyscallError> {
    VFS_BPF_CALLBACKS.get().copied().ok_or(SyscallError::ENOSYS)
}

pub(super) static VFS_FALLOCATE_CALLBACK: spin::Once<
    fn(i32, i32, u64, u64) -> Result<(), SyscallError>,
> = spin::Once::new();

#[inline]
pub(super) fn get_vfs_open_callback() -> Option<VfsOpenCallback> {
    VFS_OPEN_CALLBACK.get().copied()
}

#[inline]
pub(super) fn get_futex_callback() -> Option<FutexCallback> {
    FUTEX_CALLBACK.get().copied()
}

#[inline]
pub(super) fn get_vfs_lseek_callback() -> Option<VfsLseekCallback> {
    VFS_LSEEK_CALLBACK.get().copied()
}

#[inline]
pub(super) fn get_vfs_durability_callbacks() -> Option<VfsDurabilityCallbacks> {
    #[cfg(test)]
    if let Some(cb) = test_durability_override::get() {
        return Some(cb);
    }
    VFS_DURABILITY_CALLBACKS.get().copied()
}

#[cfg(test)]
mod test_durability_override {
    extern crate std;

    use super::VfsDurabilityCallbacks;
    use crate::SyscallError;
    use core::cell::Cell;
    use core::marker::PhantomData;

    std::thread_local! {
        static OVERRIDE: Cell<Option<VfsDurabilityCallbacks>> = const { Cell::new(None) };
    }

    #[inline]
    pub(super) fn get() -> Option<VfsDurabilityCallbacks> {
        OVERRIDE.with(Cell::get)
    }

    pub(in crate::syscall) struct ScopedVfsDurabilityCallbacks {
        prev: Option<VfsDurabilityCallbacks>,
        _not_send: PhantomData<*const ()>,
    }

    impl ScopedVfsDurabilityCallbacks {
        pub(in crate::syscall) fn install(
            fsync: fn(i32) -> Result<(), SyscallError>,
            fdatasync: fn(i32) -> Result<(), SyscallError>,
            sync: fn() -> Result<(), SyscallError>,
            syncfs: fn(i32) -> Result<(), SyscallError>,
            sync_file_range: fn(i32, i64, i64, u32) -> Result<(), SyscallError>,
        ) -> Self {
            let prev = OVERRIDE.with(|slot| {
                slot.replace(Some(VfsDurabilityCallbacks {
                    fsync,
                    fdatasync,
                    sync,
                    syncfs,
                    sync_file_range,
                }))
            });
            Self {
                prev,
                _not_send: PhantomData,
            }
        }
    }

    impl Drop for ScopedVfsDurabilityCallbacks {
        fn drop(&mut self) {
            OVERRIDE.with(|slot| slot.set(self.prev));
        }
    }
}

#[cfg(test)]
pub(super) use test_durability_override::ScopedVfsDurabilityCallbacks;

#[inline]
pub(super) fn get_vfs_pread_callback() -> Option<VfsPreadCallback> {
    VFS_PREAD_CALLBACK.get().copied()
}

#[inline]
pub(super) fn get_vfs_pwrite_callback() -> Option<VfsPwriteCallback> {
    VFS_PWRITE_CALLBACK.get().copied()
}

#[inline]
pub(super) fn get_vfs_flock_callback() -> Option<fn(i32, i32) -> Result<(), SyscallError>> {
    VFS_FLOCK_CALLBACK.get().copied()
}

#[inline]
pub(super) fn get_vfs_device_ioctl_callback() -> Option<fn(i32, u64, u64) -> Option<SyscallResult>>
{
    VFS_DEVICE_IOCTL_CALLBACK.get().copied()
}

#[inline]
pub(super) fn get_vfs_posix_lock_callbacks() -> Option<&'static VfsPosixLockCallbacks> {
    VFS_POSIX_LOCK_CALLBACKS.get()
}

/// Fast lock-free check for whether any process currently holds a POSIX record lock.
#[inline]
pub fn has_active_posix_locks() -> bool {
    VFS_POSIX_LOCK_CALLBACKS
        .get()
        .is_some_and(|cb| (cb.has_active_process_locks)())
}

/// Release any POSIX process locks held by `tgid` on the inode of `desc`.
/// Must be called strictly outside Process/FilesTable locks.
#[inline]
pub fn release_posix_locks_for_closed_fd(
    tgid: crate::process::ProcessId,
    desc: &crate::process::FileDescriptor,
) {
    if let Some(cb) = VFS_POSIX_LOCK_CALLBACKS.get() {
        if (cb.has_active_process_locks)() {
            if let Some((fs_id, ino)) = desc.posix_lock_inode() {
                (cb.release_process_inode)(tgid as u64, fs_id, ino);
            }
        }
    }
}

/// Release all POSIX process locks owned by `tgid` across all inodes (on exit).
#[inline]
pub fn release_posix_locks_for_process(tgid: crate::process::ProcessId) {
    if let Some(cb) = VFS_POSIX_LOCK_CALLBACKS.get() {
        if (cb.has_active_process_locks)() {
            (cb.release_process_all)(tgid as u64);
        }
    }
}

#[inline]
pub(super) fn get_vfs_fallocate_callback(
) -> Option<fn(i32, i32, u64, u64) -> Result<(), SyscallError>> {
    VFS_FALLOCATE_CALLBACK.get().copied()
}

#[inline]
pub(super) fn get_pipe_create_callback() -> Option<PipeCreateCallback> {
    PIPE_CREATE_CALLBACK.get().copied()
}

#[inline]
pub(super) fn get_fd_read_callback() -> Option<FdReadCallback> {
    FD_READ_CALLBACK.get().copied()
}

#[inline]
pub(super) fn get_fd_write_callback() -> Option<FdWriteCallback> {
    FD_WRITE_CALLBACK.get().copied()
}

#[inline]
pub(super) fn get_fd_close_callback() -> Option<FdCloseCallback> {
    FD_CLOSE_CALLBACK.get().copied()
}

/// Copy a NUL-terminated user path onto a 256-byte uninitialized stack buffer
/// (zero heap allocation for 99.9% of paths), falling back to heap
/// `copy_user_cstring` for paths >= 256 bytes, validate UTF-8, and invoke `f`.
#[inline]
pub(super) fn with_user_path_str<R>(
    path: *const u8,
    f: impl FnOnce(&str) -> Result<R, SyscallError>,
) -> Result<R, SyscallError> {
    if path.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut stack_buf = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    match crate::usercopy::copy_user_cstring_into_uninit(path, &mut stack_buf)
        .map_err(|_| SyscallError::EFAULT)?
    {
        Some(bytes) => {
            let s = core::str::from_utf8(bytes).map_err(|_| SyscallError::EINVAL)?;
            f(s)
        }
        None => {
            let heap_bytes =
                crate::usercopy::copy_user_cstring_checked(path).map_err(|e| match e {
                    crate::usercopy::CopyCstringError::Fault => SyscallError::EFAULT,
                    crate::usercopy::CopyCstringError::TooLong => SyscallError::ENAMETOOLONG,
                    crate::usercopy::CopyCstringError::NoMem => SyscallError::ENOMEM,
                })?;
            let s = core::str::from_utf8(&heap_bytes).map_err(|_| SyscallError::EINVAL)?;
            f(s)
        }
    }
}

/// Lock-free boot-time-once VFS callbacks (eliminates global spinlock bounce
/// across CPUs on every stat/lstat/readlink/unlink/rename/readdir/openat2).
pub(super) static VFS_OPEN_WITH_RESOLVE_CALLBACK: spin::Once<VfsOpenWithResolveCallback> =
    spin::Once::new();
pub(super) static VFS_STAT_CALLBACK: spin::Once<VfsStatCallback> = spin::Once::new();
pub(super) static VFS_READ_FILE_CALLBACK: spin::Once<VfsReadFileCallback> = spin::Once::new();
pub(super) static VFS_READ_FILE_AT_CALLBACK: spin::Once<VfsReadFileAtCallback> = spin::Once::new();
pub(super) static VFS_CREATE_CALLBACK: spin::Once<VfsCreateCallback> = spin::Once::new();
pub(super) static VFS_UNLINK_CALLBACK: spin::Once<VfsUnlinkCallback> = spin::Once::new();
pub(super) static VFS_RENAME_CALLBACK: spin::Once<VfsRenameCallback> = spin::Once::new();
pub(super) static VFS_READDIR_CALLBACK: spin::Once<VfsReaddirCallback> = spin::Once::new();
pub(super) static VFS_TRUNCATE_CALLBACK: spin::Once<VfsTruncateCallback> = spin::Once::new();
pub(super) static VFS_SHUTDOWN_SYNC_CALLBACK: spin::Once<fn()> = spin::Once::new();
pub(super) static VFS_SYMLINK_CALLBACK: spin::Once<VfsSymlinkCallback> = spin::Once::new();
pub(super) static VFS_READLINK_CALLBACK: spin::Once<VfsReadlinkCallback> = spin::Once::new();
pub(super) static VFS_STAT_NOFOLLOW_CALLBACK: spin::Once<VfsStatNofollowCallback> =
    spin::Once::new();

#[inline]
pub(super) fn get_vfs_stat_callback() -> Option<VfsStatCallback> {
    VFS_STAT_CALLBACK.get().copied()
}

#[inline]
pub(super) fn get_vfs_read_file_callback() -> Option<VfsReadFileCallback> {
    VFS_READ_FILE_CALLBACK.get().copied()
}

pub(super) fn get_vfs_read_file_at_callback() -> Option<VfsReadFileAtCallback> {
    VFS_READ_FILE_AT_CALLBACK.get().copied()
}

#[inline]
pub(super) fn get_vfs_create_callback() -> Option<VfsCreateCallback> {
    VFS_CREATE_CALLBACK.get().copied()
}

#[inline]
pub(super) fn get_vfs_unlink_callback() -> Option<VfsUnlinkCallback> {
    VFS_UNLINK_CALLBACK.get().copied()
}

#[inline]
pub(super) fn get_vfs_rename_callback() -> Option<VfsRenameCallback> {
    VFS_RENAME_CALLBACK.get().copied()
}

#[inline]
pub(super) fn get_vfs_readdir_callback() -> Option<VfsReaddirCallback> {
    VFS_READDIR_CALLBACK.get().copied()
}

#[inline]
pub(super) fn get_vfs_truncate_callback() -> Option<VfsTruncateCallback> {
    VFS_TRUNCATE_CALLBACK.get().copied()
}

#[inline]
pub(super) fn get_vfs_symlink_callback() -> Option<VfsSymlinkCallback> {
    VFS_SYMLINK_CALLBACK.get().copied()
}

#[inline]
pub(super) fn get_vfs_readlink_callback() -> Option<VfsReadlinkCallback> {
    VFS_READLINK_CALLBACK.get().copied()
}

#[inline]
pub(super) fn get_vfs_stat_nofollow_callback() -> Option<VfsStatNofollowCallback> {
    VFS_STAT_NOFOLLOW_CALLBACK.get().copied()
}

lazy_static::lazy_static! {
    /// Mount namespace materialization callback
    pub(super) static ref MOUNT_NS_MATERIALIZE_CALLBACK: spin::Mutex<Option<MountNsMaterializeCallback>> = spin::Mutex::new(None);
    pub(super) static ref MOUNT_NS_MATERIALIZE_ROLLBACK_CALLBACK: spin::Mutex<Option<MountNsMaterializeRollbackCallback>> = spin::Mutex::new(None);
}

/// 注册管道创建回调
pub fn register_pipe_callback(cb: PipeCreateCallback) {
    PIPE_CREATE_CALLBACK.call_once(|| cb);
}

/// 注册文件描述符读取回调
pub fn register_fd_read_callback(cb: FdReadCallback) {
    FD_READ_CALLBACK.call_once(|| cb);
}

/// 注册文件描述符写入回调
pub fn register_fd_write_callback(cb: FdWriteCallback) {
    FD_WRITE_CALLBACK.call_once(|| cb);
}

/// 注册文件描述符关闭回调
pub fn register_fd_close_callback(cb: FdCloseCallback) {
    FD_CLOSE_CALLBACK.call_once(|| cb);
}

/// 注册 Futex 操作回调
pub fn register_futex_callback(cb: FutexCallback) {
    FUTEX_CALLBACK.call_once(|| cb);
}

/// Exact number of live buckets currently resident in the IPC futex table.
/// Mirrored with `SeqCst` by `ipc::futex` whenever a bucket is inserted or
/// removed so `sys_futex(FUTEX_WAKE*)` can return `0` after an `smp_mb()`
/// (`fence(SeqCst)`) without re-entering IPC or locking `PROCESS_TABLE`/`PCB`.
static FUTEX_ACTIVE_BUCKETS: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

#[inline]
pub fn set_futex_active_buckets(len: usize) {
    FUTEX_ACTIVE_BUCKETS.store(len, core::sync::atomic::Ordering::SeqCst);
}

#[inline]
pub fn inc_futex_active_buckets() {
    FUTEX_ACTIVE_BUCKETS.fetch_add(1, core::sync::atomic::Ordering::SeqCst); // lint-fetch-add: allow (atomic active futex bucket counter)
}

#[inline]
pub fn dec_futex_active_buckets() {
    FUTEX_ACTIVE_BUCKETS.fetch_sub(1, core::sync::atomic::Ordering::SeqCst);
}

#[inline]
pub(super) fn futex_has_active_buckets() -> bool {
    FUTEX_ACTIVE_BUCKETS.load(core::sync::atomic::Ordering::SeqCst) != 0
}

/// 注册 VFS 打开文件回调
pub fn register_vfs_open_callback(cb: VfsOpenCallback) {
    VFS_OPEN_CALLBACK.call_once(|| cb);
}

/// 注册 VFS 带 resolve 标志的打开文件回调 (openat2)
pub fn register_vfs_open_with_resolve_callback(cb: VfsOpenWithResolveCallback) {
    VFS_OPEN_WITH_RESOLVE_CALLBACK.call_once(|| cb);
}

/// 注册 VFS stat 回调
pub fn register_vfs_stat_callback(cb: VfsStatCallback) {
    VFS_STAT_CALLBACK.call_once(|| cb);
}

/// 注册 VFS read-whole-file-for-exec 回调
pub fn register_vfs_read_file_callback(cb: VfsReadFileCallback) {
    VFS_READ_FILE_CALLBACK.call_once(|| cb);
}

/// 注册 VFS read-whole-file-for-execat 回调 (`execveat(322)`)
pub fn register_vfs_read_file_at_callback(cb: VfsReadFileAtCallback) {
    VFS_READ_FILE_AT_CALLBACK.call_once(|| cb);
}

/// 注册 VFS lseek 回调
pub fn register_vfs_lseek_callback(cb: VfsLseekCallback) {
    VFS_LSEEK_CALLBACK.call_once(|| cb);
}

/// 注册 VFS 创建回调
pub fn register_vfs_create_callback(cb: VfsCreateCallback) {
    VFS_CREATE_CALLBACK.call_once(|| cb);
}

/// 注册 VFS 删除回调
pub fn register_vfs_unlink_callback(cb: VfsUnlinkCallback) {
    VFS_UNLINK_CALLBACK.call_once(|| cb);
}

/// 注册 VFS 重命名回调
pub fn register_vfs_rename_callback(cb: VfsRenameCallback) {
    VFS_RENAME_CALLBACK.call_once(|| cb);
}

/// 注册 VFS 读取目录回调
pub fn register_vfs_readdir_callback(cb: VfsReaddirCallback) {
    VFS_READDIR_CALLBACK.call_once(|| cb);
}

/// 注册 VFS 截断回调
pub fn register_vfs_truncate_callback(cb: VfsTruncateCallback) {
    VFS_TRUNCATE_CALLBACK.call_once(|| cb);
}

/// Register fsync/fdatasync, sync, syncfs and sync_file_range.
pub fn register_vfs_durability_callbacks(
    fsync: fn(i32) -> Result<(), SyscallError>,
    fdatasync: fn(i32) -> Result<(), SyscallError>,
    sync: fn() -> Result<(), SyscallError>,
    syncfs: fn(i32) -> Result<(), SyscallError>,
    sync_file_range: fn(i32, i64, i64, u32) -> Result<(), SyscallError>,
) {
    VFS_DURABILITY_CALLBACKS.call_once(|| VfsDurabilityCallbacks {
        fsync,
        fdatasync,
        sync,
        syncfs,
        sync_file_range,
    });
}

/// Architecture power-control callbacks (ACPI FADT reboot / S5 poweroff)
/// registered at boot by `kernel/src/main.rs`.
#[derive(Clone, Copy)]
pub struct PowerControlHooks {
    pub reboot: fn() -> !,
    pub power_off: fn() -> !,
}

static POWER_CONTROL_HOOKS: spin::Once<PowerControlHooks> = spin::Once::new();

/// Register architecture reboot/poweroff hooks for `sys_reboot(2)`.
pub fn register_power_control_hooks(hooks: PowerControlHooks) {
    POWER_CONTROL_HOOKS.call_once(|| hooks);
}

/// Invoke registered architecture reboot hook if present.
pub fn invoke_power_reboot() {
    if let Some(hooks) = POWER_CONTROL_HOOKS.get() {
        (hooks.reboot)();
    }
}

/// Invoke registered architecture power-off hook if present.
pub fn invoke_power_off() {
    if let Some(hooks) = POWER_CONTROL_HOOKS.get() {
        (hooks.power_off)();
    }
}

/// Register the VFS shutdown sync hook invoked before PID 1 emits `CI-EXIT`.
pub fn register_vfs_shutdown_sync_callback(cb: fn()) {
    VFS_SHUTDOWN_SYNC_CALLBACK.call_once(|| cb);
}

/// Best-effort flush of all mounted filesystems before PID 1 exits.
pub fn invoke_vfs_shutdown_sync() {
    if let Some(&sync_fn) = VFS_SHUTDOWN_SYNC_CALLBACK.get() {
        sync_fn();
    }
}

/// 注册 VFS positioned read 回调 (pread64)
pub fn register_vfs_pread_callback(cb: VfsPreadCallback) {
    VFS_PREAD_CALLBACK.call_once(|| cb);
}

/// 注册 VFS positioned write 回调 (pwrite64)
pub fn register_vfs_pwrite_callback(cb: VfsPwriteCallback) {
    VFS_PWRITE_CALLBACK.call_once(|| cb);
}

/// Register BSD `flock(2)` callback.
pub fn register_vfs_flock_callback(cb: fn(i32, i32) -> Result<(), SyscallError>) {
    VFS_FLOCK_CALLBACK.call_once(|| cb);
}

/// Register VFS block/loop/FUSE device ioctl dispatcher callback.
pub fn register_vfs_device_ioctl_callback(cb: fn(i32, u64, u64) -> Option<SyscallResult>) {
    VFS_DEVICE_IOCTL_CALLBACK.call_once(|| cb);
}

/// Register POSIX & OFD byte-range advisory lock callbacks.
pub fn register_vfs_posix_lock_callbacks(cb: VfsPosixLockCallbacks) {
    VFS_POSIX_LOCK_CALLBACKS.call_once(|| cb);
}

/// Register Linux `fallocate(2)` callback.
pub fn register_vfs_fallocate_callback(cb: fn(i32, i32, u64, u64) -> Result<(), SyscallError>) {
    VFS_FALLOCATE_CALLBACK.call_once(|| cb);
}

/// 注册 VFS symlink 创建回调
pub fn register_vfs_symlink_callback(cb: VfsSymlinkCallback) {
    VFS_SYMLINK_CALLBACK.call_once(|| cb);
}

/// 注册 VFS readlink 回调
pub fn register_vfs_readlink_callback(cb: VfsReadlinkCallback) {
    VFS_READLINK_CALLBACK.call_once(|| cb);
}

/// 注册 VFS lstat (no-follow) 回调
pub fn register_vfs_stat_nofollow_callback(cb: VfsStatNofollowCallback) {
    VFS_STAT_NOFOLLOW_CALLBACK.call_once(|| cb);
}

/// Register mount namespace materialization callback.
///
/// The VFS module **must** call this at initialization to register the function
/// that materializes mount namespace tables. This forces eager table creation
/// to prevent parent namespace mounts from leaking into child namespaces.
///
/// # R74-2 Enhancement
///
/// Missing registration will panic during namespace creation to avoid silent
/// isolation bypasses. This enforces proper initialization order: VFS callbacks
/// must be registered before any namespace operations (clone/unshare with CLONE_NEWNS).
pub fn register_mount_ns_materialize_callback(cb: MountNsMaterializeCallback) {
    *MOUNT_NS_MATERIALIZE_CALLBACK.lock() = Some(cb);
}

pub fn register_mount_ns_materialize_rollback_callback(cb: MountNsMaterializeRollbackCallback) {
    *MOUNT_NS_MATERIALIZE_ROLLBACK_CALLBACK.lock() = Some(cb);
}

/// Test Helper: Check if mount namespace materialization callback is registered.
///
/// Used by runtime tests to verify the R74-2 fix is properly initialized.
/// Returns true if the callback is registered, false otherwise.
pub fn test_is_mount_ns_callback_registered() -> bool {
    MOUNT_NS_MATERIALIZE_CALLBACK.lock().is_some()
}

/// Mandatory mount namespace materialization.
///
/// Private helper used by sys_clone and sys_unshare to ensure mount tables are
/// eagerly materialized when namespaces are created.
///
/// # R74-2 Enhancement: Panic if Callback Absent
///
/// This function will panic if the VFS has not registered the materialization
/// callback. This prevents silent isolation bypasses where namespace operations
/// could proceed without proper mount table snapshots, potentially leaking
/// parent namespace mounts to child namespaces.
///
/// # Returns
///
/// `Err(())` if the VFS callback could not materialize the table (OOM); the caller maps it to
/// ENOMEM. A silently-dropped failure would reintroduce the R74-2
/// lazy-materialization namespace mount-leak, so the error MUST propagate.
///
/// # Panics
///
/// Panics with a critical error if `register_mount_ns_materialize_callback()`
/// was not called before this function is invoked.
pub(super) fn materialize_namespace(
    ns: &Arc<crate::mount_namespace::MountNamespace>,
) -> Result<(), SyscallError> {
    // Enhancement: Mandatory callback - panic if not registered.
    // Copy the fn pointer out immediately to avoid holding lock during callback.
    // MountNsMaterializeCallback is `fn(...)` which is Copy, so we dereference
    // to copy the pointer and release the mutex before invoking.
    let cb = *MOUNT_NS_MATERIALIZE_CALLBACK.lock().as_ref().expect(
        "CRITICAL: Mount namespace materialization callback not registered! \
         VFS must call register_mount_ns_materialize_callback() before any \
         namespace operations (clone/unshare with CLONE_NEWNS). This is a \
         kernel initialization bug.",
    );
    cb(ns)
}

pub(super) fn rollback_materialized_namespace(ns: &Arc<crate::mount_namespace::MountNamespace>) {
    let cb = *MOUNT_NS_MATERIALIZE_ROLLBACK_CALLBACK
        .lock()
        .as_ref()
        .expect("CRITICAL: mount namespace materialization rollback callback not registered");
    cb(ns);
}

/// Owns the VFS table of a newly-created mount namespace until the namespace
/// is published into a live PCB. Every pre-publication error removes the exact
/// globally-unique namespace ID from the VFS registry.
pub(super) struct PreparedMountTableGuard {
    pub(super) ns: Arc<crate::mount_namespace::MountNamespace>,
    pub(super) armed: bool,
}

impl PreparedMountTableGuard {
    pub(super) fn commit(&mut self) {
        self.armed = false;
    }
}

impl Drop for PreparedMountTableGuard {
    fn drop(&mut self) {
        if self.armed {
            rollback_materialized_namespace(&self.ns);
        }
    }
}

// ============================================================================
// VFS 辅助函数
// ============================================================================

/// S_IFDIR 常量 - 目录类型标识
pub(super) const S_IFDIR: u32 = 0o040000;
/// S_IFMT 常量 - 文件类型掩码
pub(super) const S_IFMT: u32 = 0o170000;

/// 检查 mode 是否表示目录
#[inline]
pub(super) fn is_directory_mode(mode: u32) -> bool {
    (mode & S_IFMT) == S_IFDIR
}

/// 用户空间地址上界
///
/// x86_64 规范地址空间中，用户空间使用低半区（0x0000_0000_0000_0000 - 0x0000_7FFF_FFFF_FFFF）
/// 内核空间使用高半区（0xFFFF_8000_0000_0000 - 0xFFFF_FFFF_FFFF_FFFF）
pub(super) const USER_SPACE_TOP: usize = 0x0000_8000_0000_0000;

/// sys_exec / sys_spawn_image maximum executable image size (16 MiB).
///
/// Images above `EXEC_IMAGE_HEAP_FAST_BYTES` (64 KiB) are staged in physical
/// 4 KiB frames (`ExecImage::Paged`), so a full 16 MiB binary consumes only
/// ~32 KiB of kernel heap for frame metadata while concurrent exec paths remain
/// serialized by `mm::TransientPeakGuard`.
pub(super) const MAX_EXEC_IMAGE_SIZE: usize = crate::elf_loader::MAX_EXEC_IMAGE_BYTES;

// (exec disambiguation) limits.
/// First-line scan window for a `#!` shebang (Linux BINPRM_BUF_SIZE-class).
pub(super) const MAX_SHEBANG_LINE: usize = 256;
/// Interpreter-chain depth cap for nested shebangs; exceeding it returns ELOOP.
pub(super) const MAX_SHEBANG_DEPTH: usize = 4;
/// Hard cap (PATH_MAX-class) on an execve pathname / shebang interpreter token.
pub(super) const MAX_EXEC_PATH_LEN: usize = 4096;

/// 用于 LSM 策略检查的 ELF 前缀哈希长度
///
/// 对 ELF 二进制内容的前 4KB 计算 SHA-256 哈希，替代使用 argv[0] 路径。
/// 这防止了攻击者通过伪造 argv[0] 绕过 LSM 策略。
pub(super) const EXEC_HASH_WINDOW: usize = 4096;

// mmap 跟踪已移至 Process 结构体的 mmap_regions 和 next_mmap_addr 字段

/// 验证用户空间指针
///
/// 检查指针是否：
/// 1. 非空
/// 2. 长度有效（非零）
/// 3. 地址范围在用户空间内（不会访问内核内存）
/// 4. 不会发生地址回绕
///
/// # Arguments
/// * `ptr` - 用户提供的指针
/// * `len` - 要访问的字节数
///
/// # Returns
/// 如果指针有效返回 Ok(()), 否则返回 EFAULT 错误
pub(super) fn validate_user_ptr(ptr: *const u8, len: usize) -> Result<(), SyscallError> {
    // 空指针检查
    if ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }

    // 零长度检查
    if len == 0 {
        return Err(SyscallError::EFAULT);
    }

    let start = ptr as usize;

    // Reject pointers below MMAP_MIN_ADDR to prevent NULL dereference
    // exploitation. If a kernel NULL pointer dereference bug exists and a user can
    // map page 0 through a path that bypasses sys_mmap(), validate_user_ptr() would
    // otherwise accept the low address. This provides defense-in-depth matching the
    // MMAP_MIN_ADDR enforcement already in sys_mmap() and usercopy::is_user_range().
    if start < crate::usercopy::MMAP_MIN_ADDR {
        return Err(SyscallError::EFAULT);
    }

    // 地址回绕检查
    let end = match start.checked_add(len) {
        Some(e) => e,
        None => return Err(SyscallError::EFAULT),
    };

    // 用户空间边界检查：确保整个缓冲区都在用户空间内
    // This uses `>` (end > USER_SPACE_TOP) while usercopy::validate_user_range()
    // uses `<` (end < USER_SPACE_TOP). The difference is intentional:
    //   - validate_user_ptr: `end > USER_SPACE_TOP` rejects end == TOP+1 but allows end == TOP.
    //     Since len >= 1 is enforced above, end == TOP means the last byte is at TOP-1 (valid).
    //   - validate_user_range: `end < USER_SPACE_TOP` is stricter, rejecting end == TOP.
    //     This is conservative for usercopy where USER_SPACE_TOP itself is never a valid byte.
    // Both are safe: the canonical hole starts at USER_SPACE_TOP, so the strictest correct
    // bound is `end <= USER_SPACE_TOP` (which `end > TOP` implements via negation).
    if end > USER_SPACE_TOP {
        return Err(SyscallError::EFAULT);
    }

    Ok(())
}

/// 验证用户空间可写指针
///
/// 与 validate_user_ptr 相同的检查，用于写入操作
#[inline]
pub(super) fn validate_user_ptr_mut(ptr: *mut u8, len: usize) -> Result<(), SyscallError> {
    validate_user_ptr(ptr as *const u8, len)
}

/// Get audit subject from current process context
///
/// Returns AuditSubject with host-mapped euid/egid (65534 if unmapped) and
/// `user_ns_id`. Uses `AuditSubject::UNKNOWN_ID` when credentials cannot be read
/// (never defaulting to host uid 0) and `AuditSubject::kernel()` only when there
/// is no current process.
#[inline]
pub(super) fn get_audit_subject() -> AuditSubject {
    crate::process::current_audit_subject()
}

// ============================================================================
// LSM Integration Helpers
// ============================================================================

/// Map LSM errors to syscall errno values.
#[inline]
/// U.S2-SLICE-3: `pub` for the same reason as `lsm_process_ctx_from` — one
/// canonical LsmError→errno mapping shared with out-of-crate cap-install sites.
pub fn lsm_error_to_syscall(err: lsm::LsmError) -> SyscallError {
    match err {
        lsm::LsmError::Denied => SyscallError::EPERM,
        lsm::LsmError::Internal => SyscallError::EPERM,
    }
}

/// Map capability errors to syscall errno values.
///
/// This ensures proper error reporting when capability operations fail,
/// rather than silently swallowing errors.
///
/// U.S2-SLICE-3: `pub` — the pipe cap-install site (ipc crate) maps CapError
/// through this same canonical table (TableFull→EMFILE, OutOfMemory→ENOMEM).
#[inline]
pub fn cap_error_to_syscall(err: cap::CapError) -> SyscallError {
    match err {
        cap::CapError::TableFull => SyscallError::EMFILE,
        cap::CapError::GenerationExhausted => SyscallError::ERANGE, // No EOVERFLOW, use ERANGE
        cap::CapError::InvalidCapId => SyscallError::EBADF,
        cap::CapError::DelegationDenied => SyscallError::EPERM,
        cap::CapError::InsufficientRights => SyscallError::EPERM,
        cap::CapError::InvalidOperation => SyscallError::EINVAL,
        cap::CapError::NoCurrentProcess => SyscallError::ESRCH,
        // table-grow OOM is memory pressure (ENOMEM), distinct from the EMFILE
        // MAX_CAP_SLOTS ceiling.
        cap::CapError::OutOfMemory => SyscallError::ENOMEM,
    }
}

/// Map socket layer errors to syscall errno values.
///
/// Used by sys_socket/sys_bind/sys_sendto/sys_recvfrom to convert
/// SocketError into appropriate Linux errno codes.
#[inline]
pub(super) fn socket_error_to_syscall(err: net::SocketError) -> SyscallError {
    match err {
        net::SocketError::InvalidDomain => SyscallError::EAFNOSUPPORT,
        net::SocketError::InvalidType => SyscallError::EPROTOTYPE,
        net::SocketError::InvalidProtocol => SyscallError::EPROTONOSUPPORT,
        net::SocketError::PermissionDenied | net::SocketError::PrivilegedPort => {
            SyscallError::EACCES
        }
        net::SocketError::PortInUse => SyscallError::EADDRINUSE,
        net::SocketError::AddrNotAvailable => SyscallError::EADDRNOTAVAIL,
        net::SocketError::NoPorts => SyscallError::EAGAIN,
        net::SocketError::NotBound => SyscallError::EDESTADDRREQ,
        net::SocketError::Closed | net::SocketError::NotFound => SyscallError::EBADF,
        net::SocketError::Timeout | net::SocketError::ConnectionTimedOut => SyscallError::ETIMEDOUT,
        net::SocketError::ConnectionRefused => SyscallError::ECONNREFUSED,
        net::SocketError::ConnectionReset => SyscallError::ECONNRESET,
        net::SocketError::MessageTooLarge => SyscallError::EMSGSIZE,
        net::SocketError::NoProcess => SyscallError::ESRCH,
        net::SocketError::AlreadyConnected => SyscallError::EISCONN,
        net::SocketError::InProgress => SyscallError::EINPROGRESS,
        net::SocketError::WouldBlock => SyscallError::EAGAIN,
        net::SocketError::InvalidState => SyscallError::ENOTCONN,
        // Per-namespace socket quota exceeded maps to EAGAIN (retriable)
        net::SocketError::QuotaExceeded => SyscallError::EAGAIN,
        net::SocketError::Udp(net::UdpError::PayloadTooLarge) => SyscallError::EMSGSIZE,
        net::SocketError::Udp(_) => SyscallError::EINVAL,
        // Socket ID counter overflow (u64 exhaustion) maps to ENOSPC
        net::SocketError::IdExhausted => SyscallError::ENOSPC,
        net::SocketError::Lsm(e) => lsm_error_to_syscall(e),
        net::SocketError::NoMemory => SyscallError::ENOMEM,
        net::SocketError::DeviceNotFound => SyscallError::ENODEV,
        // A blocking socket op interrupted by a pending kill -> EINTR.
        net::SocketError::Interrupted => SyscallError::EINTR,
        net::SocketError::Tx(e) => tx_error_to_syscall(e),
    }
}

/// Map network TX errors to syscall errno values.
///
/// Used when transmitting TCP segments or UDP datagrams via the network device.
#[inline]
pub(super) fn tx_error_to_syscall(err: net::TxError) -> SyscallError {
    match err {
        net::TxError::QueueFull => SyscallError::EAGAIN,
        net::TxError::LinkDown => SyscallError::ENETDOWN,
        net::TxError::FirewallDenied => SyscallError::EPERM,
        // D3 NETNS-ROUTING: Local (until TX-loopback delivers) and
        // Unroutable destinations fail closed as network-unreachable.
        net::TxError::Unreachable => SyscallError::ENETUNREACH,
        // D3 PENDING-FRAME v2: an unresolved on-link neighbor is
        // host-unreachable (Linux neighbor-resolution-failure errno). The
        // production TX path parks instead of returning this; it surfaces
        // only through resolution seams and the pre-registration window.
        net::TxError::NeighborUnresolved => SyscallError::EHOSTUNREACH,
        net::TxError::InvalidBuffer => SyscallError::EINVAL,
        net::TxError::MessageTooLarge => SyscallError::EMSGSIZE,
        net::TxError::NoMemory => SyscallError::ENOMEM,
        net::TxError::NoBuffers => SyscallError::ENOBUFS,
        net::TxError::IoError => SyscallError::EIO,
    }
}

/// Build an LSM ProcessCtx from current process state.
/// Returns None if no current process is available.
#[inline]
pub(super) fn lsm_current_process_ctx() -> Option<lsm::ProcessCtx> {
    lsm::ProcessCtx::from_current()
}

/// Build an LSM ProcessCtx from a locked Process struct.
#[inline]
/// U.S2-SLICE-3: `pub` so cap-allocating fd-install sites OUTSIDE kernel_core
/// (ipc::pipe_create_callback) build the LSM subject from the SAME canonical
/// constructor as the in-crate sites (sys_socket/sys_accept) — a locked-proc
/// snapshot of the CURRENT credentials (CRITICAL-3: never VFS-cached values).
pub fn lsm_process_ctx_from(
    proc: &crate::process::Process,
) -> Result<lsm::ProcessCtx, SyscallError> {
    let creds = proc.try_credentials_read().ok_or(SyscallError::EAGAIN)?;
    Ok(lsm_process_ctx_from_credentials(proc, &creds))
}

/// Build an LSM subject from credentials whose read guard is already held.
///
/// review-fix: authorization transactions use this form so the same
/// credential state remains immutable through capability/FD publication.
#[inline]
pub fn lsm_process_ctx_from_credentials(
    proc: &crate::process::Process,
    creds: &crate::process::Credentials,
) -> lsm::ProcessCtx {
    let (audit_uid, audit_gid, audit_user_ns_id) =
        crate::process::host_audit_ids_from_creds(creds, &proc.user_ns);
    lsm::ProcessCtx::new(
        proc.pid, proc.tgid, creds.uid, creds.gid, creds.euid, creds.egid,
    )
    .with_audit_ids(audit_uid, audit_gid, audit_user_ns_id)
}

/// Enforce task_fork LSM hook after fork/clone succeeds.
/// On denial, cleans up the child process and returns EPERM.
///
/// # H.0.9 Restriction
///
/// This function uses `cleanup_unscheduled_process()` which skips cpuset/cgroup
/// teardown. It is ONLY safe to call on children created via `create_process()`
/// that were never passed through `fork_inner()` (i.e., the CLONE_VM main path
/// in sys_clone). For fork-based children where fork_inner ran (cpuset joined,
/// cgroup attached), callers must inline the LSM check and use
/// `request_process_exit()` + scheduler enqueue instead.
pub(super) fn enforce_lsm_task_fork(
    parent_pid: ProcessId,
    child_pid: ProcessId,
    child_credentials: &Arc<crate::process::SharedCredentials>,
) -> Result<(), SyscallError> {
    enforce_lsm_task_fork_with(parent_pid, child_pid, child_credentials, |parent, child| {
        lsm::hook_task_fork(parent, child).map_err(lsm_error_to_syscall)
    })
}

/// Fast path for `sys_clone` that already holds `parent_arc` and `child_arc`,
/// avoiding two `PROCESS_TABLE.read()` acquisitions and skipping `ProcessCtx`
/// construction when LSM is permissive-noop (still preserving credential-busy
/// `EAGAIN` checks via `try_read()`).
pub(super) fn enforce_lsm_task_fork_arcs(
    parent_arc: &ProcessArc,
    child_arc: &ProcessArc,
    parent_pid: ProcessId,
    child_pid: ProcessId,
    child_credentials: &Arc<crate::process::SharedCredentials>,
) -> Result<(), SyscallError> {
    let result = if lsm::is_permissive_noop() {
        let _cred_guard = child_credentials.try_read().ok_or(SyscallError::EAGAIN);
        if _cred_guard.is_err() {
            Err(SyscallError::EAGAIN)
        } else {
            let parent = parent_arc.lock();
            if parent.try_credentials_read().is_none() {
                Err(SyscallError::EAGAIN)
            } else {
                Ok(())
            }
        }
    } else {
        (|| {
            let (parent_ctx, child_ctx) = {
                let parent = parent_arc.lock();
                let child = child_arc.lock();
                let credentials = child_credentials.try_read().ok_or(SyscallError::EAGAIN)?;
                (
                    lsm_process_ctx_from(&parent)?,
                    lsm_process_ctx_from_credentials(&child, &credentials),
                )
            };
            lsm::hook_task_fork(&parent_ctx, &child_ctx).map_err(lsm_error_to_syscall)
        })()
    };

    if result.is_err() {
        let _ = parent_pid;
        // `cleanup_unscheduled_process` atomically unlinks `child_pid` from its
        // final parent (deferring backing reclamation outside locks) and wakes
        // any concurrent parent/sibling `wait*` caller.
        cleanup_unscheduled_process(child_pid);
    }
    result
}

pub(super) fn enforce_lsm_task_fork_with(
    parent_pid: ProcessId,
    child_pid: ProcessId,
    child_credentials: &Arc<crate::process::SharedCredentials>,
    hook: impl FnOnce(&lsm::ProcessCtx, &lsm::ProcessCtx) -> Result<(), SyscallError>,
) -> Result<(), SyscallError> {
    // The prepared Arc is the exact identity installed after scheduler
    // reservation. Before that boundary the child's default credentials must
    // neither authorize the clone nor be replaced while its state is Ready.
    // Every lookup/read/hook error shares the same post-lock cleanup envelope.
    let result = (|| {
        let parent_arc = get_process(parent_pid).ok_or(SyscallError::ESRCH)?;
        let child_arc = get_process(child_pid).ok_or(SyscallError::ESRCH)?;
        let (parent_ctx, child_ctx) = {
            let parent = parent_arc.lock();
            let child = child_arc.lock();
            let credentials = child_credentials.try_read().ok_or(SyscallError::EAGAIN)?;
            (
                lsm_process_ctx_from(&parent)?,
                lsm_process_ctx_from_credentials(&child, &credentials),
            )
        };
        hook(&parent_ctx, &child_ctx)
    })();

    if result.is_err() {
        // Rollback: remove child from parent's children list and terminate
        if let Some(parent) = get_process(parent_pid) {
            let mut parent = parent.lock();
            parent.remove_child(child_pid);
        }
        // Use exit code 128 + signal (SIGSYS=31) to indicate security termination
        // Child was never scheduled — use cleanup_unscheduled_process to
        // avoid cgroup/cpuset/IPC detach on never-joined subsystems.
        cleanup_unscheduled_process(child_pid);
    }
    result
}

#[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
mod clone_credential_lsm_tests {
    use super::*;
    use crate::process::{child_creation_test_support::Fixture, Credentials, SharedCredentials};

    fn prospective() -> Arc<SharedCredentials> {
        Arc::new(SharedCredentials::new(Credentials::with_ids(
            70001, 70002, 70001, 70002,
        )))
    }

    #[test]
    fn credential_lifecycle_lsm_checks_prospective_identity() {
        let fixture = Fixture::new();
        let (parent_pid, child_pid) = fixture.pids();
        let selected = prospective();
        let called = core::cell::Cell::new(false);
        enforce_lsm_task_fork_with(parent_pid, child_pid, &selected, |parent, child| {
            assert_eq!((parent.pid, parent.uid), (parent_pid, 65534));
            assert_eq!((child.pid, child.uid, child.gid), (child_pid, 70001, 70002));
            assert_eq!(
                fixture.child.lock().try_credentials_read().unwrap().uid,
                65534
            );
            called.set(true);
            Ok(())
        })
        .unwrap();
        assert!(called.get());
        assert!(get_process(child_pid).is_some());
        assert!(fixture.parent.lock().children.contains(&child_pid));
        assert_eq!(fixture.child.lock().state, ProcessState::Ready);
    }

    #[test]
    fn credential_lifecycle_lsm_denial_and_contention_cleanup() {
        for busy in 0..3 {
            let fixture = Fixture::new();
            let (parent_pid, child_pid) = fixture.pids();
            let selected = prospective();
            let parent_identity = fixture.parent.lock().shared_credentials();
            let called = core::cell::Cell::new(false);
            let check = || {
                enforce_lsm_task_fork_with(parent_pid, child_pid, &selected, |_, child| {
                    assert_eq!(child.uid, 70001);
                    called.set(true);
                    Err(SyscallError::EPERM)
                })
            };
            let result = match busy {
                1 => parent_identity.with_hosted_pending_writer(check),
                2 => selected.with_hosted_pending_writer(check),
                _ => check(),
            };
            assert_eq!(
                result,
                Err(if busy == 0 {
                    SyscallError::EPERM
                } else {
                    SyscallError::EAGAIN
                })
            );
            assert_eq!(called.get(), busy == 0);
            fixture.assert_child_removed();
        }
    }
}

// ============================================================================
// Capability Operation Wrappers with LSM/Audit Integration
// ============================================================================

/// Allocate a capability with LSM check and audit logging.
///
/// # Security
///
/// 1. Calls LSM hook_task_cap_modify before allocation
/// 2. If LSM denies, returns EPERM without allocating
/// 3. On success, emits audit event for tracking
///
/// # Arguments
///
/// * `cap_table` - The capability table to allocate in
/// * `entry` - The capability entry to allocate
/// * `proc_ctx` - Process context for LSM check
///
/// # Returns
///
/// * `Ok(CapId)` - The allocated capability ID
/// * `Err(SyscallError)` - LSM denied or allocation failed
/// U.S2-SLICE-3: `pub` — the pipe cap-install site (ipc::pipe_create_callback)
/// allocates both pipe-end caps through this same LSM-gated, audit-emitting
/// composition instead of hand-rolling the hook/allocate/audit sequence.
/// Opaque two-phase capability mint. The reservation owns the authorization
/// token and canonical LSM subject, so callers cannot mix a subject from one
/// process with another process's capability table or outlive the credential
/// state that was mediated.
pub struct AuthorizedCapReservation<'a> {
    pub(super) capability: cap::PreparedCapAllocation<'a>,
    pub(super) proc_ctx: lsm::ProcessCtx,
    pub(super) _authorization: crate::process::CredentialAuthorization,
}

impl<'a> AuthorizedCapReservation<'a> {
    pub(crate) fn new(
        capability: cap::PreparedCapAllocation<'a>,
        proc_ctx: lsm::ProcessCtx,
        authorization: crate::process::CredentialAuthorization,
    ) -> Self {
        Self {
            capability,
            proc_ctx,
            _authorization: authorization,
        }
    }

    #[inline]
    pub fn cap_id(&self) -> cap::CapId {
        self.capability.cap_id()
    }

    #[inline]
    pub(super) fn process_context(&self) -> &lsm::ProcessCtx {
        &self.proc_ctx
    }

    pub fn install(self, entry: cap::CapEntry) -> AuthorizedCapGrant {
        let Self {
            capability,
            proc_ctx,
            _authorization,
        } = self;
        let cap_id = capability.install(entry);
        AuthorizedCapGrant {
            pending_audit: PendingCapAllocationAudit::new(
                cap_id,
                proc_ctx,
                _authorization,
                KernelCapAllocationAuditEmitter,
            ),
        }
    }
}

/// Cross-crate broker entry point. The capability-table authority is obtained
/// from the exact locked Process and never exposed to the caller; the returned
/// reservation still owns the credential authorization through publication.
pub(super) fn prepare_cap_allocation_authorized<'a>(
    process: &crate::process::Process,
    authority: &'a crate::process::CapabilityTableAuthority,
    authorization: crate::process::CredentialAuthorization,
) -> Result<AuthorizedCapReservation<'a>, SyscallError> {
    process.prepare_capability_allocation_authorized(authority, authorization)
}

pub(super) fn allocate_cap_authorized_direct(
    process: &crate::process::Process,
    authority: &crate::process::CapabilityTableAuthority,
    authorization: crate::process::CredentialAuthorization,
    entry: cap::CapEntry,
) -> Result<(cap::CapId, AuthorizedCapGrant), SyscallError> {
    process.allocate_capability_authorized_direct(authority, authorization, entry)
}

pub fn prepare_process_cap_allocation_authorized<'a>(
    process: &crate::process::Process,
    authority: &'a crate::process::CapabilityTableAuthority,
    authorization: crate::process::CredentialAuthorization,
) -> Result<AuthorizedCapReservation<'a>, SyscallError> {
    prepare_cap_allocation_authorized(process, authority, authorization)
}

#[must_use = "installed capability grants must complete allocation audit"]
pub struct AuthorizedCapGrant {
    // This RAII object also owns the credential authorization. Its Drop runs
    // the audit fallback before any field (including the authorization token)
    // is released, preserving the mediated subject through observation.
    pub(super) pending_audit: PendingCapAllocationAudit<
        KernelCapAllocationAuditEmitter,
        crate::process::CredentialAuthorization,
    >,
}

impl AuthorizedCapGrant {
    #[inline]
    pub(crate) fn new(
        cap_id: cap::CapId,
        proc_ctx: lsm::ProcessCtx,
        authorization: crate::process::CredentialAuthorization,
    ) -> Self {
        Self {
            pending_audit: PendingCapAllocationAudit::new(
                cap_id,
                proc_ctx,
                authorization,
                KernelCapAllocationAuditEmitter,
            ),
        }
    }
}

pub(super) trait CapAllocationAuditEmitter {
    fn emit(&self, proc_ctx: &lsm::ProcessCtx, cap_id: cap::CapId);
}

pub(super) struct KernelCapAllocationAuditEmitter;

impl CapAllocationAuditEmitter for KernelCapAllocationAuditEmitter {
    #[inline]
    fn emit(&self, proc_ctx: &lsm::ProcessCtx, cap_id: cap::CapId) {
        emit_cap_allocate_audit(proc_ctx, cap_id);
    }
}

/// Exactly-once audit owner for one already-published capability. The
/// authorization proof is deliberately retained inside this Drop-bearing
/// object, so both explicit completion and fallback emission observe the exact
/// credential identity that was mediated through publication.
pub(super) struct PendingCapAllocationAudit<E: CapAllocationAuditEmitter, A> {
    pub(super) cap_id: cap::CapId,
    pub(super) proc_ctx: lsm::ProcessCtx,
    pub(super) _authorization: A,
    pub(super) emitter: E,
    pub(super) pending: bool,
}

impl<E: CapAllocationAuditEmitter, A> PendingCapAllocationAudit<E, A> {
    pub(super) fn new(
        cap_id: cap::CapId,
        proc_ctx: lsm::ProcessCtx,
        authorization: A,
        emitter: E,
    ) -> Self {
        Self {
            cap_id,
            proc_ctx,
            _authorization: authorization,
            emitter,
            pending: true,
        }
    }

    #[inline]
    pub(super) fn emit_once(&mut self) {
        if self.pending {
            // Disarm first. Audit emission is currently non-panicking, but this
            // ordering also prevents a future re-entrant/unwinding path from
            // reporting the same successful allocation twice.
            self.pending = false;
            self.emitter.emit(&self.proc_ctx, self.cap_id);
        }
    }

    pub(super) fn complete(mut self) -> cap::CapId {
        let cap_id = self.cap_id;
        self.emit_once();
        cap_id
    }
}

impl<E: CapAllocationAuditEmitter, A> Drop for PendingCapAllocationAudit<E, A> {
    fn drop(&mut self) {
        self.emit_once();
    }
}

impl AuthorizedCapGrant {
    pub fn audit(self) -> cap::CapId {
        self.pending_audit.complete()
    }
}

/// review-fix regression for mandatory allocation audit completion.
/// Uses the exact generic RAII owner embedded in `AuthorizedCapGrant`, with an
/// allocation-free probe emitter, so explicit completion and Drop fallback are
/// both deterministic and independent of the global audit ring.
pub fn run_authorized_cap_grant_audit_self_test() {
    use core::cell::Cell;

    struct AuthorizationDropProbe<'a>(&'a Cell<bool>);

    impl Drop for AuthorizationDropProbe<'_> {
        fn drop(&mut self) {
            self.0.set(true);
        }
    }

    struct CountingEmitter<'a> {
        count: &'a Cell<usize>,
        authorization_dropped: &'a Cell<bool>,
        expected_pid: usize,
        expected_cap: cap::CapId,
    }

    impl CapAllocationAuditEmitter for CountingEmitter<'_> {
        fn emit(&self, proc_ctx: &lsm::ProcessCtx, cap_id: cap::CapId) {
            assert_eq!(proc_ctx.pid, self.expected_pid);
            assert_eq!(cap_id, self.expected_cap);
            assert!(
                !self.authorization_dropped.get(),
                "cap allocation audit ran after authorization proof was released"
            );
            self.count.set(self.count.get() + 1);
        }
    }

    let count = Cell::new(0usize);
    let authorization_dropped = Cell::new(false);
    let proc_ctx = lsm::ProcessCtx::new(0x186_5002, 0x186_5002, 1000, 1000, 1000, 1000);
    let explicit_cap = cap::CapId::from_parts(17, 186);
    let explicit = PendingCapAllocationAudit::new(
        explicit_cap,
        proc_ctx,
        AuthorizationDropProbe(&authorization_dropped),
        CountingEmitter {
            count: &count,
            authorization_dropped: &authorization_dropped,
            expected_pid: proc_ctx.pid,
            expected_cap: explicit_cap,
        },
    );
    assert_eq!(explicit.complete(), explicit_cap);
    assert_eq!(
        count.get(),
        1,
        "explicit grant audit must emit exactly once"
    );
    assert!(authorization_dropped.get());

    authorization_dropped.set(false);
    let fallback_cap = cap::CapId::from_parts(18, 186);
    {
        let _fallback = PendingCapAllocationAudit::new(
            fallback_cap,
            proc_ctx,
            AuthorizationDropProbe(&authorization_dropped),
            CountingEmitter {
                count: &count,
                authorization_dropped: &authorization_dropped,
                expected_pid: proc_ctx.pid,
                expected_cap: fallback_cap,
            },
        );
    }
    assert_eq!(count.get(), 2, "Drop fallback must emit exactly once");
    assert!(authorization_dropped.get());
}
