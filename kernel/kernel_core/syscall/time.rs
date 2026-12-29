//! Syscall family module: `time` (split from monolithic `syscall.rs`, N2.0a).

use super::*;

// ============================================================================
// 时间系统调用
// ============================================================================

/// sys_nanosleep - 高精度睡眠
///
/// 当前使用忙等待实现，未来应使用定时器。
pub(super) fn sys_nanosleep(req: *const TimeSpec, rem: *mut TimeSpec) -> SyscallResult {
    if req.is_null() {
        return Err(SyscallError::EFAULT);
    }

    let mut ts = TimeSpec::default();
    // lint-repr-c-copy: allow (no-padding: TimeSpec {i64,i64} = 16 bytes; user→kernel)
    let ts_bytes = unsafe {
        core::slice::from_raw_parts_mut(
            &mut ts as *mut TimeSpec as *mut u8,
            core::mem::size_of::<TimeSpec>(),
        )
    };
    crate::usercopy::copy_from_user_safe(ts_bytes, req as *const u8)
        .map_err(|_| SyscallError::EFAULT)?;

    if ts.tv_sec < 0 || ts.tv_nsec < 0 || ts.tv_nsec >= 1_000_000_000 {
        return Err(SyscallError::EINVAL);
    }

    // High-resolution and monotonic-deadline sleep path: never return early
    // relative to `monotonic_ns()` (`CLOCK_MONOTONIC`). Previously, sleeps >= 1ms
    // fell back to `get_ticks() < start + ceil(ns/1ms)`, which could return up
    // to ~1ms early when invoked late inside a 1ms tick window.
    const NS_PER_MS: u64 = 1_000_000;
    let total_ns = (ts.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(ts.tv_nsec as u64);

    if total_ns == 0 {
        if crate::process::active_ptrace_restart_deadlines() != 0 {
            if let Some(pid) = current_pid() {
                let _ = super::ptrace::take_ptrace_restart_deadline(pid, 35);
            }
        }
        if !rem.is_null() {
            let rem_ts = TimeSpec::default();
            // lint-repr-c-copy: allow (no-padding: TimeSpec {i64,i64} = 16 bytes; kernel→user)
            let rem_bytes = unsafe {
                core::slice::from_raw_parts(
                    &rem_ts as *const TimeSpec as *const u8,
                    core::mem::size_of::<TimeSpec>(),
                )
            };
            crate::usercopy::copy_to_user_safe(rem as *mut u8, rem_bytes)
                .map_err(|_| SyscallError::EFAULT)?;
        }
        return Ok(0);
    }

    // Preserve original monotonic nanosecond deadline across ptrace restarts
    // consistently across both high-res and tick-fallback paths (syscall 35).
    let now_mono = crate::time::monotonic_ns();
    let fresh_deadline_mono = now_mono.saturating_add(total_ns);
    let deadline_mono = current_pid()
        .and_then(|pid| super::ptrace::take_ptrace_restart_deadline(pid, 35))
        .map_or(fresh_deadline_mono, |saved| saved.min(fresh_deadline_mono));

    // RAII guard clearing `sleep_until_tick` on every return (deadline or EINTR).
    struct SleepDeadlineGuard {
        pid: Option<ProcessId>,
        armed_tick: core::cell::Cell<u64>,
    }
    impl SleepDeadlineGuard {
        fn ensure_armed(&self, deadline_tick: u64) {
            let Some(pid) = self.pid else {
                return;
            };
            let now_tick = crate::time::get_ticks();
            let mut updated = false;
            let _ = crate::process::with_process_ref(pid, |proc_arc| {
                let proc = proc_arc.lock();
                let cur = proc
                    .sleep_until_tick
                    .load(core::sync::atomic::Ordering::Acquire);
                if cur == 0 || cur <= now_tick || cur > deadline_tick {
                    proc.sleep_until_tick
                        .store(deadline_tick, core::sync::atomic::Ordering::Release);
                    updated = true;
                }
            });
            if updated {
                self.armed_tick.set(deadline_tick);
                crate::process::note_sleep_wake_tick(cpu_local::current_cpu_id(), deadline_tick);
            }
        }

        fn disarm(&self) {
            if self.armed_tick.replace(0) == 0 {
                return;
            }
            if let Some(pid) = self.pid {
                let is_current = current_pid() == Some(pid);
                let _ = crate::process::with_process_ref(pid, |proc_arc| {
                    let mut proc = proc_arc.lock();
                    proc.sleep_until_tick
                        .store(0, core::sync::atomic::Ordering::Release);
                    if is_current
                        && proc.on_cpu.load(core::sync::atomic::Ordering::Acquire)
                        && !proc.is_sleep_armed()
                        && matches!(
                            proc.state,
                            crate::process::ProcessState::Running
                                | crate::process::ProcessState::Ready
                        )
                        && !proc.eevdf.is_exec_active()
                    {
                        proc.arm_exec_clock_now();
                    }
                });
            }
        }
    }
    impl Drop for SleepDeadlineGuard {
        fn drop(&mut self) {
            self.disarm();
        }
    }

    let sleep_guard = SleepDeadlineGuard {
        pid: current_pid(),
        armed_tick: core::cell::Cell::new(0),
    };
    let mut hr_guard = crate::hrtimer::HrTimerSleepGuard::new(current_pid());
    let mut interrupted = false;
    while crate::time::monotonic_ns() < deadline_mono {
        crate::scheduler_hook::reschedule_if_needed();
        if let Some(pid) = current_pid() {
            if wait_should_abort(pid) {
                interrupted = true;
                break;
            }
            if super::ptrace::has_pending_ptrace_wait_stop(pid) {
                sleep_guard.disarm();
                hr_guard.disarm();
                match super::ptrace::maybe_handle_ptrace_stop_in_wait(pid) {
                    super::ptrace::WaitPtraceAction::None => {}
                    super::ptrace::WaitPtraceAction::ContinueWait => continue,
                    super::ptrace::WaitPtraceAction::AbortToSyscallExit => {
                        super::ptrace::save_ptrace_restart_deadline(pid, 35, deadline_mono);
                        interrupted = true;
                        break;
                    }
                }
            }
            if crate::signal::has_deliverable_signal(pid) {
                interrupted = true;
                break;
            }
        }
        let now_mono = crate::time::monotonic_ns();
        if now_mono >= deadline_mono {
            break;
        }
        let rem_ns = deadline_mono.saturating_sub(now_mono);
        let highres = crate::hrtimer::is_highres_active();
        let slack_ns = (rem_ns / 10).min(crate::hrtimer::DEFAULT_TIMER_SLACK_NS);
        if highres {
            let hr_armed = hr_guard.ensure_armed_before_yield(deadline_mono, slack_ns);
            if !hr_armed || rem_ns >= NS_PER_MS {
                // Floor whole-ms tick hint when hrtimer is armed so `sleep_until_tick`
                // never overshoots `deadline_mono`; ceil only on non-hrtimer fallback.
                let rem_ticks = if hr_armed {
                    rem_ns / NS_PER_MS
                } else {
                    (rem_ns / NS_PER_MS)
                        .saturating_add(u64::from(rem_ns % NS_PER_MS != 0))
                        .max(1)
                };
                let wake_tick = crate::time::get_ticks().saturating_add(rem_ticks);
                sleep_guard.ensure_armed(wake_tick);
            } else {
                sleep_guard.disarm();
            }
        } else {
            let rem_ticks = (rem_ns / NS_PER_MS)
                .saturating_add(u64::from(rem_ns % NS_PER_MS != 0))
                .max(1);
            let wake_tick = crate::time::get_ticks().saturating_add(rem_ticks);
            sleep_guard.ensure_armed(wake_tick);
        }
        crate::scheduler_hook::force_reschedule();
        if crate::time::monotonic_ns() >= deadline_mono {
            break;
        }
        if let Some(pid) = current_pid() {
            if wait_should_abort(pid) || crate::signal::has_deliverable_signal(pid) {
                interrupted = true;
                break;
            }
        }
        // Guarantee pre-halt execution is settled and parked with IF=1 even if
        // `force_reschedule()` above returned early on transient lock contention,
        // and immediately resume accounting once the CPU returns from `hlt`.
        crate::process::settle_current_exec_for_park_process_ctx();
        if crate::time::monotonic_ns() >= deadline_mono {
            crate::process::resume_current_exec_after_halt_process_ctx();
            break;
        }
        if highres {
            x86_64::instructions::interrupts::disable();
            if crate::time::monotonic_ns() < deadline_mono {
                hr_guard.ensure_armed_on_current_cpu_irq_disabled(deadline_mono, slack_ns);
                unsafe {
                    core::arch::asm!("sti", "hlt", options(nomem, nostack, preserves_flags));
                }
            } else {
                x86_64::instructions::interrupts::enable();
            }
        } else {
            unsafe {
                core::arch::asm!("hlt", options(nomem, nostack, preserves_flags));
            }
        }
        crate::process::resume_current_exec_after_halt_process_ctx();
    }
    drop(hr_guard);
    drop(sleep_guard);

    // Report the REMAINING time on EINTR (POSIX), 0 on normal completion.
    if !rem.is_null() {
        let remaining_ns = if interrupted {
            deadline_mono.saturating_sub(crate::time::monotonic_ns())
        } else {
            0
        };
        let rem_ts = timespec_from_ns(remaining_ns);
        // lint-repr-c-copy: allow (no-padding: TimeSpec {i64,i64} = 16 bytes; kernel→user)
        let rem_bytes = unsafe {
            core::slice::from_raw_parts(
                &rem_ts as *const TimeSpec as *const u8,
                core::mem::size_of::<TimeSpec>(),
            )
        };
        crate::usercopy::copy_to_user_safe(rem as *mut u8, rem_bytes)
            .map_err(|_| SyscallError::EFAULT)?;
    }

    if interrupted {
        return Err(SyscallError::EINTR);
    }
    Ok(0)
}

// ============================================================================
// 时间辅助 (shared timespec/timeval construction + startup clock support)
// ============================================================================

/// CLOCK_* ids that the single millisecond tick can satisfy today (Linux ABI).
pub(super) const CLOCK_REALTIME: i32 = 0;
pub(super) const CLOCK_MONOTONIC: i32 = 1;
pub(super) const CLOCK_PROCESS_CPUTIME_ID: i32 = 2;
pub(super) const CLOCK_THREAD_CPUTIME_ID: i32 = 3;
pub(super) const CLOCK_MONOTONIC_RAW: i32 = 4;
pub(super) const CLOCK_REALTIME_COARSE: i32 = 5;
pub(super) const CLOCK_MONOTONIC_COARSE: i32 = 6;
pub(super) const CLOCK_BOOTTIME: i32 = 7;
pub(super) const CLOCK_TAI: i32 = 11;

/// Build a `struct timespec` from nanoseconds.
#[inline]
pub(super) fn timespec_from_ns(ns: u64) -> TimeSpec {
    TimeSpec {
        tv_sec: (ns / 1_000_000_000) as i64,
        tv_nsec: (ns % 1_000_000_000) as i64,
    }
}

/// Build a `struct timeval` from nanoseconds.
#[inline]
pub(super) fn timeval_from_ns(ns: u64) -> TimeVal {
    TimeVal {
        tv_sec: (ns / 1_000_000_000) as i64,
        tv_usec: ((ns % 1_000_000_000) / 1_000) as i64,
    }
}

/// Build a `struct timespec` from a millisecond count (sec + nanosecond remainder).
pub(super) fn timespec_from_ms(ms: u64) -> TimeSpec {
    TimeSpec {
        tv_sec: (ms / 1000) as i64,
        tv_nsec: ((ms % 1000) * 1_000_000) as i64,
    }
}

/// Build a `struct timeval` from a millisecond count (sec + microsecond remainder).
pub(super) fn timeval_from_ms(ms: u64) -> TimeVal {
    TimeVal {
        tv_sec: (ms / 1000) as i64,
        tv_usec: ((ms % 1000) * 1000) as i64,
    }
}

/// Convert a validated Linux `TimeSpec` into nanoseconds.
#[inline]
pub(super) fn timespec_to_ns(ts: &TimeSpec) -> Result<u64, SyscallError> {
    if ts.tv_sec < 0 || ts.tv_nsec < 0 || ts.tv_nsec >= 1_000_000_000 {
        return Err(SyscallError::EINVAL);
    }
    Ok((ts.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(ts.tv_nsec as u64))
}

/// Convert a validated Linux `TimeVal` pair `(sec, usec)` into nanoseconds.
#[inline]
pub(super) fn timeval_pair_to_ns(sec: i64, usec: i64) -> Result<u64, SyscallError> {
    if sec < 0 || usec < 0 || usec >= 1_000_000 {
        return Err(SyscallError::EINVAL);
    }
    Ok((sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add((usec as u64).saturating_mul(1_000)))
}

// CPU clocks expose integral millisecond accounting even with a high-resolution HPET.
fn resolution_for_clock_ns(clockid: i32) -> u64 {
    match clockid {
        CLOCK_PROCESS_CPUTIME_ID | CLOCK_THREAD_CPUTIME_ID => 1_000_000,
        _ => crate::time::clock_resolution_ns(matches!(
            clockid,
            CLOCK_REALTIME_COARSE | CLOCK_MONOTONIC_COARSE
        )),
    }
}

/// Read the nanosecond timestamp for a supported `CLOCK_*` id, applying active
/// `CLONE_NEWTIME` namespace offsets to `CLOCK_MONOTONIC`, `CLOCK_MONOTONIC_COARSE`,
/// and `CLOCK_BOOTTIME` (never `CLOCK_REALTIME` or `CLOCK_MONOTONIC_RAW`).
#[inline]
pub(super) fn read_clock_ns(clockid: i32) -> Result<u64, SyscallError> {
    match clockid {
        CLOCK_REALTIME | CLOCK_REALTIME_COARSE | CLOCK_TAI => Ok(crate::time::realtime_ns()),
        CLOCK_MONOTONIC_RAW => Ok(crate::time::monotonic_ns()),
        CLOCK_MONOTONIC | CLOCK_MONOTONIC_COARSE => {
            let host_ns = crate::time::monotonic_ns();
            if !crate::time_namespace::any_nonzero_timens_offsets() {
                return Ok(host_ns);
            }
            Ok(crate::process::current_time_ns()
                .map_or(host_ns, |ns| ns.apply_monotonic_ns(host_ns)))
        }
        CLOCK_PROCESS_CPUTIME_ID => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let (self_ticks, tgid, single_member, exited_u, exited_s, group) = {
                let proc = proc_arc.lock();
                // Read `members()` BEFORE `exited_member_ticks()` (matching
                // `sys_getrusage`) so a concurrent reaper that records worker
                // ticks and then decrements `members` to 1 can never cause the
                // single-member fast path to observe stale exited totals.
                let single_member = proc.thread_group.members() <= 1;
                let (eu, es) = proc.thread_group.exited_member_ticks();
                (
                    proc.cpu_time,
                    proc.tgid,
                    single_member,
                    eu,
                    es,
                    Arc::clone(&proc.thread_group),
                )
            };
            let total_ticks = if single_member {
                self_ticks.saturating_add(exited_u).saturating_add(exited_s)
            } else {
                let (u, s) = super::sys::thread_group_user_sys_ticks_total(tgid, &group);
                u.saturating_add(s)
            };
            Ok(total_ticks.saturating_mul(1_000_000))
        }
        CLOCK_THREAD_CPUTIME_ID => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let ticks = crate::process::with_process_ref(pid, |p| p.lock().cpu_time)
                .ok_or(SyscallError::ESRCH)?;
            Ok(ticks.saturating_mul(1_000_000))
        }
        CLOCK_BOOTTIME => Ok(crate::time::current_boottime_ns()),
        _ => Err(SyscallError::EINVAL),
    }
}

/// Map a `clockid` accepted by `timer_create` / `clock_nanosleep` to `TimerClock`.
#[inline]
pub(super) fn clockid_to_timer_clock(
    clockid: i32,
) -> Result<crate::time::TimerClock, SyscallError> {
    match clockid {
        CLOCK_REALTIME | CLOCK_TAI => Ok(crate::time::TimerClock::Realtime),
        CLOCK_MONOTONIC => Ok(crate::time::TimerClock::Monotonic),
        CLOCK_BOOTTIME => Ok(crate::time::TimerClock::Boottime),
        _ => Err(SyscallError::EINVAL),
    }
}

/// Whether `clock_gettime` / `clock_getres` can satisfy `clockid`.
pub(super) fn startup_clockid_supported(clockid: i32) -> bool {
    matches!(
        clockid,
        CLOCK_REALTIME
            | CLOCK_MONOTONIC
            | CLOCK_PROCESS_CPUTIME_ID
            | CLOCK_THREAD_CPUTIME_ID
            | CLOCK_MONOTONIC_RAW
            | CLOCK_REALTIME_COARSE
            | CLOCK_MONOTONIC_COARSE
            | CLOCK_BOOTTIME
            | CLOCK_TAI
    )
}

/// sys_clock_gettime - high-resolution clock query (syscall 228).
///
/// `CLOCK_REALTIME` / `CLOCK_REALTIME_COARSE` return wall-clock Unix
/// epoch nanoseconds (seeded from CMOS RTC at boot); monotonic/boottime clocks
/// return nanosecond monotonic uptime (HPET 64-bit counter with 1 kHz fallback).
#[inline]
pub(super) fn sys_clock_gettime_on_cpu(
    cpu: usize,
    pid: ProcessId,
    clockid: i32,
    tp: *mut TimeSpec,
) -> SyscallResult {
    if tp.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let ns = read_clock_ns(clockid)?;
    let timespec = timespec_from_ns(ns);
    crate::usercopy::copy_to_user_u64x2_on_cpu(
        cpu,
        pid,
        tp as *mut u8,
        timespec.tv_sec as u64,
        timespec.tv_nsec as u64,
    )
    .map_err(|_| SyscallError::EFAULT)?;

    Ok(0)
}

pub(super) fn sys_clock_gettime(clockid: i32, tp: *mut TimeSpec) -> SyscallResult {
    if tp.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let ns = read_clock_ns(clockid)?;
    let timespec = timespec_from_ns(ns);

    // lint-repr-c-copy: allow (no-padding: TimeSpec {i64,i64} = 16 bytes)
    let tp_bytes = unsafe {
        core::slice::from_raw_parts(
            &timespec as *const TimeSpec as *const u8,
            core::mem::size_of::<TimeSpec>(),
        )
    };
    crate::usercopy::copy_to_user_safe(tp as *mut u8, tp_bytes)
        .map_err(|_| SyscallError::EFAULT)?;

    Ok(0)
}

/// Linux `CAP_SYS_TIME` capability number (`include/uapi/linux/capability.h`).
const CAP_SYS_TIME: u32 = 25;

#[inline]
fn caller_has_root_cap(cap: u32) -> Result<bool, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let proc = proc_arc.lock();
    let creds_arc = proc.shared_credentials();
    let creds = creds_arc.try_read().ok_or(SyscallError::EAGAIN)?;
    let ok = proc.user_ns.is_root() && creds.has_cap(cap);
    if ok {
        proc.thread_group.mark_acct_su();
    }
    Ok(ok)
}

/// sys_time - query current wall-clock time in seconds since Unix epoch (syscall 201).
pub(super) fn sys_time(tloc: *mut i64) -> SyscallResult {
    let secs = (crate::time::realtime_ns() / 1_000_000_000) as i64;
    if !tloc.is_null() {
        let bytes = secs.to_ne_bytes();
        crate::usercopy::copy_to_user_safe(tloc as *mut u8, &bytes)
            .map_err(|_| SyscallError::EFAULT)?;
    }
    Ok(secs as usize)
}

/// sys_clock_settime - set `CLOCK_REALTIME` wall clock (syscall 227).
pub(super) fn sys_clock_settime(clockid: i32, tp: *const TimeSpec) -> SyscallResult {
    sys_clock_settime_inner(None, clockid, tp)
}

#[inline(never)]
pub(super) fn sys_clock_settime_on_cpu(
    cpu: usize,
    pid: ProcessId,
    clockid: i32,
    tp: *const TimeSpec,
) -> SyscallResult {
    sys_clock_settime_inner(Some((cpu, pid)), clockid, tp)
}

fn sys_clock_settime_inner(
    on_cpu: Option<(usize, ProcessId)>,
    clockid: i32,
    tp: *const TimeSpec,
) -> SyscallResult {
    if clockid != CLOCK_REALTIME {
        return Err(SyscallError::EINVAL);
    }
    if tp.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut ts = TimeSpec::default();
    // lint-repr-c-copy: allow (no-padding: TimeSpec {i64,i64} = 16 bytes; user→kernel)
    let ts_bytes = unsafe {
        core::slice::from_raw_parts_mut(
            &mut ts as *mut TimeSpec as *mut u8,
            core::mem::size_of::<TimeSpec>(),
        )
    };
    let copy_res = match on_cpu {
        Some((cpu, pid)) => {
            crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, ts_bytes, tp as *const u8)
        }
        None => crate::usercopy::copy_from_user_safe(ts_bytes, tp as *const u8),
    };
    copy_res.map_err(|_| SyscallError::EFAULT)?;
    if ts.tv_sec < 0 || ts.tv_nsec < 0 || ts.tv_nsec >= 1_000_000_000 {
        return Err(SyscallError::EINVAL);
    }
    let target_ns = (ts.tv_sec as u64)
        .checked_mul(1_000_000_000)
        .and_then(|s| s.checked_add(ts.tv_nsec as u64))
        .ok_or(SyscallError::EINVAL)?;
    if !caller_has_root_cap(CAP_SYS_TIME)? {
        return Err(SyscallError::EPERM);
    }
    crate::time::set_wall_clock_ns(target_ns).map_err(|()| SyscallError::EINVAL)?;
    Ok(0)
}

/// sys_settimeofday - set wall-clock time and/or timezone (syscall 164).
pub(super) fn sys_settimeofday(tv: *const TimeVal, tz: *const u8) -> SyscallResult {
    sys_settimeofday_inner(None, tv, tz)
}

#[inline(never)]
pub(super) fn sys_settimeofday_on_cpu(
    cpu: usize,
    pid: ProcessId,
    tv: *const TimeVal,
    tz: *const u8,
) -> SyscallResult {
    sys_settimeofday_inner(Some((cpu, pid)), tv, tz)
}

fn sys_settimeofday_inner(
    on_cpu: Option<(usize, ProcessId)>,
    tv: *const TimeVal,
    tz: *const u8,
) -> SyscallResult {
    let parsed_tv = if !tv.is_null() {
        let mut val = TimeVal::default();
        // lint-repr-c-copy: allow (no-padding: TimeVal {i64,i64} = 16 bytes; user→kernel)
        let bytes = unsafe {
            core::slice::from_raw_parts_mut(
                &mut val as *mut TimeVal as *mut u8,
                core::mem::size_of::<TimeVal>(),
            )
        };
        let copy_res = match on_cpu {
            Some((cpu, pid)) => {
                crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, bytes, tv as *const u8)
            }
            None => crate::usercopy::copy_from_user_safe(bytes, tv as *const u8),
        };
        copy_res.map_err(|_| SyscallError::EFAULT)?;
        if val.tv_sec < 0 || val.tv_usec < 0 || val.tv_usec >= 1_000_000 {
            return Err(SyscallError::EINVAL);
        }
        let target_ns = (val.tv_sec as u64)
            .checked_mul(1_000_000_000)
            .and_then(|s| s.checked_add((val.tv_usec as u64) * 1_000))
            .ok_or(SyscallError::EINVAL)?;
        Some(target_ns)
    } else {
        None
    };

    if !tz.is_null() {
        let mut raw_tz = [0u8; 8];
        let copy_res = match on_cpu {
            Some((cpu, pid)) => {
                crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut raw_tz, tz)
            }
            None => crate::usercopy::copy_from_user_safe(&mut raw_tz, tz),
        };
        copy_res.map_err(|_| SyscallError::EFAULT)?;
        let minuteswest = i32::from_ne_bytes([raw_tz[0], raw_tz[1], raw_tz[2], raw_tz[3]]);
        if !(-15 * 60..=15 * 60).contains(&minuteswest) {
            return Err(SyscallError::EINVAL);
        }
    }

    if !caller_has_root_cap(CAP_SYS_TIME)? {
        return Err(SyscallError::EPERM);
    }
    if let Some(target_ns) = parsed_tv {
        crate::time::set_wall_clock_ns(target_ns).map_err(|()| SyscallError::EINVAL)?;
    }
    Ok(0)
}

#[inline]
pub(super) fn sys_clock_getres_on_cpu(
    cpu: usize,
    pid: ProcessId,
    clockid: i32,
    res: *mut TimeSpec,
) -> SyscallResult {
    if !startup_clockid_supported(clockid) {
        return Err(SyscallError::EINVAL);
    }
    if res.is_null() {
        return Ok(0);
    }
    let res_ts = timespec_from_ns(resolution_for_clock_ns(clockid));
    crate::usercopy::copy_to_user_u64x2_on_cpu(
        cpu,
        pid,
        res as *mut u8,
        res_ts.tv_sec as u64,
        res_ts.tv_nsec as u64,
    )
    .map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

/// sys_clock_getres - query clock resolution (syscall 229, N2.6b).
///
/// Linux/POSIX: a NULL `res` pointer is valid and checks `clockid` only.
pub(super) fn sys_clock_getres(clockid: i32, res: *mut TimeSpec) -> SyscallResult {
    if !startup_clockid_supported(clockid) {
        return Err(SyscallError::EINVAL);
    }
    if res.is_null() {
        return Ok(0);
    }
    let res_ts = timespec_from_ns(resolution_for_clock_ns(clockid));
    // lint-repr-c-copy: allow (no-padding: TimeSpec {i64,i64} = 16 bytes)
    let bytes = unsafe {
        core::slice::from_raw_parts(
            &res_ts as *const TimeSpec as *const u8,
            core::mem::size_of::<TimeSpec>(),
        )
    };
    crate::usercopy::copy_to_user_safe(res as *mut u8, bytes).map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

/// Linux `TIMER_ABSTIME` flag for `clock_nanosleep(2)` and `timer_settime(2)`.
pub(super) const TIMER_ABSTIME: i32 = 1;

/// sys_clock_nanosleep - high-resolution sleep with selectable clock and
/// optional `TIMER_ABSTIME` (syscall 230, N2.6b).
pub(super) fn sys_clock_nanosleep(
    clockid: i32,
    flags: i32,
    req: *const TimeSpec,
    rem: *mut TimeSpec,
) -> SyscallResult {
    if req.is_null() {
        return Err(SyscallError::EFAULT);
    }
    if (flags & !TIMER_ABSTIME) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let clock = clockid_to_timer_clock(clockid)?;
    let abstime = (flags & TIMER_ABSTIME) != 0;

    let mut ts = TimeSpec::default();
    // lint-repr-c-copy: allow (no-padding: TimeSpec {i64,i64} = 16 bytes; user→kernel)
    let ts_bytes = unsafe {
        core::slice::from_raw_parts_mut(
            &mut ts as *mut TimeSpec as *mut u8,
            core::mem::size_of::<TimeSpec>(),
        )
    };
    crate::usercopy::copy_from_user_safe(ts_bytes, req as *const u8)
        .map_err(|_| SyscallError::EFAULT)?;
    let req_ns = timespec_to_ns(&ts)?;
    if !abstime && req_ns == 0 {
        return Ok(0);
    }

    let now_mono = crate::time::monotonic_ns();
    let deadline_mono = if abstime {
        match clock {
            crate::time::TimerClock::Realtime => {
                req_ns.saturating_sub(crate::time::wall_clock_offset_ns())
            }
            crate::time::TimerClock::Monotonic => {
                if crate::time_namespace::any_nonzero_timens_offsets() {
                    crate::process::current_time_ns()
                        .map_or(req_ns, |tns| tns.unapply_monotonic_ns(req_ns))
                } else {
                    req_ns
                }
            }
            crate::time::TimerClock::Boottime => {
                if crate::time_namespace::any_nonzero_timens_offsets() {
                    crate::process::current_time_ns()
                        .map_or(req_ns, |tns| tns.unapply_boottime_ns(req_ns))
                } else {
                    req_ns
                }
            }
        }
    } else {
        let fresh = now_mono.saturating_add(req_ns);
        current_pid()
            .and_then(|pid| super::ptrace::take_ptrace_restart_deadline(pid, 230))
            .map_or(fresh, |saved| saved.min(fresh))
    };

    struct ClockSleepGuard {
        pid: Option<ProcessId>,
        armed_tick: core::cell::Cell<u64>,
    }
    impl ClockSleepGuard {
        fn ensure_armed(&self, wake_tick: u64) {
            let Some(pid) = self.pid else {
                return;
            };
            let now_tick = crate::time::get_ticks();
            let mut updated = false;
            let _ = crate::process::with_process_ref(pid, |proc_arc| {
                let proc = proc_arc.lock();
                let cur = proc
                    .sleep_until_tick
                    .load(core::sync::atomic::Ordering::Acquire);
                if cur == 0 || cur <= now_tick || cur > wake_tick {
                    proc.sleep_until_tick
                        .store(wake_tick, core::sync::atomic::Ordering::Release);
                    updated = true;
                }
            });
            if updated {
                self.armed_tick.set(wake_tick);
                crate::process::note_sleep_wake_tick(cpu_local::current_cpu_id(), wake_tick);
            }
        }

        fn disarm(&self) {
            if self.armed_tick.replace(0) == 0 {
                return;
            }
            if let Some(pid) = self.pid {
                let is_current = current_pid() == Some(pid);
                let _ = crate::process::with_process_ref(pid, |proc_arc| {
                    let mut proc = proc_arc.lock();
                    proc.sleep_until_tick
                        .store(0, core::sync::atomic::Ordering::Release);
                    if is_current
                        && proc.on_cpu.load(core::sync::atomic::Ordering::Acquire)
                        && !proc.is_sleep_armed()
                        && matches!(
                            proc.state,
                            crate::process::ProcessState::Running
                                | crate::process::ProcessState::Ready
                        )
                        && !proc.eevdf.is_exec_active()
                    {
                        proc.arm_exec_clock_now();
                    }
                });
            }
        }
    }
    impl Drop for ClockSleepGuard {
        fn drop(&mut self) {
            self.disarm();
        }
    }
    let sleep_guard = ClockSleepGuard {
        pid: current_pid(),
        armed_tick: core::cell::Cell::new(0),
    };
    let mut hr_guard = crate::hrtimer::HrTimerSleepGuard::new(current_pid());
    let mut interrupted = false;
    while crate::time::monotonic_ns() < deadline_mono {
        crate::scheduler_hook::reschedule_if_needed();
        if let Some(pid) = current_pid() {
            if wait_should_abort(pid) {
                interrupted = true;
                break;
            }
            if super::ptrace::has_pending_ptrace_wait_stop(pid) {
                sleep_guard.disarm();
                hr_guard.disarm();
                match super::ptrace::maybe_handle_ptrace_stop_in_wait(pid) {
                    super::ptrace::WaitPtraceAction::None => {}
                    super::ptrace::WaitPtraceAction::ContinueWait => continue,
                    super::ptrace::WaitPtraceAction::AbortToSyscallExit => {
                        if !abstime {
                            super::ptrace::save_ptrace_restart_deadline(pid, 230, deadline_mono);
                        }
                        interrupted = true;
                        break;
                    }
                }
            }
            if crate::signal::has_deliverable_signal(pid) {
                interrupted = true;
                break;
            }
        }
        let now_mono = crate::time::monotonic_ns();
        if now_mono >= deadline_mono {
            break;
        }
        let rem_ns = deadline_mono.saturating_sub(now_mono);
        let highres = crate::hrtimer::is_highres_active();
        let slack_ns = (rem_ns / 10).min(crate::hrtimer::DEFAULT_TIMER_SLACK_NS);
        if highres {
            // Publish `sleep_until_ns` and arm wakeup hrtimer BEFORE yielding
            // so even the final sub-ms remainder makes SCHED_FIFO ineligible
            // and wakes on schedule if another task runs.
            let hr_armed = hr_guard.ensure_armed_before_yield(deadline_mono, slack_ns);
            if !hr_armed || rem_ns >= 1_000_000 {
                // Also record whole-millisecond tick hint for tick-based trackers
                // (or fall back to tick wakeup if hrtimer arming failed).
                let wake_tick = crate::time::get_ticks()
                    .saturating_add((rem_ns / 1_000_000).max(u64::from(!hr_armed)));
                sleep_guard.ensure_armed(wake_tick);
            } else {
                sleep_guard.disarm();
            }
        } else {
            let rem_ticks = (rem_ns / 1_000_000)
                .saturating_add(u64::from(rem_ns % 1_000_000 != 0))
                .max(1);
            let wake_tick = crate::time::get_ticks().saturating_add(rem_ticks);
            sleep_guard.ensure_armed(wake_tick);
        }
        crate::scheduler_hook::force_reschedule();
        if crate::time::monotonic_ns() >= deadline_mono {
            break;
        }
        if let Some(pid) = current_pid() {
            if wait_should_abort(pid) || crate::signal::has_deliverable_signal(pid) {
                interrupted = true;
                break;
            }
        }
        debug_assert!(
            x86_64::instructions::interrupts::are_enabled(),
            "clock_nanosleep loop must hlt with IRQs enabled"
        );
        crate::process::settle_current_exec_for_park_process_ctx();
        if crate::time::monotonic_ns() >= deadline_mono {
            crate::process::resume_current_exec_after_halt_process_ctx();
            break;
        }
        if highres {
            x86_64::instructions::interrupts::disable();
            if crate::time::monotonic_ns() < deadline_mono {
                hr_guard.ensure_armed_on_current_cpu_irq_disabled(deadline_mono, slack_ns);
                unsafe {
                    core::arch::asm!("sti", "hlt", options(nomem, nostack, preserves_flags));
                }
            } else {
                x86_64::instructions::interrupts::enable();
            }
        } else {
            unsafe {
                core::arch::asm!("hlt", options(nomem, nostack, preserves_flags));
            }
        }
        crate::process::resume_current_exec_after_halt_process_ctx();
    }
    drop(hr_guard);
    drop(sleep_guard);

    // POSIX: `rem` is written ONLY on relative-sleep EINTR (never for TIMER_ABSTIME).
    if interrupted && !abstime && !rem.is_null() {
        let remaining_ns = deadline_mono.saturating_sub(crate::time::monotonic_ns());
        let rem_ts = timespec_from_ns(remaining_ns);
        // lint-repr-c-copy: allow (no-padding: TimeSpec {i64,i64} = 16 bytes; kernel→user)
        let rem_bytes = unsafe {
            core::slice::from_raw_parts(
                &rem_ts as *const TimeSpec as *const u8,
                core::mem::size_of::<TimeSpec>(),
            )
        };
        crate::usercopy::copy_to_user_safe(rem as *mut u8, rem_bytes)
            .map_err(|_| SyscallError::EFAULT)?;
    }

    if interrupted {
        Err(SyscallError::EINTR)
    } else {
        Ok(0)
    }
}

// ============================================================================
// Interval Timers (`alarm`, `getitimer`, `setitimer`) & POSIX Timers
// ============================================================================

pub(super) const ITIMER_REAL: i32 = 0;
pub(super) const ITIMER_VIRTUAL: i32 = 1;
pub(super) const ITIMER_PROF: i32 = 2;

pub(super) const SIGEV_SIGNAL: i32 = 0;
pub(super) const SIGEV_NONE: i32 = 1;
pub(super) const SIGEV_THREAD_ID: i32 = 4;

fn current_tgid() -> Result<ProcessId, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let tgid = proc_arc.lock().tgid;
    Ok(tgid)
}

#[inline]
pub(super) fn itimerval_from_ns(interval_ns: u64, value_ns: u64) -> ITimerVal {
    let iv = timeval_from_ns(interval_ns);
    // Round sub-microsecond non-zero remaining time up to 1 us so an armed timer
    // never reports `{0, 0}` as if disarmed (Linux `ns_to_timeval` itimer rule).
    let val = if value_ns > 0 && value_ns < 1_000 {
        TimeVal {
            tv_sec: 0,
            tv_usec: 1,
        }
    } else {
        timeval_from_ns(value_ns)
    };
    ITimerVal {
        it_interval_sec: iv.tv_sec,
        it_interval_usec: iv.tv_usec,
        it_value_sec: val.tv_sec,
        it_value_usec: val.tv_usec,
    }
}

#[inline]
pub(super) fn itimerspec_from_ns(interval_ns: u64, value_ns: u64) -> ITimerSpec {
    let iv = timespec_from_ns(interval_ns);
    let val = timespec_from_ns(value_ns);
    ITimerSpec {
        it_interval_sec: iv.tv_sec,
        it_interval_nsec: iv.tv_nsec,
        it_value_sec: val.tv_sec,
        it_value_nsec: val.tv_nsec,
    }
}

/// Convert previous remaining `ITIMER_REAL` nanoseconds to POSIX `alarm(2)` return seconds.
/// Returns 0 if disarmed, otherwise rounds up to at least 1 second (POSIX).
#[inline]
pub(super) fn alarm_remaining_secs(remaining_ns: u64) -> usize {
    if remaining_ns == 0 {
        0
    } else {
        let secs = remaining_ns / 1_000_000_000;
        let rem = remaining_ns % 1_000_000_000;
        let rounded = if rem >= 500_000_000 { secs + 1 } else { secs };
        rounded.max(1) as usize
    }
}

/// sys_alarm - set a one-shot `SIGALRM` delivery timer in seconds (syscall 37, N2.6b).
pub(super) fn sys_alarm(seconds: u32) -> SyscallResult {
    let tgid = current_tgid()?;
    sys_alarm_with_tgid(tgid, None, seconds)
}

#[inline]
pub(super) fn sys_alarm_with_tgid(
    tgid: ProcessId,
    group_id: Option<u64>,
    seconds: u32,
) -> SyscallResult {
    let value_ns = (seconds as u64).saturating_mul(1_000_000_000);
    let (_prev_iv, prev_rem) =
        crate::time::set_real_itimer_with_group(tgid, group_id, 0, value_ns)?;
    Ok(alarm_remaining_secs(prev_rem))
}

/// sys_getitimer - query an interval timer (syscall 36, N2.6b).
pub(super) fn sys_getitimer(which: i32, curr_value: *mut ITimerVal) -> SyscallResult {
    if !matches!(which, ITIMER_REAL | ITIMER_VIRTUAL | ITIMER_PROF) {
        return Err(SyscallError::EINVAL);
    }
    if curr_value.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let tgid = current_tgid()?;
    sys_getitimer_with_tgid(tgid, which, curr_value)
}

#[inline]
pub(super) fn sys_getitimer_with_tgid(
    tgid: ProcessId,
    which: i32,
    curr_value: *mut ITimerVal,
) -> SyscallResult {
    if !matches!(which, ITIMER_REAL | ITIMER_VIRTUAL | ITIMER_PROF) {
        return Err(SyscallError::EINVAL);
    }
    if curr_value.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let (iv_ns, rem_ns) = match which {
        ITIMER_REAL => crate::time::get_real_itimer(tgid),
        ITIMER_VIRTUAL => crate::process::get_cpu_itimer(tgid, false),
        ITIMER_PROF => crate::process::get_cpu_itimer(tgid, true),
        _ => return Err(SyscallError::EINVAL),
    };
    let out = itimerval_from_ns(iv_ns, rem_ns);
    // lint-repr-c-copy: allow (ITimerVal is 32B #[repr(C)] no padding; kernel→user)
    let bytes = unsafe {
        core::slice::from_raw_parts(
            &out as *const ITimerVal as *const u8,
            core::mem::size_of::<ITimerVal>(),
        )
    };
    copy_to_user(curr_value as *mut u8, bytes)?;
    Ok(0)
}

/// sys_setitimer - arm/disarm an interval timer (syscall 38, N2.6b).
pub(super) fn sys_setitimer(
    which: i32,
    new_value: *const ITimerVal,
    old_value: *mut ITimerVal,
) -> SyscallResult {
    if !matches!(which, ITIMER_REAL | ITIMER_VIRTUAL | ITIMER_PROF) {
        return Err(SyscallError::EINVAL);
    }
    let tgid = current_tgid()?;
    sys_setitimer_with_tgid(tgid, None, which, new_value, old_value)
}

#[inline]
pub(super) fn sys_setitimer_with_tgid(
    tgid: ProcessId,
    group_id: Option<u64>,
    which: i32,
    new_value: *const ITimerVal,
    old_value: *mut ITimerVal,
) -> SyscallResult {
    if !matches!(which, ITIMER_REAL | ITIMER_VIRTUAL | ITIMER_PROF) {
        return Err(SyscallError::EINVAL);
    }
    if new_value.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut req = ITimerVal::default();
    // lint-repr-c-copy: allow (ITimerVal is 32B #[repr(C)] no padding; user→kernel)
    let req_bytes = unsafe {
        core::slice::from_raw_parts_mut(
            &mut req as *mut ITimerVal as *mut u8,
            core::mem::size_of::<ITimerVal>(),
        )
    };
    copy_from_user(req_bytes, new_value as *const u8)?;
    let interval_ns = timeval_pair_to_ns(req.it_interval_sec, req.it_interval_usec)?;
    let value_ns = timeval_pair_to_ns(req.it_value_sec, req.it_value_usec)?;

    if !old_value.is_null() {
        verify_user_memory(
            old_value as *const u8,
            core::mem::size_of::<ITimerVal>(),
            true,
        )?;
    }

    let (prev_iv, prev_rem) = match which {
        ITIMER_REAL => {
            crate::time::set_real_itimer_with_group(tgid, group_id, interval_ns, value_ns)?
        }
        ITIMER_VIRTUAL => crate::process::set_cpu_itimer(tgid, false, interval_ns, value_ns)?,
        ITIMER_PROF => crate::process::set_cpu_itimer(tgid, true, interval_ns, value_ns)?,
        _ => return Err(SyscallError::EINVAL),
    };

    if !old_value.is_null() {
        let out = itimerval_from_ns(prev_iv, prev_rem);
        // lint-repr-c-copy: allow (ITimerVal is 32B #[repr(C)] no padding; kernel→user)
        let bytes = unsafe {
            core::slice::from_raw_parts(
                &out as *const ITimerVal as *const u8,
                core::mem::size_of::<ITimerVal>(),
            )
        };
        copy_to_user(old_value as *mut u8, bytes)?;
    }
    Ok(0)
}

/// sys_timer_create - create a POSIX per-process timer (syscall 222, N2.6b).
pub(super) fn sys_timer_create(
    clockid: i32,
    sevp: *const SigEvent,
    timerid_out: *mut i32,
) -> SyscallResult {
    if timerid_out.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let clock = clockid_to_timer_clock(clockid)?;
    verify_user_memory(timerid_out as *const u8, core::mem::size_of::<i32>(), true)?;

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let (tgid, group_id, mm_exec_gen, owning_ns) = {
        let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
        let proc = proc_arc.lock();
        (
            proc.tgid,
            proc.thread_group.id(),
            proc.mm.exec_gen(),
            crate::pid_namespace::owning_namespace(&proc.pid_ns_chain),
        )
    };

    let notify = if sevp.is_null() {
        None
    } else {
        let mut ev = SigEvent::default();
        // lint-repr-c-copy: allow (SigEvent is 64B #[repr(C)] with explicit _pad; user→kernel)
        let ev_bytes = unsafe {
            core::slice::from_raw_parts_mut(
                &mut ev as *mut SigEvent as *mut u8,
                core::mem::size_of::<SigEvent>(),
            )
        };
        copy_from_user(ev_bytes, sevp as *const u8)?;
        match ev.sigev_notify {
            SIGEV_NONE => Some(crate::time::PosixTimerNotify::None),
            SIGEV_SIGNAL => {
                let sig = crate::signal::Signal::from_raw(ev.sigev_signo)
                    .map_err(|_| SyscallError::EINVAL)?;
                Some(crate::time::PosixTimerNotify::Signal {
                    sig,
                    sival: ev.sigev_value,
                })
            }
            SIGEV_THREAD_ID => {
                if ev.sigev_notify_tid <= 0 {
                    return Err(SyscallError::EINVAL);
                }
                let sig = crate::signal::Signal::from_raw(ev.sigev_signo)
                    .map_err(|_| SyscallError::EINVAL)?;
                let target_tid = match &owning_ns {
                    Some(ns) => crate::pid_namespace::resolve_pid_in_namespace(
                        ns,
                        ev.sigev_notify_tid as ProcessId,
                    )
                    .ok_or(SyscallError::EINVAL)?,
                    None => ev.sigev_notify_tid as ProcessId,
                };
                let target_arc = get_process(target_tid).ok_or(SyscallError::EINVAL)?;
                let tid_generation = {
                    let target = target_arc.lock();
                    if target.tgid != tgid
                        || matches!(
                            target.state,
                            crate::process::ProcessState::Zombie
                                | crate::process::ProcessState::Terminated
                        )
                    {
                        return Err(SyscallError::EINVAL);
                    }
                    target.generation
                };
                Some(crate::time::PosixTimerNotify::ThreadSignal {
                    tid: target_tid,
                    tid_generation,
                    sig,
                    sival: ev.sigev_value,
                })
            }
            _ => return Err(SyscallError::EINVAL),
        }
    };

    let id = crate::time::create_posix_timer_with_identity(
        tgid,
        group_id,
        Some(mm_exec_gen),
        clock,
        notify,
    )?;
    if copy_to_user(timerid_out as *mut u8, &id.to_ne_bytes()).is_err() {
        let _ = crate::time::delete_posix_timer(tgid, id);
        return Err(SyscallError::EFAULT);
    }
    Ok(0)
}

/// sys_timer_settime - arm/disarm a POSIX per-process timer (syscall 223, N2.6b).
pub(super) fn sys_timer_settime(
    timerid: i32,
    flags: i32,
    new_value: *const ITimerSpec,
    old_value: *mut ITimerSpec,
) -> SyscallResult {
    let tgid = current_tgid()?;
    sys_timer_settime_with_tgid(tgid, timerid, flags, new_value, old_value)
}

#[inline]
pub(super) fn sys_timer_settime_with_tgid(
    tgid: ProcessId,
    timerid: i32,
    flags: i32,
    new_value: *const ITimerSpec,
    old_value: *mut ITimerSpec,
) -> SyscallResult {
    if (flags & !TIMER_ABSTIME) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if new_value.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut req = ITimerSpec::default();
    // lint-repr-c-copy: allow (ITimerSpec is 32B #[repr(C)] no padding; user→kernel)
    let req_bytes = unsafe {
        core::slice::from_raw_parts_mut(
            &mut req as *mut ITimerSpec as *mut u8,
            core::mem::size_of::<ITimerSpec>(),
        )
    };
    copy_from_user(req_bytes, new_value as *const u8)?;
    let interval_ns = timespec_to_ns(&TimeSpec {
        tv_sec: req.it_interval_sec,
        tv_nsec: req.it_interval_nsec,
    })?;
    let value_ns = timespec_to_ns(&TimeSpec {
        tv_sec: req.it_value_sec,
        tv_nsec: req.it_value_nsec,
    })?;

    if !old_value.is_null() {
        verify_user_memory(
            old_value as *const u8,
            core::mem::size_of::<ITimerSpec>(),
            true,
        )?;
    }

    let (prev_iv, prev_rem) = crate::time::settime_posix_timer(
        tgid,
        timerid,
        (flags & TIMER_ABSTIME) != 0,
        interval_ns,
        value_ns,
    )?;

    if !old_value.is_null() {
        let out = itimerspec_from_ns(prev_iv, prev_rem);
        // lint-repr-c-copy: allow (ITimerSpec is 32B #[repr(C)] no padding; kernel→user)
        let bytes = unsafe {
            core::slice::from_raw_parts(
                &out as *const ITimerSpec as *const u8,
                core::mem::size_of::<ITimerSpec>(),
            )
        };
        copy_to_user(old_value as *mut u8, bytes)?;
    }
    Ok(0)
}

/// sys_timer_gettime - fetch remaining time of a POSIX timer (syscall 224, N2.6b).
pub(super) fn sys_timer_gettime(timerid: i32, curr_value: *mut ITimerSpec) -> SyscallResult {
    let tgid = current_tgid()?;
    sys_timer_gettime_with_tgid(tgid, timerid, curr_value)
}

#[inline]
pub(super) fn sys_timer_gettime_on_cpu(
    cpu: usize,
    pid: ProcessId,
    tgid: ProcessId,
    timerid: i32,
    curr_value: *mut ITimerSpec,
) -> SyscallResult {
    if curr_value.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let (iv_ns, rem_ns) = crate::time::gettime_posix_timer(tgid, timerid)?;
    let out = itimerspec_from_ns(iv_ns, rem_ns);
    // lint-repr-c-copy: allow (ITimerSpec is 32B #[repr(C)] no padding; kernel→user)
    let bytes = unsafe {
        core::slice::from_raw_parts(
            &out as *const ITimerSpec as *const u8,
            core::mem::size_of::<ITimerSpec>(),
        )
    };
    crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, curr_value as *mut u8, bytes)
        .map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

pub(super) fn sys_timer_gettime_with_tgid(
    tgid: ProcessId,
    timerid: i32,
    curr_value: *mut ITimerSpec,
) -> SyscallResult {
    if curr_value.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let (iv_ns, rem_ns) = crate::time::gettime_posix_timer(tgid, timerid)?;
    let out = itimerspec_from_ns(iv_ns, rem_ns);
    // lint-repr-c-copy: allow (ITimerSpec is 32B #[repr(C)] no padding; kernel→user)
    let bytes = unsafe {
        core::slice::from_raw_parts(
            &out as *const ITimerSpec as *const u8,
            core::mem::size_of::<ITimerSpec>(),
        )
    };
    copy_to_user(curr_value as *mut u8, bytes)?;
    Ok(0)
}

/// sys_timer_getoverrun - get overrun count for a POSIX timer (syscall 225, N2.6b).
pub(super) fn sys_timer_getoverrun(timerid: i32) -> SyscallResult {
    let tgid = current_tgid()?;
    sys_timer_getoverrun_with_tgid(tgid, timerid)
}

#[inline]
pub(super) fn sys_timer_getoverrun_with_tgid(tgid: ProcessId, timerid: i32) -> SyscallResult {
    let overrun = crate::time::getoverrun_posix_timer(tgid, timerid)?;
    Ok(overrun as usize)
}

/// sys_timer_delete - delete a POSIX per-process timer (syscall 226, N2.6b).
pub(super) fn sys_timer_delete(timerid: i32) -> SyscallResult {
    let tgid = current_tgid()?;
    sys_timer_delete_with_tgid(tgid, timerid)
}

#[inline]
pub(super) fn sys_timer_delete_with_tgid(tgid: ProcessId, timerid: i32) -> SyscallResult {
    crate::time::delete_posix_timer(tgid, timerid)?;
    Ok(0)
}

/// M0 #2 self-test for the pure startup-ABI helpers — the wires a green
/// build/boot can't catch (clock-id accept/reject set, ms→timespec/timeval
/// boundary arithmetic, and the rt_sigprocmask Linux-semantics validator
/// including the NULL-`set` how-skip). Panics on failure (caught by `make test`
/// / `make boot-check`).
pub fn run_startup_abi_self_test() {
    // --- clock-id acceptance set ---
    for id in [
        CLOCK_REALTIME,
        CLOCK_MONOTONIC,
        CLOCK_PROCESS_CPUTIME_ID,
        CLOCK_THREAD_CPUTIME_ID,
        CLOCK_MONOTONIC_RAW,
        CLOCK_REALTIME_COARSE,
        CLOCK_MONOTONIC_COARSE,
        CLOCK_BOOTTIME,
        CLOCK_TAI,
    ] {
        assert!(
            startup_clockid_supported(id),
            "clockid {} must be supported",
            id
        );
    }
    // Unknown/negative/extreme ids are rejected.
    for id in [8_i32, 9, 10, 12, -1, i32::MAX, i32::MIN] {
        assert!(
            !startup_clockid_supported(id),
            "clockid {} must be rejected",
            id
        );
    }

    // --- ms -> timespec / timeval boundary arithmetic ---
    // (ms, expected_sec, expected_nsec)
    let cases = [
        (0u64, 0i64, 0i64),
        (1, 0, 1_000_000),
        (999, 0, 999_000_000),
        (1000, 1, 0),
        (1500, 1, 500_000_000),
        (3_600_000, 3600, 0),
    ];
    for (ms, sec, nsec) in cases {
        let ts = timespec_from_ms(ms);
        assert_eq!(ts.tv_sec, sec, "timespec sec for ms={}", ms);
        assert_eq!(ts.tv_nsec, nsec, "timespec nsec for ms={}", ms);
        assert!(
            ts.tv_nsec >= 0 && ts.tv_nsec < 1_000_000_000,
            "timespec nsec out of range for ms={}",
            ms
        );
        let tv = timeval_from_ms(ms);
        assert_eq!(tv.tv_sec, sec, "timeval sec for ms={}", ms);
        assert_eq!(tv.tv_usec, nsec / 1000, "timeval usec for ms={}", ms);
        assert!(
            tv.tv_usec >= 0 && tv.tv_usec < 1_000_000,
            "timeval usec out of range for ms={}",
            ms
        );
    }

    // --- rt_sigprocmask argument validator (Linux semantics) ---
    // Valid how + correct size, with a real `set`.
    assert!(validate_rt_sigprocmask_args(SIG_BLOCK, false, LINUX_KERNEL_SIGSET_SIZE).is_ok());
    assert!(validate_rt_sigprocmask_args(SIG_UNBLOCK, false, LINUX_KERNEL_SIGSET_SIZE).is_ok());
    assert!(validate_rt_sigprocmask_args(SIG_SETMASK, false, LINUX_KERNEL_SIGSET_SIZE).is_ok());
    // Wrong sigsetsize always fails, regardless of set/how.
    assert_eq!(
        validate_rt_sigprocmask_args(SIG_BLOCK, false, 0),
        Err(SyscallError::EINVAL)
    );
    assert_eq!(
        validate_rt_sigprocmask_args(SIG_BLOCK, false, 16),
        Err(SyscallError::EINVAL)
    );
    assert_eq!(
        validate_rt_sigprocmask_args(SIG_BLOCK, true, 4),
        Err(SyscallError::EINVAL)
    );
    // Non-NULL set + invalid how => EINVAL.
    assert_eq!(
        validate_rt_sigprocmask_args(-1, false, LINUX_KERNEL_SIGSET_SIZE),
        Err(SyscallError::EINVAL)
    );
    assert_eq!(
        validate_rt_sigprocmask_args(3, false, LINUX_KERNEL_SIGSET_SIZE),
        Err(SyscallError::EINVAL)
    );
    // NULL set is a pure query: `how` is ignored, so even a bogus how is OK.
    assert!(validate_rt_sigprocmask_args(-1, true, LINUX_KERNEL_SIGSET_SIZE).is_ok());
    assert!(validate_rt_sigprocmask_args(999, true, LINUX_KERNEL_SIGSET_SIZE).is_ok());

    // --- readv segment selection (the single segment readv services) ---
    let z = core::ptr::null::<u8>();
    // All-empty (incl. the iovcnt==0 case) selects nothing => readv returns 0.
    assert_eq!(first_nonempty_iovec(&[]), None);
    assert_eq!(
        first_nonempty_iovec(&[Iovec {
            iov_base: z,
            iov_len: 0
        }]),
        None
    );
    assert_eq!(
        first_nonempty_iovec(&[
            Iovec {
                iov_base: z,
                iov_len: 0
            },
            Iovec {
                iov_base: z,
                iov_len: 0
            },
        ]),
        None
    );
    // First non-empty wins; leading zero-length segments are skipped.
    assert_eq!(
        first_nonempty_iovec(&[Iovec {
            iov_base: z,
            iov_len: 5
        }]),
        Some(0)
    );
    assert_eq!(
        first_nonempty_iovec(&[
            Iovec {
                iov_base: z,
                iov_len: 0
            },
            Iovec {
                iov_base: z,
                iov_len: 3
            },
        ]),
        Some(1)
    );
    assert_eq!(
        first_nonempty_iovec(&[
            Iovec {
                iov_base: z,
                iov_len: 0
            },
            Iovec {
                iov_base: z,
                iov_len: 0
            },
            Iovec {
                iov_base: z,
                iov_len: 7
            },
            Iovec {
                iov_base: z,
                iov_len: 1
            },
        ]),
        Some(2)
    );
}

#[inline]
pub(super) fn sys_gettimeofday_on_cpu(
    cpu: usize,
    pid: ProcessId,
    tv: *mut TimeVal,
    _tz: usize,
) -> SyscallResult {
    if tv.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let timeval = timeval_from_ns(crate::time::realtime_ns());
    crate::usercopy::copy_to_user_u64x2_on_cpu(
        cpu,
        pid,
        tv as *mut u8,
        timeval.tv_sec as u64,
        timeval.tv_usec as u64,
    )
    .map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

/// sys_gettimeofday - 获取当前墙钟时间 (N2.6b: CMOS RTC epoch + ns monotonic)
pub(super) fn sys_gettimeofday(tv: *mut TimeVal, _tz: usize) -> SyscallResult {
    if tv.is_null() {
        return Err(SyscallError::EFAULT);
    }

    let timeval = timeval_from_ns(crate::time::realtime_ns());

    // lint-repr-c-copy: allow (no-padding: TimeVal {i64,i64} = 16 bytes)
    let tv_bytes = unsafe {
        core::slice::from_raw_parts(
            &timeval as *const TimeVal as *const u8,
            core::mem::size_of::<TimeVal>(),
        )
    };
    crate::usercopy::copy_to_user_safe(tv as *mut u8, tv_bytes)
        .map_err(|_| SyscallError::EFAULT)?;

    Ok(0)
}

#[cfg(test)]
mod timer_tests {
    use super::*;
    use crate::time::{
        advance_expired_timer, cleanup_all_timers_for_process, cleanup_posix_timers_for_exec,
        compute_timer_deadline_ns, create_posix_timer, delete_posix_timer, get_real_itimer,
        getoverrun_posix_timer, gettime_posix_timer, set_real_itimer, settime_posix_timer,
        PosixTimerNotify, TimerClock, MAX_POSIX_TIMERS_PER_PROCESS,
    };

    #[test]
    fn nanosecond_conversions_and_alarm_rounding() {
        let ts = timespec_from_ns(1_795_838_400_123_456_789);
        assert_eq!(ts.tv_sec, 1_795_838_400);
        assert_eq!(ts.tv_nsec, 123_456_789);
        assert_eq!(timespec_to_ns(&ts), Ok(1_795_838_400_123_456_789));

        let tv = timeval_from_ns(1_795_838_400_123_456_789);
        assert_eq!(tv.tv_sec, 1_795_838_400);
        assert_eq!(tv.tv_usec, 123_456);
        assert_eq!(timeval_pair_to_ns(1, 500_000), Ok(1_500_000_000));
        assert_eq!(timeval_pair_to_ns(-1, 0), Err(SyscallError::EINVAL));
        assert_eq!(timeval_pair_to_ns(0, 1_000_000), Err(SyscallError::EINVAL));
        assert_eq!(
            timespec_to_ns(&TimeSpec {
                tv_sec: 0,
                tv_nsec: 1_000_000_000
            }),
            Err(SyscallError::EINVAL)
        );

        // POSIX alarm(2) rounding: 0 stays 0; nonzero sub-second rounds up to 1.
        assert_eq!(alarm_remaining_secs(0), 0);
        assert_eq!(alarm_remaining_secs(1), 1);
        assert_eq!(alarm_remaining_secs(499_999_999), 1);
        assert_eq!(alarm_remaining_secs(1_499_999_999), 1);
        assert_eq!(alarm_remaining_secs(1_500_000_000), 2);
    }

    #[test]
    fn clock_resolution_and_abstime_deadline_math() {
        for clock in [CLOCK_PROCESS_CPUTIME_ID, CLOCK_THREAD_CPUTIME_ID] {
            assert_eq!(resolution_for_clock_ns(clock), 1_000_000);
        }
        assert_eq!(crate::time::clock_resolution_ns(true), 1_000_000);
        assert!(crate::time::clock_resolution_ns(false) >= 1);
        assert_eq!(
            clockid_to_timer_clock(CLOCK_REALTIME),
            Ok(TimerClock::Realtime)
        );
        assert_eq!(
            clockid_to_timer_clock(CLOCK_MONOTONIC),
            Ok(TimerClock::Monotonic)
        );
        assert_eq!(
            clockid_to_timer_clock(CLOCK_BOOTTIME),
            Ok(TimerClock::Boottime)
        );
        assert_eq!(clockid_to_timer_clock(CLOCK_TAI), Ok(TimerClock::Realtime));
        assert_eq!(clockid_to_timer_clock(99), Err(SyscallError::EINVAL));

        // Relative vs absolute deadline conversion on monotonic and realtime clocks.
        let mono = 10_000_000_000u64;
        let offset = 1_700_000_000_000_000_000u64;
        assert_eq!(
            compute_timer_deadline_ns(0, false, TimerClock::Monotonic, mono, offset),
            None
        );
        assert_eq!(
            compute_timer_deadline_ns(500_000_000, false, TimerClock::Monotonic, mono, offset),
            Some(mono + 500_000_000)
        );
        assert_eq!(
            compute_timer_deadline_ns(
                offset + mono + 250_000_000,
                true,
                TimerClock::Realtime,
                mono,
                offset
            ),
            Some(mono + 250_000_000)
        );
    }

    #[test]
    fn real_itimer_and_overrun_advancement() {
        mm::publish_heap_budgets();
        let tgid = 910_001usize;
        cleanup_all_timers_for_process(tgid);
        assert_eq!(get_real_itimer(tgid), (0, 0));

        // Arm periodic ITIMER_REAL: 500ms initial, 200ms interval.
        let prev = set_real_itimer(tgid, 200_000_000, 500_000_000).unwrap();
        assert_eq!(prev, (0, 0));
        let (iv, rem) = get_real_itimer(tgid);
        assert_eq!(iv, 200_000_000);
        assert!(rem > 0 && rem <= 500_000_000);

        // Disarming returns previous interval + remaining and clears entry.
        let (old_iv, old_rem) = set_real_itimer(tgid, 0, 0).unwrap();
        assert_eq!(old_iv, 200_000_000);
        assert!(old_rem > 0);
        assert_eq!(get_real_itimer(tgid), (0, 0));

        // Overrun math: one-shot disarms with overrun 0; periodic computes missed intervals.
        assert_eq!(advance_expired_timer(1_000, 0, 5_000), (None, 0));
        assert_eq!(advance_expired_timer(1_000, 100, 1_050), (Some(1_100), 0));
        assert_eq!(advance_expired_timer(1_000, 100, 1_350), (Some(1_400), 3));
    }

    #[test]
    fn posix_timers_quota_lifecycle_and_exec_cleanup() {
        mm::publish_heap_budgets();
        let tgid = 910_002usize;
        cleanup_all_timers_for_process(tgid);

        // Arm ITIMER_REAL alongside POSIX timers to verify exec preserves ITIMER_REAL
        // while deleting POSIX timers (POSIX.1-2008).
        set_real_itimer(tgid, 0, 5_000_000_000).unwrap();

        let mut ids = [0i32; MAX_POSIX_TIMERS_PER_PROCESS];
        for slot in ids.iter_mut() {
            *slot = create_posix_timer(
                tgid,
                TimerClock::Monotonic,
                Some(PosixTimerNotify::Signal {
                    sig: crate::signal::Signal::from_raw(34).unwrap(),
                    sival: 0x1234,
                }),
            )
            .expect("within per-process quota");
        }
        // Per-process cap enforced with EAGAIN.
        assert_eq!(
            create_posix_timer(tgid, TimerClock::Monotonic, None),
            Err(SyscallError::EAGAIN)
        );

        // Arm, query, check overrun, and delete one timer.
        let tid0 = ids[0];
        let old = settime_posix_timer(tgid, tid0, false, 100_000_000, 1_000_000_000).unwrap();
        assert_eq!(old, (0, 0));
        let (iv, rem) = gettime_posix_timer(tgid, tid0).unwrap();
        assert_eq!(iv, 100_000_000);
        assert!(rem > 0 && rem <= 1_000_000_000);
        assert_eq!(getoverrun_posix_timer(tgid, tid0), Ok(0));
        assert!(delete_posix_timer(tgid, tid0).is_ok());
        assert_eq!(gettime_posix_timer(tgid, tid0), Err(SyscallError::EINVAL));

        // Exec cleanup deletes all remaining POSIX timers, keeps ITIMER_REAL.
        cleanup_posix_timers_for_exec(tgid);
        assert_eq!(gettime_posix_timer(tgid, ids[1]), Err(SyscallError::EINVAL));
        assert!(get_real_itimer(tgid).1 > 0);

        // Process exit cleanup removes ITIMER_REAL too.
        cleanup_all_timers_for_process(tgid);
        assert_eq!(get_real_itimer(tgid), (0, 0));
    }

    #[test]
    fn process_cputime_clock_retains_exited_worker_ticks() {
        mm::publish_heap_budgets();
        let _cpu_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let (pid, proc_arc) = {
            let mut table = crate::process::PROCESS_TABLE.lock();
            let slot = (20..256)
                .find(|&p| table.get(p).is_none_or(Option::is_none))
                .expect("unused process slot");
            let p = crate::process::Process::try_new_pcb(
                slot,
                0,
                crate::process::ProcessNameSnapshot::from_parts("cputime-test", ""),
                120,
            )
            .expect("pcb");
            if table.len() <= slot {
                let missing = slot + 1 - table.len();
                table.try_reserve_exact(missing).unwrap();
                while table.len() <= slot {
                    table.push_reserved(None).unwrap();
                }
            }
            table[slot] = Some(p.clone());
            (slot, p)
        };
        struct Cleanup {
            prev: Option<ProcessId>,
            pid: ProcessId,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                crate::process::set_current_pid(self.prev);
                let mut table = crate::process::PROCESS_TABLE.lock();
                if let Some(s) = table.get_mut(self.pid) {
                    *s = None;
                }
            }
        }
        let _cleanup = Cleanup {
            prev: current_pid(),
            pid,
        };
        crate::process::set_current_pid(Some(pid));

        {
            let mut p = proc_arc.lock();
            p.cpu_time = 12;
            p.sys_ticks = 4;
            p.thread_group.record_exited_member_ticks(70, 30);
        }
        assert_eq!(read_clock_ns(CLOCK_PROCESS_CPUTIME_ID), Ok(112_000_000));
        assert_eq!(read_clock_ns(CLOCK_THREAD_CPUTIME_ID), Ok(12_000_000));
    }
}
