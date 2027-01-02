//! Signal handling for Zero-OS
//!
//! Provides POSIX-like signal support including:
//! - Signal definitions (SIGKILL, SIGTERM, SIGSTOP, etc.)
//! - Pending signals bitmap per process
//! - Default signal actions
//! - Signal delivery mechanism

use crate::process::{self, ProcessArc, ProcessId, ProcessState};
use crate::syscall::SyscallError;
use crate::user_namespace::UserNamespace;
use alloc::sync::Arc;
use core::sync::atomic::{AtomicU64, Ordering};
use spin::{Mutex, Once};

/// Maximum signal number supported (1-64)
const MAX_SIGNAL: u8 = 64;

// ============================================================================
// 调度器集成回调
// ============================================================================

/// Resume is identity-bound from authorization through scheduler
/// mutation. A reusable PID is never sufficient authority after the target PCB
/// lock has been released.
type ResumeCallback = fn(ProcessArc, ProcessId, u64) -> bool;

/// 全局恢复回调（由调度器注册）
static RESUME_CALLBACK: Mutex<Option<ResumeCallback>> = Mutex::new(None);

/// 注册恢复回调
///
/// 由调度器在初始化时调用，注册 resume_stopped 函数
pub fn register_resume_callback(callback: ResumeCallback) {
    *RESUME_CALLBACK.lock() = Some(callback);
}

/// 获取恢复回调
fn get_resume_callback() -> Option<ResumeCallback> {
    *RESUME_CALLBACK.lock()
}

/// sub-slice 1b: cross-CPU reschedule-kick callback type. A bare `Blocked -> Ready`
/// flip makes the target SELECTABLE on the CPU that owns its ready queue, but that CPU may
/// be idle (in HLT) with no pending reschedule — and unlike the kill-wake (which TERMINATES
/// a stranded task via the deferred-kill cascade), the signal-wake needs the task to actually
/// RUN to deliver. So after a wake we ask the scheduler to broadcast a reschedule IPI so the
/// queue-owning CPU re-selects the now-Ready task promptly instead of at the next timer tick.
type KickCallback = fn();

/// 全局重调度 kick 回调（由调度器注册）。
static KICK_CALLBACK: Once<KickCallback> = Once::new();

/// 注册重调度 kick 回调（调度器初始化时调用，注册广播 reschedule-IPI 的函数）。
pub fn register_kick_callback(callback: KickCallback) {
    KICK_CALLBACK.call_once(|| callback);
}

/// Broadcast a reschedule kick to all CPUs if the scheduler kick hook is registered.
#[inline]
pub(crate) fn trigger_kick_all() {
    if let Some(kick) = KICK_CALLBACK.get().copied() {
        kick();
    }
}

fn get_kick_callback() -> Option<KickCallback> {
    KICK_CALLBACK.get().copied()
}

/// lock-free post-publication wake used after every PCB/table guard
/// has been released. Returns false only before scheduler initialization.
pub(crate) fn kernel_kick_reschedule() -> bool {
    let Some(kick) = get_kick_callback() else {
        return false;
    };
    kick();
    true
}

/// C3 repair 3 (#90): the targeted form of [`kernel_kick_reschedule`] for a
/// wake that notifies. It sets `need_resched` here and on every CPU whose
/// queue the wake published for, and sends each of the others one IPI
/// (`wait_kick::kick_published`), instead of an IPI to every CPU. Called
/// after every PCB/table guard has been released, as the broadcast was.
pub(crate) fn kernel_kick_published() -> bool {
    crate::wait_kick::kick_published().is_some()
}

/// Resume one exact task identity after its caller has released the PCB lock.
/// The callback mutates the supplied resident PCB in place; it never re-resolves
/// `expected_pid`. A successful Ready transition is followed by a cross-CPU kick.
pub fn kernel_resume_stopped(
    proc_arc: ProcessArc,
    expected_pid: ProcessId,
    expected_generation: u64,
) -> bool {
    let resumed = get_resume_callback()
        .map(|resume| resume(proc_arc, expected_pid, expected_generation))
        .unwrap_or(false);
    if resumed {
        kernel_kick_published();
    }
    resumed
}

/// Signal identifier (1-64, 0 is invalid)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Signal(u8);

impl Signal {
    // Standard POSIX signals
    pub const SIGHUP: Signal = Signal(1); // Hangup
    pub const SIGINT: Signal = Signal(2); // Interrupt (Ctrl+C)
    pub const SIGQUIT: Signal = Signal(3); // Quit (Ctrl+\)
    pub const SIGILL: Signal = Signal(4); // Illegal instruction
    pub const SIGTRAP: Signal = Signal(5); // Trace/breakpoint trap
    pub const SIGABRT: Signal = Signal(6); // Abort
    pub const SIGBUS: Signal = Signal(7); // Bus error
    pub const SIGFPE: Signal = Signal(8); // Floating-point exception
    pub const SIGKILL: Signal = Signal(9); // Kill (cannot be caught/ignored)
    pub const SIGUSR1: Signal = Signal(10); // User-defined signal 1
    pub const SIGSEGV: Signal = Signal(11); // Segmentation fault
    pub const SIGUSR2: Signal = Signal(12); // User-defined signal 2
    pub const SIGPIPE: Signal = Signal(13); // Broken pipe
    pub const SIGALRM: Signal = Signal(14); // Alarm clock
    pub const SIGTERM: Signal = Signal(15); // Termination
    pub const SIGCHLD: Signal = Signal(17); // Child status changed
    pub const SIGCONT: Signal = Signal(18); // Continue if stopped
    pub const SIGSTOP: Signal = Signal(19); // Stop (cannot be caught/ignored)
    pub const SIGTSTP: Signal = Signal(20); // Stop typed at terminal
    pub const SIGTTIN: Signal = Signal(21); // Background read from tty
    pub const SIGTTOU: Signal = Signal(22); // Background write to tty
    pub const SIGURG: Signal = Signal(23); // Urgent condition on socket (POSIX/Linux default: Ignore)
    pub const SIGXFSZ: Signal = Signal(25); // File size limit exceeded (RLIMIT_FSIZE)
    pub const SIGVTALRM: Signal = Signal(26); // Virtual alarm clock (ITIMER_VIRTUAL)
    pub const SIGPROF: Signal = Signal(27); // Profiling timer expired (ITIMER_PROF)
    pub const SIGWINCH: Signal = Signal(28); // Terminal window size change
    pub const SIGSYS: Signal = Signal(31); // Bad system call (seccomp-BPF SECCOMP_RET_TRAP)

    /// First real-time signal number (Linux x86_64 `SIGRTMIN`).
    pub const SIGRTMIN: u8 = 32;
    /// Last real-time signal number (Linux x86_64 `SIGRTMAX`).
    pub const SIGRTMAX: u8 = 64;

    /// Create signal from raw signal number
    pub fn from_raw(raw: i32) -> Result<Self, SignalError> {
        if raw <= 0 || raw > MAX_SIGNAL as i32 {
            return Err(SignalError::InvalidSignal);
        }
        Ok(Signal(raw as u8))
    }

    /// Create signal from 1-based index
    pub fn from_index(idx: u8) -> Option<Self> {
        if idx == 0 || idx > MAX_SIGNAL {
            None
        } else {
            Some(Signal(idx))
        }
    }

    /// Get raw signal number
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self.0
    }

    /// Get signal number as i32 (for syscall compatibility)
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self.0 as i32
    }

    /// Get bit mask for this signal in pending signals bitmap
    #[inline]
    pub fn bit(self) -> u64 {
        1u64 << (self.0 - 1)
    }

    /// Check if this is a stop signal (SIGSTOP, SIGTSTP, SIGTTIN, SIGTTOU)
    #[inline]
    pub fn is_stop(self) -> bool {
        matches!(self.0, 19 | 20 | 21 | 22)
    }

    /// Check if this is SIGCONT
    #[inline]
    pub fn is_continue(self) -> bool {
        self == Signal::SIGCONT
    }

    /// Check if this signal cannot be caught or ignored (SIGKILL, SIGSTOP)
    #[inline]
    pub fn is_uncatchable(self) -> bool {
        self == Signal::SIGKILL || self == Signal::SIGSTOP
    }

    /// Check if this is a POSIX real-time queued signal (32..=64).
    #[inline]
    pub fn is_realtime(self) -> bool {
        self.0 >= Self::SIGRTMIN
    }
}

// ============================================================================
// Real-time signal metadata (`SigInfo`), bounded FIFO queue, and
// alternate signal stack (`SigAltStack`)
// ============================================================================

/// Linux x86_64 `siginfo_t.si_code` values (`uapi/asm-generic/siginfo.h`).
pub const SI_USER: i32 = 0;
pub const SI_QUEUE: i32 = -1;
pub const SI_TIMER: i32 = -2;
pub const SI_MESGQ: i32 = -3;
pub const SI_TKILL: i32 = -6;
pub const SI_KERNEL: i32 = 0x80;

/// Linux x86_64 `stack_t.ss_flags` values (`uapi/asm-generic/signal.h`).
pub const SS_ONSTACK: u32 = 1;
pub const SS_DISABLE: u32 = 2;
pub const SS_AUTODISARM: u32 = 1 << 31;
/// Minimum alternate signal stack size (Linux x86_64 `MINSIGSTKSZ`).
pub const MINSIGSTKSZ: usize = 2048;

/// Bounded per-task and per-group real-time signal queue capacity
/// (aligned with Linux `RLIMIT_SIGPENDING` baseline, zero heap allocation for 0..=1 signal).
pub const MAX_QUEUED_RT_SIGNALS: usize = 1024;

/// Linux x86-64 `SIGTRAP` `si_code` values for hardware/software traps.
pub const TRAP_BRKPT: i32 = 1;
pub const TRAP_TRACE: i32 = 2;
pub const TRAP_HWBKPT: i32 = 4;

/// Linux x86-64 `SIGSEGV` / `SIGBUS` `si_code` values for memory faults.
pub const SEGV_MAPERR: i32 = 1;
pub const SEGV_ACCERR: i32 = 2;
pub const BUS_ADRERR: i32 = 2;

/// Linux x86-64 `SIGSYS` `si_code` value for seccomp-BPF `SECCOMP_RET_TRAP`.
pub const SYS_SECCOMP: i32 = 1;

/// Linux x86-64 `SIGCHLD` `si_code` values (`uapi/asm-generic/siginfo.h`).
pub const CLD_EXITED: i32 = 1;
pub const CLD_KILLED: i32 = 2;
pub const CLD_DUMPED: i32 = 3;
pub const CLD_TRAPPED: i32 = 4;
pub const CLD_STOPPED: i32 = 5;
pub const CLD_CONTINUED: i32 = 6;

/// Compact kernel representation of a signal's `siginfo_t` payload.
/// `signo == 0` marks an empty slot in [`RtSigQueue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SigInfo {
    pub signo: i32,
    pub errno: i32,
    pub code: i32,
    pub pid: i32,
    pub uid: u32,
    pub value: u64,
    /// Faulting / trap instruction address (`_sifields._sigfault.si_addr`,
    /// bytes `16..24` of Linux x86-64 `siginfo_t`) for synchronous fault/trap
    /// signals (`SIGTRAP` with `TRAP_BRKPT`/`TRAP_TRACE`, etc.).
    pub addr: u64,
}

impl SigInfo {
    /// Empty sentinel slot.
    pub const EMPTY: Self = Self {
        signo: 0,
        errno: 0,
        code: 0,
        pid: 0,
        uid: 0,
        value: 0,
        addr: 0,
    };

    /// Minimal `SI_USER` metadata for a signal with no explicitly queued payload.
    #[inline]
    pub const fn default_for(signal: Signal) -> Self {
        Self {
            signo: signal.0 as i32,
            errno: 0,
            code: SI_USER,
            pid: 0,
            uid: 0,
            value: 0,
            addr: 0,
        }
    }

    /// Minimal `SI_USER` metadata for a raw signal number.
    #[inline]
    pub const fn default_for_raw(signum: u32) -> Self {
        Self {
            signo: signum as i32,
            errno: 0,
            code: SI_USER,
            pid: 0,
            uid: 0,
            value: 0,
            addr: 0,
        }
    }

    /// Construct metadata for a `kill`/`tkill`/`tgkill` or kernel-originated signal.
    #[inline]
    pub const fn from_sender(signal: Signal, code: i32, pid: i32, uid: u32) -> Self {
        Self {
            signo: signal.0 as i32,
            errno: 0,
            code,
            pid,
            uid,
            value: 0,
            addr: 0,
        }
    }

    /// Construct `_sigfault` metadata for a synchronous fault signal
    /// (`SIGSEGV`, `SIGBUS`, `SIGILL`, `SIGFPE`, `SIGTRAP`) carrying the
    /// faulting address in `si_addr`.
    #[inline]
    pub const fn for_fault(signal: Signal, code: i32, fault_addr: u64) -> Self {
        Self {
            signo: signal.0 as i32,
            errno: 0,
            code,
            pid: 0,
            uid: 0,
            value: 0,
            addr: fault_addr,
        }
    }

    /// Construct `_sigfault` metadata for a synchronous `SIGTRAP` (`TRAP_BRKPT`
    /// or `TRAP_TRACE`) carrying the architectural trap address in `si_addr`.
    #[inline]
    pub const fn for_trap(code: i32, trap_addr: u64) -> Self {
        Self::for_fault(Signal::SIGTRAP, code, trap_addr)
    }

    /// Construct `_sigsys` metadata for a synchronous `SIGSYS` (`SYS_SECCOMP`)
    /// delivered by `SECCOMP_RET_TRAP`.
    ///
    /// Wire layout (Linux x86-64 `siginfo_t._sifields._sigsys`):
    /// - `si_signo = SIGSYS (31)`
    /// - `si_errno = SECCOMP_RET_DATA` (16-bit trap payload)
    /// - `si_code  = SYS_SECCOMP (1)`
    /// - `si_call_addr` (`addr`, bytes `16..24`) = post-`syscall` user RIP
    /// - `si_syscall` (`value as u32`, bytes `24..28`) = trapped syscall number
    /// - `si_arch` (`(value >> 32) as u32`, bytes `28..32`) = `AUDIT_ARCH_X86_64`
    #[inline]
    pub const fn for_seccomp(errno: i32, call_addr: u64, syscall_nr: i32, arch: u32) -> Self {
        Self {
            signo: Signal::SIGSYS.0 as i32,
            errno,
            code: SYS_SECCOMP,
            pid: 0,
            uid: 0,
            value: (syscall_nr as u32 as u64) | ((arch as u64) << 32),
            addr: call_addr,
        }
    }

    /// Construct a `SIGCHLD` `SigInfo` carrying child PID, UID, `CLD_*` code, and status.
    #[inline]
    pub const fn sigchld(code: i32, pid: i32, uid: u32, status: i32) -> Self {
        Self {
            signo: Signal::SIGCHLD.0 as i32,
            errno: 0,
            code,
            pid,
            uid,
            value: status as u32 as u64,
            addr: 0,
        }
    }

    /// True when this record uses the Linux `_sigchld` union layout
    /// (`si_pid` at `16..20`, `si_uid` at `20..24`, `si_status` at `24..28`).
    #[inline]
    pub const fn is_sigchld_layout(&self) -> bool {
        self.signo == Signal::SIGCHLD.0 as i32 && self.code > 0
    }

    /// True when this record uses the Linux `_sigsys` union layout
    /// (`si_call_addr` at `16..24`, `si_syscall` at `24..28`, `si_arch` at `28..32`).
    #[inline]
    pub const fn is_sigsys_layout(&self) -> bool {
        self.signo == 31 && self.code == SYS_SECCOMP
    }

    /// True when this record uses the Linux `_sigfault` union layout
    /// (`si_addr` at bytes `16..24`) instead of `_rt`/`_kill` (`si_pid`/`si_uid`/`si_value`).
    #[inline]
    pub const fn is_sigfault_layout(&self) -> bool {
        if self.code <= 0 {
            return false;
        }
        matches!(
            self.signo,
            4 | 5 | 7 | 8 | 11 // SIGILL, SIGTRAP, SIGBUS, SIGFPE, SIGSEGV
        )
    }

    /// Serialize into a 128-byte Linux x86_64 `siginfo_t` wire buffer.
    /// Zero-fills the entire buffer so no kernel stack residue can leak.
    pub fn write_wire_bytes(&self, out: &mut [u8; 128]) {
        out.fill(0);
        out[0..4].copy_from_slice(&self.signo.to_ne_bytes());
        out[4..8].copy_from_slice(&self.errno.to_ne_bytes());
        out[8..12].copy_from_slice(&self.code.to_ne_bytes());
        // Bytes 12..16: 4-byte alignment pad before `_sifields` on x86_64.
        if self.is_sigsys_layout() {
            out[16..24].copy_from_slice(&self.addr.to_ne_bytes());
            out[24..28].copy_from_slice(&(self.value as u32).to_ne_bytes());
            out[28..32].copy_from_slice(&((self.value >> 32) as u32).to_ne_bytes());
        } else if self.is_sigfault_layout() {
            out[16..24].copy_from_slice(&self.addr.to_ne_bytes());
        } else if self.is_sigchld_layout() {
            out[16..20].copy_from_slice(&self.pid.to_ne_bytes());
            out[20..24].copy_from_slice(&self.uid.to_ne_bytes());
            out[24..28].copy_from_slice(&(self.value as i32).to_ne_bytes());
        } else {
            out[16..20].copy_from_slice(&self.pid.to_ne_bytes());
            out[20..24].copy_from_slice(&self.uid.to_ne_bytes());
            out[24..32].copy_from_slice(&self.value.to_ne_bytes());
        }
    }

    /// Parse a user-supplied 128-byte `siginfo_t` wire buffer for
    /// `rt_sigqueueinfo` / `rt_tgsigqueueinfo`, overriding `si_signo` with `sig`.
    pub fn from_wire_bytes(sig: i32, bytes: &[u8; 128]) -> Self {
        let rd_i32 =
            |o: usize| i32::from_ne_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        let rd_u32 =
            |o: usize| u32::from_ne_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        let rd_u64 = |o: usize| {
            u64::from_ne_bytes([
                bytes[o],
                bytes[o + 1],
                bytes[o + 2],
                bytes[o + 3],
                bytes[o + 4],
                bytes[o + 5],
                bytes[o + 6],
                bytes[o + 7],
            ])
        };
        let errno = rd_i32(4);
        let code = rd_i32(8);
        if sig == Signal::SIGTRAP.0 as i32
            && (code == TRAP_BRKPT || code == TRAP_TRACE || code == TRAP_HWBKPT)
        {
            Self {
                signo: sig,
                errno,
                code,
                pid: 0,
                uid: 0,
                value: 0,
                addr: rd_u64(16),
            }
        } else {
            Self {
                signo: sig,
                errno,
                code,
                pid: rd_i32(16),
                uid: rd_u32(20),
                value: rd_u64(24),
                addr: 0,
            }
        }
    }
}

const RT_SIGQUEUE_OVERFLOW_CAP: usize = MAX_QUEUED_RT_SIGNALS - 1;

// ============================================================================
// Per-host-UID `RLIMIT_SIGPENDING` lock-free accounting (S7 StaticAtomicLedger)
// ============================================================================

/// Sentinel `charge_slot` marking an uncharged `QueuedSigEntry` / `InlineSigSlot`.
pub(crate) const SIGPENDING_UNCHARGED: u16 = mm::resource_ledger::STATIC_SLOT_UNCHARGED;
const SIGPENDING_MAX_UID_SLOTS: usize = 1024;

static SIGPENDING_LEDGER: mm::resource_ledger::StaticAtomicLedger<SIGPENDING_MAX_UID_SLOTS> =
    mm::resource_ledger::StaticAtomicLedger::new(mm::resource_ledger::ResourceClass::SignalPending);

/// Charge one queued signal slot against `host_uid`'s `RLIMIT_SIGPENDING` budget
/// (keyed by `OwnerKey::RealHostUid(host_uid)` under S7).
///
/// When `override_rlimit` is `false`, fails closed with `SignalError::QueueFull`
/// if `current_count >= rlim_cur` (including `rlim_cur == 0`) or if the UID
/// accounting table is saturated. When `override_rlimit` is `true` (kernel-
/// authoritative signals like `SI_KERNEL` / synchronous faults / `SIGCHLD`),
/// still increments the UID's count when a slot is available so user-queued
/// signals account for it, without ever rejecting the kernel signal.
pub(crate) fn try_charge_sigpending(
    host_uid: u32,
    rlim_cur: u64,
    override_rlimit: bool,
) -> Result<u16, SignalError> {
    SIGPENDING_LEDGER
        .try_reserve_raw_slot(host_uid, rlim_cur, override_rlimit)
        .map_err(|_| SignalError::QueueFull)
}

/// Release one previously charged `RLIMIT_SIGPENDING` slot (lock-free, IRQ-safe).
#[inline]
pub(crate) fn uncharge_sigpending(slot: u16) {
    SIGPENDING_LEDGER.release_raw_slot(slot);
}

/// Hosted test helper returning the current queued-signal charge for `host_uid`.
#[cfg(test)]
pub(crate) fn uid_sigpending_count(host_uid: u32) -> u32 {
    SIGPENDING_LEDGER.uid_count(host_uid)
}

/// RAII-owned queued signal entry tying a [`SigInfo`] payload to its optional
/// per-host-UID `RLIMIT_SIGPENDING` charge slot.
///
/// Intentionally non-`Copy` / non-`Clone`: transferring the entry between
/// `ThreadGroup::shared_rt_sigqueue`, `Process::rt_sigqueue`, and `signalfd`
/// rollback buffers preserves the exact charge with zero double-charging or
/// leaks; dropping the entry (on delivery, discard, or task exit) releases the
/// charge automatically.
#[derive(Debug)]
pub(crate) struct QueuedSigEntry {
    info: SigInfo,
    charge_slot: u16,
}

impl QueuedSigEntry {
    #[inline]
    pub(crate) const fn uncharged(info: SigInfo) -> Self {
        Self {
            info,
            charge_slot: SIGPENDING_UNCHARGED,
        }
    }

    #[inline]
    pub(crate) const fn charged(info: SigInfo, charge_slot: u16) -> Self {
        Self { info, charge_slot }
    }

    #[inline]
    pub(crate) const fn info(&self) -> SigInfo {
        self.info
    }

    /// Consume this entry (releasing any `RLIMIT_SIGPENDING` charge) and
    /// return its [`SigInfo`] payload.
    #[inline]
    pub(crate) fn into_info(self) -> SigInfo {
        let info = self.info;
        drop(self);
        info
    }

    /// Disarm the RAII drop and return `(info, charge_slot)` for transfer into
    /// [`InlineSigSlot`].
    #[inline]
    fn into_parts(mut self) -> (SigInfo, u16) {
        let info = self.info;
        let slot = self.charge_slot;
        self.charge_slot = SIGPENDING_UNCHARGED;
        (info, slot)
    }
}

impl Drop for QueuedSigEntry {
    fn drop(&mut self) {
        if self.charge_slot != SIGPENDING_UNCHARGED {
            uncharge_sigpending(self.charge_slot);
            self.charge_slot = SIGPENDING_UNCHARGED;
        }
    }
}

/// Packed 40-byte inline slot storing `SigInfo` plus `charge_slot` inside the
/// 4-byte alignment gap after `uid: u32`, keeping [`RtSigQueue`] at 48 bytes.
#[derive(Debug)]
struct InlineSigSlot {
    signo: i32,
    errno: i32,
    code: i32,
    pid: i32,
    uid: u32,
    charge_slot: u16,
    _pad: u16,
    value: u64,
    addr: u64,
}

impl InlineSigSlot {
    const EMPTY: Self = Self {
        signo: 0,
        errno: 0,
        code: 0,
        pid: 0,
        uid: 0,
        charge_slot: SIGPENDING_UNCHARGED,
        _pad: 0,
        value: 0,
        addr: 0,
    };

    #[inline]
    fn from_entry(entry: QueuedSigEntry) -> Self {
        let (info, charge_slot) = entry.into_parts();
        Self {
            signo: info.signo,
            errno: info.errno,
            code: info.code,
            pid: info.pid,
            uid: info.uid,
            charge_slot,
            _pad: 0,
            value: info.value,
            addr: info.addr,
        }
    }

    #[inline]
    const fn to_siginfo(&self) -> SigInfo {
        SigInfo {
            signo: self.signo,
            errno: self.errno,
            code: self.code,
            pid: self.pid,
            uid: self.uid,
            value: self.value,
            addr: self.addr,
        }
    }

    #[inline]
    fn take_entry(&mut self) -> Option<QueuedSigEntry> {
        if self.signo == 0 {
            return None;
        }
        let info = self.to_siginfo();
        let slot = self.charge_slot;
        *self = Self::EMPTY;
        Some(QueuedSigEntry::charged(info, slot))
    }
}

/// Lazy overflow storage for queued signals beyond the 1 inline slot.
/// Allocated fallibly via `Box::try_new` + `AdmittedVec` (`HeapClass::CoreProcess`)
/// only when a process actually queues `2..=MAX_QUEUED_RT_SIGNALS` simultaneous
/// signals, keeping `Process` and `ThreadGroup` compact (48 bytes inline) while
/// charging every overflow entry against `HeapAdmission`.
#[derive(Debug)]
struct RtSigQueueOverflow {
    entries: mm::AdmittedVec<QueuedSigEntry>,
}

/// Compact bounded FIFO queue of pending signal payloads (48 bytes inline).
///
/// Stores the first pending payload inline (zero heap allocation for normal
/// single-signal delivery and IRQ claims) and lazily allocates a fallibly
/// growing admitted overflow vector only when `2..=[MAX_QUEUED_RT_SIGNALS]`
/// signals are simultaneously queued. Every entry carries its optional
/// `RLIMIT_SIGPENDING` charge token via RAII so delivery, discard, and queue
/// teardown never leak UID quota.
#[derive(Debug)]
pub struct RtSigQueue {
    first: InlineSigSlot,
    overflow: Option<alloc::boxed::Box<RtSigQueueOverflow>>,
}

const _: () = assert!(
    core::mem::size_of::<RtSigQueue>() <= 48,
    "RtSigQueue must stay compact inside Process/ThreadGroup to preserve PCB heap admission budgets"
);

impl Drop for RtSigQueue {
    fn drop(&mut self) {
        let _ = self.first.take_entry();
    }
}

impl RtSigQueue {
    pub const fn new() -> Self {
        Self {
            first: InlineSigSlot::EMPTY,
            overflow: None,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        if self.first.signo == 0 {
            0
        } else {
            1 + self.overflow.as_ref().map_or(0, |o| o.entries.len())
        }
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.first.signo == 0
    }

    /// Append an uncharged `info` in FIFO order. Returns `Err(())` if the
    /// bounded queue is full or if fallible heap-admitted overflow allocation
    /// fails (OOM).
    pub fn push(&mut self, info: SigInfo) -> Result<(), ()> {
        self.push_entry(QueuedSigEntry::uncharged(info))
            .map_err(|_| ())
    }

    /// Append a [`QueuedSigEntry`] in FIFO order. Returns `Err(entry)` (keeping
    /// its charge intact for caller handling or automatic Drop uncharge) if the
    /// queue is full or allocation fails.
    pub(crate) fn push_entry(&mut self, entry: QueuedSigEntry) -> Result<(), QueuedSigEntry> {
        if entry.info.signo == 0 {
            return Err(entry);
        }
        if self.first.signo == 0 {
            self.first = InlineSigSlot::from_entry(entry);
            return Ok(());
        }
        if let Some(ov) = self.overflow.as_mut() {
            if ov.entries.len() >= RT_SIGQUEUE_OVERFLOW_CAP {
                return Err(entry);
            }
            if ov.entries.try_reserve(1).is_err() {
                return Err(entry);
            }
            return ov.entries.push_reserved(entry).map_err(|e| e);
        }
        let mut entries = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        if entries.try_reserve(4).is_err() {
            return Err(entry);
        }
        let Ok(mut slab) = alloc::boxed::Box::try_new(RtSigQueueOverflow { entries }) else {
            return Err(entry);
        };
        if let Err(entry) = slab.entries.push_reserved(entry) {
            return Err(entry);
        }
        self.overflow = Some(slab);
        Ok(())
    }

    /// Charge `RLIMIT_SIGPENDING` for `host_uid` and append `info` in FIFO order.
    /// Automatically uncharges on queue-full or OOM failure.
    pub(crate) fn push_charged(
        &mut self,
        info: SigInfo,
        host_uid: u32,
        rlim_cur: u64,
        override_rlimit: bool,
    ) -> Result<(), SignalError> {
        if info.signo == 0 {
            return Err(SignalError::InvalidSignal);
        }
        if self.len() >= MAX_QUEUED_RT_SIGNALS {
            return Err(SignalError::QueueFull);
        }
        let slot = try_charge_sigpending(host_uid, rlim_cur, override_rlimit)?;
        let entry = QueuedSigEntry::charged(info, slot);
        self.push_entry(entry).map_err(|_| SignalError::QueueFull)
    }

    /// Prepend `entry` at the **head** of the FIFO queue (used for `signalfd`
    /// `EFAULT` rollback so rolled-back signals preserve exact FIFO order and
    /// `RLIMIT_SIGPENDING` charges).
    pub(crate) fn push_front_entry(&mut self, entry: QueuedSigEntry) -> Result<(), QueuedSigEntry> {
        if entry.info.signo == 0 {
            return Err(entry);
        }
        if self.first.signo == 0 {
            self.first = InlineSigSlot::from_entry(entry);
            return Ok(());
        }
        if self.len() >= MAX_QUEUED_RT_SIGNALS {
            return Err(entry);
        }
        if let Some(ov) = self.overflow.as_mut() {
            if ov.entries.len() >= RT_SIGQUEUE_OVERFLOW_CAP || ov.entries.try_reserve(1).is_err() {
                return Err(entry);
            }
            let Some(old_first) = self.first.take_entry() else {
                self.first = InlineSigSlot::from_entry(entry);
                return Ok(());
            };
            self.first = InlineSigSlot::from_entry(entry);
            let _ = ov.entries.push_reserved(old_first);
            ov.entries.as_mut_slice().rotate_right(1);
            return Ok(());
        }
        let mut entries = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        if entries.try_reserve(4).is_err() {
            return Err(entry);
        }
        let Ok(mut slab) = alloc::boxed::Box::try_new(RtSigQueueOverflow { entries }) else {
            return Err(entry);
        };
        let Some(old_first) = self.first.take_entry() else {
            self.first = InlineSigSlot::from_entry(entry);
            return Ok(());
        };
        self.first = InlineSigSlot::from_entry(entry);
        let _ = slab.entries.push_reserved(old_first);
        self.overflow = Some(slab);
        Ok(())
    }

    /// Append an uncharged `info` in FIFO order without allocating (IRQ-safe).
    pub fn push_no_alloc(&mut self, info: SigInfo) -> Result<(), ()> {
        self.push_entry_no_alloc(QueuedSigEntry::uncharged(info))
            .map_err(|_| ())
    }

    /// Append a [`QueuedSigEntry`] in FIFO order without allocating (IRQ-safe:
    /// uses the inline slot or spare capacity in an already-allocated overflow
    /// buffer, returning `Err(entry)` otherwise).
    pub(crate) fn push_entry_no_alloc(
        &mut self,
        entry: QueuedSigEntry,
    ) -> Result<(), QueuedSigEntry> {
        if entry.info.signo == 0 {
            return Err(entry);
        }
        if self.first.signo == 0 {
            self.first = InlineSigSlot::from_entry(entry);
            return Ok(());
        }
        let Some(ov) = self.overflow.as_mut() else {
            return Err(entry);
        };
        if ov.entries.len() >= RT_SIGQUEUE_OVERFLOW_CAP || ov.entries.len() >= ov.entries.capacity()
        {
            return Err(entry);
        }
        ov.entries.push_reserved(entry)
    }

    /// Return the oldest queued payload for `signal` without removing it.
    pub fn peek(&self, signal: Signal) -> Option<SigInfo> {
        let target = signal.as_i32();
        if self.first.signo == 0 {
            return None;
        }
        if self.first.signo == target {
            return Some(self.first.to_siginfo());
        }
        self.overflow
            .as_ref()?
            .entries
            .iter()
            .find(|e| e.info.signo == target)
            .map(|e| e.info)
    }

    /// Remove and return the oldest queued [`QueuedSigEntry`] for `signal`
    /// without releasing its `RLIMIT_SIGPENDING` charge, preserving FIFO order
    /// of all remaining entries.
    pub(crate) fn pop_entry(&mut self, signal: Signal) -> Option<QueuedSigEntry> {
        let target = signal.as_i32();
        if self.first.signo == 0 {
            return None;
        }
        if self.first.signo == target {
            let item = self.first.take_entry()?;
            if let Some(ov) = self.overflow.as_mut() {
                if let Some(next_first) = ov.entries.remove(0) {
                    self.first = InlineSigSlot::from_entry(next_first);
                    if ov.entries.is_empty() {
                        self.overflow = None;
                    }
                    return Some(item);
                }
            }
            return Some(item);
        }
        let ov = self.overflow.as_mut()?;
        let pos = ov.entries.iter().position(|e| e.info.signo == target)?;
        let item = ov.entries.remove(pos)?;
        if ov.entries.is_empty() {
            self.overflow = None;
        }
        Some(item)
    }

    /// Remove and return the oldest queued payload for `signal`, releasing its
    /// `RLIMIT_SIGPENDING` charge and preserving FIFO order of remaining entries.
    pub fn pop(&mut self, signal: Signal) -> Option<SigInfo> {
        self.pop_entry(signal).map(QueuedSigEntry::into_info)
    }

    /// True if at least one entry for `signal` remains queued.
    pub fn has_signal(&self, signal: Signal) -> bool {
        let target = signal.as_i32();
        if self.first.signo == 0 {
            return false;
        }
        if self.first.signo == target {
            return true;
        }
        self.overflow
            .as_ref()
            .is_some_and(|ov| ov.entries.iter().any(|e| e.info.signo == target))
    }

    /// Remove all queued entries for `signal`, releasing their `RLIMIT_SIGPENDING` charges.
    pub fn remove_all(&mut self, signal: Signal) {
        let target = signal.as_i32();
        if self.first.signo == 0 {
            return;
        }
        if let Some(ov) = self.overflow.as_mut() {
            ov.entries.retain(|e| e.info.signo != target);
        }
        if self.first.signo == target {
            let _ = self.first.take_entry();
            if let Some(ov) = self.overflow.as_mut() {
                if let Some(next_first) = ov.entries.remove(0) {
                    self.first = InlineSigSlot::from_entry(next_first);
                }
            }
        }
        if self
            .overflow
            .as_ref()
            .is_some_and(|ov| ov.entries.is_empty())
        {
            self.overflow = None;
        }
    }

    /// Move every entry whose signal bit is set in `mask` into `dst`,
    /// preserving charge tokens (if `dst` is full, displaced entries drop and
    /// release their charges cleanly while bitmap visibility stays intact).
    pub fn drain_mask_into(&mut self, mask: u64, dst: &mut RtSigQueue) {
        if mask == 0 || self.first.signo == 0 {
            return;
        }
        let matches_signo =
            |signo: i32| Signal::from_raw(signo).is_ok_and(|s| (mask & s.bit()) != 0);
        if matches_signo(self.first.signo) {
            if let Some(entry) = self.first.take_entry() {
                let _ = dst.push_entry(entry);
            }
        }
        if let Some(ov) = self.overflow.as_mut() {
            let mut write = 0usize;
            let len = ov.entries.len();
            for read in 0..len {
                let matched = matches_signo(ov.entries.as_slice()[read].info.signo);
                let moved = core::mem::replace(
                    &mut ov.entries.as_mut_slice()[read],
                    QueuedSigEntry::uncharged(SigInfo::EMPTY),
                );
                if matched {
                    let _ = dst.push_entry(moved);
                } else if self.first.signo == 0 {
                    self.first = InlineSigSlot::from_entry(moved);
                } else {
                    ov.entries.as_mut_slice()[write] = moved;
                    write += 1;
                }
            }
            while ov.entries.len() > write {
                let _ = ov.entries.pop();
            }
        }
        if self
            .overflow
            .as_ref()
            .is_some_and(|ov| ov.entries.is_empty())
        {
            self.overflow = None;
        }
    }

    pub fn clear(&mut self) {
        let _ = self.first.take_entry();
        self.overflow = None;
    }
}

impl Default for RtSigQueue {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-task alternate signal stack configuration (`sigaltstack(2)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SigAltStack {
    pub sp: u64,
    pub size: u64,
    /// `SS_DISABLE` when disabled, `0` (or `SS_AUTODISARM`) when enabled.
    pub flags: u32,
}

impl SigAltStack {
    pub const fn disabled() -> Self {
        Self {
            sp: 0,
            size: 0,
            flags: SS_DISABLE,
        }
    }

    #[inline]
    pub const fn is_enabled(self) -> bool {
        (self.flags & SS_DISABLE) == 0 && self.size >= MINSIGSTKSZ as u64 && self.sp != 0
    }

    /// True if `rsp` currently lies inside the active alternate signal stack.
    /// Matches Linux `on_sig_stack(sp)`: `sp > ss_sp && sp - ss_sp <= ss_size`.
    #[inline]
    pub const fn on_stack(self, rsp: u64) -> bool {
        self.is_enabled() && rsp > self.sp && rsp.saturating_sub(self.sp) <= self.size
    }

    /// Exclusive top VA of the alternate signal stack (`sp + size`).
    #[inline]
    pub const fn top(self) -> Option<u64> {
        if self.is_enabled() {
            self.sp.checked_add(self.size)
        } else {
            None
        }
    }

    /// True if `SS_AUTODISARM` is armed on an enabled alternate signal stack.
    #[inline]
    pub const fn is_autodisarm(self) -> bool {
        self.is_enabled() && (self.flags & SS_AUTODISARM) != 0
    }

    /// Format `(ss_sp, ss_flags, ss_size)` for `old_ss` or `ucontext.uc_stack`.
    #[inline]
    pub const fn as_stack_t_fields(self, current_rsp: u64) -> (u64, u32, u64) {
        if !self.is_enabled() {
            (0, SS_DISABLE, 0)
        } else {
            let autodisarm = self.flags & SS_AUTODISARM;
            if self.on_stack(current_rsp) {
                (self.sp, SS_ONSTACK | autodisarm, self.size)
            } else {
                (self.sp, autodisarm, self.size)
            }
        }
    }
}

/// Pending signals bitmap (supports signals 1-64)
#[derive(Debug, Clone, Copy)]
pub struct PendingSignals {
    bits: u64,
}

impl PendingSignals {
    /// Create empty pending signals set
    pub const fn new() -> Self {
        Self { bits: 0 }
    }

    /// Set a signal as pending (callers with a `Process` must bump its
    /// thread-group slow-event sequence via `Process::bump_task_slow_event_seq`).
    #[inline]
    pub fn set(&mut self, signal: Signal) {
        self.bits |= signal.bit();
    }

    /// Clear a pending signal
    #[inline]
    pub fn clear(&mut self, signal: Signal) {
        self.bits &= !signal.bit();
    }

    /// Check if a specific signal is pending
    #[inline]
    pub fn is_pending(&self, signal: Signal) -> bool {
        (self.bits & signal.bit()) != 0
    }

    /// Check if any signal is pending
    #[inline]
    pub fn has_pending(&self) -> bool {
        self.bits != 0
    }

    /// Take the next pending signal (lowest numbered first)
    pub fn take_next(&mut self) -> Option<Signal> {
        // Delegate the lowest-bit pick to the shared `select_lowest_deliverable`
        // so this third copy of trailing_zeros/from_index cannot re-fork (currently has no
        // callers — class-hardening insurance), then pop exactly the selected bit.
        let sig = select_lowest_deliverable(self.bits)?;
        self.bits &= !sig.bit();
        Some(sig)
    }

    /// Get raw bits (for debugging)
    #[inline]
    pub fn bits(&self) -> u64 {
        self.bits
    }

    /// Clear all pending signals
    #[inline]
    pub fn clear_all(&mut self) {
        self.bits = 0;
    }

    /// exec step 2: take over another task's set (`bits` comes from
    /// that task's own `PendingSignals`). Callers with a `Process` bump its
    /// thread-group slow-event sequence via `Process::bump_task_slow_event_seq`.
    #[inline]
    pub(crate) fn replace_bits(&mut self, bits: u64) {
        self.bits = bits;
    }
}

impl Default for PendingSignals {
    fn default() -> Self {
        Self::new()
    }
}

/// Default signal action
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignalAction {
    /// Ignore the signal
    Ignore,
    /// Terminate the process
    Terminate,
    /// Stop the process
    Stop,
    /// Continue if stopped
    Continue,
}

// ============================================================================
// M0 item 5 (sub-slice 1a): user signal-handler dispositions
// ============================================================================

/// `sa_handler` sentinel: take the default action.
pub const SIG_DFL: u64 = 0;
/// `sa_handler` sentinel: ignore the signal.
pub const SIG_IGN: u64 = 1;

// `sa_flags` bits (Linux x86-64 ABI). Only SA_RESTORER is load-bearing in slice 1a
// (required); the rest are stored faithfully but several are inert (documented M0
// divergences): SA_RESTART (no syscall restart — interrupted syscalls return EINTR),
// SA_SIGINFO (siginfo is minimally synthesized), SA_ONSTACK (no sigaltstack yet).
pub const SA_NOCLDSTOP: u64 = 0x0000_0001;
pub const SA_NOCLDWAIT: u64 = 0x0000_0002;
pub const SA_SIGINFO: u64 = 0x0000_0004;
pub const SA_RESTORER: u64 = 0x0400_0000;
pub const SA_ONSTACK: u64 = 0x0800_0000;
pub const SA_RESTART: u64 = 0x1000_0000;
pub const SA_NODEFER: u64 = 0x4000_0000;
pub const SA_RESETHAND: u64 = 0x8000_0000;

/// The set of `sa_flags` bits this kernel recognizes (others are rejected at install
/// so an unknown flag can never silently change behavior).
pub const SA_SUPPORTED_FLAGS: u64 = SA_NOCLDSTOP
    | SA_NOCLDWAIT
    | SA_SIGINFO
    | SA_RESTORER
    | SA_ONSTACK
    | SA_RESTART
    | SA_NODEFER
    | SA_RESETHAND;

/// Per-signal disposition. `#[repr(C)]` with the Linux `kernel_sigaction` field
/// order (handler, flags, restorer, mask) so a future shared-table / userspace
/// `struct sigaction` copy stays layout-aligned. 32 bytes, `Copy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct SigAction {
    /// `sa_handler` / `sa_sigaction`: SIG_DFL, SIG_IGN, or a user handler VA.
    pub handler: u64,
    /// `sa_flags`.
    pub flags: u64,
    /// `sa_restorer`: the userspace trampoline that issues `rt_sigreturn(15)`.
    /// REQUIRED (SA_RESTORER) for a real handler in slice 1a.
    pub restorer: u64,
    /// `sa_mask`: additional signals blocked for the duration of the handler.
    pub mask: u64,
}

impl SigAction {
    pub const fn default_action() -> Self {
        Self {
            handler: SIG_DFL,
            flags: 0,
            restorer: 0,
            mask: 0,
        }
    }
    /// True when a real user handler is installed (not SIG_DFL / SIG_IGN).
    #[inline]
    pub fn is_handler(&self) -> bool {
        self.handler != SIG_DFL && self.handler != SIG_IGN
    }
}

/// Number of entries in the per-task sigaction table (signals 1..=64).
pub const NSIG: usize = 64;

/// A born-clean sigaction table (every signal → SIG_DFL).
#[inline]
pub fn default_sigactions() -> [SigAction; NSIG] {
    [SigAction::default_action(); NSIG]
}

/// The signal-disposition table as an explicit shared handle.
///
/// `fork` gives the child a private table whose contents are copied from the
/// parent; `clone(CLONE_SIGHAND)` shares the parent's `Arc`. Only dispositions
/// are shared: blocked masks, pending sets, handler scratch state, robust lists
/// and clear-tid stay per task in `Process`.
///
/// Lock contract: `actions` is a LEAF lock ordered after the owning PCB lock
/// (PCB -> SignalTable); nothing is acquired while it is held. Process context
/// uses `lock()`; IRQ-return delivery uses only `try_lock()` and defers on
/// contention, so the lock needs no IRQ masking (an IRQ that interrupts a
/// same-CPU holder fails its try-lock instead of spinning).
#[derive(Debug)]
pub struct SignalTable {
    actions: Mutex<[SigAction; NSIG]>,
    /// Bumped on every disposition mutation (rt_sigaction, exec reset,
    /// SA_RESETHAND). Diagnostic/revalidation aid; not a lock.
    generation: AtomicU64,
    /// Monotonic latch set on the first mutation so `copy_from` can safely
    /// short-circuit untouched default tables without relying on `generation`
    /// never wrapping around.
    mutated: core::sync::atomic::AtomicBool,
    /// True iff at least one entry currently holds a custom user handler
    /// (`SigAction::is_handler()`), allowing single-threaded tasks with only
    /// `SIG_DFL`/`SIG_IGN` to skip syscall-frame snapshotting even after
    /// another process sets the global `ANY_HANDLER_INSTALLED` latch.
    has_custom_handler: core::sync::atomic::AtomicBool,
    /// Bitmask of signals (`bit (sig - 1)`) whose disposition currently differs
    /// from `SigAction::default_action()`. Zero bit proves `SIG_DFL` lock-free.
    non_dfl_mask: AtomicU64,
}

#[inline]
fn compute_non_dfl_mask(actions: &[SigAction; NSIG]) -> u64 {
    const _: () = assert!(NSIG <= 64);
    let dfl = SigAction::default_action();
    let mut mask = 0u64;
    let mut i = 0usize;
    while i < NSIG {
        if actions[i] != dfl {
            mask |= 1u64 << i;
        }
        i += 1;
    }
    mask
}

impl SignalTable {
    pub const fn new() -> Self {
        Self {
            actions: Mutex::new([SigAction::default_action(); NSIG]),
            generation: AtomicU64::new(0),
            mutated: core::sync::atomic::AtomicBool::new(false),
            has_custom_handler: core::sync::atomic::AtomicBool::new(false),
            non_dfl_mask: AtomicU64::new(0),
        }
    }

    /// Issue #109 §3.1: Out-of-line fallible heap constructor so the 2 KiB
    /// `[SigAction; NSIG]` staging buffer does not inflate `Process::try_new_pcb`'s
    /// stack frame.
    #[inline(never)]
    pub fn try_new_arc() -> Result<alloc::sync::Arc<Self>, alloc::alloc::AllocError> {
        alloc::sync::Arc::try_new(Self::new())
    }

    /// Process-context lock. Callers may hold their own PCB lock.
    #[inline]
    pub fn lock(&self) -> spin::MutexGuard<'_, [SigAction; NSIG]> {
        self.actions.lock()
    }

    /// IRQ-context lock attempt. `None` means defer to a later safe point.
    #[inline]
    pub fn try_lock(&self) -> Option<spin::MutexGuard<'_, [SigAction; NSIG]>> {
        self.actions.try_lock()
    }

    /// IRQ-context snapshot. `None` means defer to a later safe point.
    #[inline]
    pub fn try_snapshot(&self) -> Option<[SigAction; NSIG]> {
        self.actions.try_lock().map(|actions| *actions)
    }

    #[inline]
    pub fn get(&self, index: usize) -> SigAction {
        self.lock()[index]
    }

    /// Install `action` at `index`, returning the previous disposition.
    pub fn replace(&self, index: usize, action: SigAction) -> SigAction {
        let mut actions = self.lock();
        let old = core::mem::replace(&mut actions[index], action);
        if action.is_handler() {
            self.has_custom_handler.store(true, Ordering::Release);
        } else if old.is_handler() {
            let any = actions.iter().any(SigAction::is_handler);
            self.has_custom_handler.store(any, Ordering::Release);
        }
        let mut mask = self.non_dfl_mask.load(Ordering::Relaxed);
        if index < 64 {
            if action == SigAction::default_action() {
                mask &= !(1u64 << index);
            } else {
                mask |= 1u64 << index;
            }
            self.non_dfl_mask.store(mask, Ordering::Release);
        }
        self.mutated.store(mask != 0, Ordering::Release);
        drop(actions);
        // Diagnostic mutation counter, never an identity. lint-fetch-add: allow
        self.generation.fetch_add(1, Ordering::Release);
        crate::process::bump_syscall_slow_event_seq();
        old
    }

    /// SA_RESETHAND commit: reset `index` to SIG_DFL only if it still holds
    /// `expected`, so a sibling's concurrent rt_sigaction is never overwritten.
    /// Returns whether the reset happened.
    pub fn reset_if_unchanged(&self, index: usize, expected: SigAction) -> bool {
        let mut actions = self.lock();
        if actions[index] != expected {
            return false;
        }
        actions[index] = SigAction::default_action();
        let any = actions.iter().any(SigAction::is_handler);
        self.has_custom_handler.store(any, Ordering::Release);
        let mut mask = self.non_dfl_mask.load(Ordering::Relaxed);
        if index < 64 {
            mask &= !(1u64 << index);
            self.non_dfl_mask.store(mask, Ordering::Release);
        }
        self.mutated.store(mask != 0, Ordering::Release);
        drop(actions);
        // Diagnostic mutation counter, never an identity. lint-fetch-add: allow
        self.generation.fetch_add(1, Ordering::Release);
        crate::process::bump_syscall_slow_event_seq();
        true
    }

    /// Copy another table's dispositions into this private table (fork).
    pub fn copy_from(&self, source: &SignalTable) {
        self.copy_from_inner(source, true);
    }

    /// Copy signal dispositions from `source` into an unpublished child PCB
    /// during `fork()`, avoiding an unnecessary global `SYSCALL_SLOW_EVENT_SEQ`
    /// invalidation on the parent's per-CPU syscall entry cache.
    pub fn copy_from_unpublished(&self, source: &SignalTable) {
        self.copy_from_inner(source, false);
    }

    fn copy_from_inner(&self, source: &SignalTable, notify_slow_seq: bool) {
        if core::ptr::eq(self, source) {
            return;
        }
        // Fast path: untouched default disposition tables (`!mutated`) are
        // already identical `[SigAction::default_action(); NSIG]`, avoiding
        // two mutex locks and a 4 KiB stack/heap copy on every default fork.
        if !source.was_mutated() && !self.was_mutated() {
            return;
        }
        // Sparse fast path: when destination is clean (`!self.was_mutated()`) and
        // source has <= 8 non-default entries, copy only the active entries
        // instead of copying 2 KiB through the stack.
        if !self.was_mutated() {
            let mut sparse = [(0u8, SigAction::default_action()); 8];
            let sparse_snap = {
                let src = source.lock();
                let mask = source.non_dfl_mask.load(Ordering::Acquire);
                if mask.count_ones() <= 8 {
                    let mut n = 0usize;
                    let mut any = false;
                    let mut bits = mask;
                    while bits != 0 {
                        let idx = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let act = src[idx];
                        if act.is_handler() {
                            any = true;
                        }
                        sparse[n] = (idx as u8, act);
                        n += 1;
                    }
                    Some((n, mask, any))
                } else {
                    None
                }
            };
            if let Some((n, mask, any)) = sparse_snap {
                if n > 0 {
                    let mut dst = self.lock();
                    for &(idx, act) in &sparse[..n] {
                        dst[idx as usize] = act;
                    }
                    self.has_custom_handler.store(any, Ordering::Release);
                    self.non_dfl_mask.store(mask, Ordering::Release);
                    self.mutated.store(mask != 0, Ordering::Release);
                    drop(dst);
                    // Diagnostic mutation counter, never an identity. lint-fetch-add: allow
                    self.generation.fetch_add(1, Ordering::Release);
                    if notify_slow_seq {
                        crate::process::bump_syscall_slow_event_seq();
                    }
                }
                return;
            }
        }
        let snapshot = *source.lock();
        let any = snapshot.iter().any(SigAction::is_handler);
        let mask = compute_non_dfl_mask(&snapshot);
        let mut dst = self.lock();
        *dst = snapshot;
        self.has_custom_handler.store(any, Ordering::Release);
        self.non_dfl_mask.store(mask, Ordering::Release);
        self.mutated.store(mask != 0, Ordering::Release);
        drop(dst);
        // Diagnostic mutation counter, never an identity. lint-fetch-add: allow
        self.generation.fetch_add(1, Ordering::Release);
        if notify_slow_seq {
            crate::process::bump_syscall_slow_event_seq();
        }
    }

    /// Copy signal dispositions from `source` for `clone3(CLONE_CLEAR_SIGHAND)`:
    /// resets all caught signal handlers to `SIG_DFL` while preserving `SIG_IGN`,
    /// matching Linux `kernel/fork.c:copy_sighand`.
    pub fn copy_from_clearing_handlers(&self, source: &SignalTable, notify_slow_seq: bool) {
        if core::ptr::eq(self, source) {
            return;
        }
        if !source.was_mutated() && !self.was_mutated() {
            return;
        }
        let mut snapshot = *source.lock();
        for act in snapshot.iter_mut() {
            if act.handler == SIG_IGN {
                act.flags = 0;
                act.restorer = 0;
                act.mask = 0;
            } else {
                *act = SigAction::default_action();
            }
        }
        let mask = compute_non_dfl_mask(&snapshot);
        let mut dst = self.lock();
        *dst = snapshot;
        self.has_custom_handler.store(false, Ordering::Release);
        self.non_dfl_mask.store(mask, Ordering::Release);
        self.mutated.store(mask != 0, Ordering::Release);
        drop(dst);
        // Diagnostic mutation counter, never an identity. lint-fetch-add: allow
        self.generation.fetch_add(1, Ordering::Release);
        if notify_slow_seq {
            crate::process::bump_syscall_slow_event_seq();
        }
    }

    /// Overwrite this table with a previously captured snapshot.
    pub fn store_all(&self, snapshot: &[SigAction; NSIG]) {
        let any = snapshot.iter().any(SigAction::is_handler);
        let mask = compute_non_dfl_mask(snapshot);
        let mut dst = self.lock();
        *dst = *snapshot;
        self.has_custom_handler.store(any, Ordering::Release);
        self.non_dfl_mask.store(mask, Ordering::Release);
        self.mutated.store(mask != 0, Ordering::Release);
        drop(dst);
        // Diagnostic mutation counter, never an identity. lint-fetch-add: allow
        self.generation.fetch_add(1, Ordering::Release);
        crate::process::bump_syscall_slow_event_seq();
    }

    /// Reset a uniquely owned table back to clean default dispositions before
    /// parking its `Process` PCB in the recycle pool. Untouched default tables
    /// (`!mutated`) return immediately with zero locking and zero writes.
    pub fn reset_for_recycle(&self) {
        if !self.was_mutated() {
            return;
        }
        let mask = self.non_dfl_mask.load(Ordering::Acquire);
        if mask != 0 {
            let mut dst = self.lock();
            let mut bits = mask;
            while bits != 0 {
                let idx = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                dst[idx] = SigAction::default_action();
            }
        }
        self.has_custom_handler.store(false, Ordering::Release);
        self.non_dfl_mask.store(0, Ordering::Release);
        self.generation.store(0, Ordering::Release);
        self.mutated.store(false, Ordering::Release);
    }

    /// Return whether this task's signal table currently has any custom user handler.
    #[inline]
    pub fn has_custom_handler(&self) -> bool {
        self.has_custom_handler.load(Ordering::Acquire)
    }

    /// Bitmask of signals whose current disposition differs from `SIG_DFL`.
    #[inline]
    pub fn non_dfl_mask(&self) -> u64 {
        self.non_dfl_mask.load(Ordering::Acquire)
    }

    /// Finalize `reset_sigactions_for_exec` while the caller holds `actions`:
    /// clears `has_custom_handler`, refreshes `non_dfl_mask` and `mutated`
    /// (clearing `mutated` whenever all entries are back to `SIG_DFL`), and
    /// advances the generation / slow-event sequence.
    #[inline]
    pub fn finish_exec_reset_locked(&self, actions: &[SigAction; NSIG]) {
        let mask = compute_non_dfl_mask(actions);
        self.has_custom_handler.store(false, Ordering::Release);
        self.non_dfl_mask.store(mask, Ordering::Release);
        self.mutated.store(mask != 0, Ordering::Release);
        // Diagnostic mutation counter, never an identity. lint-fetch-add: allow
        self.generation.fetch_add(1, Ordering::Release);
        crate::process::bump_syscall_slow_event_seq();
    }

    /// Reset a single `SA_RESETHAND` entry while the caller already holds `actions`.
    #[inline]
    pub fn clear_action_locked(&self, actions: &mut [SigAction; NSIG], index: usize) {
        actions[index] = SigAction::default_action();
        let any = actions.iter().any(SigAction::is_handler);
        self.has_custom_handler.store(any, Ordering::Release);
        let mut mask = self.non_dfl_mask.load(Ordering::Relaxed);
        if index < 64 {
            mask &= !(1u64 << index);
            self.non_dfl_mask.store(mask, Ordering::Release);
        }
        self.mutated.store(mask != 0, Ordering::Release);
        // Diagnostic mutation counter, never an identity. lint-fetch-add: allow
        self.generation.fetch_add(1, Ordering::Release);
        crate::process::bump_syscall_slow_event_seq();
    }

    /// Clear `has_custom_handler` after `reset_sigactions_for_exec` resets all
    /// caught dispositions back to `SIG_DFL`.
    #[inline]
    pub fn clear_custom_handler(&self) {
        self.has_custom_handler.store(false, Ordering::Release);
    }

    #[inline]
    pub fn note_mutation(&self) {
        // Release ordering pairs with `was_mutated()` Acquire in `copy_from`.
        self.mutated.store(true, Ordering::Release);
        // Diagnostic mutation counter, never an identity. lint-fetch-add: allow
        self.generation.fetch_add(1, Ordering::Release);
        crate::process::bump_syscall_slow_event_seq();
    }

    #[inline]
    pub fn was_mutated(&self) -> bool {
        self.mutated.load(Ordering::Acquire)
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }
}

/// The mask of signals that can NEVER be blocked or caught (SIGKILL, SIGSTOP).
#[inline]
pub fn uncatchable_mask() -> u64 {
    Signal::SIGKILL.bit() | Signal::SIGSTOP.bit()
}

/// The SINGLE lowest-deliverable-bit selector — pure / total / lock-free. Takes
/// the ALREADY-MASKED deliverable set, so the uncatchable-mask choice lives at the call site
/// as an explicit, deliberate decision (NOT an accidental omission): `signal_is_deliverable`
/// / `should_abort_pending_block` pass `pending & !blocked & !uncatchable_mask()` (a lone
/// pending SIGKILL/SIGSTOP must take the kill / stop leg, never the handler-EINTR leg), while
/// `maybe_deliver_signal` Phase-1 passes the UNMASKED `pending & !blocked` (it must still
/// select a lone uncatchable so its `Default` arm terminates / stops). Both, plus
/// `PendingSignals::take_next`, share THIS `trailing_zeros` / `from_index` / None-guard, so
/// the wake-gate selector and the delivery selector can NEVER drift apart (the lost-wakeup /
/// wrong-signal divergence the finding pinned). `from_index` already None-guards
/// `bit + 1 > MAX_SIGNAL`, so a spurious high bit is dropped, never panicked.
pub fn select_lowest_deliverable(deliverable: u64) -> Option<Signal> {
    if deliverable == 0 {
        return None;
    }
    let bit = deliverable.trailing_zeros() as u8; // signal = bit + 1, lowest first
    Signal::from_index(bit + 1)
}

/// The effective disposition of a signal under a sigaction table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Disposition {
    /// Run a user handler (slice 1a: only delivered at the syscall-return safe point).
    Handler { handler: u64, flags: u64, mask: u64 },
    /// Take the kernel default action.
    Default(SignalAction),
    /// Explicitly ignored (SIG_IGN).
    Ignored,
}

/// Resolve a signal's disposition from a sigaction table. SIGKILL/SIGSTOP ALWAYS
/// resolve to their default (uncatchable) regardless of the table — the table can
/// never hold a handler for them (rt_sigaction rejects that), but this is a
/// defense-in-depth re-check so an uncatchable signal can never be handler-dispatched.
pub fn resolve_disposition(sigactions: &[SigAction; NSIG], signal: Signal) -> Disposition {
    if signal.is_uncatchable() {
        return Disposition::Default(default_action(signal));
    }
    let sa = sigactions[(signal.as_u8() - 1) as usize];
    if sa.is_handler() {
        Disposition::Handler {
            handler: sa.handler,
            flags: sa.flags,
            mask: sa.mask,
        }
    } else if sa.handler == SIG_IGN {
        Disposition::Ignored
    } else {
        Disposition::Default(default_action(signal))
    }
}

/// `how` argument values for `rt_sigprocmask` (Linux ABI).
pub const SIG_BLOCK: i32 = 0;
pub const SIG_UNBLOCK: i32 = 1;
pub const SIG_SETMASK: i32 = 2;

/// Pure read-modify-write of the per-task blocked mask. SIGKILL/SIGSTOP are ALWAYS
/// force-cleared from the result so they can never be blocked (POSIX). Factored out
/// for self-testing.
pub fn apply_sigprocmask(old: u64, how: i32, set: u64) -> u64 {
    let next = match how {
        SIG_BLOCK => old | set,
        SIG_UNBLOCK => old & !set,
        SIG_SETMASK => set,
        _ => old, // unreachable: callers validate `how` first.
    };
    next & !uncatchable_mask()
}

/// Monotonic hint for handler-frame preparation only. Default-signal delivery
/// and temporary-mask restoration must never be skipped based on this hint.
static ANY_HANDLER_INSTALLED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Record that a real handler was installed (called from `rt_sigaction`).
#[inline]
pub fn note_handler_installed() {
    ANY_HANDLER_INSTALLED.store(true, core::sync::atomic::Ordering::Relaxed);
}

/// Lock-free hint for handler-frame preparation only.
#[inline]
pub fn any_handler_installed() -> bool {
    ANY_HANDLER_INSTALLED.load(core::sync::atomic::Ordering::Relaxed)
}

#[derive(Clone, Copy)]
pub(crate) enum DeliveryMode {
    HandlerOnly,
    AnyActionable,
    /// Select any unblocked pending signal (including `SIG_IGN` and default-ignore),
    /// used before ptrace signal-delivery stops so debuggers observe ignored signals
    /// before their disposition is applied.
    AnyUnblocked,
}

/// Select real work without allowing an inert low bit to starve another signal.
/// Callers supply a coherent PCB-locked snapshot. Matches Linux semantics:
/// nested signal delivery is gated exclusively by `blocked` (never by an
/// in-handler boolean), so unblocked caught signals (e.g. `SA_NODEFER`, a
/// different unblocked signal, or a signal unmasked by `rt_sigsuspend`) are
/// immediately selectable while inside an active signal handler.
pub(crate) fn select_for_delivery(
    pending: u64,
    blocked: u64,
    sigactions: &[SigAction; NSIG],
    mode: DeliveryMode,
) -> Option<Signal> {
    let mut candidates = pending & !(blocked & !uncatchable_mask());
    while let Some(signal) = select_lowest_deliverable(candidates) {
        candidates &= !signal.bit();
        if matches!(mode, DeliveryMode::AnyUnblocked) {
            return Some(signal);
        }
        match resolve_disposition(sigactions, signal) {
            Disposition::Handler { .. } => return Some(signal),
            Disposition::Default(SignalAction::Terminate | SignalAction::Stop)
                if matches!(mode, DeliveryMode::AnyActionable) =>
            {
                return Some(signal)
            }
            _ => {}
        }
    }
    None
}

/// Revalidate a previously selected default at the PCB-locked commit point.
/// A concurrent SIGCONT can have cancelled a pending stop since selection.
pub(crate) fn pending_default_action(
    pending: u64,
    blocked: u64,
    sigactions: &[SigAction; NSIG],
    signal: Signal,
) -> Option<SignalAction> {
    if pending & signal.bit() == 0 || blocked & signal.bit() & !uncatchable_mask() != 0 {
        return None;
    }
    match resolve_disposition(sigactions, signal) {
        Disposition::Default(action) => Some(action),
        _ => None,
    }
}

pub(crate) fn discard_inert_pending(proc: &mut process::Process) {
    let mut candidates = proc.pending_bits() & !proc.blocked;
    while let Some(signal) = select_lowest_deliverable(candidates) {
        candidates &= !signal.bit();
        if matches!(
            resolve_disposition(&proc.sigactions.lock(), signal),
            Disposition::Ignored
                | Disposition::Default(SignalAction::Ignore | SignalAction::Continue)
        ) {
            proc.discard_pending(signal);
        }
    }
}

/// Variant of [`discard_inert_pending`] using an already-locked `sigactions` table
/// so `maybe_deliver_pending_signal` takes `proc.sigactions.lock()` only once.
#[inline]
pub(crate) fn discard_inert_pending_with_actions(
    proc: &mut process::Process,
    actions: &[SigAction; NSIG],
) {
    let mut candidates = proc.pending_bits() & !proc.blocked;
    while let Some(signal) = select_lowest_deliverable(candidates) {
        candidates &= !signal.bit();
        if matches!(
            resolve_disposition(actions, signal),
            Disposition::Ignored
                | Disposition::Default(SignalAction::Ignore | SignalAction::Continue)
        ) {
            proc.discard_pending(signal);
        }
    }
}

#[cfg(test)]
mod delivery_tests {
    use super::*;

    #[test]
    fn pid_ancestry_alone_is_not_signal_authority() {
        assert!(!namespace_init_authorized(
            false, false, true, false, false, false, false
        ));
        assert!(!namespace_init_authorized(
            false, false, true, true, false, false, false
        ));
        assert!(namespace_init_authorized(
            false, false, true, true, true, false, false
        ));
        assert!(namespace_init_authorized(
            false, false, true, false, false, true, false
        ));
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn namespace_init_uses_owning_namespace_not_root_visibility() {
        use crate::pid_namespace::{
            assign_pid_chain, detach_pid_chain, PidNamespace, ROOT_PID_NAMESPACE,
        };
        let root = ROOT_PID_NAMESPACE.clone();
        let target = PidNamespace::new_child(root.clone()).unwrap();
        let sibling = PidNamespace::new_child(root.clone()).unwrap();
        let descendant = PidNamespace::new_child(target.clone()).unwrap();
        let cases = [
            (target.clone(), true, false),
            (sibling, false, false),
            (descendant, false, false),
            (root.clone(), false, true),
        ];
        for (index, (owning, same, ancestor)) in cases.into_iter().enumerate() {
            let pid = 24000 + index;
            let chain = assign_pid_chain(owning, pid).unwrap();
            assert!(Arc::ptr_eq(&chain[0].ns, &root));
            let relationship = pid_namespace_signal_relationship(&chain, &target);
            assert_eq!(relationship, (same, ancestor));
            assert_eq!(
                namespace_init_authorized(
                    false,
                    relationship.0,
                    relationship.1,
                    false,
                    false,
                    false,
                    ancestor
                ),
                ancestor
            );
            assert!(!pid_namespace_signal_relationship(&chain, &root).1);
            detach_pid_chain(&chain, pid);
        }
        assert_eq!(
            pid_namespace_signal_relationship(&[], &target),
            (false, false)
        );
        assert!(!namespace_init_authorized(
            false, false, false, false, false, false, false
        ));
        // Self and explicitly delegated ancestor-user supervision remain valid.
        assert!(namespace_init_authorized(
            true, true, false, false, false, false, false
        ));
        assert!(namespace_init_authorized(
            false, true, false, true, true, false, false
        ));
        assert!(!namespace_init_authorized(
            false, true, false, false, true, false, false
        ));
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn signal_authority_is_bound_to_the_target_user_namespace() {
        use crate::pid_namespace::{
            assign_pid_chain, detach_pid_chain, PidNamespace, ROOT_PID_NAMESPACE,
        };
        use crate::user_namespace::ROOT_USER_NAMESPACE;
        use cap::{CapEntry, CapFlags, CapObject, CapRights};

        let fixture = process::HostedTasks::new();
        let [sender, target] = &fixture.tasks;
        let [sender_pid, target_pid] = fixture.pids;
        process::set_current_pid(Some(sender_pid));
        let root = ROOT_USER_NAMESPACE.clone();
        let a = UserNamespace::new_child_with_owner(root.clone(), Some((1000, 1000))).unwrap();
        let b = UserNamespace::new_child_with_owner(root.clone(), Some((2000, 2000))).unwrap();
        let creds = sender.lock().shared_credentials();
        creds.hosted_mutate_credentials(|c| {
            *c = process::Credentials::with_ids(1000, 1000, 1000, 1000)
        });
        let table = sender.lock().share_capability_table().clone_table();
        table
            .allocate(CapEntry::new(
                CapObject::Namespace(a.id()),
                CapRights::ADMIN,
            ))
            .unwrap();
        table
            .allocate(CapEntry::new(
                CapObject::Process(target_pid),
                CapRights::ADMIN,
            ))
            .unwrap();
        table
            .allocate(CapEntry::with_flags(
                CapObject::Namespace(b.id()),
                CapRights::ADMIN,
                CapFlags::O_PATH,
            ))
            .unwrap();
        table
            .allocate(CapEntry::new(CapObject::Namespace(b.id()), CapRights::READ))
            .unwrap();
        {
            let mut p = target.lock();
            p.user_ns = b.clone();
            p.blocked = Signal::SIGUSR1.bit();
        }
        let send = || send_signal_thread(target_pid, Signal::SIGUSR1);
        assert_eq!(send(), Err(SignalError::PermissionDenied));
        // Effective CAP_KILL in B or its ancestor works, but not in A.
        creds.hosted_mutate_credentials(|c| c.cap_effective = 1 << process::CAP_KILL);
        sender.lock().user_ns = a.clone();
        assert_eq!(send(), Err(SignalError::PermissionDenied));
        sender.lock().user_ns = b.clone();
        assert!(send().is_ok());
        sender.lock().user_ns = root.clone();
        assert!(send().is_ok());
        creds.hosted_mutate_credentials(|c| c.cap_effective = 0);
        target.lock().discard_pending(Signal::SIGUSR1);

        let pid_ns = PidNamespace::new_child(ROOT_PID_NAMESPACE.clone()).unwrap();
        let chain = assign_pid_chain(pid_ns, target_pid).unwrap();
        assert_eq!(chain.last().unwrap().pid, 1);
        target.lock().pid_ns_chain = chain;
        assert_eq!(send(), Err(SignalError::PermissionDenied));
        assert_eq!(target.lock().pending_bits() & Signal::SIGUSR1.bit(), 0);
        let grant = table
            .allocate(CapEntry::new(
                CapObject::Namespace(b.id()),
                CapRights::ADMIN,
            ))
            .unwrap();
        assert!(send().is_ok());
        target.lock().user_ns = UserNamespace::new_child(b.clone()).unwrap();
        assert!(send().is_ok());
        table.revoke(grant).unwrap();
        assert_eq!(send(), Err(SignalError::PermissionDenied));
        creds.hosted_mutate_credentials(|c| c.euid = 2000);
        assert!(send().is_ok(), "owner of B supervises its descendants");
        detach_pid_chain(&target.lock().pid_ns_chain, target_pid);
    }

    #[test]
    fn blocked_defaults_wait_until_unmask_without_any_handler() {
        let actions = default_sigactions();
        for sig in [Signal::SIGTERM, Signal::SIGTSTP] {
            assert_eq!(
                select_for_delivery(sig.bit(), sig.bit(), &actions, DeliveryMode::AnyActionable),
                None
            );
            assert_eq!(
                select_for_delivery(sig.bit(), 0, &actions, DeliveryMode::AnyActionable),
                Some(sig)
            );
        }
        assert_eq!(
            apply_sigprocmask(0, SIG_BLOCK, u64::MAX) & uncatchable_mask(),
            0
        );
    }

    #[test]
    fn ignored_and_default_bits_do_not_starve_irq_handlers() {
        let mut actions = default_sigactions();
        actions[0].handler = SIG_IGN;
        actions[(Signal::SIGUSR1.as_u8() - 1) as usize].handler = 0x400000;
        let pending = Signal::SIGHUP.bit() | Signal::SIGUSR1.bit() | Signal::SIGKILL.bit();
        assert_eq!(
            select_for_delivery(pending, 0, &actions, DeliveryMode::HandlerOnly),
            Some(Signal::SIGUSR1)
        );
    }

    #[test]
    fn caught_signal_selection_is_gated_by_blocked_mask_not_handler_nesting() {
        let mut actions = default_sigactions();
        let sigpwr = Signal::from_raw(30).unwrap();
        actions[(Signal::SIGUSR1.as_u8() - 1) as usize].handler = 0x400000;
        actions[(sigpwr.as_u8() - 1) as usize].handler = 0x401000;
        let pending = Signal::SIGUSR1.bit() | Signal::SIGTERM.bit();
        // Unblocked caught signal is selectable even when another signal is pending.
        assert_eq!(
            select_for_delivery(pending, 0, &actions, DeliveryMode::AnyActionable),
            Some(Signal::SIGUSR1)
        );
        // Blocking SIGUSR1 (e.g. while inside its own handler) defers it to SIGTERM.
        assert_eq!(
            select_for_delivery(
                pending,
                Signal::SIGUSR1.bit(),
                &actions,
                DeliveryMode::AnyActionable
            ),
            Some(Signal::SIGTERM)
        );
        // Unmasking SIGPWR via rt_sigsuspend (blocking all others) makes SIGPWR deliverable.
        let sigsuspend_mask = !(sigpwr.bit());
        assert_eq!(
            select_for_delivery(
                sigpwr.bit() | Signal::SIGTERM.bit(),
                sigsuspend_mask,
                &actions,
                DeliveryMode::AnyActionable
            ),
            Some(sigpwr)
        );
    }

    #[test]
    fn cancelled_or_remasked_stop_is_rejected_at_commit() {
        let actions = default_sigactions();
        let stop = Signal::SIGTSTP;
        assert_eq!(
            pending_default_action(stop.bit(), 0, &actions, stop),
            Some(SignalAction::Stop)
        );
        assert_eq!(pending_default_action(0, 0, &actions, stop), None);
        assert_eq!(
            pending_default_action(stop.bit(), stop.bit(), &actions, stop),
            None
        );
    }
}

/// A blocked syscall must unwind for caught signals or catchable default
/// terminate/stop actions. Uncatchables retain their dedicated kill/stop path.
/// An inert low bit cannot hide later actionable work.
fn signal_is_deliverable(pending: u64, blocked: u64, sigactions: &[SigAction; NSIG]) -> bool {
    select_for_delivery(
        pending & !uncatchable_mask(),
        blocked,
        sigactions,
        DeliveryMode::AnyActionable,
    )
    .is_some()
}

/// Does this task have an actionable catchable signal that should unwind a
/// blocking syscall? Includes defaults and caught handlers; snapshots the PCB.
///
/// # Lock Contract
///
/// **Use this variant when the Process lock is NOT held by the caller.**
///
/// This function internally acquires the Process lock via `get_process(pid).lock()`.
/// If called while already holding the Process lock for `pid`, it will **deadlock** (same-thread
/// re-entry of a non-reentrant lock).
///
/// **When you already hold `&Process` or `&mut Process`:** Use [`has_deliverable_signal_locked`]
/// instead to avoid the re-lock. Common scenarios:
/// - ppoll/pselect6 sigmask restore (syscall.rs:18623) — already holds proc guard for sigmask stash
/// - should_abort_pending_block callsites — already inside the Blocked-commit critical section
/// - Signal delivery epilogues — guard held to update signal_handler_depth / blocked / pending
///
/// See [`has_deliverable_signal_locked`] for the lock-free variant when the guard is already held.
///
/// G7 (review D3): this is the wait-abort check, so group signals count
/// only for the member chosen for them (`wait_pending_bits`); the others would
/// return a spurious EINTR for a signal another member takes.
/// True when a traced thread has at least one unblocked pending signal (including
/// external `SIGSTOP` and `SIG_IGN` signals) awaiting a ptrace signal-delivery stop.
#[inline]
pub(crate) fn has_ptrace_stop_signal_locked(proc: &crate::process::Process) -> bool {
    if proc.tracer_pid.is_none() {
        return false;
    }
    let actions = proc.sigactions.lock();
    select_for_delivery(
        proc.wait_pending_bits(),
        proc.blocked,
        &actions,
        DeliveryMode::AnyUnblocked,
    )
    .is_some()
}

pub fn has_deliverable_signal(pid: ProcessId) -> bool {
    let arc = match process::get_process(pid) {
        Some(a) => a,
        None => return false,
    };
    let proc = arc.lock();
    let actions = proc.sigactions.lock();
    let ptrace_bit = proc.ptrace_pending_bits();
    if signal_is_deliverable(
        proc.wait_pending_bits() | ptrace_bit,
        proc.blocked,
        &actions,
    ) {
        return true;
    }
    proc.tracer_pid.is_some()
        && select_for_delivery(
            proc.wait_pending_bits(),
            proc.blocked,
            &actions,
            DeliveryMode::AnyUnblocked,
        )
        .is_some()
}

fn pending_fatal_signal_in_mask(
    pending_bits: u64,
    blocked: u64,
    actions: &[SigAction; MAX_SIGNAL as usize],
) -> Option<u8> {
    let mut unblocked = pending_bits & !(blocked & !Signal::SIGKILL.bit());
    while unblocked != 0 {
        let bit = unblocked.trailing_zeros() as u8;
        unblocked &= unblocked - 1;
        let Some(sig) = Signal::from_index(bit + 1) else {
            continue;
        };
        if matches!(
            resolve_disposition(actions, sig),
            Disposition::Default(SignalAction::Terminate)
        ) {
            return Some(sig.as_u8());
        }
    }
    None
}

/// Return the signal number of a pending unblocked fatal signal (`SIGKILL`,
/// `pending_kill`, or any signal resolving to `Terminate` / `CoreDump`) through
/// an already-held PCB guard (`Process -> SignalTable` leaf lock order).
pub fn pending_fatal_signal_locked(proc: &crate::process::Process) -> Option<u8> {
    if proc
        .pending_kill
        .load(core::sync::atomic::Ordering::Acquire)
    {
        return Some(Signal::SIGKILL.as_u8());
    }
    let actions = proc.sigactions.lock();
    pending_fatal_signal_in_mask(proc.wait_pending_bits(), proc.blocked, &actions)
}

/// Return the signal number of a pending unblocked fatal signal (`SIGKILL` or
/// any signal resolving to `Terminate` / `CoreDump`), or `None` if no fatal
/// signal is pending. Used by blocking `#PF` waits (`userfaultfd`) to terminate
/// promptly on fatal signals without livelocking on catchable signals.
pub fn pending_fatal_signal(pid: ProcessId) -> Option<u8> {
    let arc = process::get_process(pid)?;
    let proc = arc.lock();
    pending_fatal_signal_locked(&proc)
}

/// Returns `true` iff `SIGKILL` (or `pending_kill` fatal-abort) is pending for
/// `pid`, matching Linux `fatal_signal_pending()` / `TASK_KILLABLE` semantics
/// (e.g. `SECCOMP_FILTER_FLAG_WAIT_KILLABLE_RECV`).
pub fn has_pending_sigkill(pid: ProcessId) -> bool {
    let Some(arc) = process::get_process(pid) else {
        return false;
    };
    let proc = arc.lock();
    proc.pending_kill
        .load(core::sync::atomic::Ordering::Acquire)
        || (proc.wait_pending_bits() & Signal::SIGKILL.bit()) != 0
}
/// Only the `SignalTable` leaf lock is taken. Defaults remain actionable during a handler;
/// caught signals follow the existing no-nested-handler-frame policy.
///
/// # Lock Contract
///
/// **Use this variant when the Process lock IS already held by the caller.**
///
/// This function does NOT acquire the Process lock — it reads signal state directly from the
/// provided `&Process` guard. Its only acquisition is the `SignalTable` leaf lock, taken
/// briefly for the disposition snapshot; the order is always PCB -> SignalTable. The caller MUST
/// hold the Process lock for the task being checked, and that lock MUST cover the entire read of
/// `pending_signals` and `blocked` to ensure a consistent snapshot.
///
/// **When you do NOT hold `&Process`:** Use [`has_deliverable_signal`] instead, which acquires
/// the lock internally. Calling this function without holding the lock is a **data race** (reads
/// mutable Process fields without synchronization).
///
/// # Example (from ppoll sigmask restore, syscall.rs:18623)
///
/// ```ignore
/// let mut proc = process_arc.lock();  // Acquire Process lock
/// if has_deliverable_signal_locked(&proc) {  // No re-lock — reads from held guard
///     // ... EINTR path
/// }
/// ```
///
/// See [`has_deliverable_signal`] for the self-locking variant when no guard is held.
pub fn has_deliverable_signal_locked(proc: &crate::process::Process) -> bool {
    let actions = proc.sigactions.lock();
    let ptrace_bit = proc.ptrace_pending_bits();
    if signal_is_deliverable(proc.pending_bits() | ptrace_bit, proc.blocked, &actions) {
        return true;
    }
    proc.tracer_pid.is_some()
        && select_for_delivery(
            proc.pending_bits(),
            proc.blocked,
            &actions,
            DeliveryMode::AnyUnblocked,
        )
        .is_some()
}

/// sub-slice 1b: should a task ABOUT to publish Blocked bail instead? True if a kill is
/// pending OR a deliverable handler signal exists. Called UNDER the proc lock at the
/// Blocked-commit point (where the wakers also take the lock) to close the lost-wakeup window
/// between a top-of-wait bail and publishing Blocked — a window in which the bare
/// state-flip wake (which fires only on state==Blocked) would otherwise be missed, stranding
/// the task indefinitely (signals, unlike kills, have no deferred-kill-cascade backstop).
/// Takes `&Process` so the caller can re-use its already-held guard (no re-lock / deadlock).
///
/// exec step 2 (review F1): it also reports an exec handed to this
/// leader, matching `wait_should_abort`. A publish that lands between a wait's
/// loop-top check and this commit-time check does not wake a running leader,
/// so without it the leader could commit `Blocked` and hold up the exec.
pub fn should_abort_pending_block(proc: &crate::process::Process) -> bool {
    if proc
        .pending_kill
        .load(core::sync::atomic::Ordering::Acquire)
        || proc.exec_handoff.is_some()
        || proc.ptrace_request_stop_sig != 0
    {
        return true;
    }
    let actions = proc.sigactions.lock();
    let ptrace_bit = proc.ptrace_pending_bits();
    if signal_is_deliverable(
        proc.wait_pending_bits() | ptrace_bit,
        proc.blocked,
        &actions,
    ) {
        return true;
    }
    proc.tracer_pid.is_some()
        && select_for_delivery(
            proc.wait_pending_bits(),
            proc.blocked,
            &actions,
            DeliveryMode::AnyUnblocked,
        )
        .is_some()
}

/// Signal-related errors
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignalError {
    /// Invalid signal number
    InvalidSignal,
    /// Target process does not exist
    NoSuchProcess,
    /// Permission denied
    PermissionDenied,
    /// A credential writer has closed reader admission; caller may retry.
    CredentialBusy,
    /// Bounded real-time signal queue is full (`EAGAIN`).
    QueueFull,
}

impl From<SignalError> for SyscallError {
    fn from(err: SignalError) -> Self {
        match err {
            SignalError::InvalidSignal => SyscallError::EINVAL,
            SignalError::NoSuchProcess => SyscallError::ESRCH,
            SignalError::PermissionDenied => SyscallError::EPERM,
            SignalError::CredentialBusy => SyscallError::EAGAIN,
            SignalError::QueueFull => SyscallError::EAGAIN,
        }
    }
}

/// Calculate exit code for signal termination (128 + signal number)
// Exposed `pub(crate)` so the namespace
// init-death cascade can compute SIGKILL's exit code without re-deriving the
// `128 + signum` convention (avoids a drifting magic number).
#[inline]
pub(crate) fn signal_exit_code(signal: Signal) -> i32 {
    128 + signal.as_u8() as i32
}

/// Get default action for a signal
///
/// SIGKILL and SIGSTOP always execute their default action.
pub fn default_action(signal: Signal) -> SignalAction {
    if signal.is_continue() {
        SignalAction::Continue
    } else if signal.is_stop() {
        SignalAction::Stop
    } else if signal == Signal::SIGCHLD || signal == Signal::SIGWINCH || signal == Signal::SIGURG {
        SignalAction::Ignore
    } else {
        SignalAction::Terminate
    }
}

/// Send a signal to a process (user-facing, enforces POSIX permission checks).
///
/// Executes the default action immediately for SIGKILL/SIGSTOP.
/// Other signals are queued for later delivery.
///
/// # Arguments
///
/// * `pid` - Target process ID
/// * `signal` - Signal to send
///
/// # Returns
///
/// The action taken on success, or error
///
/// # Permission Model (Z-9 fix: POSIX-compliant UID/EUID checks)
///
/// POSIX permission rules for kill():
/// - Root (euid == 0) can signal any process
/// - Process can signal itself
/// - sender.uid == target.uid
/// - sender.euid == target.uid
/// - PID 1 (init) is additionally protected: only self can signal
pub fn send_signal(pid: ProcessId, signal: Signal) -> Result<SignalAction, SignalError> {
    // kill() is process-directed; a thread group picks the
    // member that will take it. Single-task processes are unaffected.
    send_process_signal(pid, signal, true, None, false, None)
}

/// process-directed signal bound to a pinned `ThreadGroup`
/// (eliminating PID-recycling TOCTOU for `pidfd_send_signal`).
pub fn send_signal_to_group(
    pid: ProcessId,
    signal: Signal,
    expected_group: &Arc<process::ThreadGroup>,
) -> Result<SignalAction, SignalError> {
    send_process_signal(pid, signal, true, None, false, Some(expected_group))
}

/// process-directed `rt_sigqueueinfo(2)` with explicit `SigInfo` payload.
/// Fails with `SignalError::QueueFull` (`EAGAIN`) if the bounded RT queue is full.
pub fn send_signal_queueinfo(
    pid: ProcessId,
    signal: Signal,
    info: SigInfo,
) -> Result<SignalAction, SignalError> {
    send_process_signal(pid, signal, true, Some(info), true, None)
}

/// process-directed `pidfd_send_signal` with explicit `SigInfo`
/// bound to a pinned `ThreadGroup`.
pub fn send_signal_queueinfo_to_group(
    pid: ProcessId,
    signal: Signal,
    info: SigInfo,
    expected_group: &Arc<process::ThreadGroup>,
) -> Result<SignalAction, SignalError> {
    send_process_signal(pid, signal, true, Some(info), true, Some(expected_group))
}

/// Optional identity pin checked atomically under the target PCB lock before
/// queueing a signal. Prevents PID-reuse and post-exec cross-privilege signal
/// injection for deferred kernel notifications (`mq_notify`, `F_SETLEASE`,
/// `ITIMER_REAL`, and POSIX timers).
#[derive(Clone, Copy, Debug)]
pub(crate) enum TtyAttachPin {
    Console(u64),
    Pty { index: usize, epoch: u64 },
}

#[derive(Clone, Copy, Debug)]
struct JobTargetPin {
    /// Non-reusable job generation authorized by the controlling terminal.
    job_generation: u64,
    /// When set (`SIGTSTP`), requires the originating console or PTY session
    /// attachment epoch to still match under the target PCB lock so a
    /// concurrent hangup (`SIGHUP` + `SIGCONT`), even across reattach, cannot
    /// be overtaken by a stale `SIGTSTP`.
    attach_pin: Option<TtyAttachPin>,
}

#[derive(Clone, Copy, Debug)]
struct SignalTargetPin {
    /// Non-reusable job generation authorized by the controlling terminal.
    expected_job: Option<JobTargetPin>,
    /// Expected `ThreadGroup::id()` (shared by all threads in one process lifetime).
    expected_group_id: Option<u64>,
    /// Expected task `Process::generation` (for thread-directed timers).
    expected_generation: Option<u64>,
    /// Expected `MmState::mm_exec_gen` (rejects delivery across `execve`).
    expected_mm_exec_gen: Option<u64>,
}

/// G7 (review D3): the member is chosen without its lock, so it can
/// exit before the signal is queued. Choose again rather than report ESRCH for
/// a live process (a chosen member that is gone makes the next choice skip it).
fn send_process_signal(
    pid: ProcessId,
    signal: Signal,
    enforce_permissions: bool,
    info: Option<SigInfo>,
    fail_on_queue_full: bool,
    expected_group: Option<&Arc<process::ThreadGroup>>,
) -> Result<SignalAction, SignalError> {
    send_process_signal_pinned(
        pid,
        signal,
        enforce_permissions,
        info,
        fail_on_queue_full,
        expected_group,
        None,
    )
}

fn send_process_signal_pinned(
    pid: ProcessId,
    signal: Signal,
    enforce_permissions: bool,
    info: Option<SigInfo>,
    fail_on_queue_full: bool,
    expected_group: Option<&Arc<process::ThreadGroup>>,
    target_pin: Option<SignalTargetPin>,
) -> Result<SignalAction, SignalError> {
    send_process_signal_pinned_opts(
        pid,
        signal,
        enforce_permissions,
        info,
        fail_on_queue_full,
        expected_group,
        target_pin,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn send_process_signal_pinned_opts(
    pid: ProcessId,
    signal: Signal,
    enforce_permissions: bool,
    info: Option<SigInfo>,
    fail_on_queue_full: bool,
    expected_group: Option<&Arc<process::ThreadGroup>>,
    target_pin: Option<SignalTargetPin>,
    defer_self_terminate: bool,
) -> Result<SignalAction, SignalError> {
    const ATTEMPTS: usize = 4;
    let pinned = expected_group.is_some() || target_pin.is_some();
    let mut last = Err(SignalError::NoSuchProcess);
    let mut prev_target: Option<ProcessId> = None;
    for _ in 0..ATTEMPTS {
        let target = process::select_process_directed_target(pid, signal.bit());
        last = send_signal_inner_pinned_opts(
            target,
            signal,
            enforce_permissions,
            SignalScope::Process,
            info,
            fail_on_queue_full,
            expected_group,
            target_pin,
            defer_self_terminate,
        );
        if last != Err(SignalError::NoSuchProcess)
            || prev_target == Some(target)
            || (!pinned && target == pid)
        {
            return last;
        }
        prev_target = Some(target);
    }
    last
}

/// thread-directed delivery (`tkill`, `tgkill`) to exactly
/// `tid`, with the same POSIX permission checks as `send_signal`. Fatal and
/// job-control defaults still act on the whole group. Real-time signals obey
/// `RLIMIT_SIGPENDING` (returning `QueueFull` / `-EAGAIN` when exhausted).
pub fn send_signal_thread(tid: ProcessId, signal: Signal) -> Result<SignalAction, SignalError> {
    send_signal_inner(
        tid,
        signal,
        true,
        SignalScope::Thread,
        None,
        signal.is_realtime(),
        None,
    )
}

/// thread-directed `rt_tgsigqueueinfo(2)` with explicit `SigInfo` payload.
/// Fails with `SignalError::QueueFull` (`EAGAIN`) if the bounded RT queue is full.
pub fn send_signal_tgsigqueueinfo(
    tid: ProcessId,
    signal: Signal,
    info: SigInfo,
) -> Result<SignalAction, SignalError> {
    send_signal_inner(
        tid,
        signal,
        true,
        SignalScope::Thread,
        Some(info),
        true,
        None,
    )
}

/// Publish a deferred fatal `SIGKILL` under an already-held PCB lock.
///
/// Caller MUST drop the PCB lock (and any cgroup/table locks) before passing
/// the returned [`process::FatalExitPost`] to [`finish_deferred_sigkill`].
pub(crate) fn post_deferred_sigkill_locked(proc: &mut process::Process) -> process::FatalExitPost {
    if proc.is_kthread || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated) {
        return process::FatalExitPost::None;
    }
    let code = signal_exit_code(Signal::SIGKILL);
    let post = process::request_process_exit_locked(proc, code, crate::get_ticks());
    if post != process::FatalExitPost::None {
        proc.group_fatal = true;
        if proc.term_sig == 0 {
            proc.term_sig = Signal::SIGKILL.as_u8();
        }
        proc.thread_group
            .record_term_sig_if_unset(Signal::SIGKILL.as_u8() as u32);
    }
    post
}

/// Complete scheduler wakeup and signalfd notifications for a deferred fatal
/// `SIGKILL` published by [`post_deferred_sigkill_locked`]. Must be called with
/// no PCB, `PROCESS_TABLE`, or cgroup locks held.
pub(crate) fn finish_deferred_sigkill(post: process::FatalExitPost) -> bool {
    if post == process::FatalExitPost::None {
        return false;
    }
    if crate::event_fd::has_active_signalfds() {
        crate::event_fd::notify_signalfds_for_signal(Signal::SIGKILL);
    }
    process::finish_process_exit_request(post)
}

/// Post a deferred fatal `SIGKILL` to `pid` without ever diverging inline.
///
/// Unlike `send_signal(..., Signal::SIGKILL)`, this helper NEVER calls
/// `terminate_group_self_and_halt()` directly when `pid == current_pid()`.
/// Instead it publishes `pending_kill` + `group_fatal = true` under the PCB lock
/// and completes the scheduler kick after dropping the lock, so callers holding
/// VFS/file locks (such as `cgroup.kill` inside `FileHandle::write`) unwind and
/// release all locks/allocations cleanly before terminating at syscall return.
pub(crate) fn post_deferred_sigkill(pid: ProcessId) -> bool {
    if pid == 0 {
        return false;
    }
    let Some(proc_arc) = process::get_process(pid) else {
        return false;
    };
    let post = {
        let mut proc = proc_arc.lock();
        post_deferred_sigkill_locked(&mut proc)
    };
    finish_deferred_sigkill(post)
}

/// Kernel-authoritative signal delivery — bypasses POSIX permission checks.
///
/// Only callable from kernel-internal paths that require unconditional authority:
/// - PID namespace init-death cascade (must SIGKILL all members regardless of UID)
/// - OOM killer
/// - Seccomp enforcement
///
/// MUST NOT be exposed to user-facing syscalls.
pub fn send_signal_kernel(pid: ProcessId, signal: Signal) -> Result<SignalAction, SignalError> {
    send_process_signal(pid, signal, false, None, false, None)
}

/// Kernel-authoritative process-directed signal that defers fatal
/// self-termination (and unwinds self-stop waits on fatal exit) so callers
/// holding cloned file handles or softirq guards clean up before exit.
pub fn send_signal_kernel_deferred(
    pid: ProcessId,
    signal: Signal,
) -> Result<SignalAction, SignalError> {
    send_process_signal_pinned_opts(pid, signal, false, None, false, None, None, true)
}

/// A terminal may address a job without user credential checks only
/// while both the process and job still match the captured identities.
/// Deferred TTY signal without attachment-epoch pinning (non-stop signals or
/// callers outside console/PTY stop paths).
pub(crate) fn send_tty_signal_deferred(
    tgid: ProcessId,
    signal: Signal,
    process_id: u64,
    job: process::JobGroup,
) -> Result<SignalAction, SignalError> {
    send_tty_signal_deferred_pinned(tgid, signal, process_id, job, None)
}

/// Deferred TTY signal with optional console/PTY attachment epoch pinning for
/// `SIGTSTP`, checked atomically under the target PCB lock.
pub(crate) fn send_tty_signal_deferred_pinned(
    tgid: ProcessId,
    signal: Signal,
    process_id: u64,
    job: process::JobGroup,
    attach_pin: Option<TtyAttachPin>,
) -> Result<SignalAction, SignalError> {
    send_process_signal_pinned_opts(
        tgid,
        signal,
        false,
        None,
        false,
        None,
        Some(SignalTargetPin {
            expected_job: Some(JobTargetPin {
                job_generation: job.generation(),
                attach_pin: (signal == Signal::SIGTSTP).then_some(attach_pin).flatten(),
            }),
            expected_group_id: Some(process_id),
            expected_generation: None,
            expected_mm_exec_gen: None,
        }),
        true,
    )
}

/// Kernel-authoritative process-directed signal with explicit `SigInfo`
/// (e.g. `ITIMER_REAL` / POSIX `timer_create(SIGEV_SIGNAL)` with `SI_TIMER`).
pub fn send_signal_kernel_with_info(
    pid: ProcessId,
    signal: Signal,
    info: SigInfo,
) -> Result<SignalAction, SignalError> {
    send_process_signal(pid, signal, false, Some(info), false, None)
}

/// Kernel-authoritative process-directed signal pinned to a non-reusable
/// `ThreadGroup::id()` and optional `MmState::mm_exec_gen` (e.g. `mq_notify`,
/// `F_SETLEASE`). Fails with `NoSuchProcess` if the PID was recycled or the
/// target executed a new image via `execve(2)`.
pub fn send_signal_kernel_for_identity(
    pid: ProcessId,
    signal: Signal,
    expected_group_id: u64,
    expected_mm_exec_gen: Option<u64>,
) -> Result<SignalAction, SignalError> {
    send_process_signal_pinned(
        pid,
        signal,
        false,
        None,
        false,
        None,
        Some(SignalTargetPin {
            expected_job: None,
            expected_group_id: Some(expected_group_id),
            expected_generation: None,
            expected_mm_exec_gen,
        }),
    )
}

/// Kernel-authoritative process-directed signal with explicit `SigInfo`,
/// pinned to `expected_group_id` and optional `expected_mm_exec_gen`, with
/// fatal self-termination deferred to the next safe point so softirq/timer
/// drain guards unwind cleanly before exit.
pub fn send_signal_kernel_with_info_for_identity_deferred(
    pid: ProcessId,
    signal: Signal,
    info: SigInfo,
    expected_group_id: u64,
    expected_mm_exec_gen: Option<u64>,
) -> Result<SignalAction, SignalError> {
    send_process_signal_pinned_opts(
        pid,
        signal,
        false,
        Some(info),
        false,
        None,
        Some(SignalTargetPin {
            expected_job: None,
            expected_group_id: Some(expected_group_id),
            expected_generation: None,
            expected_mm_exec_gen,
        }),
        true,
    )
}

/// Kernel-authoritative process-directed signal with explicit `SigInfo`,
/// pinned to `expected_group_id` and optional `expected_mm_exec_gen`
/// (e.g. `ITIMER_REAL` and POSIX `SIGEV_SIGNAL` timers).
pub fn send_signal_kernel_with_info_for_identity(
    pid: ProcessId,
    signal: Signal,
    info: SigInfo,
    expected_group_id: u64,
    expected_mm_exec_gen: Option<u64>,
) -> Result<SignalAction, SignalError> {
    send_process_signal_pinned(
        pid,
        signal,
        false,
        Some(info),
        false,
        None,
        Some(SignalTargetPin {
            expected_job: None,
            expected_group_id: Some(expected_group_id),
            expected_generation: None,
            expected_mm_exec_gen,
        }),
    )
}

/// Kernel-authoritative process-directed signal with explicit `SigInfo`,
/// deferring fatal self-termination to the next safe point so softirq/timer
/// drain guards unwind cleanly before exit.
pub fn send_signal_kernel_with_info_deferred(
    pid: ProcessId,
    signal: Signal,
    info: SigInfo,
) -> Result<SignalAction, SignalError> {
    send_process_signal_pinned_opts(pid, signal, false, Some(info), false, None, None, true)
}

/// Kernel-authoritative process-directed signal with explicit `SigInfo`,
/// pinned to `expected_group_id` and optional `expected_mm_exec_gen`, while
/// enforcing `RLIMIT_SIGPENDING` for real-time signals (e.g. POSIX
/// `timer_create(SIGEV_SIGNAL)` with `SI_TIMER` and `mq_notify` with `SI_MESGQ`).
/// Fatal self-termination is deferred to the next safe point so softirq/timer
/// drain guards and `PosixMq` handles unwind cleanly before exit.
pub fn send_signal_kernel_with_info_for_identity_rlimit(
    pid: ProcessId,
    signal: Signal,
    info: SigInfo,
    expected_group_id: u64,
    expected_mm_exec_gen: Option<u64>,
) -> Result<SignalAction, SignalError> {
    send_process_signal_pinned_opts(
        pid,
        signal,
        false,
        Some(info),
        true,
        None,
        Some(SignalTargetPin {
            expected_job: None,
            expected_group_id: Some(expected_group_id),
            expected_generation: None,
            expected_mm_exec_gen,
        }),
        true,
    )
}

/// Kernel-authoritative thread-directed signal with explicit `SigInfo`,
/// pinned to `(expected_group_id, expected_generation, expected_mm_exec_gen)`
/// (e.g. POSIX `SIGEV_THREAD_ID` timers).
pub fn send_signal_kernel_thread_with_info_for_identity(
    tid: ProcessId,
    signal: Signal,
    info: SigInfo,
    expected_group_id: u64,
    expected_generation: u64,
    expected_mm_exec_gen: Option<u64>,
) -> Result<SignalAction, SignalError> {
    send_signal_inner_pinned(
        tid,
        signal,
        false,
        SignalScope::Thread,
        Some(info),
        false,
        None,
        Some(SignalTargetPin {
            expected_job: None,
            expected_group_id: Some(expected_group_id),
            expected_generation: Some(expected_generation),
            expected_mm_exec_gen,
        }),
    )
}

/// Kernel-authoritative thread-directed signal with explicit `SigInfo`,
/// pinned to `(expected_group_id, expected_generation, expected_mm_exec_gen)`,
/// while enforcing `RLIMIT_SIGPENDING` for real-time signals (e.g. POSIX
/// `timer_create(SIGEV_THREAD_ID)` with `SI_TIMER`). Fatal self-termination is
/// deferred to the next safe point so softirq/timer drain guards unwind cleanly.
pub fn send_signal_kernel_thread_with_info_for_identity_rlimit(
    tid: ProcessId,
    signal: Signal,
    info: SigInfo,
    expected_group_id: u64,
    expected_generation: u64,
    expected_mm_exec_gen: Option<u64>,
) -> Result<SignalAction, SignalError> {
    send_signal_inner_pinned_opts(
        tid,
        signal,
        false,
        SignalScope::Thread,
        Some(info),
        true,
        None,
        Some(SignalTargetPin {
            expected_job: None,
            expected_group_id: Some(expected_group_id),
            expected_generation: Some(expected_generation),
            expected_mm_exec_gen,
        }),
        true,
    )
}

/// Kernel-authoritative thread-directed signal with explicit `SigInfo` and
/// deferred fatal self-termination (softirq/timer drain safe).
pub fn send_signal_kernel_thread_with_info_deferred(
    tid: ProcessId,
    signal: Signal,
    info: SigInfo,
) -> Result<SignalAction, SignalError> {
    send_signal_inner_pinned_opts(
        tid,
        signal,
        false,
        SignalScope::Thread,
        Some(info),
        false,
        None,
        None,
        true,
    )
}

/// Kernel-authoritative thread-directed signal (e.g. synchronous `SIGPIPE` on
/// broken pipe/FIFO/socket writes). Queues strictly on the faulting thread
/// (`SignalScope::Thread`) so per-thread masks prevent killing sibling threads.
///
/// Fatal self-termination is deferred to the syscall return safe point
/// (`defer_self_terminate = true`) so write/send callers unwind and drop
/// scratch buffers and file/pipe `Arc` references cleanly before exiting.
pub fn send_signal_kernel_thread(
    tid: ProcessId,
    signal: Signal,
) -> Result<SignalAction, SignalError> {
    let process_arc = process::get_process(tid).ok_or(SignalError::NoSuchProcess)?;
    send_signal_inner_with_arc(
        tid,
        process_arc,
        signal,
        false,
        false,
        SignalScope::Thread,
        None,
        false,
        None,
        None,
        true,
    )
}

/// Enforce fatal `SIGSEGV` termination semantics for an invalid/corrupt
/// `rseq(2)` ABI area observed on IRQ return (R9-03 / R10-01 / R11-01 / R12-01 / R12-02).
///
/// Matches Zero-OS's syscall/exception rseq fault sites
/// (`syscall/modern.rs:484`, `syscall/signal.rs:3617`, `syscall/signal.rs:4756`):
/// unconditionally resets `SIGSEGV` to `SIG_DFL` via [`SignalTable::replace`]
/// (keeping `has_custom_handler`, `non_dfl_mask`, `mutated`, `generation`, and
/// `SYSCALL_SLOW_EVENT_SEQ` coherent across `CLONE_SIGHAND` siblings), unblocks
/// `SIGSEGV`, marks `group_fatal = true` and `term_sig = SIGSEGV`, publishes
/// `SIGSEGV` to `thread_group.record_term_sig_if_unset` (so a non-leader fault
/// still reports `WIFSIGNALED(SIGSEGV)` on the zombie leader), and sets
/// `pending_kill = true` without queuing a shared signal. The caller immediately
/// invokes `terminate_self_and_halt(pid, 128 + 11)`.
pub fn force_rseq_sigsegv_disposition(tid: ProcessId) {
    if let Some(proc_arc) = process::get_process(tid) {
        force_rseq_sigsegv_disposition_with_arc(&proc_arc);
    }
}

/// Shared process-context termination helper for fatal `rseq(2)` ABI/access
/// faults across IRQ return, syscall return, and signal delivery (B-05).
///
/// Resets `SIGSEGV` to `SIG_DFL`, records `group_fatal` and `term_sig = SIGSEGV`
/// on both the task and its thread group (ensuring `WIFSIGNALED(SIGSEGV)` wait
/// status), and immediately terminates the calling thread. Callers must hold
/// no PCB or table locks.
#[cold]
pub fn terminate_rseq_fault_self(tid: ProcessId) -> ! {
    force_rseq_sigsegv_disposition(tid);
    process::terminate_self_and_halt(tid, 128 + Signal::SIGSEGV.as_u8() as i32);
}

pub(crate) fn force_rseq_sigsegv_disposition_with_arc(proc_arc: &process::ProcessArc) {
    let mut proc = proc_arc.lock();
    proc.sigactions.replace(
        (Signal::SIGSEGV.as_u8() - 1) as usize,
        SigAction::default_action(),
    );
    proc.blocked &= !Signal::SIGSEGV.bit();
    proc.group_fatal = true;
    if proc.term_sig == 0 {
        proc.term_sig = Signal::SIGSEGV.as_u8();
    }
    proc.thread_group
        .record_term_sig_if_unset(Signal::SIGSEGV.as_u8() as u32);
    proc.pending_kill.store(true, Ordering::Release);
}

/// Kernel-authoritative thread-directed signal with explicit `SigInfo`
/// (e.g. POSIX `timer_create(SIGEV_THREAD_ID)` with `SI_TIMER`).
pub fn send_signal_kernel_thread_with_info(
    tid: ProcessId,
    signal: Signal,
    info: SigInfo,
) -> Result<SignalAction, SignalError> {
    send_signal_inner(
        tid,
        signal,
        false,
        SignalScope::Thread,
        Some(info),
        false,
        None,
    )
}

/// G7: where a generated signal is queued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SignalScope {
    /// Process-directed: the thread group's shared set; any member may take it.
    Process,
    /// Thread-directed (`tkill`, `tgkill`): the target task's own set.
    Thread,
}

// User-authorized signal paths require an authenticated current
// task.  Keep the conversion in a pure helper so the fail-closed contract is
// regression-tested without manufacturing a live process-table entry.
#[inline]
fn require_signal_sender_pid(current: Option<ProcessId>) -> Result<ProcessId, SignalError> {
    current.ok_or(SignalError::NoSuchProcess)
}

/// Check whether `sender`'s user namespace is a strict ancestor of `target`'s.
/// User namespace depth is bounded by `MAX_USER_NS_LEVEL`; the bound also makes
/// this helper robust against a corrupted parent cycle.
pub(crate) fn user_namespace_is_strict_ancestor(
    sender: &Arc<UserNamespace>,
    target: &Arc<UserNamespace>,
) -> bool {
    let mut cursor = target.parent();
    for _ in 0..=crate::user_namespace::MAX_USER_NS_LEVEL {
        let Some(namespace) = cursor else {
            break;
        };
        if Arc::ptr_eq(sender, &namespace) {
            return true;
        }
        cursor = namespace.parent();
    }
    false
}

/// Visibility in an ancestor namespace is not supervisor authority: every
/// PID chain contains the root. Only the sender's owning (leaf) namespace may
/// be compared with the target's strict ancestors. An absent identity denies.
pub(crate) fn pid_namespace_signal_relationship(
    sender_chain: &[crate::pid_namespace::PidNamespaceMembership],
    target: &crate::pid_namespace::PidNamespaceArc,
) -> (bool, bool) {
    let Some(sender) = sender_chain.last() else {
        return (false, false);
    };
    let same = Arc::ptr_eq(&sender.ns, target);
    let mut cursor = target.parent();
    for _ in 0..=crate::pid_namespace::MAX_PID_NS_LEVEL {
        let Some(namespace) = cursor else {
            break;
        };
        if Arc::ptr_eq(&sender.ns, &namespace) {
            return (same, true);
        }
        cursor = namespace.parent();
    }
    (same, false)
}

/// Pure authorization decision for the namespace-init gate.  Keeping the
/// policy separate from the process/namespace snapshots makes the dangerous
/// cases executable in the hosted unit-test suite without manufacturing live
/// scheduler tasks.
#[inline]
pub(crate) fn namespace_init_authorized(
    self_signal: bool,
    same_pid_namespace: bool,
    ancestor_pid_namespace: bool,
    ancestor_user_namespace: bool,
    admin_for_target: bool,
    cap_kill_for_target: bool,
    has_dac_permission: bool,
) -> bool {
    if self_signal {
        return true;
    }
    // A peer in init's own PID namespace cannot use ordinary DAC to
    // bring down the namespace. Only a privileged *strict* user ancestor
    // can supervise from there. Both grants are already target-scoped.
    let supervisor = ancestor_user_namespace && (admin_for_target || cap_kill_for_target);
    supervisor
        || (!same_pid_namespace
            && ancestor_pid_namespace
            && (has_dac_permission || cap_kill_for_target || admin_for_target))
}

/// Compare mapped identities without turning two unmapped UIDs into a match.
///
/// N-5: Privileged signal override requires `CAP_KILL` in the target's user
/// namespace (or a strict ancestor), never a bare `euid == 0` bypass.
fn mapped_signal_dac(
    sender_uid: Option<u32>,
    sender_euid: Option<u32>,
    sender_has_cap_kill: bool,
    target_uid: Option<u32>,
) -> bool {
    sender_has_cap_kill
        || target_uid
            .is_some_and(|target| sender_uid == Some(target) || sender_euid == Some(target))
}

/// Use the same target-bound check for kill(0) probes and final delivery.
/// Snapshot each PCB separately so a self-signal never takes a lock twice.
/// When requested, return sender IDs translated into this receiver's view.
pub(crate) fn authorize_user_signal(
    target: &ProcessArc,
    synthesize: bool,
) -> Result<Option<(i32, u32)>, SignalError> {
    let sender_pid = require_signal_sender_pid(process::current_pid())?;
    let sender = process::get_process(sender_pid).ok_or(SignalError::NoSuchProcess)?;
    let (target_ns, target_tgid, target_uid, init_ns, owning_ns) = {
        let proc = target.lock();
        if proc.is_unpublished() {
            return Err(SignalError::NoSuchProcess);
        }
        let creds = proc
            .try_credentials_read()
            .ok_or(SignalError::CredentialBusy)?;
        let init_ns = proc
            .pid_ns_chain
            .iter()
            .rev()
            .find(|m| m.pid == 1 || m.ns.is_init(proc.tgid))
            .map(|m| Arc::clone(&m.ns));
        (
            Arc::clone(&proc.user_ns),
            proc.tgid,
            creds.host_real_ids(&proc.user_ns).0,
            init_ns,
            crate::pid_namespace::owning_namespace(&proc.pid_ns_chain),
        )
    };
    let (sender_tgid, host_uid) = {
        let proc = sender.lock();
        let creds = proc
            .try_credentials_read()
            .ok_or(SignalError::CredentialBusy)?;
        let uid = creds.host_real_ids(&proc.user_ns).0;
        // Same-group signals remain valid even without a UID mapping.
        if proc.tgid != target_tgid {
            if target_tgid == 1 {
                return Err(SignalError::PermissionDenied);
            }
            let manages = proc.user_ns.is_same_or_ancestor_of(&target_ns);
            let cap_kill = manages && creds.has_cap(process::CAP_KILL);
            let euid = creds.host_effective_ids(&proc.user_ns).0;
            let dac = mapped_signal_dac(uid, euid, cap_kill, target_uid);
            // ADMIN on an unrelated object (including a sibling namespace)
            // must never act as ambient authority in the sender's namespace.
            let admin = manages
                && !cap_kill
                && (!dac || init_ns.is_some())
                && (euid
                    .and_then(|uid| proc.user_ns.map_uid_to_ns(uid))
                    .is_some_and(|uid| target_ns.owned_by(&proc.user_ns, uid))
                    || proc.has_signal_admin(&target_ns));
            let allowed = if let Some(init) = init_ns {
                let (same, ancestor) = pid_namespace_signal_relationship(&proc.pid_ns_chain, &init);
                namespace_init_authorized(
                    false,
                    same,
                    ancestor,
                    manages && proc.user_ns.id() != target_ns.id(),
                    admin,
                    cap_kill,
                    dac,
                )
            } else {
                dac || admin
            };
            if !allowed {
                return Err(SignalError::PermissionDenied);
            }
            if cap_kill || admin {
                proc.thread_group.mark_acct_su();
            }
        }
        (proc.tgid, uid)
    };
    Ok(synthesize.then(|| {
        let visible_pid = owning_ns.map_or(sender_tgid, |ns| {
            crate::pid_namespace::pid_in_namespace(&ns, sender_tgid).unwrap_or(0)
        });
        (
            visible_pid as i32,
            translate_sender_uid_for_target(host_uid, &target_ns),
        )
    }))
}

#[cfg(test)]
#[test]
fn signal_dac_requires_mapped_identity() {
    assert!(!mapped_signal_dac(None, None, false, None));
    assert!(!mapped_signal_dac(
        Some(1000),
        Some(1000),
        false,
        Some(2000)
    ));
    assert!(mapped_signal_dac(Some(1000), Some(1000), false, Some(1000)));
    assert!(mapped_signal_dac(Some(1000), Some(2000), false, Some(2000)));
    // N-5: bare euid == 0 without CAP_KILL must not bypass signal DAC;
    // explicit CAP_KILL does.
    assert!(!mapped_signal_dac(Some(0), Some(0), false, None));
    assert!(mapped_signal_dac(Some(0), Some(0), true, None));
}

/// Single-lock fast path for a task signaling itself (`kill(self, sig)`,
/// `tkill(self, sig)`, `tgkill(self, self, sig)`). Falls back to
/// `send_process_signal` when a process-directed signal targets a multi-threaded
/// group so sibling selection runs identically.
pub(crate) fn send_signal_self_fast(
    pid: ProcessId,
    process_arc: ProcessArc,
    signal: Signal,
    scope: SignalScope,
    explicit_info: Option<SigInfo>,
    fail_on_queue_full: bool,
    expected_group: Option<&Arc<process::ThreadGroup>>,
    single_thread_verified: bool,
) -> Result<SignalAction, SignalError> {
    if matches!(scope, SignalScope::Process)
        && !single_thread_verified
        && process_arc.lock().thread_group.members() > 1
    {
        // Drop `process_arc` before delegating so a fatal self-signal that
        // enters `terminate_group_self_and_halt` never leaks this Arc.
        drop(process_arc);
        return send_process_signal(
            pid,
            signal,
            true,
            explicit_info,
            fail_on_queue_full,
            expected_group,
        );
    }
    send_signal_inner_with_arc(
        pid,
        process_arc,
        signal,
        true,
        true,
        scope,
        explicit_info,
        fail_on_queue_full,
        expected_group,
        None,
        false,
    )
}

/// Inner implementation shared by user-facing and kernel-internal signal paths.
///
/// When `enforce_permissions` is true, POSIX UID/EUID checks are applied.
/// A missing current task is an authorization failure (`NoSuchProcess`).
/// When false, the signal is delivered unconditionally (kernel authority).
fn send_signal_inner(
    pid: ProcessId,
    signal: Signal,
    enforce_permissions: bool,
    scope: SignalScope,
    explicit_info: Option<SigInfo>,
    fail_on_queue_full: bool,
    expected_group: Option<&Arc<process::ThreadGroup>>,
) -> Result<SignalAction, SignalError> {
    send_signal_inner_pinned(
        pid,
        signal,
        enforce_permissions,
        scope,
        explicit_info,
        fail_on_queue_full,
        expected_group,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn send_signal_inner_pinned(
    pid: ProcessId,
    signal: Signal,
    enforce_permissions: bool,
    scope: SignalScope,
    explicit_info: Option<SigInfo>,
    fail_on_queue_full: bool,
    expected_group: Option<&Arc<process::ThreadGroup>>,
    target_pin: Option<SignalTargetPin>,
) -> Result<SignalAction, SignalError> {
    send_signal_inner_pinned_opts(
        pid,
        signal,
        enforce_permissions,
        scope,
        explicit_info,
        fail_on_queue_full,
        expected_group,
        target_pin,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn send_signal_inner_pinned_opts(
    pid: ProcessId,
    signal: Signal,
    enforce_permissions: bool,
    scope: SignalScope,
    explicit_info: Option<SigInfo>,
    fail_on_queue_full: bool,
    expected_group: Option<&Arc<process::ThreadGroup>>,
    target_pin: Option<SignalTargetPin>,
    defer_self_terminate: bool,
) -> Result<SignalAction, SignalError> {
    let process_arc = process::get_process(pid).ok_or(SignalError::NoSuchProcess)?;
    send_signal_inner_with_arc(
        pid,
        process_arc,
        signal,
        enforce_permissions,
        false,
        scope,
        explicit_info,
        fail_on_queue_full,
        expected_group,
        target_pin,
        defer_self_terminate,
    )
}

/// Hosted test helper exercising the process-directed self-signal fast path
/// (`verified_self = true`, `SignalScope::Process`) directly against a fixture PCB.
#[cfg(test)]
pub(crate) fn send_signal_with_info_for_test_arc(
    proc_arc: &ProcessArc,
    signal: Signal,
    explicit_info: Option<SigInfo>,
) {
    let pid = proc_arc.lock().pid;
    let _ = send_signal_inner_with_arc(
        pid,
        Arc::clone(proc_arc),
        signal,
        false,
        true,
        SignalScope::Process,
        explicit_info,
        false,
        None,
        None,
        false,
    );
}

/// Hosted test helper exercising `send_signal_inner_with_arc` with full control
/// over `enforce_permissions`, `scope`, `explicit_info`, and `fail_on_queue_full`
/// against a fixture PCB.
#[cfg(test)]
pub(crate) fn send_signal_full_for_test_arc(
    proc_arc: &ProcessArc,
    signal: Signal,
    enforce_permissions: bool,
    scope: SignalScope,
    explicit_info: Option<SigInfo>,
    fail_on_queue_full: bool,
) -> Result<SignalAction, SignalError> {
    let pid = proc_arc.lock().pid;
    send_signal_inner_with_arc(
        pid,
        Arc::clone(proc_arc),
        signal,
        enforce_permissions,
        true,
        scope,
        explicit_info,
        fail_on_queue_full,
        None,
        None,
        false,
    )
}

/// Translate a signal sender's canonical host real UID into the receiver's user
/// namespace, falling back to Linux's `overflowuid` (`65534`) when unmapped
/// (`kc-signal-ptrace-10`).
#[inline]
fn translate_sender_uid_for_target(
    sender_host_ruid: Option<u32>,
    target_user_ns: &crate::user_namespace::UserNamespace,
) -> u32 {
    sender_host_ruid
        .and_then(|host_uid| target_user_ns.map_uid_to_ns(host_uid))
        .unwrap_or(process::OVERFLOW_UID)
}

#[allow(clippy::too_many_arguments)]
fn send_signal_inner_with_arc(
    pid: ProcessId,
    process_arc: ProcessArc,
    signal: Signal,
    enforce_permissions: bool,
    verified_self: bool,
    scope: SignalScope,
    explicit_info: Option<SigInfo>,
    fail_on_queue_full: bool,
    expected_group: Option<&Arc<process::ThreadGroup>>,
    target_pin: Option<SignalTargetPin>,
    defer_self_terminate: bool,
) -> Result<SignalAction, SignalError> {
    // 注意：我们需要调用调度器的 resume_stopped，它在 sched crate 中
    // 由于循环依赖的限制，我们通过回调机制实现

    // Synthesize `SigInfo` when the caller did not supply an explicit one (e.g.
    // `kill`, `tkill`, `tgkill`, or kernel-originated signal).
    let mut synthesized_sender: Option<(i32, u32)> = None;
    let is_self_signal =
        verified_self || (enforce_permissions && process::current_pid() == Some(pid));

    // 【安全修复 Z-9】POSIX 权限检查（深度防御）
    // 使用 UID/EUID 而非仅父子关系
    // Only enforce permission checks on user-facing paths.
    // Kernel-internal paths (namespace cascade, OOM killer) use send_signal_kernel()
    // which sets enforce_permissions=false to bypass these checks.
    if enforce_permissions && !is_self_signal {
        {
            let target = process_arc.lock();
            if target.is_unpublished()
                || expected_group.is_some_and(|group| !Arc::ptr_eq(&target.thread_group, group))
            {
                return Err(SignalError::NoSuchProcess);
            }
        }
        synthesized_sender = authorize_user_signal(&process_arc, explicit_info.is_none())?;
    }

    // process_arc already obtained above
    let action = default_action(signal);
    let mut needs_reschedule = false;
    let mut stop_cpus = 0;
    let mut terminate_code: Option<i32> = None;
    let mut fatal_post = process::FatalExitPost::None;
    let mut fatal_group = None;
    let target_generation;
    // sub-slice 1b: set when the EINTR-wake flips a blocked target Ready, so we
    // broadcast a reschedule kick AFTER releasing the proc lock.
    let mut needs_kick = false;
    // A stop applied here (false) or a SIGCONT (true) is
    // carried to the rest of the thread group after the lock is released.
    let mut group_job_control = None;
    // Notify parent of job-control stop (Some(true)) or continue (Some(false)).
    let mut job_control_notify_stopped: Option<bool> = None;
    // G7 (review D3): a process-directed signal the selected member
    // cannot take now is offered to another member after the lock is released.
    let mut retarget_group: Option<Arc<process::ThreadGroup>> = None;

    {
        let mut proc = process_arc.lock();
        // Check again at queueing, including self/fast paths. Kernel-originated
        // teardown (namespace cascade, OOM) must still reach an in-flight child.
        if enforce_permissions && proc.is_unpublished() {
            return Err(SignalError::NoSuchProcess);
        }
        // Linux PF_KTHREAD (SIGNAL_UNKILLABLE): kernel threads ignore signals
        // so userspace kill/pgid/broadcast signals can never terminate them.
        if proc.is_kthread {
            return Ok(SignalAction::Ignore);
        }

        // bind every post-lock action to the same task identity that
        // passed authorization. The Arc pins the object; the generation rejects
        // stale or malformed callers without consulting PROCESS_TABLE again.
        if proc.pid != pid {
            return Err(SignalError::NoSuchProcess);
        }
        if let Some(exp_group) = expected_group {
            if !Arc::ptr_eq(&proc.thread_group, exp_group) {
                return Err(SignalError::NoSuchProcess);
            }
        }
        if let Some(pin) = target_pin {
            if let Some(job) = pin.expected_job {
                if proc.thread_group.job().generation() != job.job_generation {
                    return Err(SignalError::NoSuchProcess);
                }
                if let Some(attach_pin) = job.attach_pin {
                    let valid = match attach_pin {
                        TtyAttachPin::Console(epoch) => {
                            epoch != 0 && process::console_tty_attach_epoch() == epoch
                        }
                        TtyAttachPin::Pty { index, epoch } => {
                            epoch != 0 && crate::pty::pty_session_attach_epoch(index) == epoch
                        }
                    };
                    if !valid {
                        return Err(SignalError::NoSuchProcess);
                    }
                }
            }
            if let Some(exp_group_id) = pin.expected_group_id {
                if proc.thread_group.id() != exp_group_id {
                    return Err(SignalError::NoSuchProcess);
                }
            }
            if let Some(exp_gen) = pin.expected_generation {
                if proc.generation != exp_gen {
                    return Err(SignalError::NoSuchProcess);
                }
            }
            if let Some(exp_mm_exec_gen) = pin.expected_mm_exec_gen {
                if proc.mm.exec_gen() != exp_mm_exec_gen {
                    return Err(SignalError::NoSuchProcess);
                }
            }
        }
        target_generation = proc.generation;

        // Recheck under the PCB lock: a selected target can have claimed
        // exit and started a blocking close before its Zombie publication.
        if proc.teardown_claimed.load(Ordering::Acquire)
            || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
        {
            return Err(SignalError::NoSuchProcess);
        }

        // Self-signal fast path: synthesize sender metadata and enforce
        // CredentialBusy consistency inside the single PCB lock.
        if enforce_permissions && is_self_signal {
            let creds = proc
                .try_credentials_read()
                .ok_or(SignalError::CredentialBusy)?;
            if explicit_info.is_none() {
                let visible_pid = if proc.ns_tgid != 0 {
                    proc.ns_tgid
                } else {
                    crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain)
                        .unwrap_or(proc.tgid)
                };
                let visible_uid = translate_sender_uid_for_target(
                    creds.host_real_ids(&proc.user_ns).0,
                    &proc.user_ns,
                );
                synthesized_sender = Some((visible_pid as i32, visible_uid));
            }
        }

        // Queue the signal (always — delivery/clear decisions follow).
        // G7 + N2.6a: process-directed signals go to the group's shared
        // set/queue, so they survive the exit of the member chosen to be woken.
        let siginfo = match explicit_info {
            Some(mut si) => {
                si.signo = signal.as_i32();
                Some(si)
            }
            None => {
                if enforce_permissions {
                    let (spid, suid) = synthesized_sender.unwrap_or((0, 0));
                    let code = match scope {
                        SignalScope::Process => SI_USER,
                        SignalScope::Thread => SI_TKILL,
                    };
                    Some(SigInfo::from_sender(signal, code, spid, suid))
                } else {
                    Some(SigInfo::from_sender(signal, SI_KERNEL, 0, 0))
                }
            }
        };
        // Fast-track single-threaded unblocked self-handler delivery directly
        // into `proc.pending_signals` + `proc.rt_sigqueue`: since the signal
        // will be delivered immediately at THIS syscall's return safe point,
        // skipping `thread_group.shared_rt_sigqueue` eliminates 2 spinlocks
        // (`queue_shared_info` + `claim_shared_with_info`) with identical
        // observable semantics.
        //
        // Resolve the target's disposition upfront when needed so explicitly
        // ignored non-traced signals drop immediately without consuming
        // `RLIMIT_SIGPENDING` quota or spuriously failing with `-EAGAIN`.
        let pre_resolved_disposition = {
            let sa = proc.sigactions.lock();
            resolve_disposition(&sa, signal)
        };
        if matches!(pre_resolved_disposition, Disposition::Ignored)
            && proc.tracer_pid.is_none()
            && !signal.is_stop()
            && !signal.is_continue()
            && (uncatchable_mask() & signal.bit()) == 0
        {
            proc.discard_pending(signal);
            return Ok(SignalAction::Ignore);
        }
        let direct_self_handler = is_self_signal
            && matches!(scope, SignalScope::Process)
            && proc.thread_group.members() == 1
            && (proc.blocked & signal.bit()) == 0
            && (proc.pending_bits() & signal.bit()) == 0
            && proc.tracer_pid.is_none()
            && !signal.is_stop()
            && !signal.is_continue()
            && (uncatchable_mask() & signal.bit()) == 0
            && matches!(pre_resolved_disposition, Disposition::Handler { .. });
        let host_uid = proc.sigpending_host_uid();
        let rlim_cur = proc.sigpending_rlim_cur();
        let override_rlimit = !enforce_permissions && !fail_on_queue_full;
        match scope {
            SignalScope::Process if !direct_self_handler => {
                proc.thread_group.queue_shared_info_charged(
                    signal,
                    siginfo,
                    host_uid,
                    rlim_cur,
                    override_rlimit,
                    fail_on_queue_full,
                )?;
                // This member was chosen for it: its waits now abort for it
                // (unless it cannot take it; see the retarget below).
                proc.shared_chosen |= signal.bit();
            }
            SignalScope::Process | SignalScope::Thread => {
                if let Some(si) = siginfo {
                    if signal.is_realtime() {
                        if proc
                            .rt_sigqueue
                            .push_charged(si, host_uid, rlim_cur, override_rlimit)
                            .is_err()
                            && fail_on_queue_full
                        {
                            return Err(SignalError::QueueFull);
                        }
                    } else if !proc.pending_signals.is_pending(signal)
                        && !proc.rt_sigqueue.has_signal(signal)
                    {
                        let _ =
                            proc.rt_sigqueue
                                .push_charged(si, host_uid, rlim_cur, override_rlimit);
                    }
                }
                proc.pending_signals.set(signal);
                proc.bump_task_slow_event_seq();
                // A thread-directed (or immediate self-delivered) instance is
                // this task's own, not a claimed group signal to hand back.
                proc.group_claimed &= !signal.bit();
            }
        }

        // POSIX job-control mutual exclusion (Codex review): generating SIGCONT
        // DISCARDS any pending stop signals, and generating a stop signal discards a
        // pending SIGCONT — they are opposite job-control transitions. Without this,
        // a stop bit left pending (a stop is applied at send time but its bit is not
        // cleared) could be re-applied at a later syscall-return safe point once the
        // delivery scan is active, spuriously re-stopping a resumed task.
        if signal.is_continue() {
            proc.discard_pending(Signal::SIGSTOP);
            proc.discard_pending(Signal::SIGTSTP);
            proc.discard_pending(Signal::SIGTTIN);
            proc.discard_pending(Signal::SIGTTOU);
        } else if signal.is_stop() {
            proc.discard_pending(Signal::SIGCONT);
        }

        // M0 item 5 (sub-slice 1a): resolve the disposition.
        //
        // `resolve_disposition` special-cases SIGKILL/SIGSTOP to their (uncatchable)
        // DEFAULT before any table consult, so a fatal kill is never diverted to a
        // handler and the kill leg stays mask-independent — SIGKILL is unblockable by
        // construction. A catchable signal WITH a user handler is SET-PENDING-ONLY
        // here and delivered at the target's next syscall-return safe point
        // (sub-slice 1a does NOT wake a blocked-in-syscall target — that is 1b); its
        // default action is NOT executed at send time.
        let disposition = pre_resolved_disposition;
        let (should_wake, clear_sleep_on_handler) = if direct_self_handler {
            (
                matches!(disposition, Disposition::Handler { .. })
                    && proc.state == ProcessState::Blocked
                    && !proc.stopped,
                !proc.sleep_blocks_nonfatal_signal(),
            )
        } else if matches!(disposition, Disposition::Handler { .. }) {
            let sa = proc.sigactions.lock();
            let wake_for_ptrace = proc.tracer_pid.is_some()
                && !proc.ptrace_stopped
                && select_for_delivery(
                    proc.wait_pending_bits(),
                    proc.blocked,
                    &sa,
                    DeliveryMode::AnyUnblocked,
                )
                .is_some();
            let sleep_blocks =
                proc.sleep_blocks_signal_wake(signal == Signal::SIGKILL, wake_for_ptrace);
            let wake_sleeping =
                proc.is_sleep_armed() && !sleep_blocks && !proc.stopped && !proc.ptrace_stopped;
            let sigwait_match = (proc.sigwait_mask & signal.bit()) != 0;
            let wake = (proc.state == ProcessState::Blocked || wake_sleeping)
                && !proc.stopped
                && (signal_is_deliverable(proc.pending_bits(), proc.blocked, &sa)
                    || wake_for_ptrace
                    || sigwait_match);
            (wake, !sleep_blocks)
        } else {
            (false, false)
        };
        match disposition {
            Disposition::Handler { .. } => {
                if should_wake {
                    let now_tick = crate::get_ticks();
                    if clear_sleep_on_handler {
                        proc.clear_sleep_deadlines_locked(now_tick);
                    }
                    if proc.state == ProcessState::Blocked {
                        proc.enter_ready_at(now_tick);
                    } else if let Some(queue_cpu) = crate::steal_hint::hint().queue_cpu(pid) {
                        crate::wait_kick::note_ready_on(queue_cpu);
                    }
                    needs_kick = true;
                }
            }
            Disposition::Ignored if proc.tracer_pid.is_some() && signal != Signal::SIGKILL => {
                // Wave 4 (Linux ptrace(2)): Ignored signals still stop a traced
                // thread for debugger observation/substitution before disposition
                // is applied. Retain pending and wake interruptible/killable sleepers.
                let ptrace_sleep_blocks = proc.sleep_blocks_signal_wake(false, true);
                let is_sleeping = proc.is_sleep_armed() && !ptrace_sleep_blocks;
                if (proc.blocked & signal.bit() == 0
                    || uncatchable_mask() & signal.bit() != 0
                    || proc.sigwait_mask & signal.bit() != 0)
                    && (proc.state == ProcessState::Blocked || is_sleeping)
                    && !proc.stopped
                    && !proc.ptrace_stopped
                {
                    let now_tick = crate::get_ticks();
                    if !ptrace_sleep_blocks {
                        proc.clear_sleep_deadlines_locked(now_tick);
                    }
                    if proc.state == ProcessState::Blocked {
                        proc.enter_ready_at(now_tick);
                    } else if let Some(queue_cpu) = crate::steal_hint::hint().queue_cpu(pid) {
                        crate::wait_kick::note_ready_on(queue_cpu);
                    }
                    needs_kick = true;
                }
            }
            Disposition::Ignored => {
                // Explicitly ignored — drop it.
                proc.discard_pending(signal);
            }
            Disposition::Default(_)
                if proc.tracer_pid.is_some()
                    && signal != Signal::SIGKILL
                    && !(signal.is_continue()
                        && proc.ptrace_seized
                        && (proc.stopped
                            || proc.ptrace_in_group_stop
                            || proc.ptrace_listening))
                    && (proc.blocked & signal.bit() == 0
                        || uncatchable_mask() & signal.bit() != 0) =>
            {
                // Traced thread receiving an unblocked non-SIGKILL signal
                // MUST stop for ptrace signal-delivery-stop BEFORE applying its
                // default Terminate/Stop disposition, allowing the debugger to
                // observe, modify, or suppress the signal.
                let ptrace_sleep_blocks = proc.sleep_blocks_signal_wake(false, true);
                let is_sleeping = proc.is_sleep_armed() && !ptrace_sleep_blocks;
                if (proc.state == ProcessState::Blocked || is_sleeping)
                    && !proc.stopped
                    && !proc.ptrace_stopped
                {
                    let now_tick = crate::get_ticks();
                    if !ptrace_sleep_blocks {
                        proc.clear_sleep_deadlines_locked(now_tick);
                    }
                    if proc.state == ProcessState::Blocked {
                        proc.enter_ready_at(now_tick);
                    } else if let Some(queue_cpu) = crate::steal_hint::hint().queue_cpu(pid) {
                        crate::wait_kick::note_ready_on(queue_cpu);
                    }
                    needs_kick = true;
                }
            }
            Disposition::Default(_)
                if (proc.blocked & signal.bit() != 0 || proc.sigwait_mask & signal.bit() != 0)
                    && uncatchable_mask() & signal.bit() == 0 =>
            {
                // Delivery is deferred while blocked or awaited by `rt_sigtimedwait`.
                // Wake a task actively awaiting this signal in `rt_sigtimedwait`.
                if (proc.sigwait_mask & signal.bit()) != 0 && !proc.stopped && !proc.ptrace_stopped
                {
                    let is_sleeping = proc.is_sleep_armed() && !proc.sleep_blocks_nonfatal_signal();
                    if proc.state == ProcessState::Blocked || is_sleeping {
                        let now_tick = crate::get_ticks();
                        if !proc.sleep_blocks_nonfatal_signal() {
                            proc.clear_sleep_deadlines_locked(now_tick);
                        }
                        if proc.state == ProcessState::Blocked {
                            proc.enter_ready_at(now_tick);
                        } else if let Some(queue_cpu) = crate::steal_hint::hint().queue_cpu(pid) {
                            crate::wait_kick::note_ready_on(queue_cpu);
                        }
                        needs_kick = true;
                    }
                }
            }
            Disposition::Default(default) => match default {
                SignalAction::Terminate => {
                    let code = signal_exit_code(signal);
                    terminate_code = Some(code);
                    // Publication, runnable normalization, and
                    // unstop are one PCB-locked transaction. The IPI is emitted
                    // only after this guard is released.
                    fatal_post =
                        process::request_process_exit_locked(&mut proc, code, crate::get_ticks());
                    // Pin the group, not its recyclable numeric TGID. The table
                    // scan and all IPIs must run after dropping the PCB lock.
                    if proc.thread_group.members() > 1 {
                        fatal_group = Some(Arc::clone(&proc.thread_group));
                    }
                    proc.group_fatal = true;
                    if proc.term_sig == 0 {
                        proc.term_sig = signal.as_u8();
                    }
                    proc.thread_group
                        .record_term_sig_if_unset(signal.as_u8() as u32);
                }
                SignalAction::Stop => {
                    // Job-control stop is orthogonal to scheduler state.
                    // Do NOT overwrite Blocked/Sleeping, or we lose the wait condition
                    // and break wait queue invariants (H-34 lost wakeup fix).
                    // A lock-serialized fatal publication wins over
                    // a later stop and cannot be stranded again.
                    if process::try_mark_job_control_stopped_locked(&mut proc) {
                        proc.ptrace_group_stop_sig = signal.as_u8();
                        let seq = proc.thread_group.record_stop_event(signal.as_u8());
                        if proc.thread_group.members() > 1 {
                            group_job_control =
                                Some((false, Arc::clone(&proc.thread_group), Some(seq)));
                        }
                        job_control_notify_stopped = Some(true);
                        if process::current_pid() == Some(pid) {
                            needs_reschedule = true;
                        } else {
                            stop_cpus = process::arm_stop_reschedule_locked(&proc);
                        }
                    }
                    proc.discard_pending(signal);
                }
                SignalAction::Continue => {
                    // Generation-time resume is committed below under this guard.
                    proc.discard_pending(signal);
                }
                SignalAction::Ignore => {
                    proc.discard_pending(signal);
                }
            },
        }
        if signal.is_continue() {
            needs_kick |= process::resume_job_control_locked(&mut proc, pid, target_generation);
            let seq = if let Some(seq) = proc.thread_group.record_continue_on_sigcont() {
                job_control_notify_stopped = Some(false);
                seq
            } else {
                // Keep sibling propagation active for `PTRACE_LISTEN` wakeups
                // without bumping `job_control_seq` or publishing a duplicate
                // `WCONTINUED`, while still aborting if a newer stop begins.
                proc.thread_group.job_control_seq()
            };
            if proc.thread_group.members() > 1 {
                group_job_control = Some((true, Arc::clone(&proc.thread_group), Some(seq)));
            }
        }
        // G7 (review D3): the selection read this member's mask without its
        // lock held; if the queued signal is still waiting and this member now
        // blocks it, hand it to another member.
        if matches!(scope, SignalScope::Process)
            && proc.thread_group.members() > 1
            && proc.thread_group.shared_pending() & signal.bit() != 0
            && proc.blocked & signal.bit() != 0
            && proc.sigwait_mask & signal.bit() == 0
        {
            proc.shared_chosen &= !signal.bit();
            retarget_group = Some(Arc::clone(&proc.thread_group));
        }
    } // Release process lock before calling scheduler functions

    // A running target may never make a syscall. Request an IRQ-return
    // reschedule even though stopping it did not publish a Ready wake.
    process::notify_cpuset_kick_cpus(stop_cpus);

    // Wake any signalfd watching `signal` strictly outside Process lock
    // (single Acquire load fast-path when no signalfd exists).
    if crate::event_fd::has_active_signalfds() {
        crate::event_fd::notify_signalfds_for_signal(signal);
    }

    if let Some(group) = retarget_group {
        if process::retarget_shared_signals_mask(pid, &group, signal.bit()) {
            // C3 repair 3 audit fix (F3): retarget_shared_signals already
            // drained `published[this]` and kicked all CPUs published so far.
            needs_kick = false;
        }
    }

    // Stop or continue the other members before a self-stop
    // below parks this task. No lock is held here.
    if let Some((resume, group, expected_seq)) = group_job_control {
        needs_kick |=
            process::propagate_pinned_job_control(&process_arc, &group, resume, expected_seq);
    }

    // Notify parent of WUNTRACED / WCONTINUED transition (respects SA_NOCLDSTOP).
    if let Some(stopped) = job_control_notify_stopped {
        process::notify_job_parent_if_current(pid, Some(&process_arc), stopped, signal.as_u8());
    }

    // Cross-CPU-safe fatal signal termination.
    //
    // send_signal_inner() may target a process running on another CPU (e.g. via
    // sys_kill() or namespace cascade). Calling terminate_process() directly on a
    // remote PID is the same cross-CPU UAF class as R115-1.
    //
    if let Some(code) = terminate_code {
        if process::current_pid() == Some(pid) && !defer_self_terminate {
            drop(fatal_group);
            drop(process_arc);
            process::terminate_group_self_and_halt(pid, code);
        }
        // Remote and deferred self-signals (e.g. SIGPIPE inside write) must
        // wake every member now, even if the selected task cannot unwind yet.
        if let Some(group) = fatal_group {
            fatal_post = fatal_post.merge(process::request_group_fatal_exit(pid, &group, code));
        }
        let _ = process::finish_process_exit_request(fatal_post);
        if fatal_post.kicks() {
            needs_kick = false;
        }
    }

    // sub-slice 1b: the EINTR-wake flipped a blocked target Ready on (typically) another
    // CPU. Kick the queue-owning CPU so it re-selects it promptly rather than only at its next
    // timer tick (C3 repair 3: that CPU only, no longer every CPU). No-op until the scheduler
    // registers its kick.
    if needs_kick {
        kernel_kick_published();
    }

    // A single scheduler attempt can return without a switch. In particular,
    // a just-woken syscall may be Ready+on_cpu; it must not bypass self-stop.
    drop(process_arc);
    if needs_reschedule {
        if defer_self_terminate && crate::softirq::in_serving_softirq() {
            // Never sleep inside an active softirq handler (`ActiveSoftirqGuard`
            // holds `PER_CPU_SOFTIRQ[cpu].active`). Record the deferred self-stop
            // so `do_softirq_inline()` parks this task via
            // `wait_for_job_control_resume_opts(..., true)` right after dropping
            // `ActiveSoftirqGuard` and finishing remaining timer batch entries.
            crate::softirq::note_deferred_self_stop();
        } else {
            process::wait_for_job_control_resume_opts(pid, target_generation, defer_self_terminate);
        }
    }

    Ok(action)
}

/// Check if process has any pending signals
pub fn has_pending_signals(pid: ProcessId) -> bool {
    if let Some(process_arc) = process::get_process(pid) {
        let proc = process_arc.lock();
        proc.pending_bits() != 0
    } else {
        false
    }
}

/// M0 item 5 (sub-slice 1a): pure self-test of the signal data model — the mask
/// read-modify-write (with SIGKILL/SIGSTOP force-strip) and the disposition resolver
/// (handler vs default vs ignored, plus the uncatchable defense-in-depth). Pure; any
/// failure panics (surfaced by the serial Test Summary). Registered in
/// `kernel/src/integration_test.rs`.
pub fn run_signal_self_test() {
    // A missing current task must not bypass user-facing signal
    // authorization; kernel-internal callers use the separate privileged API.
    assert_eq!(
        require_signal_sender_pid(None),
        Err(SignalError::NoSuchProcess),
        "R188-U09-3: missing sender identity must fail closed"
    );
    assert_eq!(
        require_signal_sender_pid(Some(7)),
        Ok(7),
        "R188-U09-3: present sender identity must pass the precondition"
    );

    // namespace-init authorization is fail-closed for a
    // same-namespace peer, while self, ancestor-PID, and explicitly delegated
    // ancestor-user authority retain the intended supervisor paths.
    assert!(!namespace_init_authorized(
        false, true, false, false, false, false, false
    ));
    assert!(namespace_init_authorized(
        true, true, false, false, false, false, false
    ));
    assert!(namespace_init_authorized(
        false, false, true, false, false, false, true
    ));
    assert!(!namespace_init_authorized(
        false, false, false, false, false, false, false
    ));
    assert!(namespace_init_authorized(
        false, true, false, true, true, false, false
    ));
    assert!(namespace_init_authorized(
        false, true, false, true, false, true, false
    ));
    assert!(!namespace_init_authorized(
        false, true, false, false, true, false, false
    ));

    let kill_stop = uncatchable_mask();
    assert_eq!(
        kill_stop,
        (1u64 << 8) | (1u64 << 18),
        "uncatchable == SIGKILL|SIGSTOP"
    );

    // (NO_FIX regression guard): SA_RESTART MUST remain ACCEPTED at install (it is a
    // documented M0 no-op, NOT EINVAL-rejected). glibc signal() installs handlers with
    // SA_RESTART by default and musl's pthread_cancel sets SA_RESTART|SA_SIGINFO and ignores
    // the rt_sigaction return value; removing SA_RESTART from SA_SUPPORTED_FLAGS would make
    // the unknown-flag reject fail EVERY libc handler install — strictly worse than the
    // honest no-op. This pins the invariant so a future refactor cannot "fix" R172-21 the
    // harmful way. (A real restart needs ERESTARTSYS + orig_rax + a restartability table +
    // zero-progress detection — out of M0 scope; see the doc at the SA_RESTART definition.)
    assert!(
        SA_SUPPORTED_FLAGS & SA_RESTART != 0,
        "R172-21: SA_RESTART must stay ACCEPTED (not EINVAL-rejected) — glibc/musl set it by default"
    );

    // apply_sigprocmask: BLOCK adds, always strips SIGKILL/SIGSTOP.
    let m = apply_sigprocmask(0, SIG_BLOCK, Signal::SIGUSR1.bit() | kill_stop);
    assert_eq!(
        m,
        Signal::SIGUSR1.bit(),
        "BLOCK adds; SIGKILL/SIGSTOP stripped"
    );
    // SETMASK replaces, strips uncatchable.
    let m = apply_sigprocmask(0xFFFF_FFFF, SIG_SETMASK, kill_stop | Signal::SIGTERM.bit());
    assert_eq!(
        m,
        Signal::SIGTERM.bit(),
        "SETMASK replaces; uncatchable stripped"
    );
    // UNBLOCK clears only the requested bit.
    let base = Signal::SIGUSR1.bit() | Signal::SIGUSR2.bit();
    let m = apply_sigprocmask(base, SIG_UNBLOCK, Signal::SIGUSR1.bit());
    assert_eq!(
        m,
        Signal::SIGUSR2.bit(),
        "UNBLOCK clears the requested bit only"
    );

    // resolve_disposition: default table => Default; handler => Handler; SIG_IGN =>
    // Ignored; SIGKILL/SIGSTOP => ALWAYS Default even with a (forbidden) handler.
    let mut table = default_sigactions();
    let u1 = (Signal::SIGUSR1.as_u8() - 1) as usize;
    let u2 = (Signal::SIGUSR2.as_u8() - 1) as usize;
    assert!(matches!(
        resolve_disposition(&table, Signal::SIGUSR1),
        Disposition::Default(SignalAction::Terminate)
    ));
    table[u1] = SigAction {
        handler: 0x40_0000,
        flags: SA_RESTORER,
        restorer: 0x40_1000,
        mask: 0,
    };
    assert!(matches!(
        resolve_disposition(&table, Signal::SIGUSR1),
        Disposition::Handler { .. }
    ));
    table[u2] = SigAction {
        handler: SIG_IGN,
        flags: 0,
        restorer: 0,
        mask: 0,
    };
    assert!(matches!(
        resolve_disposition(&table, Signal::SIGUSR2),
        Disposition::Ignored
    ));
    // Defense-in-depth: even a handler-looking SIGKILL entry resolves to Default.
    let k = (Signal::SIGKILL.as_u8() - 1) as usize;
    table[k] = SigAction {
        handler: 0x40_0000,
        flags: SA_RESTORER,
        restorer: 0x40_1000,
        mask: 0,
    };
    assert!(
        matches!(
            resolve_disposition(&table, Signal::SIGKILL),
            Disposition::Default(_)
        ),
        "SIGKILL is never handler-dispatched"
    );
    // default_sigactions is born clean.
    assert!(
        default_sigactions().iter().all(|s| !s.is_handler()),
        "default table is all SIG_DFL"
    );

    // The production wait predicate includes unblocked catchable defaults,
    // excludes uncatchables, and applies the non-nested handler-frame policy.
    let clean = default_sigactions();
    let usr1 = Signal::SIGUSR1.bit();
    // (a) nothing pending => false.
    assert!(!signal_is_deliverable(0, 0, &table), "no pending => false");
    // (b) lowest deliverable Handler bit => true.
    assert!(
        signal_is_deliverable(usr1, 0, &table),
        "handler pending => true"
    );
    // (c) SIG_IGN => false.
    assert!(
        !signal_is_deliverable(Signal::SIGUSR2.bit(), 0, &table),
        "SIG_IGN => false"
    );
    // (d) An unblocked default SIGTERM needs safe-point processing.
    assert!(
        signal_is_deliverable(Signal::SIGTERM.bit(), 0, &clean),
        "Default(Terminate) requires safe-point delivery"
    );
    // (e) An unblocked default SIGTSTP needs safe-point processing.
    assert!(
        signal_is_deliverable(Signal::SIGTSTP.bit(), 0, &clean),
        "Default(Stop) requires safe-point delivery"
    );
    // (f) Default(Continue) SIGCONT => false.
    assert!(
        !signal_is_deliverable(Signal::SIGCONT.bit(), 0, &clean),
        "Default(Continue) => false"
    );
    // (g) handler signal pending but BLOCKED => false.
    assert!(
        !signal_is_deliverable(usr1, usr1, &table),
        "blocked handler => false"
    );
    // (h) A lower default-terminate bit is also actionable.
    assert!(
        signal_is_deliverable((1u64 << 0) | usr1, 0, &table),
        "lowest default bit remains actionable"
    );
    // (i) a SIGKILL bit IS in pending&!blocked (send_signal sets it; SIGKILL is unblockable),
    //     but the uncatchable mask-out keeps it off the signal-EINTR leg.
    assert!(
        !signal_is_deliverable(Signal::SIGKILL.bit(), 0, &table),
        "SIGKILL masked out of the deliverable set"
    );

    // The bit primitive and explicit uncatchable filtering remain shared.
    // (k) empty set => None.
    assert!(
        select_lowest_deliverable(0).is_none(),
        "empty deliverable => None"
    );
    // (l) DIVERGENCE WITNESS — Site B's UNMASKED input: the production selector picks
    //     SIGKILL (the lowest bit), so maybe_deliver_signal routes it into the Default /
    //     terminate arm. This is the EXACT bit Site A masks out.
    assert_eq!(
        select_lowest_deliverable(Signal::SIGKILL.bit() | usr1),
        Some(Signal::SIGKILL),
        "Site-B (unmasked) selector picks the lone-lowest SIGKILL for the Default arm"
    );
    // (m) Site A's MASKED input: the predicate selector picks SIGUSR1, never SIGKILL —
    //     (l)+(m) together pin the intentional divergence (same primitive, deliberate masks).
    assert_eq!(
        select_lowest_deliverable((Signal::SIGKILL.bit() | usr1) & !uncatchable_mask()),
        Some(Signal::SIGUSR1),
        "Site-A (masked) selector skips SIGKILL and picks the catchable handler bit"
    );
    // (n) lowest-of-multiple catchable bits.
    assert_eq!(
        select_lowest_deliverable(Signal::SIGUSR2.bit() | usr1),
        Some(Signal::SIGUSR1),
        "lowest catchable bit wins"
    );
}

#[cfg(test)]
#[test]
fn sigurg_default_ignore_and_fault_siginfo() {
    assert_eq!(default_action(Signal::SIGURG), SignalAction::Ignore);
    assert_eq!(signal_name(Signal::SIGURG), "SIGURG");
    assert_eq!(default_action(Signal::SIGSYS), SignalAction::Terminate);
    assert_eq!(signal_name(Signal::SIGSYS), "SIGSYS");
    let sys_si = SigInfo::for_seccomp(7, 0x7fff_1234_5678, 257, 0xc000_003e);
    assert!(sys_si.is_sigsys_layout());
    assert!(!sys_si.is_sigfault_layout());
    let mut sys_wire = [0xffu8; 128];
    sys_si.write_wire_bytes(&mut sys_wire);
    assert_eq!(i32::from_ne_bytes(sys_wire[0..4].try_into().unwrap()), 31);
    assert_eq!(i32::from_ne_bytes(sys_wire[4..8].try_into().unwrap()), 7);
    assert_eq!(
        i32::from_ne_bytes(sys_wire[8..12].try_into().unwrap()),
        SYS_SECCOMP
    );
    assert_eq!(
        u64::from_ne_bytes(sys_wire[16..24].try_into().unwrap()),
        0x7fff_1234_5678
    );
    assert_eq!(
        i32::from_ne_bytes(sys_wire[24..28].try_into().unwrap()),
        257
    );
    assert_eq!(
        u32::from_ne_bytes(sys_wire[28..32].try_into().unwrap()),
        0xc000_003e
    );
    assert!(sys_wire[32..].iter().all(|&b| b == 0));
    let si = SigInfo::for_fault(Signal::SIGSEGV, SEGV_MAPERR, 0x1234_5000);
    assert_eq!(si.signo, Signal::SIGSEGV.as_i32());
    assert_eq!(si.code, SEGV_MAPERR);
    assert_eq!(si.addr, 0x1234_5000);
    let mut wire = [0u8; 128];
    si.write_wire_bytes(&mut wire);
    assert_eq!(
        u64::from_ne_bytes(wire[16..24].try_into().unwrap()),
        0x1234_5000
    );
}

#[cfg(all(test, feature = "host_harness"))]
#[test]
fn provisioning_children_reject_user_signals_but_accept_kernel_delivery() {
    mm::publish_heap_budgets();
    let child = process::Process::try_new_pcb(
        88_111,
        1,
        process::ProcessNameSnapshot::from_parts("unpublished", ""),
        120,
    )
    .unwrap();
    let sig = Signal::SIGUSR1;
    child.lock().blocked = sig.bit();
    for (state, hidden) in [
        (ProcessState::Provisioning, true),
        (ProcessState::Provisioning, false),
        (ProcessState::Ready, true),
    ] {
        {
            let mut p = child.lock();
            p.state = state;
            p.procfs_unpublished = hidden;
        }
        assert_eq!(
            send_signal_inner_with_arc(
                88_111,
                Arc::clone(&child),
                sig,
                true,
                false,
                SignalScope::Process,
                None,
                false,
                None,
                None,
                false,
            ),
            Err(SignalError::NoSuchProcess),
        );
        assert_eq!(
            send_signal_full_for_test_arc(&child, sig, true, SignalScope::Thread, None, false),
            Err(SignalError::NoSuchProcess),
        );
        assert!(!child.lock().pending_signals.is_pending(sig));
    }
    child.lock().state = ProcessState::Provisioning;
    send_signal_full_for_test_arc(&child, sig, false, SignalScope::Thread, None, false).unwrap();
    assert!(child.lock().pending_signals.is_pending(sig));
    child.lock().publish_ready_at(1);
    send_signal_full_for_test_arc(&child, sig, true, SignalScope::Thread, None, false).unwrap();
}

#[cfg(all(test, feature = "host_harness"))]
#[test]
fn signal_target_pin_rejects_recycled_group_generation_and_post_exec_mm() {
    mm::publish_heap_budgets();

    let proc_arc = process::Process::try_new_pcb(
        88_100,
        0,
        process::ProcessNameSnapshot::from_parts("sigpin", ""),
        120,
    )
    .expect("create pcb");
    let (group_id, task_gen, mm_exec_gen) = {
        let mut p = proc_arc.lock();
        p.state = ProcessState::Ready;
        let gid = p.thread_group.id();
        let gen = p.generation;
        let exec_gen = p.mm.lock().mm_exec_gen;
        (gid, gen, exec_gen)
    };
    assert!(group_id >= 1);

    // Mismatched group_id (PID reuse) must be rejected atomically under PCB lock.
    let wrong_group = send_signal_inner_with_arc(
        88_100,
        Arc::clone(&proc_arc),
        Signal::SIGURG,
        false,
        false,
        SignalScope::Process,
        None,
        false,
        None,
        Some(SignalTargetPin {
            expected_job: None,
            expected_group_id: Some(group_id.wrapping_add(1)),
            expected_generation: None,
            expected_mm_exec_gen: Some(mm_exec_gen),
        }),
        false,
    );
    assert_eq!(wrong_group, Err(SignalError::NoSuchProcess));

    // Mismatched task generation (TID reuse for SIGEV_THREAD_ID) must be rejected.
    let wrong_gen = send_signal_inner_with_arc(
        88_100,
        Arc::clone(&proc_arc),
        Signal::SIGURG,
        false,
        false,
        SignalScope::Thread,
        None,
        false,
        None,
        Some(SignalTargetPin {
            expected_job: None,
            expected_group_id: Some(group_id),
            expected_generation: Some(task_gen.wrapping_add(1)),
            expected_mm_exec_gen: Some(mm_exec_gen),
        }),
        false,
    );
    assert_eq!(wrong_gen, Err(SignalError::NoSuchProcess));

    // Exact identity pin succeeds before execve.
    let ok_before_exec = send_signal_inner_with_arc(
        88_100,
        Arc::clone(&proc_arc),
        Signal::SIGURG,
        false,
        false,
        SignalScope::Process,
        None,
        false,
        None,
        Some(SignalTargetPin {
            expected_job: None,
            expected_group_id: Some(group_id),
            expected_generation: None,
            expected_mm_exec_gen: Some(mm_exec_gen),
        }),
        false,
    );
    assert!(ok_before_exec.is_ok());

    // Simulate execve() rotating mm_exec_gen via next_mm_exec_gen(): stale
    // exec-pinned delivery (mq_notify / F_SETLEASE / POSIX timer) is rejected,
    // while ITIMER_REAL (expected_mm_exec_gen: None) still delivers.
    let next_gen = process::next_mm_exec_gen();
    assert_ne!(next_gen, mm_exec_gen);
    proc_arc.lock().mm.lock().mm_exec_gen = next_gen;
    assert_eq!(proc_arc.lock().mm.exec_gen(), next_gen);

    let stale_after_exec = send_signal_inner_with_arc(
        88_100,
        Arc::clone(&proc_arc),
        Signal::SIGURG,
        false,
        false,
        SignalScope::Process,
        None,
        false,
        None,
        Some(SignalTargetPin {
            expected_job: None,
            expected_group_id: Some(group_id),
            expected_generation: None,
            expected_mm_exec_gen: Some(mm_exec_gen),
        }),
        false,
    );
    assert_eq!(stale_after_exec, Err(SignalError::NoSuchProcess));

    let itimer_after_exec = send_signal_inner_with_arc(
        88_100,
        Arc::clone(&proc_arc),
        Signal::SIGURG,
        false,
        false,
        SignalScope::Process,
        None,
        false,
        None,
        Some(SignalTargetPin {
            expected_job: None,
            expected_group_id: Some(group_id),
            expected_generation: None,
            expected_mm_exec_gen: None,
        }),
        false,
    );
    assert!(itimer_after_exec.is_ok());
}

#[cfg(all(test, feature = "host_harness"))]
#[test]
fn sigpipe_deferred_thread_signal_records_term_sig_and_group_term_sig() {
    mm::publish_heap_budgets();
    let proc_arc = process::Process::try_new_pcb(
        88_110,
        1,
        process::ProcessNameSnapshot::from_parts("sigpipe-t", ""),
        120,
    )
    .expect("create pcb");
    proc_arc.lock().state = ProcessState::Ready;
    let res = send_signal_inner_with_arc(
        88_110,
        Arc::clone(&proc_arc),
        Signal::SIGPIPE,
        false,
        false,
        SignalScope::Thread,
        None,
        false,
        None,
        None,
        true,
    );
    assert_eq!(res, Ok(SignalAction::Terminate));
    let p = proc_arc.lock();
    assert!(p.pending_kill.load(Ordering::Acquire));
    assert_eq!(
        p.pending_exit_code.load(Ordering::Acquire),
        128 + Signal::SIGPIPE.as_i32()
    );
    assert!(p.group_fatal);
    assert_eq!(p.term_sig, Signal::SIGPIPE.as_u8());
    assert_eq!(
        p.thread_group.coredump_outcome().0,
        Signal::SIGPIPE.as_u8() as u32
    );
}

#[cfg(all(test, feature = "host_harness"))]
#[test]
fn untraced_fatal_sigterm_records_term_sig_and_group_term_sig() {
    mm::publish_heap_budgets();
    let proc_arc = process::Process::try_new_pcb(
        88_111,
        1,
        process::ProcessNameSnapshot::from_parts("sigterm-t", ""),
        120,
    )
    .expect("create pcb");
    proc_arc.lock().state = ProcessState::Ready;
    let res = send_signal_inner_with_arc(
        88_111,
        Arc::clone(&proc_arc),
        Signal::SIGTERM,
        false,
        false,
        SignalScope::Process,
        None,
        false,
        None,
        None,
        true,
    );
    assert_eq!(res, Ok(SignalAction::Terminate));
    let p = proc_arc.lock();
    assert!(p.tracer_pid.is_none());
    assert_eq!(p.term_sig, Signal::SIGTERM.as_u8());
    assert_eq!(
        p.thread_group.coredump_outcome(),
        (Signal::SIGTERM.as_u8() as u32, false)
    );
}

#[cfg(test)]
#[test]
fn pending_fatal_signal_maps_1_based_signal_numbers() {
    let actions = [SigAction::default_action(); MAX_SIGNAL as usize];
    // Bit 0 is SIGHUP (1, default Terminate) — previously skipped by off-by-one.
    assert_eq!(
        pending_fatal_signal_in_mask(Signal::SIGHUP.bit(), 0, &actions),
        Some(Signal::SIGHUP.as_u8())
    );
    // SIGCHLD (17) and SIGWINCH (28) default to Ignore and must NOT report fatal.
    assert_eq!(
        pending_fatal_signal_in_mask(Signal::SIGCHLD.bit() | Signal::SIGWINCH.bit(), 0, &actions),
        None
    );
    // SIGTERM (15) reports fatal unless blocked or handled.
    assert_eq!(
        pending_fatal_signal_in_mask(Signal::SIGTERM.bit(), 0, &actions),
        Some(Signal::SIGTERM.as_u8())
    );
    assert_eq!(
        pending_fatal_signal_in_mask(Signal::SIGTERM.bit(), Signal::SIGTERM.bit(), &actions),
        None
    );
    // SIGKILL (9) cannot be blocked.
    assert_eq!(
        pending_fatal_signal_in_mask(Signal::SIGKILL.bit(), !0u64, &actions),
        Some(Signal::SIGKILL.as_u8())
    );
}

#[cfg(test)]
#[test]
fn sigaltstack_fields_preserve_ss_autodisarm() {
    let stack = SigAltStack {
        sp: 0x20_0000,
        size: 0x4000,
        flags: SS_AUTODISARM,
    };
    assert!(stack.is_enabled());
    assert!(stack.is_autodisarm());
    assert_eq!(
        stack.as_stack_t_fields(0x7fff_0000),
        (0x20_0000, SS_AUTODISARM, 0x4000)
    );
    assert_eq!(
        stack.as_stack_t_fields(0x20_2000),
        (0x20_0000, SS_ONSTACK | SS_AUTODISARM, 0x4000)
    );
}

#[cfg(test)]
#[test]
fn sigchld_siginfo_wire_signalfd_and_itimer_signal_defaults() {
    assert_eq!(default_action(Signal::SIGVTALRM), SignalAction::Terminate);
    assert_eq!(default_action(Signal::SIGPROF), SignalAction::Terminate);
    assert_eq!(signal_name(Signal::SIGVTALRM), "SIGVTALRM");
    assert_eq!(signal_name(Signal::SIGPROF), "SIGPROF");

    let cases = [
        (CLD_EXITED, 42, 1000u32, 7),
        (CLD_KILLED, 43, 0, Signal::SIGTERM.as_i32()),
        (CLD_DUMPED, 44, 1001, Signal::SIGSEGV.as_i32()),
        (CLD_STOPPED, 45, 1002, Signal::SIGTSTP.as_i32()),
        (CLD_CONTINUED, 46, 1003, Signal::SIGCONT.as_i32()),
    ];
    for (code, pid, uid, status) in cases {
        let si = SigInfo::sigchld(code, pid, uid, status);
        assert!(si.is_sigchld_layout());
        assert!(!si.is_sigfault_layout());
        assert!(!si.is_sigsys_layout());

        let mut wire = [0xAAu8; 128];
        si.write_wire_bytes(&mut wire);
        assert_eq!(i32::from_ne_bytes(wire[0..4].try_into().unwrap()), 17);
        assert_eq!(i32::from_ne_bytes(wire[8..12].try_into().unwrap()), code);
        assert_eq!(i32::from_ne_bytes(wire[16..20].try_into().unwrap()), pid);
        assert_eq!(u32::from_ne_bytes(wire[20..24].try_into().unwrap()), uid);
        assert_eq!(i32::from_ne_bytes(wire[24..28].try_into().unwrap()), status);
        assert_eq!(&wire[28..32], &[0, 0, 0, 0]);

        let mut sfd_buf = [0x55u8; crate::event_fd::SIGNALFD_SIGINFO_SIZE];
        crate::event_fd::encode_signalfd_siginfo(Signal::SIGCHLD, si, &mut sfd_buf);
        assert_eq!(u32::from_ne_bytes(sfd_buf[0..4].try_into().unwrap()), 17);
        assert_eq!(i32::from_ne_bytes(sfd_buf[8..12].try_into().unwrap()), code);
        assert_eq!(
            u32::from_ne_bytes(sfd_buf[12..16].try_into().unwrap()),
            pid as u32
        );
        assert_eq!(u32::from_ne_bytes(sfd_buf[16..20].try_into().unwrap()), uid);
        assert_eq!(
            i32::from_ne_bytes(sfd_buf[40..44].try_into().unwrap()),
            status
        );
    }
}

#[cfg(test)]
#[test]
fn rt_sigqueue_rlimit_sigpending_enforces_quota_and_releases_on_delivery_and_drop() {
    assert!(core::mem::size_of::<RtSigQueue>() <= 48);
    let uid = 77_001u32;
    assert_eq!(uid_sigpending_count(uid), 0);

    let sig34 = Signal::from_raw(34).unwrap();
    let make_si = |val: u64| SigInfo {
        signo: sig34.as_i32(),
        errno: 0,
        code: SI_QUEUE,
        pid: 123,
        uid,
        value: val,
        addr: 0,
    };

    // rlim_cur == 0 rejects non-override queued entries immediately.
    let mut q0 = RtSigQueue::new();
    assert_eq!(
        q0.push_charged(make_si(1), uid, 0, false),
        Err(SignalError::QueueFull)
    );
    assert_eq!(uid_sigpending_count(uid), 0);
    // Kernel override succeeds even at rlim_cur == 0 and releases cleanly on drop.
    assert!(q0.push_charged(make_si(2), uid, 0, true).is_ok());
    assert_eq!(uid_sigpending_count(uid), 1);
    drop(q0);
    assert_eq!(uid_sigpending_count(uid), 0);

    // Quota of 3 enforces strict ceiling, FIFO delivery, push_front_entry rollback,
    // remove_all release, and Drop release across inline + overflow storage.
    {
        let mut q = RtSigQueue::new();
        assert!(q.push_charged(make_si(10), uid, 3, false).is_ok());
        assert!(q.push_charged(make_si(20), uid, 3, false).is_ok());
        assert!(q.push_charged(make_si(30), uid, 3, false).is_ok());
        assert_eq!(uid_sigpending_count(uid), 3);
        assert_eq!(
            q.push_charged(make_si(40), uid, 3, false),
            Err(SignalError::QueueFull)
        );
        assert_eq!(uid_sigpending_count(uid), 3);

        // Pop 1st entry preserving charge, then roll back to FIFO head.
        let head = q.pop_entry(sig34).expect("head entry");
        assert_eq!(head.info().value, 10);
        assert_eq!(uid_sigpending_count(uid), 3);
        assert!(q.push_front_entry(head).is_ok());
        assert_eq!(uid_sigpending_count(uid), 3);

        // Deliver 1st entry (releases charge), allowing 4th push.
        let delivered = q.pop(sig34).expect("delivered");
        assert_eq!(delivered.value, 10);
        assert_eq!(uid_sigpending_count(uid), 2);
        assert!(q.push_charged(make_si(40), uid, 3, false).is_ok());
        assert_eq!(uid_sigpending_count(uid), 3);

        // Verify remaining FIFO order: 20, 30, 40.
        assert_eq!(q.pop(sig34).unwrap().value, 20);
        assert_eq!(uid_sigpending_count(uid), 2);
        // Drop remaining 2 entries (inline + overflow) automatically.
    }
    assert_eq!(uid_sigpending_count(uid), 0);
}

#[cfg(test)]
#[test]
fn rt_signal_send_rlimit_policy_standard_coalescing_kill_fallback_and_sig_ign_discard() {
    let uid = 77_002u32;
    assert_eq!(uid_sigpending_count(uid), 0);

    mm::publish_heap_budgets();
    let proc_arc = process::Process::try_new_pcb(
        912,
        1,
        process::ProcessNameSnapshot::from_parts("rlimit-sig", ""),
        10,
    )
    .expect("rlimit-sig pcb");
    proc_arc.lock().state = ProcessState::Ready;
    let sig34 = Signal::from_raw(34).unwrap();
    let sig35 = Signal::from_raw(35).unwrap();
    let sig36 = Signal::from_raw(36).unwrap();
    let sigusr1 = Signal::SIGUSR1;

    {
        let mut proc = proc_arc.lock();
        proc.shared_credentials().hosted_mutate_credentials(|c| {
            c.uid = uid;
            c.euid = uid;
            c.suid = uid;
            c.fsuid = uid;
        });
        proc.set_rlimit(
            process::RLIMIT_SIGPENDING,
            process::RLimit {
                rlim_cur: 2,
                rlim_max: 2,
            },
        );
        proc.blocked = sig34.bit() | sig35.bit() | sig36.bit() | sigusr1.bit();
    }

    // 1. Standard signal occupies 1 RLIMIT_SIGPENDING slot on first send and coalesces on repeat.
    assert!(send_signal_full_for_test_arc(
        &proc_arc,
        sigusr1,
        true,
        SignalScope::Process,
        None,
        false
    )
    .is_ok());
    assert_eq!(uid_sigpending_count(uid), 1);
    assert!(send_signal_full_for_test_arc(
        &proc_arc,
        sigusr1,
        true,
        SignalScope::Process,
        None,
        false
    )
    .is_ok());
    assert_eq!(uid_sigpending_count(uid), 1);

    // 2. First RT rt_sigqueueinfo succeeds (count 1 -> 2).
    let si34 = SigInfo {
        signo: sig34.as_i32(),
        errno: 0,
        code: SI_QUEUE,
        pid: 912,
        uid,
        value: 0x111,
        addr: 0,
    };
    assert!(send_signal_full_for_test_arc(
        &proc_arc,
        sig34,
        true,
        SignalScope::Process,
        Some(si34),
        true
    )
    .is_ok());
    assert_eq!(uid_sigpending_count(uid), 2);

    // 3. Second RT rt_sigqueueinfo exceeds rlim_cur=2 -> QueueFull WITHOUT setting pending bit.
    let si35 = SigInfo {
        signo: sig35.as_i32(),
        errno: 0,
        code: SI_QUEUE,
        pid: 912,
        uid,
        value: 0x222,
        addr: 0,
    };
    assert_eq!(
        send_signal_full_for_test_arc(
            &proc_arc,
            sig35,
            true,
            SignalScope::Process,
            Some(si35),
            true
        ),
        Err(SignalError::QueueFull)
    );
    assert_eq!(proc_arc.lock().pending_bits() & sig35.bit(), 0);
    assert_eq!(uid_sigpending_count(uid), 2);

    // 4. Thread-directed RT tkill (`fail_on_queue_full = true`) also obeys RLIMIT_SIGPENDING.
    assert_eq!(
        send_signal_full_for_test_arc(&proc_arc, sig35, true, SignalScope::Thread, None, true),
        Err(SignalError::QueueFull)
    );
    assert_eq!(proc_arc.lock().pending_bits() & sig35.bit(), 0);

    // 5. kill(SI_USER, fail_on_queue_full=false) falls back to pending bit without EAGAIN.
    assert!(send_signal_full_for_test_arc(
        &proc_arc,
        sig35,
        true,
        SignalScope::Process,
        None,
        false
    )
    .is_ok());
    assert_ne!(proc_arc.lock().pending_bits() & sig35.bit(), 0);
    assert_eq!(uid_sigpending_count(uid), 2);

    // 6. Kernel override (SI_KERNEL: enforce=false, fail=false) queues even above rlim_cur.
    let si_kern = SigInfo::from_sender(sig34, SI_KERNEL, 0, 0);
    assert!(send_signal_full_for_test_arc(
        &proc_arc,
        sig34,
        false,
        SignalScope::Process,
        Some(si_kern),
        false
    )
    .is_ok());
    assert_eq!(uid_sigpending_count(uid), 3);

    // 7. Explicitly ignored RT signal (SIG_IGN) skips queueing even when RLIMIT_SIGPENDING is full.
    {
        let proc = proc_arc.lock();
        let mut sa = SigAction::default_action();
        sa.handler = SIG_IGN;
        proc.sigactions.replace((sig36.as_u8() - 1) as usize, sa);
    }
    let si36 = SigInfo {
        signo: sig36.as_i32(),
        errno: 0,
        code: SI_QUEUE,
        pid: 912,
        uid,
        value: 0x333,
        addr: 0,
    };
    assert_eq!(
        send_signal_full_for_test_arc(
            &proc_arc,
            sig36,
            true,
            SignalScope::Process,
            Some(si36),
            true
        ),
        Ok(SignalAction::Ignore)
    );
    assert_eq!(proc_arc.lock().pending_bits() & sig36.bit(), 0);
    assert_eq!(uid_sigpending_count(uid), 3);

    // 8. Drain in lowest-signal-number-first and FIFO-per-signal order; verify quota returns to 0.
    {
        let mut proc = proc_arc.lock();
        let (s, _) = proc
            .take_pending_for_sigwait(sigusr1.bit() | sig34.bit() | sig35.bit())
            .expect("sigusr1 first");
        assert_eq!(s, sigusr1);
        assert_eq!(uid_sigpending_count(uid), 2);

        let (s1, i1) = proc
            .take_pending_for_sigwait(sig34.bit() | sig35.bit())
            .expect("sig34 #1");
        assert_eq!(s1, sig34);
        assert_eq!(i1.code, SI_QUEUE);
        assert_eq!(i1.value, 0x111);
        assert_eq!(uid_sigpending_count(uid), 1);

        let (s2, i2) = proc
            .take_pending_for_sigwait(sig34.bit() | sig35.bit())
            .expect("sig34 #2");
        assert_eq!(s2, sig34);
        assert_eq!(i2.code, SI_KERNEL);
        assert_eq!(uid_sigpending_count(uid), 0);

        let (s3, i3) = proc
            .take_pending_for_sigwait(sig34.bit() | sig35.bit())
            .expect("sig35 fallback");
        assert_eq!(s3, sig35);
        assert_eq!(i3.code, SI_USER);
        assert_eq!(uid_sigpending_count(uid), 0);
    }

    // 9. Verify zombie teardown path (`take_shared_pending` + `rt_sigqueue.clear`) frees quota.
    assert!(send_signal_full_for_test_arc(
        &proc_arc,
        sig34,
        true,
        SignalScope::Process,
        Some(si34),
        true
    )
    .is_ok());
    assert!(send_signal_full_for_test_arc(
        &proc_arc,
        sig35,
        true,
        SignalScope::Thread,
        Some(si35),
        true
    )
    .is_ok());
    assert_eq!(uid_sigpending_count(uid), 2);
    let dropped_shared = {
        let mut proc = proc_arc.lock();
        proc.rt_sigqueue.clear();
        proc.pending_signals.clear_all();
        proc.thread_group.take_shared_pending()
    };
    drop(dropped_shared);
    assert_eq!(uid_sigpending_count(uid), 0);
}

#[cfg(test)]
#[test]
fn signalfd_si_timer_si_mesg_wire_layout_and_batch_efault_fifo_charge_rollback() {
    let sig35 = Signal::from_raw(35).unwrap();
    let timer_si = SigInfo {
        signo: sig35.as_i32(),
        errno: 0,
        code: SI_TIMER,
        pid: 7,
        uid: 3,
        value: 0x1122_3344_5566_7788,
        addr: 0,
    };
    let mut sfd_buf = [0xAAu8; crate::event_fd::SIGNALFD_SIGINFO_SIZE];
    crate::event_fd::encode_signalfd_siginfo(sig35, timer_si, &mut sfd_buf);
    assert_eq!(u32::from_ne_bytes(sfd_buf[0..4].try_into().unwrap()), 35);
    assert_eq!(
        i32::from_ne_bytes(sfd_buf[8..12].try_into().unwrap()),
        SI_TIMER
    );
    assert_eq!(u32::from_ne_bytes(sfd_buf[12..16].try_into().unwrap()), 0);
    assert_eq!(u32::from_ne_bytes(sfd_buf[16..20].try_into().unwrap()), 0);
    assert_eq!(u32::from_ne_bytes(sfd_buf[24..28].try_into().unwrap()), 7);
    assert_eq!(u32::from_ne_bytes(sfd_buf[32..36].try_into().unwrap()), 3);
    assert_eq!(
        i32::from_ne_bytes(sfd_buf[44..48].try_into().unwrap()),
        0x5566_7788u32 as i32
    );
    assert_eq!(
        u64::from_ne_bytes(sfd_buf[48..56].try_into().unwrap()),
        0x1122_3344_5566_7788
    );

    let mq_si = SigInfo {
        signo: sig35.as_i32(),
        errno: 0,
        code: SI_MESGQ,
        pid: 42,
        uid: 1000,
        value: 0xdead_beef_cafe_babe,
        addr: 0,
    };
    crate::event_fd::encode_signalfd_siginfo(sig35, mq_si, &mut sfd_buf);
    assert_eq!(
        i32::from_ne_bytes(sfd_buf[8..12].try_into().unwrap()),
        SI_MESGQ
    );
    assert_eq!(u32::from_ne_bytes(sfd_buf[12..16].try_into().unwrap()), 42);
    assert_eq!(
        u32::from_ne_bytes(sfd_buf[16..20].try_into().unwrap()),
        1000
    );
    assert_eq!(
        u64::from_ne_bytes(sfd_buf[48..56].try_into().unwrap()),
        0xdead_beef_cafe_babe
    );

    // Multi-record EFAULT rollback preserves exact FIFO order and RLIMIT_SIGPENDING quota.
    let uid = 77_003u32;
    assert_eq!(uid_sigpending_count(uid), 0);
    mm::publish_heap_budgets();
    let proc_arc = process::Process::try_new_pcb(
        913,
        1,
        process::ProcessNameSnapshot::from_parts("sfd-rollback", ""),
        10,
    )
    .expect("sfd-rollback pcb");
    {
        let mut proc = proc_arc.lock();
        proc.shared_credentials().hosted_mutate_credentials(|c| {
            c.uid = uid;
            c.euid = uid;
        });
        proc.set_rlimit(
            process::RLIMIT_SIGPENDING,
            process::RLimit {
                rlim_cur: 8,
                rlim_max: 8,
            },
        );
        proc.blocked = sig35.bit();
        for v in [1u64, 2, 3, 4] {
            let si = SigInfo {
                signo: sig35.as_i32(),
                errno: 0,
                code: SI_QUEUE,
                pid: 913,
                uid,
                value: v,
                addr: 0,
            };
            assert!(proc.rt_sigqueue.push_charged(si, uid, 8, false).is_ok());
            proc.pending_signals.set(sig35);
        }
        assert_eq!(uid_sigpending_count(uid), 4);

        let (s1, e1, sh1) = proc.take_pending_entry_for_sigwait(sig35.bit()).unwrap();
        let (s2, e2, sh2) = proc.take_pending_entry_for_sigwait(sig35.bit()).unwrap();
        assert_eq!((s1, e1.info().value, sh1), (sig35, 1, false));
        assert_eq!((s2, e2.info().value, sh2), (sig35, 2, false));
        // Charges remain live while entries are in-flight for copyout.
        assert_eq!(uid_sigpending_count(uid), 4);

        // Reverse rollback to FIFO head restores [1, 2, 3, 4] cleanly.
        proc.requeue_signalfd_rollback_entry(s2, e2, sh2);
        proc.requeue_signalfd_rollback_entry(s1, e1, sh1);
        assert_eq!(uid_sigpending_count(uid), 4);

        for expected in [1u64, 2, 3, 4] {
            let (s, info) = proc.take_pending_for_sigwait(sig35.bit()).unwrap();
            assert_eq!(s, sig35);
            assert_eq!(info.value, expected);
        }
        assert!(proc.take_pending_for_sigwait(sig35.bit()).is_none());
        assert_eq!(uid_sigpending_count(uid), 0);

        // Shared fast-path rollback (`claim_lowest_shared_entry` + `requeue_shared_front`).
        for v in [10u64, 20, 30] {
            let si = SigInfo {
                signo: sig35.as_i32(),
                errno: 0,
                code: SI_QUEUE,
                pid: 913,
                uid,
                value: v,
                addr: 0,
            };
            assert!(proc
                .thread_group
                .queue_shared_info_charged(sig35, Some(si), uid, 8, false, true)
                .is_ok());
        }
        assert_eq!(uid_sigpending_count(uid), 3);
        let (s, e, more) = proc
            .thread_group
            .claim_lowest_shared_entry(sig35.bit())
            .unwrap();
        assert_eq!((s, e.info().value, more), (sig35, 10, true));
        assert_eq!(uid_sigpending_count(uid), 3);
        proc.thread_group.requeue_shared_front(s, e, false);
        assert_eq!(uid_sigpending_count(uid), 3);
        for expected in [10u64, 20, 30] {
            let (s, info) = proc.take_pending_for_sigwait(sig35.bit()).unwrap();
            assert_eq!(s, sig35);
            assert_eq!(info.value, expected);
        }
        assert_eq!(uid_sigpending_count(uid), 0);

        // Mixed private + shared standard SIGUSR1 batch EFAULT rollback restores
        // each instance to its originating queue without dropping either payload.
        let sigusr1 = Signal::SIGUSR1;
        let priv_si = SigInfo::from_sender(sigusr1, SI_TKILL, 913, uid);
        let shared_si = SigInfo::from_sender(sigusr1, SI_USER, 700, uid);
        assert!(proc
            .rt_sigqueue
            .push_charged(priv_si, uid, 8, false)
            .is_ok());
        proc.pending_signals.set(sigusr1);
        assert!(proc
            .thread_group
            .queue_shared_info_charged(sigusr1, Some(shared_si), uid, 8, false, false)
            .is_ok());
        assert_eq!(uid_sigpending_count(uid), 2);
        let (p_sig, p_ent, p_sh) = proc.take_pending_entry_for_sigwait(sigusr1.bit()).unwrap();
        let (g_sig, g_ent, g_sh) = proc.take_pending_entry_for_sigwait(sigusr1.bit()).unwrap();
        assert_eq!((p_sig, p_ent.info().pid, p_sh), (sigusr1, 913, false));
        assert_eq!((g_sig, g_ent.info().pid, g_sh), (sigusr1, 700, true));
        proc.requeue_signalfd_rollback_entry(g_sig, g_ent, g_sh);
        proc.requeue_signalfd_rollback_entry(p_sig, p_ent, p_sh);
        assert_ne!(proc.pending_signals.bits() & sigusr1.bit(), 0);
        assert_ne!(proc.thread_group.shared_pending() & sigusr1.bit(), 0);
        assert_eq!(uid_sigpending_count(uid), 2);
        let (_, r1) = proc.take_pending_for_sigwait(sigusr1.bit()).unwrap();
        let (_, r2) = proc.take_pending_for_sigwait(sigusr1.bit()).unwrap();
        assert_eq!(r1.pid, 913);
        assert_eq!(r2.pid, 700);
        assert_eq!(uid_sigpending_count(uid), 0);
    }
}

#[cfg(test)]
#[test]
fn force_rseq_sigsegv_disposition_resets_handler_ign_and_blocked_to_fatal_sigsegv() {
    let segv_idx = (Signal::SIGSEGV.as_u8() - 1) as usize;
    let pcb = process::Process::try_new_pcb(
        940_001,
        0,
        process::ProcessNameSnapshot::from_parts("rseq_sig", ""),
        120,
    )
    .expect("pcb");

    // 1. Even with an unblocked custom `SIGSEGV` handler installed via
    //    `SignalTable::replace`, fatal rseq termination resets to `SIG_DFL`,
    //    updates SignalTable cached metadata (`has_custom_handler`,
    //    `non_dfl_mask`, `mutated`, `generation`), records `SIGSEGV` on the
    //    thread group, and never queues a shared SIGSEGV (R11-01 / R12-01 / R12-02).
    let gen_before_reset = {
        let mut proc = pcb.lock();
        let mut custom = SigAction::default_action();
        custom.handler = 0x401000;
        proc.sigactions.replace(segv_idx, custom);
        assert!(proc.sigactions.has_custom_handler());
        assert_ne!(proc.sigactions.non_dfl_mask() & Signal::SIGSEGV.bit(), 0);
        assert!(proc.sigactions.was_mutated());
        proc.blocked &= !Signal::SIGSEGV.bit();
        proc.sigactions.generation()
    };
    force_rseq_sigsegv_disposition_with_arc(&pcb);
    {
        let proc = pcb.lock();
        assert_eq!(
            proc.sigactions.get(segv_idx),
            SigAction::default_action(),
            "rseq force_sigsegv must reset custom handler to SIG_DFL"
        );
        assert!(!proc.sigactions.has_custom_handler());
        assert_eq!(proc.sigactions.non_dfl_mask() & Signal::SIGSEGV.bit(), 0);
        assert!(!proc.sigactions.was_mutated());
        assert!(proc.sigactions.generation() > gen_before_reset);
        assert_eq!(proc.blocked & Signal::SIGSEGV.bit(), 0);
        assert!(proc.group_fatal);
        assert_eq!(proc.term_sig, Signal::SIGSEGV.as_u8());
        assert_eq!(
            proc.thread_group.coredump_outcome(),
            (Signal::SIGSEGV.as_u8() as u32, false)
        );
        assert!(proc.pending_kill.load(Ordering::Acquire));
        assert_eq!(
            proc.thread_group.shared_pending() & Signal::SIGSEGV.bit(),
            0
        );
    }

    // 2. Blocked `SIG_IGN` installed via `SignalTable::replace` is likewise
    //    reset to unblocked fatal `SIG_DFL` with coherent SignalTable metadata.
    let gen_before_ign_reset = {
        let mut proc = pcb.lock();
        let mut ign = SigAction::default_action();
        ign.handler = SIG_IGN;
        proc.sigactions.replace(segv_idx, ign);
        assert!(!proc.sigactions.has_custom_handler());
        assert_ne!(proc.sigactions.non_dfl_mask() & Signal::SIGSEGV.bit(), 0);
        assert!(proc.sigactions.was_mutated());
        proc.blocked |= Signal::SIGSEGV.bit();
        proc.group_fatal = false;
        proc.term_sig = 0;
        proc.pending_kill.store(false, Ordering::Release);
        proc.sigactions.generation()
    };
    force_rseq_sigsegv_disposition_with_arc(&pcb);
    {
        let proc = pcb.lock();
        assert_eq!(proc.sigactions.get(segv_idx), SigAction::default_action());
        assert!(!proc.sigactions.has_custom_handler());
        assert_eq!(proc.sigactions.non_dfl_mask() & Signal::SIGSEGV.bit(), 0);
        assert!(!proc.sigactions.was_mutated());
        assert!(proc.sigactions.generation() > gen_before_ign_reset);
        assert_eq!(proc.blocked & Signal::SIGSEGV.bit(), 0);
        assert!(proc.group_fatal);
        assert_eq!(proc.term_sig, Signal::SIGSEGV.as_u8());
        assert!(proc.pending_kill.load(Ordering::Acquire));
    }

    // 3. R12-01 + R12-02: Non-leader thread sharing `thread_group` and
    //    `sigactions` (`CLONE_THREAD | CLONE_SIGHAND`) faults on invalid rseq.
    //    Even when the leader exited normally (`term_sig == 0`, `exit_code == Some(0)`
    //    or numeric `Some(139)` from `request_exit_group_atomic`), `thread_group`
    //    records `SIGSEGV` so the leader's zombie wait event reports
    //    `WIFSIGNALED(SIGSEGV)` rather than `WIFEXITED`, and the shared
    //    `SignalTable` metadata clears cleanly.
    let leader = process::Process::try_new_pcb(
        940_010,
        0,
        process::ProcessNameSnapshot::from_parts("rseq_ldr", ""),
        120,
    )
    .expect("leader pcb");
    let worker = process::Process::try_new_pcb(
        940_011,
        0,
        process::ProcessNameSnapshot::from_parts("rseq_wrk", ""),
        120,
    )
    .expect("worker pcb");
    {
        let mut l = leader.lock();
        let mut custom = SigAction::default_action();
        custom.handler = 0x402000;
        l.sigactions.replace(segv_idx, custom);
        l.exit_code = Some(139);
        l.term_sig = 0;

        let shared_tg = Arc::clone(&l.thread_group);
        let shared_sa = Arc::clone(&l.sigactions);
        drop(l);

        let mut w = worker.lock();
        w.tgid = 940_010;
        w.thread_group = shared_tg;
        w.sigactions = shared_sa;
    }

    force_rseq_sigsegv_disposition_with_arc(&worker);

    {
        let l = leader.lock();
        assert_eq!(
            l.thread_group.coredump_outcome(),
            (Signal::SIGSEGV.as_u8() as u32, false),
            "non-leader rseq fault must publish SIGSEGV to shared ThreadGroup"
        );
        assert_eq!(
            crate::syscall::zombie_wait_event_wstatus_for_test(&l),
            Signal::SIGSEGV.as_i32(),
            "leader wait event must report WIFSIGNALED(SIGSEGV), not WIFEXITED(139)"
        );
        assert_eq!(l.sigactions.get(segv_idx), SigAction::default_action());
        assert!(!l.sigactions.has_custom_handler());
        assert_eq!(l.sigactions.non_dfl_mask() & Signal::SIGSEGV.bit(), 0);
        assert!(!l.sigactions.was_mutated());
    }
}

/// Regression test for #448 (`kc-signal-ptrace-10`): synthesized `si_uid` must
/// translate sender's host real UID into the receiver's user namespace (using
/// `OVERFLOW_UID` when unmapped) and return `CredentialBusy` instead of
/// fabricating `si_uid = 0` under sender credential write contention.
#[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
#[test]
fn si_uid_translates_across_user_namespaces_and_rejects_cred_contention() {
    let _cpu_ctx = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let root_ns = crate::user_namespace::ROOT_USER_NAMESPACE.clone();
    let child_ns = crate::user_namespace::UserNamespace::new_child(Arc::clone(&root_ns))
        .expect("child user_ns");
    child_ns
        .set_uid_map_from_parent(
            alloc::vec![crate::user_namespace::UidGidMapping {
                ns_id: 0,
                host_id: 1000,
                count: 1,
            }],
            &root_ns,
            0,
            true,
            true,
        )
        .expect("set uid_map");

    // Host UID 1000 maps to 0 inside child_ns; host UID 2000 is unmapped -> overflowuid.
    assert_eq!(translate_sender_uid_for_target(Some(1000), &child_ns), 0);
    assert_eq!(
        translate_sender_uid_for_target(Some(2000), &child_ns),
        process::OVERFLOW_UID
    );
    assert_eq!(
        translate_sender_uid_for_target(None, &root_ns),
        process::OVERFLOW_UID
    );

    let sender = process::Process::try_new_pcb(
        9981,
        1,
        process::ProcessNameSnapshot::from_parts("sig-sender", ""),
        120,
    )
    .expect("sender pcb");
    let target = process::Process::try_new_pcb(
        9982,
        1,
        process::ProcessNameSnapshot::from_parts("sig-target", ""),
        120,
    )
    .expect("target pcb");

    let (sender_pid, target_pid, sender_creds, target_creds) = {
        let mut table = process::PROCESS_TABLE.lock();
        if table.is_empty() {
            table.try_push(None).expect("reserve pid 0 slot");
        }
        let s_pid = table.len();
        table
            .try_push(Some(Arc::clone(&sender)))
            .expect("push sender");
        let t_pid = table.len();
        table
            .try_push(Some(Arc::clone(&target)))
            .expect("push target");
        let sc = {
            let mut s = sender.lock();
            s.pid = s_pid;
            s.tgid = s_pid;
            s.state = ProcessState::Ready;
            s.user_ns = Arc::clone(&child_ns);
            s.shared_credentials()
        };
        let tc = {
            let mut t = target.lock();
            t.pid = t_pid;
            t.tgid = t_pid;
            t.state = ProcessState::Ready;
            t.user_ns = Arc::clone(&root_ns);
            t.blocked = Signal::SIGUSR1.bit();
            t.shared_credentials()
        };
        (s_pid, t_pid, sc, tc)
    };
    // Sender is UID 0 inside `child_ns` (which maps to host UID 1000).
    sender_creds
        .mutate(|c| {
            c.uid = 0;
            c.euid = 0;
            c.suid = 0;
            c.fsuid = 0;
            Ok(process::CredentialMutation::Changed(()))
        })
        .expect("sender creds");
    // Target is host UID 1000 in `root_ns` (so sender's host UID 1000 has DAC permission).
    target_creds
        .mutate(|c| {
            c.uid = 1000;
            c.euid = 1000;
            c.suid = 1000;
            c.fsuid = 1000;
            Ok(process::CredentialMutation::Changed(()))
        })
        .expect("target creds");

    struct Cleanup(usize, usize);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            process::set_current_pid(None);
            let mut table = process::PROCESS_TABLE.lock();
            if let Some(s) = table.get_mut(self.0) {
                *s = None;
            }
            if let Some(s) = table.get_mut(self.1) {
                *s = None;
            }
        }
    }
    let _cleanup = Cleanup(sender_pid, target_pid);
    process::set_current_pid(Some(sender_pid));

    // Cross-namespace delivery: target in root_ns must observe si_uid == 1000, not 0.
    let _ = send_signal(target_pid, Signal::SIGUSR1).expect("send SIGUSR1");
    let entry = target
        .lock()
        .thread_group
        .claim_shared_entry(Signal::SIGUSR1)
        .flatten()
        .expect("queued siginfo");
    assert_eq!(
        entry.info.uid, 1000,
        "si_uid must be translated to target user_ns"
    );

    // Under sender credential writer contention, delivery must return CredentialBusy
    // (EAGAIN) rather than fabricating si_uid == 0.
    sender_creds
        .mutate(|_| {
            assert_eq!(
                send_signal(target_pid, Signal::SIGUSR2),
                Err(SignalError::CredentialBusy)
            );
            Ok(process::CredentialMutation::Unchanged(()))
        })
        .expect("credential contention probe");
}

/// Regression test for PR #502: a pre-Zombie PCB with `teardown_claimed == true`
/// (still in `ProcessState::Blocked` or `Running`) must be rejected by
/// `send_signal_inner_with_arc` with `NoSuchProcess` and skipped by
/// `find_live_tid_for_tgid` and `find_live_tid_for_mm_root`.
#[cfg(test)]
#[test]
fn teardown_claimed_pre_zombie_blocks_signals_and_live_tid_lookup() {
    use alloc::sync::Arc;
    use core::sync::atomic::Ordering;

    let _cpu_lock = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let [leader_pid, worker_pid] = process::reserve_test_pids::<2>();
    let mm_root = 0x5020_0000usize;
    let leader = process::Process::try_new_pcb(
        leader_pid,
        1,
        process::ProcessNameSnapshot::from_parts("td-leader", ""),
        120,
    )
    .expect("leader pcb");
    let worker = process::Process::try_new_pcb(
        worker_pid,
        1,
        process::ProcessNameSnapshot::from_parts("td-worker", ""),
        120,
    )
    .expect("worker pcb");
    {
        let mut l = leader.lock();
        l.pid = leader_pid;
        l.tgid = leader_pid;
        l.state = process::ProcessState::Blocked;
        l.memory_space = mm_root;
        let group = Arc::clone(&l.thread_group);
        drop(l);
        let mut w = worker.lock();
        w.pid = worker_pid;
        w.tgid = leader_pid;
        w.thread_group = group;
        w.state = process::ProcessState::Running;
        w.memory_space = mm_root;
    }
    {
        let mut table = process::PROCESS_TABLE.lock();
        let prev_l = table[leader_pid].replace(Arc::clone(&leader));
        let prev_w = table[worker_pid].replace(Arc::clone(&worker));
        drop(prev_l);
        drop(prev_w);
    }
    struct Cleanup {
        leader_pid: ProcessId,
        worker_pid: ProcessId,
        leader: ProcessArc,
        worker: ProcessArc,
    }
    impl Drop for Cleanup {
        fn drop(&mut self) {
            process::remove_process_for_test(self.leader_pid, &self.leader);
            process::remove_process_for_test(self.worker_pid, &self.worker);
        }
    }
    let _cleanup = Cleanup {
        leader_pid,
        worker_pid,
        leader: Arc::clone(&leader),
        worker: Arc::clone(&worker),
    };

    // Before teardown is claimed, both lookups return the live leader.
    assert_eq!(
        process::find_live_tid_for_tgid(leader_pid),
        Some(leader_pid)
    );
    assert_eq!(
        process::find_live_tid_for_mm_root(leader_pid, mm_root as u64),
        Some(leader_pid)
    );

    // Mark leader pre-Zombie `teardown_claimed = true` while keeping state `Blocked`.
    leader
        .lock()
        .teardown_claimed
        .store(true, Ordering::Release);
    assert_eq!(leader.lock().state, process::ProcessState::Blocked);

    assert_eq!(
        send_signal_inner_with_arc(
            leader_pid,
            Arc::clone(&leader),
            Signal::SIGUSR1,
            false,
            false,
            SignalScope::Thread,
            None,
            false,
            None,
            None,
            true,
        ),
        Err(SignalError::NoSuchProcess),
        "pre-Zombie teardown_claimed PCB must reject signal delivery with NoSuchProcess"
    );
    assert_eq!(
        process::find_live_tid_for_tgid(leader_pid),
        Some(worker_pid),
        "find_live_tid_for_tgid must skip pre-Zombie teardown_claimed leader"
    );
    assert_eq!(
        process::find_live_tid_for_mm_root(leader_pid, mm_root as u64),
        Some(worker_pid),
        "find_live_tid_for_mm_root must skip pre-Zombie teardown_claimed leader"
    );

    // Once worker also claims teardown (still Running), both lookups return None.
    worker
        .lock()
        .teardown_claimed
        .store(true, Ordering::Release);
    assert_eq!(worker.lock().state, process::ProcessState::Running);
    assert_eq!(process::find_live_tid_for_tgid(leader_pid), None);
    assert_eq!(
        process::find_live_tid_for_mm_root(leader_pid, mm_root as u64),
        None
    );
}

/// Regression test for PR #511: `TtyAttachPin::Console` and `TtyAttachPin::Pty`
/// must reject stale pre-hangup `SIGTSTP` after hangup + same-session reattach
/// (new attachment epoch) while delivering `SIGTSTP` carrying the current epoch.
#[cfg(test)]
#[test]
fn tty_attach_pin_rejects_stale_sigtstp_after_hangup_and_same_session_reattach() {
    use alloc::sync::Arc;

    let _cpu_lock = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let [pid] = process::reserve_test_pids::<1>();
    let pcb = process::Process::try_new_pcb(
        pid,
        1,
        process::ProcessNameSnapshot::from_parts("tty-pin", ""),
        120,
    )
    .expect("tty-pin pcb");
    let (job, tg_id) = {
        let mut p = pcb.lock();
        p.pid = pid;
        p.tgid = pid;
        p.state = process::ProcessState::Running;
        p.blocked |= Signal::SIGTSTP.bit();
        (p.thread_group.job(), p.thread_group.id())
    };
    {
        let mut table = process::PROCESS_TABLE.lock();
        let prev = table[pid].replace(Arc::clone(&pcb));
        drop(prev);
    }
    struct Cleanup {
        pid: ProcessId,
        pcb: ProcessArc,
        job: process::JobGroup,
    }
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = process::console_tty_release_session_for_hangup(self.job);
            process::remove_process_for_test(self.pid, &self.pcb);
        }
    }
    let _cleanup = Cleanup {
        pid,
        pcb: Arc::clone(&pcb),
        job,
    };

    // 1. Console TTY: attach -> capture epoch1 -> hangup -> same-session reattach -> epoch2.
    process::console_tty_attach(job, true, true).expect("console attach 1");
    let console_epoch1 = process::console_tty_attach_epoch();
    assert_ne!(console_epoch1, 0);
    let _ = process::console_tty_release_session_for_hangup(job);
    process::console_tty_attach(job, true, true).expect("console reattach 2");
    let console_epoch2 = process::console_tty_attach_epoch();
    assert_ne!(console_epoch2, 0);
    assert_ne!(console_epoch2, console_epoch1);

    assert_eq!(
        send_tty_signal_deferred_pinned(
            pid,
            Signal::SIGTSTP,
            tg_id,
            job,
            Some(TtyAttachPin::Console(console_epoch1)),
        ),
        Err(SignalError::NoSuchProcess),
        "stale pre-hangup console attach epoch must reject SIGTSTP"
    );
    assert_eq!(pcb.lock().pending_bits() & Signal::SIGTSTP.bit(), 0);

    assert!(
        send_tty_signal_deferred_pinned(
            pid,
            Signal::SIGTSTP,
            tg_id,
            job,
            Some(TtyAttachPin::Console(console_epoch2)),
        )
        .is_ok(),
        "current console attach epoch must allow SIGTSTP"
    );
    assert_ne!(pcb.lock().pending_bits() & Signal::SIGTSTP.bit(), 0);

    // Clear pending SIGTSTP before PTY leg.
    {
        let mut p = pcb.lock();
        p.pending_signals.clear(Signal::SIGTSTP);
        p.thread_group.discard_shared_signal(Signal::SIGTSTP);
    }
    assert_eq!(pcb.lock().pending_bits() & Signal::SIGTSTP.bit(), 0);

    // 2. PTY: attach -> capture pty_epoch1 -> detach -> same-session reattach -> pty_epoch2.
    let master = crate::pty::allocate_pty(0, 0).expect("allocate pty");
    let pty_idx = master.index() as usize;
    let pair = crate::pty::get_pty_by_generation(master.generation()).expect("pty pair");
    let ep = master.endpoint_ref();
    pair.attach_session(ep, job, true, true)
        .expect("pty attach 1");
    let pty_epoch1 = crate::pty::pty_session_attach_epoch(pty_idx);
    assert_ne!(pty_epoch1, 0);
    let _ = pair.detach_session(ep, job);
    pair.attach_session(ep, job, true, true)
        .expect("pty reattach 2");
    let pty_epoch2 = crate::pty::pty_session_attach_epoch(pty_idx);
    assert_ne!(pty_epoch2, 0);
    assert_ne!(pty_epoch2, pty_epoch1);

    assert_eq!(
        send_tty_signal_deferred_pinned(
            pid,
            Signal::SIGTSTP,
            tg_id,
            job,
            Some(TtyAttachPin::Pty {
                index: pty_idx,
                epoch: pty_epoch1,
            }),
        ),
        Err(SignalError::NoSuchProcess),
        "stale pre-detach PTY attach epoch must reject SIGTSTP"
    );
    assert_eq!(pcb.lock().pending_bits() & Signal::SIGTSTP.bit(), 0);

    assert!(
        send_tty_signal_deferred_pinned(
            pid,
            Signal::SIGTSTP,
            tg_id,
            job,
            Some(TtyAttachPin::Pty {
                index: pty_idx,
                epoch: pty_epoch2,
            }),
        )
        .is_ok(),
        "current PTY attach epoch must allow SIGTSTP"
    );
    assert_ne!(pcb.lock().pending_bits() & Signal::SIGTSTP.bit(), 0);

    let _ = pair.detach_session(ep, job);
    drop(pair);
    drop(master);
}

#[cfg(all(test, feature = "host_harness"))]
#[test]
fn sigstop_kicks_running_target_and_group_sibling_after_unlock() {
    extern crate std;
    std::thread_local! {
        static KICKED: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
    }
    let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    process::register_cpuset_kick_cpus(|mask| KICKED.with(|seen| seen.set(seen.get() | mask)));
    let ids = process::reserve_test_pids::<3>();
    let tasks = ids.map(|pid| {
        process::Process::try_new_pcb(
            pid,
            0,
            process::ProcessNameSnapshot::from_parts("stop", ""),
            120,
        )
        .expect("stop PCB")
    });
    let group = Arc::clone(&tasks[0].lock().thread_group);
    for (i, task) in tasks.iter().enumerate() {
        {
            let mut p = task.lock();
            p.tgid = ids[0];
            p.thread_group = Arc::clone(&group);
            p.last_cpu = (i + 1) as u8;
            p.on_cpu.store(i < 2, Ordering::Release);
            p.state = if i < 2 {
                ProcessState::Running
            } else {
                ProcessState::Blocked
            };
        }
        process::insert_process_for_test(ids[i], Arc::clone(task));
        if i > 0 {
            let _table = process::PROCESS_TABLE.lock();
            group.join_member_locked(ids[i]);
        }
    }
    let result = send_signal_kernel_thread(ids[0], Signal::SIGSTOP);
    for (pid, task) in ids.into_iter().zip(&tasks) {
        process::remove_process_for_test(pid, task);
    }
    assert_eq!(result, Ok(SignalAction::Stop));
    assert!(tasks.iter().all(|task| task.lock().is_sched_stopped()));
    assert_eq!(tasks[2].lock().state, ProcessState::Blocked);
    assert_eq!(KICKED.with(|seen| seen.get()), 0b110);
    assert!(crate::scheduler_hook::take_mandatory_desched_for_test(1));
    assert!(crate::scheduler_hook::take_mandatory_desched_for_test(2));
    assert!(!crate::scheduler_hook::take_mandatory_desched_for_test(3));
}

#[cfg(test)]
#[test]
fn sigcont_bypasses_ptrace_signal_delivery_stop_for_seized_stopped_states() {
    mm::publish_heap_budgets();

    let make_traced =
        |pid: ProcessId, seized: bool, stopped: bool, in_group_stop: bool, listening: bool| {
            let task = process::Process::try_new_pcb(
                pid,
                1,
                process::ProcessNameSnapshot::from_parts("seized-sigcont", ""),
                120,
            )
            .expect("test pcb");
            {
                let mut p = task.lock();
                p.state = if stopped || listening {
                    ProcessState::Stopped
                } else {
                    ProcessState::Running
                };
                p.tracer_pid = Some(999);
                p.ptrace_seized = seized;
                p.stopped = stopped;
                p.ptrace_in_group_stop = in_group_stop;
                p.ptrace_listening = listening;
            }
            task
        };

    let pids @ [p1, p2, p3, p4, p5, p6] = process::reserve_test_pids::<6>();
    struct PlaceholderGuard([ProcessId; 6]);
    impl Drop for PlaceholderGuard {
        fn drop(&mut self) {
            let mut table = process::PROCESS_TABLE.lock();
            for pid in self.0 {
                if let Some(slot) = table.get_mut(pid) {
                    *slot = None;
                }
            }
        }
    }
    let _guard = PlaceholderGuard(pids);

    // 1. Seized + ptrace_listening -> SIGCONT bypasses ptrace signal-delivery-stop.
    let t_listen = make_traced(p1, true, false, false, true);
    send_signal_full_for_test_arc(
        &t_listen,
        Signal::SIGCONT,
        true,
        SignalScope::Thread,
        None,
        true,
    )
    .expect("send SIGCONT to listening seized tracee");
    {
        let p = t_listen.lock();
        assert_eq!(
            p.pending_bits() & Signal::SIGCONT.bit(),
            0,
            "SIGCONT must bypass ptrace signal-delivery-stop when seized & ptrace_listening"
        );
        assert!(!p.ptrace_listening);
    }

    // 2. Seized + ptrace_in_group_stop -> SIGCONT bypasses ptrace signal-delivery-stop.
    let t_grp = make_traced(p2, true, false, true, false);
    send_signal_full_for_test_arc(
        &t_grp,
        Signal::SIGCONT,
        true,
        SignalScope::Thread,
        None,
        true,
    )
    .expect("send SIGCONT to group-stopped seized tracee");
    assert_eq!(
        t_grp.lock().pending_bits() & Signal::SIGCONT.bit(),
        0,
        "SIGCONT must bypass ptrace signal-delivery-stop when seized & ptrace_in_group_stop"
    );

    // 3. Seized + stopped -> SIGCONT bypasses ptrace signal-delivery-stop and clears stopped.
    let t_stopped = make_traced(p3, true, true, false, false);
    send_signal_full_for_test_arc(
        &t_stopped,
        Signal::SIGCONT,
        true,
        SignalScope::Thread,
        None,
        true,
    )
    .expect("send SIGCONT to stopped seized tracee");
    {
        let p = t_stopped.lock();
        assert_eq!(
            p.pending_bits() & Signal::SIGCONT.bit(),
            0,
            "SIGCONT must bypass ptrace signal-delivery-stop when seized & stopped"
        );
        assert!(!p.stopped);
    }

    // 4. Non-seized (PTRACE_ATTACH) + stopped -> SIGCONT still enters ptrace signal-delivery-stop.
    let t_attach = make_traced(p4, false, true, false, false);
    send_signal_full_for_test_arc(
        &t_attach,
        Signal::SIGCONT,
        true,
        SignalScope::Thread,
        None,
        true,
    )
    .expect("send SIGCONT to non-seized tracee");
    assert_ne!(
        t_attach.lock().pending_bits() & Signal::SIGCONT.bit(),
        0,
        "non-seized PTRACE_ATTACH tracee must still queue SIGCONT for ptrace signal-delivery-stop"
    );

    // 5. Seized + ptrace_in_group_stop + non-SIGCONT signal (SIGUSR1) -> still enters
    //    ptrace signal-delivery-stop rather than executing default termination.
    let t_non_cont = make_traced(p5, true, false, true, false);
    send_signal_full_for_test_arc(
        &t_non_cont,
        Signal::SIGUSR1,
        true,
        SignalScope::Thread,
        None,
        true,
    )
    .expect("send SIGUSR1 to group-stopped seized tracee");
    {
        let p = t_non_cont.lock();
        assert_ne!(
            p.pending_bits() & Signal::SIGUSR1.bit(),
            0,
            "non-SIGCONT signal must still enter ptrace signal-delivery-stop"
        );
        assert_eq!(p.term_sig, 0);
        assert!(!matches!(
            p.state,
            ProcessState::Zombie | ProcessState::Terminated
        ));
    }

    // 6. Seized + running (not stopped/group-stop/listening) -> SIGCONT still enters
    //    ptrace signal-delivery-stop.
    let t_running = make_traced(p6, true, false, false, false);
    send_signal_full_for_test_arc(
        &t_running,
        Signal::SIGCONT,
        true,
        SignalScope::Thread,
        None,
        true,
    )
    .expect("send SIGCONT to running seized tracee");
    assert_ne!(
        t_running.lock().pending_bits() & Signal::SIGCONT.bit(),
        0,
        "running seized tracee must still queue SIGCONT for ptrace signal-delivery-stop"
    );
}

/// Get signal name for debugging
pub fn signal_name(signal: Signal) -> &'static str {
    match signal.as_u8() {
        1 => "SIGHUP",
        2 => "SIGINT",
        3 => "SIGQUIT",
        4 => "SIGILL",
        5 => "SIGTRAP",
        6 => "SIGABRT",
        7 => "SIGBUS",
        8 => "SIGFPE",
        9 => "SIGKILL",
        10 => "SIGUSR1",
        11 => "SIGSEGV",
        12 => "SIGUSR2",
        13 => "SIGPIPE",
        14 => "SIGALRM",
        15 => "SIGTERM",
        17 => "SIGCHLD",
        18 => "SIGCONT",
        19 => "SIGSTOP",
        20 => "SIGTSTP",
        21 => "SIGTTIN",
        22 => "SIGTTOU",
        23 => "SIGURG",
        25 => "SIGXFSZ",
        26 => "SIGVTALRM",
        27 => "SIGPROF",
        28 => "SIGWINCH",
        31 => "SIGSYS",
        _ => "SIG???",
    }
}
