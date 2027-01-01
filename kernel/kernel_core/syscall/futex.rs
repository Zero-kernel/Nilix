//! Syscall family module: `futex` (split from monolithic `syscall.rs`, N2.0a).

use super::*;

// ============================================================================
// Futex 系统调用
// ============================================================================

/// futex parity: one decoded futex request, handed whole to the IPC
/// futex implementation through [`FutexCallback`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FutexRequest {
    /// FUTEX_WAIT / FUTEX_WAIT_BITSET: sleep while `*uaddr == expected`.
    /// `current` is the word read at syscall entry (the fast mismatch path);
    /// the IPC side reads it again under the bucket lock before queueing.
    /// `bitset` is FUTEX_BITSET_MATCH_ANY for plain FUTEX_WAIT, never 0.
    Wait {
        expected: u32,
        current: u32,
        timeout_ns: Option<u64>,
        bitset: u32,
    },
    /// FUTEX_WAKE / FUTEX_WAKE_BITSET: wake up to `count` waiters whose
    /// bitset intersects `bitset` (MATCH_ANY for plain FUTEX_WAKE).
    Wake { count: u32, bitset: u32 },
    /// FUTEX_REQUEUE / FUTEX_CMP_REQUEUE: wake up to `nr_wake` waiters of
    /// `uaddr`, then move up to `nr_requeue` more onto `uaddr2`, where they
    /// keep sleeping. `compare` carries CMP_REQUEUE's `val3`.
    Requeue {
        nr_wake: u32,
        nr_requeue: u32,
        uaddr2: usize,
        uaddr2_private: bool,
        compare: Option<u32>,
    },
    /// FUTEX_WAKE_OP: apply `op` atomically to `*uaddr2`, wake up to
    /// `nr_wake` waiters of `uaddr`, and, when the old value satisfies the
    /// comparison, up to `nr_wake2` waiters of `uaddr2`.
    WakeOp {
        nr_wake: u32,
        nr_wake2: u32,
        uaddr2: usize,
        op: FutexWakeOp,
    },
    /// FUTEX_LOCK_PI / FUTEX_LOCK_PI2 (`trylock` false) and
    /// FUTEX_TRYLOCK_PI (`trylock` true) under the Linux PI user-word
    /// protocol. `timeout_ns` is the time left until the caller's absolute
    /// deadline (FUTEX_TRYLOCK_PI has none).
    LockPi {
        timeout_ns: Option<u64>,
        trylock: bool,
    },
    /// FUTEX_UNLOCK_PI.
    UnlockPi,
    /// FUTEX_WAIT_REQUEUE_PI: wait on the non-PI `uaddr` while it holds
    /// `expected` until FUTEX_CMP_REQUEUE_PI hands over or requeues onto the
    /// PI futex `uaddr2`. `current` is the word read at syscall entry;
    /// `timeout_ns` is the time left until the absolute deadline.
    WaitRequeuePi {
        expected: u32,
        current: u32,
        timeout_ns: Option<u64>,
        uaddr2: usize,
    },
    /// FUTEX_CMP_REQUEUE_PI (one waiter woken as the owner at most): with
    /// `*uaddr == expected`, move up to `nr_requeue` FUTEX_WAIT_REQUEUE_PI
    /// waiters onto the PI futex `uaddr2`.
    CmpRequeuePi {
        nr_requeue: u32,
        uaddr2: usize,
        expected: u32,
    },
    /// `futex_waitv(449)` — simultaneously register on `entries[..len]`
    /// `(uaddr, expected, private)` before sleeping and return the index of
    /// the woken waiter.
    WaitV {
        entries: *const (usize, u32, bool),
        len: usize,
        timeout_ns: Option<u64>,
    },
}

/// The arithmetic half of a FUTEX_WAKE_OP word: `*uaddr2 = old OP oparg`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FutexWakeOpKind {
    Set,
    Add,
    Or,
    AndNot,
    Xor,
}

/// The comparison half of a FUTEX_WAKE_OP word: `old CMP cmparg`, signed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FutexWakeOpCmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// A decoded FUTEX_WAKE_OP operation word, Linux `FUTEX_OP(op, oparg, cmp,
/// cmparg)`: bits 28-30 select the operation, bit 31 is
/// FUTEX_OP_OPARG_SHIFT, bits 24-27 select the comparison, and bits 12-23
/// (`oparg`) and 0-11 (`cmparg`) are 12-bit two's-complement operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FutexWakeOp {
    kind: FutexWakeOpKind,
    /// The operand after FUTEX_OP_OPARG_SHIFT has been applied.
    oparg: u32,
    cmp: FutexWakeOpCmp,
    cmparg: i32,
}

/// Sign-extend a 12-bit two's-complement field.
pub(super) const fn sign_extend_12(field: u32) -> i32 {
    ((field << 20) as i32) >> 20
}

impl FutexWakeOp {
    /// Decode an operation word. An unknown operation or comparison is
    /// `ENOSYS`, as on Linux; unlike Linux, an unknown comparison is refused
    /// before the word is modified (Linux applies the operation first). An
    /// out-of-range shift is masked to 0..=31, as Linux does.
    pub fn decode(encoded: u32) -> Result<Self, SyscallError> {
        const FUTEX_OP_OPARG_SHIFT: u32 = 8;
        let kind = match (encoded >> 28) & 0x7 {
            0 => FutexWakeOpKind::Set,
            1 => FutexWakeOpKind::Add,
            2 => FutexWakeOpKind::Or,
            3 => FutexWakeOpKind::AndNot,
            4 => FutexWakeOpKind::Xor,
            _ => return Err(SyscallError::ENOSYS),
        };
        let cmp = match (encoded >> 24) & 0xf {
            0 => FutexWakeOpCmp::Eq,
            1 => FutexWakeOpCmp::Ne,
            2 => FutexWakeOpCmp::Lt,
            3 => FutexWakeOpCmp::Le,
            4 => FutexWakeOpCmp::Gt,
            5 => FutexWakeOpCmp::Ge,
            _ => return Err(SyscallError::ENOSYS),
        };
        let oparg = sign_extend_12((encoded >> 12) & 0xfff);
        let cmparg = sign_extend_12(encoded & 0xfff);
        let oparg = if (encoded >> 28) & FUTEX_OP_OPARG_SHIFT != 0 {
            1u32 << ((oparg as u32) & 31)
        } else {
            oparg as u32
        };
        Ok(Self {
            kind,
            oparg,
            cmp,
            cmparg,
        })
    }

    /// The new value of the word given its old value (two's-complement
    /// wrapping, as the Linux `int` arithmetic on x86).
    pub fn apply(self, old: u32) -> u32 {
        match self.kind {
            FutexWakeOpKind::Set => self.oparg,
            FutexWakeOpKind::Add => old.wrapping_add(self.oparg),
            FutexWakeOpKind::Or => old | self.oparg,
            FutexWakeOpKind::AndNot => old & !self.oparg,
            FutexWakeOpKind::Xor => old ^ self.oparg,
        }
    }

    /// Whether the old value selects the second wake (signed comparison).
    pub fn compare(self, old: u32) -> bool {
        let old = old as i32;
        match self.cmp {
            FutexWakeOpCmp::Eq => old == self.cmparg,
            FutexWakeOpCmp::Ne => old != self.cmparg,
            FutexWakeOpCmp::Lt => old < self.cmparg,
            FutexWakeOpCmp::Le => old <= self.cmparg,
            FutexWakeOpCmp::Gt => old > self.cmparg,
            FutexWakeOpCmp::Ge => old >= self.cmparg,
        }
    }
}

/// A decoded Linux futex request (op word level).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LinuxFutexOp {
    /// FUTEX_WAIT (bitset MATCH_ANY) or FUTEX_WAIT_BITSET; `timeout` is
    /// `None` for a NULL timeout pointer.
    Wait {
        timeout: Option<FutexTimeoutKind>,
        bitset: u32,
    },
    /// FUTEX_WAKE (bitset MATCH_ANY) or FUTEX_WAKE_BITSET.
    Wake {
        bitset: u32,
    },
    /// FUTEX_REQUEUE, or FUTEX_CMP_REQUEUE when `compare` is set.
    Requeue {
        nr_requeue: u32,
        compare: bool,
    },
    /// FUTEX_WAKE_OP; the second wake count travels in the timeout slot.
    WakeOp {
        nr_wake2: u32,
        op: FutexWakeOp,
    },
    /// FUTEX_LOCK_PI / FUTEX_LOCK_PI2 (absolute timeout, `None` for NULL).
    LockPi {
        timeout: Option<FutexTimeoutKind>,
    },
    TryLockPi,
    UnlockPi,
    /// FUTEX_WAIT_REQUEUE_PI (absolute timeout, `None` for NULL).
    WaitRequeuePi {
        timeout: Option<FutexTimeoutKind>,
    },
    /// FUTEX_CMP_REQUEUE_PI; the requeue count travels in the timeout slot.
    CmpRequeuePi {
        nr_requeue: u32,
    },
}

/// FUTEX_WAIT takes a relative timeout; FUTEX_WAIT_BITSET, the PI locks and
/// FUTEX_WAIT_REQUEUE_PI an absolute one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FutexTimeoutKind {
    Relative,
    Absolute,
}

pub(super) const FUTEX_BITSET_MATCH_ANY: u32 = u32::MAX;

/// Decode a Linux futex `op` word and its operation-specific arguments.
///
/// Futexes are private to the address space (the IPC side keys them by the
/// task's `MmState`), so FUTEX_PRIVATE_FLAG changes nothing. As on Linux,
/// FUTEX_CLOCK_REALTIME is accepted with FUTEX_WAIT_BITSET,
/// FUTEX_WAIT_REQUEUE_PI and FUTEX_LOCK_PI2 (`ENOSYS` otherwise, including
/// FUTEX_LOCK_PI, whose deadline is always CLOCK_REALTIME); both clocks read
/// the millisecond tick that `sys_clock_gettime` reports. Bitset operations
/// take any non-zero mask; an empty mask could never match and is `EINVAL`.
/// PI parity: the PI operations follow the Linux user-word protocol.
/// FUTEX_CMP_REQUEUE_PI requires `nr_wake == 1` and non-negative counts
/// (`EINVAL`). Only FUTEX_FD (2) and unknown commands are `ENOSYS`.
pub(super) fn decode_linux_futex_op(
    op: i32,
    val: u32,
    timeout_arg: usize,
    val3: u32,
) -> Result<LinuxFutexOp, SyscallError> {
    const LINUX_FUTEX_WAIT: i32 = 0;
    const LINUX_FUTEX_WAKE: i32 = 1;
    const LINUX_FUTEX_REQUEUE: i32 = 3;
    const LINUX_FUTEX_CMP_REQUEUE: i32 = 4;
    const LINUX_FUTEX_WAKE_OP: i32 = 5;
    const LINUX_FUTEX_LOCK_PI: i32 = 6;
    const LINUX_FUTEX_UNLOCK_PI: i32 = 7;
    const LINUX_FUTEX_TRYLOCK_PI: i32 = 8;
    const LINUX_FUTEX_WAIT_BITSET: i32 = 9;
    const LINUX_FUTEX_WAKE_BITSET: i32 = 10;
    const LINUX_FUTEX_WAIT_REQUEUE_PI: i32 = 11;
    const LINUX_FUTEX_CMP_REQUEUE_PI: i32 = 12;
    const LINUX_FUTEX_LOCK_PI2: i32 = 13;
    const FUTEX_PRIVATE_FLAG: i32 = 128;
    const FUTEX_CLOCK_REALTIME: i32 = 256;

    let cmd = op & !(FUTEX_PRIVATE_FLAG | FUTEX_CLOCK_REALTIME);
    if op & FUTEX_CLOCK_REALTIME != 0
        && !matches!(
            cmd,
            LINUX_FUTEX_WAIT_BITSET | LINUX_FUTEX_WAIT_REQUEUE_PI | LINUX_FUTEX_LOCK_PI2
        )
    {
        return Err(SyscallError::ENOSYS);
    }
    let timeout = |kind| (timeout_arg != 0).then_some(kind);
    let bitset = || match val3 {
        0 => Err(SyscallError::EINVAL),
        mask => Ok(mask),
    };
    match cmd {
        LINUX_FUTEX_WAIT => Ok(LinuxFutexOp::Wait {
            timeout: timeout(FutexTimeoutKind::Relative),
            bitset: FUTEX_BITSET_MATCH_ANY,
        }),
        LINUX_FUTEX_WAKE => Ok(LinuxFutexOp::Wake {
            bitset: FUTEX_BITSET_MATCH_ANY,
        }),
        LINUX_FUTEX_REQUEUE | LINUX_FUTEX_CMP_REQUEUE => {
            // Linux reads both counts as ints; the requeue count travels in
            // the low 32 bits of the timeout argument.
            let nr_requeue = timeout_arg as u32;
            if (val as i32) < 0 || (nr_requeue as i32) < 0 {
                return Err(SyscallError::EINVAL);
            }
            Ok(LinuxFutexOp::Requeue {
                nr_requeue,
                compare: cmd == LINUX_FUTEX_CMP_REQUEUE,
            })
        }
        // Linux validates neither wake count of FUTEX_WAKE_OP.
        LINUX_FUTEX_WAKE_OP => Ok(LinuxFutexOp::WakeOp {
            nr_wake2: timeout_arg as u32,
            op: FutexWakeOp::decode(val3)?,
        }),
        LINUX_FUTEX_LOCK_PI | LINUX_FUTEX_LOCK_PI2 => Ok(LinuxFutexOp::LockPi {
            timeout: timeout(FutexTimeoutKind::Absolute),
        }),
        LINUX_FUTEX_TRYLOCK_PI => Ok(LinuxFutexOp::TryLockPi),
        LINUX_FUTEX_UNLOCK_PI => Ok(LinuxFutexOp::UnlockPi),
        LINUX_FUTEX_WAIT_REQUEUE_PI => Ok(LinuxFutexOp::WaitRequeuePi {
            timeout: timeout(FutexTimeoutKind::Absolute),
        }),
        LINUX_FUTEX_CMP_REQUEUE_PI => {
            // As FUTEX_CMP_REQUEUE, and Linux wakes exactly one waiter here.
            let nr_requeue = timeout_arg as u32;
            if (val as i32) < 0 || (nr_requeue as i32) < 0 || val != 1 {
                return Err(SyscallError::EINVAL);
            }
            Ok(LinuxFutexOp::CmpRequeuePi { nr_requeue })
        }
        LINUX_FUTEX_WAIT_BITSET => Ok(LinuxFutexOp::Wait {
            timeout: timeout(FutexTimeoutKind::Absolute),
            bitset: bitset()?,
        }),
        LINUX_FUTEX_WAKE_BITSET => Ok(LinuxFutexOp::Wake { bitset: bitset()? }),
        _ => Err(SyscallError::ENOSYS),
    }
}

/// sys_futex - 快速用户空间互斥锁操作
///
/// 实现 Linux futex(2) 的一个子集，用于用户空间高效同步。
///
/// # Arguments
///
/// * `uaddr` - 用户空间 futex 地址（指向 u32）
/// * `op` - Linux 操作码：0=FUTEX_WAIT, 1=FUTEX_WAKE, 3=FUTEX_REQUEUE,
///   4=FUTEX_CMP_REQUEUE, 5=FUTEX_WAKE_OP, 6=FUTEX_LOCK_PI,
///   7=FUTEX_UNLOCK_PI, 8=FUTEX_TRYLOCK_PI, 9=FUTEX_WAIT_BITSET,
///   10=FUTEX_WAKE_BITSET, 11=FUTEX_WAIT_REQUEUE_PI, 12=FUTEX_CMP_REQUEUE_PI,
///   13=FUTEX_LOCK_PI2（见 `decode_linux_futex_op`）
/// * `val` - WAIT: 期望值；WAKE/REQUEUE/WAKE_OP: 最大唤醒数量
/// * `timeout_ptr` - FUTEX_WAIT: 相对超时 timespec；FUTEX_WAIT_BITSET、
///   LOCK_PI、LOCK_PI2、WAIT_REQUEUE_PI: 绝对超时 timespec（均可为 NULL）；
///   REQUEUE/CMP_REQUEUE_PI: 最大重排数量；WAKE_OP: 第二个唤醒数量
/// * `uaddr2` - REQUEUE 的目标地址；WAKE_OP 原子修改的字；requeue-PI 的 PI 字
/// * `val3` - CMP_REQUEUE(_PI): 期望值；BITSET 操作: 位掩码；WAKE_OP: 操作字
///
/// # Returns
///
/// * FUTEX_WAIT/FUTEX_WAIT_BITSET: 被唤醒返回 0，值不匹配返回 EAGAIN，超时返回 ETIMEDOUT
/// * FUTEX_WAKE/FUTEX_WAKE_BITSET: 返回实际唤醒的进程数量
/// * FUTEX_REQUEUE/FUTEX_CMP_REQUEUE(_PI): 返回唤醒数与重排数之和
/// * FUTEX_WAKE_OP: 返回两个地址上唤醒数之和
/// * PI 操作: 成功返回 0（GAP-5 PI parity: Linux 用户字协议）
pub(super) fn sys_futex(
    uaddr: usize,
    op: i32,
    val: u32,
    timeout_ptr: usize,
    uaddr2: usize,
    val3: u32,
) -> SyscallResult {
    sys_futex_inner(uaddr, op, val, timeout_ptr, uaddr2, val3, None)
}

#[inline]
pub(super) const fn futex_op_second_word_written(request: LinuxFutexOp) -> Option<bool> {
    match request {
        LinuxFutexOp::Requeue { .. } => Some(false),
        LinuxFutexOp::WakeOp { .. }
        | LinuxFutexOp::WaitRequeuePi { .. }
        | LinuxFutexOp::CmpRequeuePi { .. } => Some(true),
        _ => None,
    }
}

#[inline]
pub(super) const fn futex_op_reads_word(request: LinuxFutexOp) -> bool {
    matches!(
        request,
        LinuxFutexOp::Wait { .. }
            | LinuxFutexOp::Requeue { compare: true, .. }
            | LinuxFutexOp::WaitRequeuePi { .. }
            | LinuxFutexOp::CmpRequeuePi { .. }
    )
}

fn sys_futex_inner(
    uaddr: usize,
    op: i32,
    val: u32,
    timeout_ptr: usize,
    uaddr2: usize,
    val3: u32,
    uaddr2_private_override: Option<bool>,
) -> SyscallResult {
    let linux_op = op as u32;
    let request = decode_linux_futex_op(op, val, timeout_ptr, val3)?;

    // 验证用户指针
    if uaddr == 0 {
        return Err(SyscallError::EFAULT);
    }

    // 检查地址对齐（u32 需要 4 字节对齐）
    if uaddr % 4 != 0 {
        return Err(SyscallError::EINVAL);
    }

    // The second word must be a well-formed user futex address, as for a
    // Linux private futex. A non-PI requeue never writes it (moved waiters
    // are woken from it later); FUTEX_WAKE_OP updates it, and both
    // FUTEX_WAIT_REQUEUE_PI and FUTEX_CMP_REQUEUE_PI target a PI futex whose
    // owner/waiter bits the kernel updates, so `uaddr2` must be writable
    // (or copy-on-write, which the atomic probe breaks).
    // Requeue-PI also requires two distinct words (Linux: EINVAL before key lookup).
    if matches!(
        request,
        LinuxFutexOp::WaitRequeuePi { .. } | LinuxFutexOp::CmpRequeuePi { .. }
    ) && uaddr == uaddr2
    {
        return Err(SyscallError::EINVAL);
    }
    let second_word_written = futex_op_second_word_written(request);
    if let Some(written) = second_word_written {
        if uaddr2 == 0 {
            return Err(SyscallError::EFAULT);
        }
        if uaddr2 % 4 != 0 {
            return Err(SyscallError::EINVAL);
        }
        validate_user_ptr(uaddr2 as *const u8, core::mem::size_of::<u32>())?;
        if written {
            verify_user_memory(uaddr2 as *const u8, core::mem::size_of::<u32>(), true)?;
        }
    }

    // 验证用户内存可访问
    // PI lock/unlock operations write `uaddr`; WAIT / CMP_REQUEUE / REQUEUE_PI
    // operations read `*uaddr`; WAKE / non-comparing REQUEUE / WAKE_OP never
    // read `*uaddr` (only keying on `uaddr`, so an unlock-and-munmap race on
    // a private futex never faults with EFAULT).
    let writes_word = matches!(
        request,
        LinuxFutexOp::LockPi { .. } | LinuxFutexOp::TryLockPi | LinuxFutexOp::UnlockPi
    );
    let reads_word = futex_op_reads_word(request);
    let compares_word = matches!(
        request,
        LinuxFutexOp::Requeue { compare: true, .. } | LinuxFutexOp::CmpRequeuePi { .. }
    );
    let mut current_value = 0u32;
    if writes_word {
        verify_user_memory(uaddr as *const u8, core::mem::size_of::<u32>(), true)?;
    } else if reads_word {
        validate_user_ptr(uaddr as *const u8, core::mem::size_of::<u32>())?;
        let mut value_bytes = [0u8; 4];
        copy_from_user(&mut value_bytes, uaddr as *const u8)?;
        current_value = u32::from_ne_bytes(value_bytes);
    } else {
        validate_user_ptr(uaddr as *const u8, core::mem::size_of::<u32>())?;
    }

    // MAC-mediate the futex operation (raw Linux op word) after
    // argument validation and before any word read, wait or wake. Unreadable
    // credentials fail closed with EPERM, as at syscall entry. Skip PCB/Arc
    // lookup when LSM is in permissive no-op mode.
    if !lsm::is_permissive_noop() {
        let lsm_ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
        lsm::hook_ipc_futex(&lsm_ctx, uaddr, linux_op).map_err(lsm_error_to_syscall)?;
    }

    // CMP_REQUEUE's fast mismatch path; the IPC side repeats the comparison
    // under the bucket lock that serializes it with queueing waiters.
    // Keep this shortcut only when BOTH keys are private so non-private keys
    // always run full key/mapping validation in IPC before returning EAGAIN.
    let src_private = (op & FUTEX_PRIVATE_FLAG_OP) != 0;
    let uaddr2_is_private = match request {
        LinuxFutexOp::Requeue { .. } => uaddr2_private_override.unwrap_or(src_private),
        LinuxFutexOp::CmpRequeuePi { .. } => src_private,
        _ => true,
    };
    if compares_word && src_private && uaddr2_is_private && current_value != val3 {
        return Err(SyscallError::EAGAIN);
    }

    // 解析可选超时（纳秒）
    // `timeout` is set only for a non-NULL timeout pointer.
    let timeout_kind = match request {
        LinuxFutexOp::Wait { timeout, .. }
        | LinuxFutexOp::LockPi { timeout }
        | LinuxFutexOp::WaitRequeuePi { timeout } => timeout,
        _ => None,
    };
    let raw_timeout_ns = if let Some(timeout_kind) = timeout_kind {
        // 读取 timespec（copy_from_user 通过异常表处理无效指针，无需重复页表遍历）
        let mut ts_bytes = [0u8; 16]; // sizeof(TimeSpec) = 16
        copy_from_user(&mut ts_bytes, timeout_ptr as *const u8)?;

        // 解析 timespec (tv_sec: i64, tv_nsec: i64)
        let mut tv_sec_bytes = [0u8; 8];
        let mut tv_nsec_bytes = [0u8; 8];
        tv_sec_bytes.copy_from_slice(&ts_bytes[0..8]);
        tv_nsec_bytes.copy_from_slice(&ts_bytes[8..16]);
        let tv_sec = i64::from_ne_bytes(tv_sec_bytes);
        let tv_nsec = i64::from_ne_bytes(tv_nsec_bytes);

        // 验证 timespec 有效性
        if tv_sec < 0 || tv_nsec < 0 || tv_nsec >= 1_000_000_000 {
            return Err(SyscallError::EINVAL);
        }

        // 转换为纳秒
        Some(
            (tv_sec as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add(tv_nsec as u64),
        )
    } else {
        None
    };

    // Preserve the original monotonic deadline across `PTRACE_INTERRUPT`
    // restarts (and in-wait ptrace stops) for relative timed futex waits.
    let rel_deadline_mono: Option<u64> = match (timeout_kind, raw_timeout_ns) {
        (Some(FutexTimeoutKind::Relative), Some(ns)) => Some(if ns == 0 {
            0
        } else {
            let fresh = crate::time::monotonic_ns().saturating_add(ns);
            current_pid()
                .and_then(|pid| super::ptrace::take_ptrace_restart_deadline(pid, 202))
                .map_or(fresh, |saved| saved.min(fresh))
        }),
        _ => None,
    };
    let use_realtime = (linux_op & 256) != 0 || (linux_op & !(128 | 256)) == 6;
    let compute_remaining_timeout_ns = || -> Option<u64> {
        match (timeout_kind, raw_timeout_ns) {
            (Some(FutexTimeoutKind::Relative), Some(_)) => rel_deadline_mono.map(|dl| {
                if dl == 0 {
                    0
                } else {
                    dl.saturating_sub(crate::time::monotonic_ns())
                }
            }),
            // A deadline already passed becomes 0, which times out at once
            // (after the value check, as on Linux). N2.6b: honor
            // FUTEX_CLOCK_REALTIME (and FUTEX_LOCK_PI which is always realtime)
            // against wall-clock `realtime_ns()`, and monotonic ops against
            // `monotonic_ns()`.
            (Some(FutexTimeoutKind::Absolute), Some(abs_ns)) => {
                let (now_ns, target_ns) = if use_realtime {
                    (crate::time::realtime_ns(), abs_ns)
                } else {
                    let host_abs = if crate::time_namespace::any_nonzero_timens_offsets() {
                        crate::process::current_time_ns()
                            .map_or(abs_ns, |tns| tns.unapply_monotonic_ns(abs_ns))
                    } else {
                        abs_ns
                    };
                    (crate::time::monotonic_ns(), host_abs)
                };
                Some(target_ns.saturating_sub(now_ns))
            }
            _ => None,
        }
    };

    // Fast EAGAIN on FUTEX_WAIT_PRIVATE / FUTEX_WAIT_BITSET_PRIVATE value
    // mismatch (after pointer, LSM, and timespec validation): avoids entering
    // IPC/FUTEX_TABLE. Non-private waits go through IPC so `resolve_futex_key`
    // validates mapping permissions (e.g. read-only private anonymous pages)
    // before reporting EAGAIN.
    if src_private && matches!(request, LinuxFutexOp::Wait { .. }) && current_value != val {
        return Err(SyscallError::EAGAIN);
    }

    // Fast empty-table return for FUTEX_WAKE_PRIVATE / FUTEX_WAKE_BITSET_PRIVATE
    // and private-to-private FUTEX_REQUEUE (non-comparing), after pointer,
    // alignment, bounds validation, and LSM mediation. Non-private operations
    // enter IPC so `resolve_futex_key` enforces mapping validation consistently
    // regardless of whether any bucket is active. The `SeqCst` fence orders the
    // caller's prior userspace futex-word store strictly before observing
    // `FUTEX_ACTIVE_BUCKETS == 0` (matching Linux's `smp_mb()` in
    // `hb_waiters_pending()`), preventing store-buffer missed wakes.
    if let LinuxFutexOp::Wake { bitset } = request {
        if bitset == 0 {
            return Err(SyscallError::EINVAL);
        }
        if src_private {
            core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
            if !futex_has_active_buckets() {
                return Ok(0);
            }
        }
    } else if matches!(request, LinuxFutexOp::Requeue { compare: false, .. })
        && src_private
        && uaddr2_is_private
    {
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        if !futex_has_active_buckets() {
            return Ok(0);
        }
    }

    // 获取回调函数（无锁原子读取）
    let futex_fn = get_futex_callback().ok_or(SyscallError::ENOSYS)?;

    let is_private = (linux_op & 128) != 0;
    let is_blocking_wait = matches!(
        request,
        LinuxFutexOp::Wait { .. }
            | LinuxFutexOp::LockPi { .. }
            | LinuxFutexOp::WaitRequeuePi { .. }
    );
    loop {
        let timeout_ns = compute_remaining_timeout_ns();
        let call = match request {
            LinuxFutexOp::Wait { bitset, .. } => FutexRequest::Wait {
                expected: val,
                current: current_value,
                timeout_ns,
                bitset,
            },
            LinuxFutexOp::Wake { bitset } => FutexRequest::Wake { count: val, bitset },
            LinuxFutexOp::Requeue {
                nr_requeue,
                compare,
            } => FutexRequest::Requeue {
                nr_wake: val,
                nr_requeue,
                uaddr2,
                uaddr2_private: uaddr2_private_override.unwrap_or(is_private),
                compare: compare.then_some(val3),
            },
            LinuxFutexOp::WakeOp { nr_wake2, op } => FutexRequest::WakeOp {
                nr_wake: val,
                nr_wake2,
                uaddr2,
                op,
            },
            LinuxFutexOp::LockPi { .. } => FutexRequest::LockPi {
                timeout_ns,
                trylock: false,
            },
            LinuxFutexOp::TryLockPi => FutexRequest::LockPi {
                timeout_ns: None,
                trylock: true,
            },
            LinuxFutexOp::UnlockPi => FutexRequest::UnlockPi,
            LinuxFutexOp::WaitRequeuePi { .. } => FutexRequest::WaitRequeuePi {
                expected: val,
                current: current_value,
                timeout_ns,
                uaddr2,
            },
            LinuxFutexOp::CmpRequeuePi { nr_requeue } => FutexRequest::CmpRequeuePi {
                nr_requeue,
                uaddr2,
                expected: val3,
            },
        };

        match futex_fn(uaddr, is_private, call) {
            Err(SyscallError::EINTR) if is_blocking_wait => {
                if let Some(pid) = current_pid() {
                    let act = super::ptrace::maybe_handle_ptrace_stop_in_wait(pid);
                    if matches!(act, super::ptrace::WaitPtraceAction::ContinueWait)
                        && !wait_should_abort(pid)
                        && !crate::signal::has_deliverable_signal(pid)
                    {
                        if reads_word {
                            let mut value_bytes = [0u8; 4];
                            copy_from_user(&mut value_bytes, uaddr as *const u8)?;
                            current_value = u32::from_ne_bytes(value_bytes);
                            if matches!(
                                request,
                                LinuxFutexOp::Wait { .. } | LinuxFutexOp::WaitRequeuePi { .. }
                            ) && current_value != val
                            {
                                return Err(SyscallError::EAGAIN);
                            }
                        }
                        continue;
                    }
                    if matches!(act, super::ptrace::WaitPtraceAction::AbortToSyscallExit) {
                        if let Some(dl) = rel_deadline_mono.filter(|&d| d > 0) {
                            super::ptrace::save_ptrace_restart_deadline(pid, 202, dl);
                        }
                    }
                }
                return Err(SyscallError::EINTR);
            }
            other => return other,
        }
    }
}

// ============================================================================
// Linux 5.16 / 6.7 Futex2 Syscalls (449, 454, 455, 456)
// ============================================================================

const FUTEX_WAITV_MAX: usize = 128;
const FUTEX2_SIZE_U32: u32 = 0x02;
const FUTEX2_SIZE_MASK: u32 = 0x03;
const FUTEX2_PRIVATE: u32 = 0x80;
const FUTEX2_VALID_MASK: u32 = FUTEX2_SIZE_MASK | FUTEX2_PRIVATE;
const FUTEX_WAIT_BITSET_OP: i32 = 9;
const FUTEX_WAKE_BITSET_OP: i32 = 10;
const FUTEX_CMP_REQUEUE_OP: i32 = 4;
const FUTEX_PRIVATE_FLAG_OP: i32 = 128;
const FUTEX_CLOCK_REALTIME_OP: i32 = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FutexWaitv {
    pub val: u64,
    pub uaddr: u64,
    pub flags: u32,
    pub reserved: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Futex2Flags {
    pub size_bytes: usize,
    pub private: bool,
}

/// Validate Linux x86-64 futex2 flags. Upstream Linux x86-64 supports only
/// `FUTEX2_SIZE_U32` (4-byte aligned 32-bit futex words) and optional
/// `FUTEX2_PRIVATE`; sub-word sizes (`U8`, `U16`) and `U64` return `EINVAL`.
pub(crate) fn decode_futex2_flags(flags: u32) -> Result<Futex2Flags, SyscallError> {
    if (flags & !FUTEX2_VALID_MASK) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (flags & FUTEX2_SIZE_MASK) != FUTEX2_SIZE_U32 {
        return Err(SyscallError::EINVAL);
    }
    Ok(Futex2Flags {
        size_bytes: 4,
        private: (flags & FUTEX2_PRIVATE) != 0,
    })
}

fn validate_futex2_addr_and_val(
    uaddr: u64,
    val: u64,
    f: Futex2Flags,
) -> Result<usize, SyscallError> {
    if uaddr == 0 || (uaddr as usize) % f.size_bytes != 0 || val > u32::MAX as u64 {
        return Err(SyscallError::EINVAL);
    }
    Ok(uaddr as usize)
}

fn read_futex_waitv_entry(base: *const u8, index: usize) -> Result<FutexWaitv, SyscallError> {
    let ptr = (base as usize)
        .checked_add(index.checked_mul(24).ok_or(SyscallError::EINVAL)?)
        .ok_or(SyscallError::EFAULT)? as *const u8;
    let mut raw = [0u8; 24];
    copy_from_user(&mut raw, ptr)?;
    Ok(FutexWaitv {
        val: u64::from_ne_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]),
        uaddr: u64::from_ne_bytes([
            raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
        ]),
        flags: u32::from_ne_bytes([raw[16], raw[17], raw[18], raw[19]]),
        reserved: u32::from_ne_bytes([raw[20], raw[21], raw[22], raw[23]]),
    })
}

fn validate_futex2_clockid(timeout: *const u8, clockid: i32) -> Result<i32, SyscallError> {
    if timeout.is_null() {
        return Ok(0);
    }
    match clockid {
        0 => Ok(FUTEX_CLOCK_REALTIME_OP), // CLOCK_REALTIME
        1 => Ok(0),                       // CLOCK_MONOTONIC
        _ => Err(SyscallError::EINVAL),
    }
}

/// futex_wake(454) - Linux 6.7 sized futex wake with bitset mask.
pub(super) fn sys_futex_wake(uaddr: usize, mask: u64, nr: i32, flags: u32) -> SyscallResult {
    let f = decode_futex2_flags(flags)?;
    if nr < 0 || mask == 0 || mask > u32::MAX as u64 {
        return Err(SyscallError::EINVAL);
    }
    if uaddr == 0 || (uaddr % 4) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let op = FUTEX_WAKE_BITSET_OP | if f.private { FUTEX_PRIVATE_FLAG_OP } else { 0 };
    sys_futex(uaddr, op, nr as u32, 0, 0, mask as u32)
}

/// futex_wait(455) - Linux 6.7 sized futex wait with bitset mask and absolute timespec.
pub(super) fn sys_futex_wait(
    uaddr: usize,
    val: u64,
    mask: u64,
    flags: u32,
    timeout: *const u8,
    clockid: i32,
) -> SyscallResult {
    let f = decode_futex2_flags(flags)?;
    if mask == 0 || mask > u32::MAX as u64 {
        return Err(SyscallError::EINVAL);
    }
    let addr = validate_futex2_addr_and_val(uaddr as u64, val, f)?;
    let clock_bit = validate_futex2_clockid(timeout, clockid)?;
    let op = FUTEX_WAIT_BITSET_OP | clock_bit | if f.private { FUTEX_PRIVATE_FLAG_OP } else { 0 };
    sys_futex(addr, op, val as u32, timeout as usize, 0, mask as u32)
}

/// futex_requeue(456) - Linux 6.7 sized futex cmp-requeue.
pub(super) fn sys_futex_requeue(
    waiters: *const u8,
    flags: u32,
    nr_wake: i32,
    nr_requeue: i32,
) -> SyscallResult {
    if flags != 0 || nr_wake < 0 || nr_requeue < 0 {
        return Err(SyscallError::EINVAL);
    }
    if waiters.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let w0 = read_futex_waitv_entry(waiters, 0)?;
    let w1 = read_futex_waitv_entry(waiters, 1)?;
    if w0.reserved != 0 || w1.reserved != 0 {
        return Err(SyscallError::EINVAL);
    }
    let f0 = decode_futex2_flags(w0.flags)?;
    let f1 = decode_futex2_flags(w1.flags)?;
    let addr0 = validate_futex2_addr_and_val(w0.uaddr, w0.val, f0)?;
    let addr1 = validate_futex2_addr_and_val(w1.uaddr, w1.val, f1)?;
    let op = FUTEX_CMP_REQUEUE_OP | if f0.private { FUTEX_PRIVATE_FLAG_OP } else { 0 };
    sys_futex_inner(
        addr0,
        op,
        nr_wake as u32,
        nr_requeue as usize,
        addr1,
        w0.val as u32,
        Some(f1.private),
    )
}

/// futex_waitv(449) - Linux 5.16 wait on up to 128 futexes simultaneously.
///
/// Registers the caller on every requested key before sleeping via
/// `FutexRequest::WaitV` so a wake on any key (even without modifying the
/// futex word) wakes the task and reports the woken waiter's index.
pub(super) fn sys_futex_waitv(
    waiters: *const u8,
    nr_futexes: u32,
    flags: u32,
    timeout: *const u8,
    clockid: i32,
) -> SyscallResult {
    if flags != 0 || nr_futexes == 0 || (nr_futexes as usize) > FUTEX_WAITV_MAX {
        return Err(SyscallError::EINVAL);
    }
    if waiters.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let clock_bit = validate_futex2_clockid(timeout, clockid)?;
    let n = nr_futexes as usize;

    // Single-waiter fast path: avoid heap allocation and delegate directly to sys_futex_wait.
    if n == 1 {
        let w = read_futex_waitv_entry(waiters, 0)?;
        if w.reserved != 0 {
            return Err(SyscallError::EINVAL);
        }
        let f = decode_futex2_flags(w.flags)?;
        let addr = validate_futex2_addr_and_val(w.uaddr, w.val, f)?;
        let single_flags = FUTEX2_SIZE_U32 | if f.private { FUTEX2_PRIVATE } else { 0 };
        sys_futex_wait(
            addr,
            w.val,
            FUTEX_BITSET_MATCH_ANY as u64,
            single_flags,
            timeout,
            clockid,
        )?;
        return Ok(0);
    }

    let mut entries: mm::AdmittedVec<(usize, u32, bool)> =
        mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    entries.try_reserve(n).map_err(|_| SyscallError::ENOMEM)?;
    for i in 0..n {
        let w = read_futex_waitv_entry(waiters, i)?;
        if w.reserved != 0 {
            return Err(SyscallError::EINVAL);
        }
        let f = decode_futex2_flags(w.flags)?;
        let addr = validate_futex2_addr_and_val(w.uaddr, w.val, f)?;
        validate_user_ptr(addr as *const u8, f.size_bytes)?;
        entries
            .try_push((addr, w.val as u32, f.private))
            .map_err(|_| SyscallError::ENOMEM)?;
    }

    // MAC-mediate every futex target in `waitv`, matching the `n == 1` path.
    if !lsm::is_permissive_noop() {
        let lsm_ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
        for &(entry_addr, _, entry_private) in entries.as_slice() {
            let entry_op = (FUTEX_WAIT_BITSET_OP
                | clock_bit
                | if entry_private {
                    FUTEX_PRIVATE_FLAG_OP
                } else {
                    0
                }) as u32;
            lsm::hook_ipc_futex(&lsm_ctx, entry_addr, entry_op).map_err(lsm_error_to_syscall)?;
        }
    }

    // Parse optional absolute deadline for multi-waiter waitv.
    let deadline_ns: Option<u64> = if !timeout.is_null() {
        let mut ts_raw = [0u8; 16];
        copy_from_user(&mut ts_raw, timeout)?;
        let tv_sec = i64::from_ne_bytes([
            ts_raw[0], ts_raw[1], ts_raw[2], ts_raw[3], ts_raw[4], ts_raw[5], ts_raw[6], ts_raw[7],
        ]);
        let tv_nsec = i64::from_ne_bytes([
            ts_raw[8], ts_raw[9], ts_raw[10], ts_raw[11], ts_raw[12], ts_raw[13], ts_raw[14],
            ts_raw[15],
        ]);
        if tv_sec < 0 || !(0..1_000_000_000).contains(&tv_nsec) {
            return Err(SyscallError::EINVAL);
        }
        Some(
            (tv_sec as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add(tv_nsec as u64),
        )
    } else {
        None
    };

    let futex_fn = get_futex_callback().ok_or(SyscallError::ENOSYS)?;
    let is_realtime = clock_bit == FUTEX_CLOCK_REALTIME_OP;
    // Convert namespace-relative `CLOCK_MONOTONIC` deadline to host monotonic
    // time once before the wait loop (matching `clock_nanosleep` / Linux timens).
    let host_deadline_ns = match deadline_ns {
        Some(dl) if !is_realtime && crate::time_namespace::any_nonzero_timens_offsets() => {
            Some(crate::process::current_time_ns().map_or(dl, |tns| tns.unapply_monotonic_ns(dl)))
        }
        other => other,
    };
    let slice = entries.as_slice();
    loop {
        // A deadline already passed becomes `Some(0)`, which times out only
        // after `futex_waitv_with_keys` validates and compares every futex word
        // (preserving Linux `EAGAIN`/`EFAULT` precedence over `ETIMEDOUT` and
        // matching the `n == 1` fast path).
        let timeout_ns = host_deadline_ns.map(|dl| {
            let now = if is_realtime {
                crate::time::realtime_ns()
            } else {
                crate::time::monotonic_ns()
            };
            dl.saturating_sub(now)
        });

        match futex_fn(
            slice[0].0,
            slice[0].2,
            FutexRequest::WaitV {
                entries: slice.as_ptr(),
                len: slice.len(),
                timeout_ns,
            },
        ) {
            Err(SyscallError::EINTR) => {
                if let Some(pid) = current_pid() {
                    let act = super::ptrace::maybe_handle_ptrace_stop_in_wait(pid);
                    if matches!(act, super::ptrace::WaitPtraceAction::ContinueWait)
                        && !wait_should_abort(pid)
                        && !crate::signal::has_deliverable_signal(pid)
                    {
                        continue;
                    }
                }
                return Err(SyscallError::EINTR);
            }
            other => return other,
        }
    }
}

#[cfg(test)]
mod futex_abi_tests {
    use super::*;

    #[test]
    fn linux_futex_ops_decode_to_served_requests() {
        use FutexTimeoutKind::{Absolute, Relative};
        const PRIVATE: i32 = 128;
        const CLOCK_REALTIME: i32 = 256;
        let any = FUTEX_BITSET_MATCH_ANY;
        let decode = decode_linux_futex_op;
        let wait = |timeout, bitset| Ok(LinuxFutexOp::Wait { timeout, bitset });

        assert_eq!(decode(PRIVATE, 0, 0, 0), wait(None, any));
        assert_eq!(decode(0, 0, 0x1000, 0), wait(Some(Relative), any));
        assert_eq!(
            decode(1 | PRIVATE, 1, 0, 0),
            Ok(LinuxFutexOp::Wake { bitset: any })
        );
        assert_eq!(
            decode(3 | PRIVATE, 0, 1, 0),
            Ok(LinuxFutexOp::Requeue {
                nr_requeue: 1,
                compare: false
            })
        );
        // The requeue count is the low 32 bits of the timeout argument.
        assert_eq!(
            decode(4, 1, (1 << 32) | i32::MAX as usize, 7),
            Ok(LinuxFutexOp::Requeue {
                nr_requeue: i32::MAX as u32,
                compare: true
            })
        );
        assert_eq!(
            decode(6, 0, 0, 0),
            Ok(LinuxFutexOp::LockPi { timeout: None })
        );
        assert_eq!(decode(7 | PRIVATE, 0, 0, 0), Ok(LinuxFutexOp::UnlockPi));
        assert_eq!(
            decode(9 | PRIVATE | CLOCK_REALTIME, 0, 0x1000, any),
            wait(Some(Absolute), any)
        );
        assert_eq!(decode(9, 0, 0, any), wait(None, any));
        assert_eq!(
            decode(10 | PRIVATE, 1, 0, any),
            Ok(LinuxFutexOp::Wake { bitset: any })
        );

        // Negative counts, an empty bitset and a REALTIME relative wait are
        // invalid, as on Linux.
        assert_eq!(decode(3, u32::MAX, 1, 0), Err(SyscallError::EINVAL));
        assert_eq!(
            decode(4, 1, u32::MAX as usize, 0),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(decode(9, 0, 0, 0), Err(SyscallError::EINVAL));
        assert_eq!(decode(10, 1, 0, 0), Err(SyscallError::EINVAL));
        assert_eq!(decode(CLOCK_REALTIME, 0, 0, 0), Err(SyscallError::ENOSYS));
        assert_eq!(
            decode(5 | CLOCK_REALTIME, 0, 0, 0),
            Err(SyscallError::ENOSYS)
        );
        // FUTEX_FD and unknown commands stay unserved.
        for unserved in [2, 14, 15] {
            assert_eq!(decode(unserved, 0, 0, any), Err(SyscallError::ENOSYS));
        }
    }

    #[test]
    fn futex_pi_ops_decode_with_linux_clock_and_count_rules() {
        use FutexTimeoutKind::Absolute;
        const PRIVATE: i32 = 128;
        const CLOCK_REALTIME: i32 = 256;
        let decode = decode_linux_futex_op;

        // LOCK_PI and LOCK_PI2 take an absolute deadline; TRYLOCK_PI none.
        assert_eq!(
            decode(6 | PRIVATE, 0, 0x1000, 0),
            Ok(LinuxFutexOp::LockPi {
                timeout: Some(Absolute)
            })
        );
        assert_eq!(
            decode(13, 0, 0x1000, 0),
            Ok(LinuxFutexOp::LockPi {
                timeout: Some(Absolute)
            })
        );
        assert_eq!(
            decode(13, 0, 0, 0),
            Ok(LinuxFutexOp::LockPi { timeout: None })
        );
        assert_eq!(
            decode(8 | PRIVATE, 0, 0x1000, 0),
            Ok(LinuxFutexOp::TryLockPi)
        );
        // FUTEX_CLOCK_REALTIME: LOCK_PI2 and WAIT_REQUEUE_PI yes, LOCK_PI
        // (always CLOCK_REALTIME), TRYLOCK_PI, UNLOCK_PI, CMP_REQUEUE_PI no.
        assert_eq!(
            decode(13 | CLOCK_REALTIME, 0, 0x1000, 0),
            Ok(LinuxFutexOp::LockPi {
                timeout: Some(Absolute)
            })
        );
        assert_eq!(
            decode(11 | PRIVATE | CLOCK_REALTIME, 0, 0x1000, 0),
            Ok(LinuxFutexOp::WaitRequeuePi {
                timeout: Some(Absolute)
            })
        );
        for refused in [6, 7, 8, 12] {
            assert_eq!(
                decode(refused | CLOCK_REALTIME, 1, 0, 0),
                Err(SyscallError::ENOSYS)
            );
        }
        assert_eq!(
            decode(11, 0, 0, 0),
            Ok(LinuxFutexOp::WaitRequeuePi { timeout: None })
        );
        // CMP_REQUEUE_PI: nr_wake must be 1, both counts non-negative; the
        // requeue count is the low 32 bits of the timeout slot.
        assert_eq!(
            decode(12 | PRIVATE, 1, (1 << 32) | 5, 0),
            Ok(LinuxFutexOp::CmpRequeuePi { nr_requeue: 5 })
        );
        assert_eq!(
            decode(12, 1, 0, 0),
            Ok(LinuxFutexOp::CmpRequeuePi { nr_requeue: 0 })
        );
        for nr_wake in [0, 2, u32::MAX] {
            assert_eq!(decode(12, nr_wake, 1, 0), Err(SyscallError::EINVAL));
        }
        assert_eq!(
            decode(12, 1, u32::MAX as usize, 0),
            Err(SyscallError::EINVAL)
        );
        // EDEADLK is the Linux errno value.
        assert_eq!(SyscallError::EDEADLK.as_i64(), -35);
    }

    #[test]
    fn futex_parity_partial_bitsets_decode_with_their_mask() {
        assert_eq!(
            decode_linux_futex_op(9 | 128, 0, 0, 0x5),
            Ok(LinuxFutexOp::Wait {
                timeout: None,
                bitset: 0x5
            })
        );
        assert_eq!(
            decode_linux_futex_op(10, 1, 0, 0x8000_0000),
            Ok(LinuxFutexOp::Wake {
                bitset: 0x8000_0000
            })
        );
        // Plain WAIT/WAKE ignore val3 and match every bit.
        assert_eq!(
            decode_linux_futex_op(0, 0, 0, 0x5),
            Ok(LinuxFutexOp::Wait {
                timeout: None,
                bitset: FUTEX_BITSET_MATCH_ANY
            })
        );
        assert_eq!(
            decode_linux_futex_op(1, 1, 0, 0),
            Ok(LinuxFutexOp::Wake {
                bitset: FUTEX_BITSET_MATCH_ANY
            })
        );
    }

    /// Linux `FUTEX_OP(op, oparg, cmp, cmparg)`.
    const fn futex_op(op: u32, oparg: u32, cmp: u32, cmparg: u32) -> u32 {
        ((op & 0xf) << 28) | ((cmp & 0xf) << 24) | ((oparg & 0xfff) << 12) | (cmparg & 0xfff)
    }

    #[test]
    fn futex_parity_wake_op_decode_validates_the_operation_word() {
        const OPARG_SHIFT: u32 = 8;
        // The second wake count is the low 32 bits of the timeout slot.
        let word = futex_op(1, 1, 0, 0);
        assert_eq!(
            decode_linux_futex_op(5 | 128, 1, (7 << 32) | 3, word),
            Ok(LinuxFutexOp::WakeOp {
                nr_wake2: 3,
                op: FutexWakeOp::decode(word).unwrap()
            })
        );
        // Operations 5..=7 and comparisons 6..=15 are ENOSYS.
        for op in 5..=7 {
            assert_eq!(
                FutexWakeOp::decode(futex_op(op, 0, 0, 0)),
                Err(SyscallError::ENOSYS)
            );
            assert_eq!(
                decode_linux_futex_op(5, 1, 1, futex_op(op, 0, 0, 0)),
                Err(SyscallError::ENOSYS)
            );
        }
        for cmp in 6..=15 {
            assert_eq!(
                FutexWakeOp::decode(futex_op(0, 0, cmp, 0)),
                Err(SyscallError::ENOSYS)
            );
        }
        // Every valid op/cmp pair decodes, with and without the shift flag.
        for op in 0..=4 {
            for cmp in 0..=5 {
                assert!(FutexWakeOp::decode(futex_op(op, 3, cmp, 1)).is_ok());
                assert!(FutexWakeOp::decode(futex_op(op | OPARG_SHIFT, 3, cmp, 1)).is_ok());
            }
        }
    }

    #[test]
    fn futex_parity_wake_op_applies_linux_arithmetic_and_signed_compare() {
        const OPARG_SHIFT: u32 = 8;
        let op =
            |op, oparg, cmp, cmparg| FutexWakeOp::decode(futex_op(op, oparg, cmp, cmparg)).unwrap();

        // SET, ADD, OR, ANDN, XOR.
        assert_eq!(op(0, 7, 0, 0).apply(100), 7);
        assert_eq!(op(1, 3, 0, 0).apply(5), 8);
        assert_eq!(op(1, 0xfff, 0, 0).apply(5), 4); // oparg -1
        assert_eq!(op(1, 1, 0, 0).apply(u32::MAX), 0); // wraps
        assert_eq!(op(2, 0x0f0, 0, 0).apply(0x00f), 0x0ff);
        assert_eq!(op(3, 0x0f0, 0, 0).apply(0x0ff), 0x00f);
        assert_eq!(op(4, 0x0ff, 0, 0).apply(0x0f0), 0x00f);
        // A negative SET operand stores its 32-bit sign extension.
        assert_eq!(op(0, 0x800, 0, 0).apply(0), (-2048i32) as u32);
        // FUTEX_OP_OPARG_SHIFT uses 1 << oparg; out-of-range shifts are
        // masked to 0..=31 as on Linux (-1 & 31 == 31).
        assert_eq!(op(OPARG_SHIFT, 4, 0, 0).apply(0), 1 << 4);
        assert_eq!(op(2 | OPARG_SHIFT, 31, 0, 0).apply(1), 0x8000_0001);
        assert_eq!(op(OPARG_SHIFT, 0xfff, 0, 0).apply(0), 1 << 31);
        assert_eq!(op(OPARG_SHIFT, 33, 0, 0).apply(0), 1 << 1);

        // EQ, NE, LT, LE, GT, GE on the old value, signed.
        assert!(op(0, 0, 0, 5).compare(5));
        assert!(!op(0, 0, 0, 5).compare(6));
        assert!(op(0, 0, 1, 5).compare(6));
        assert!(!op(0, 0, 1, 5).compare(5));
        assert!(op(0, 0, 2, 5).compare(4));
        assert!(!op(0, 0, 2, 5).compare(5));
        assert!(op(0, 0, 3, 5).compare(5));
        assert!(!op(0, 0, 3, 5).compare(6));
        assert!(op(0, 0, 4, 5).compare(6));
        assert!(!op(0, 0, 4, 5).compare(5));
        assert!(op(0, 0, 5, 5).compare(5));
        assert!(!op(0, 0, 5, 5).compare(4));
        // cmparg is a 12-bit signed field and the old value is an int: an
        // all-ones word is -1, which is below 0 and equal to cmparg 0xfff.
        assert!(op(0, 0, 2, 0).compare(u32::MAX));
        assert!(op(0, 0, 0, 0xfff).compare(u32::MAX));
        assert!(!op(0, 0, 4, 0).compare(0x8000_0000));

        // Linux 6.7 futex2 flags, value/address validation, and clockid rules.
        assert_eq!(
            decode_futex2_flags(FUTEX2_SIZE_U32),
            Ok(Futex2Flags {
                size_bytes: 4,
                private: false
            })
        );
        assert_eq!(
            decode_futex2_flags(FUTEX2_SIZE_U32 | FUTEX2_PRIVATE),
            Ok(Futex2Flags {
                size_bytes: 4,
                private: true
            })
        );
        for bad_flags in [0x00, 0x01, 0x03, 0x04, 0x08, 0x100] {
            assert_eq!(decode_futex2_flags(bad_flags), Err(SyscallError::EINVAL));
        }
        let priv_f = decode_futex2_flags(FUTEX2_SIZE_U32 | FUTEX2_PRIVATE).unwrap();
        assert_eq!(
            validate_futex2_addr_and_val(0x1000, u32::MAX as u64, priv_f),
            Ok(0x1000)
        );
        assert_eq!(
            validate_futex2_addr_and_val(0, 0, priv_f),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_futex2_addr_and_val(0x1002, 0, priv_f),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_futex2_addr_and_val(0x1000, (u32::MAX as u64) + 1, priv_f),
            Err(SyscallError::EINVAL)
        );
        // NULL timeout ignores clockid; non-NULL accepts only REALTIME(0) / MONOTONIC(1).
        assert_eq!(validate_futex2_clockid(core::ptr::null(), 99), Ok(0));
        assert_eq!(
            validate_futex2_clockid(0x1000 as *const u8, 0),
            Ok(FUTEX_CLOCK_REALTIME_OP)
        );
        assert_eq!(validate_futex2_clockid(0x1000 as *const u8, 1), Ok(0));
        assert_eq!(
            validate_futex2_clockid(0x1000 as *const u8, 7),
            Err(SyscallError::EINVAL)
        );
    }

    #[test]
    fn futex_word_access_contract_skips_uaddr_read_on_wake_requeue_and_marks_wait_requeue_pi_uaddr2_writable(
    ) {
        let wake = decode_linux_futex_op(1, 1, 0, 0).unwrap();
        let wake_bitset = decode_linux_futex_op(10, 1, 0, 1).unwrap();
        let requeue = decode_linux_futex_op(3, 1, 1, 0).unwrap();
        let cmp_requeue = decode_linux_futex_op(4, 1, 1, 0).unwrap();
        let wake_op = decode_linux_futex_op(5, 1, 1, futex_op(0, 0, 0, 0)).unwrap();
        let wait = decode_linux_futex_op(0, 0, 0, 0).unwrap();
        let wait_bitset = decode_linux_futex_op(9, 0, 0, 1).unwrap();
        let wait_requeue_pi = decode_linux_futex_op(11, 0, 0, 0).unwrap();
        let cmp_requeue_pi = decode_linux_futex_op(12, 1, 1, 0).unwrap();

        for non_reading in [wake, wake_bitset, requeue, wake_op] {
            assert!(!futex_op_reads_word(non_reading), "{non_reading:?}");
        }
        for reading in [
            wait,
            wait_bitset,
            cmp_requeue,
            wait_requeue_pi,
            cmp_requeue_pi,
        ] {
            assert!(futex_op_reads_word(reading), "{reading:?}");
        }

        assert_eq!(futex_op_second_word_written(requeue), Some(false));
        assert_eq!(futex_op_second_word_written(cmp_requeue), Some(false));
        for writes_uaddr2 in [wake_op, wait_requeue_pi, cmp_requeue_pi] {
            assert_eq!(futex_op_second_word_written(writes_uaddr2), Some(true));
        }
        assert_eq!(futex_op_second_word_written(wake), None);
        assert_eq!(futex_op_second_word_written(wait), None);
    }
}
