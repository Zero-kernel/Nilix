//! Linux `ptrace(2)` (syscall 101) process tracing implementation.
//!
//! Enforces Linux `PTRACE_MODE_ATTACH_REALCREDS` DAC authorization, dumpable &
//! user-namespace boundary checks, Phase-2 TOCTOU re-verification under the
//! target PCB lock, and mandatory `lsm::hook_ptrace(..., ATTACH)` mediation
//! outside all PCB locks.

use super::*;
use crate::cgroup::{FaultChargeError, FaultMemoryCharge};
use crate::fork::{
    cow_flag, cow_readonly_flag, CowPageRelease, CowUniqueClaim, SharedPage, PAGE_REF_COUNT,
};
use crate::process::{
    bump_syscall_slow_event_seq, current_pid, dec_active_ptrace_count, get_process,
    inc_active_ptrace_count, notify_tracer_of_ptrace_event, resume_job_control_locked,
    try_mark_job_control_stopped_locked, wait_should_abort, Process, ProcessArc, ProcessId,
    ProcessState,
};
use crate::signal::{Signal, TRAP_HWBKPT, TRAP_TRACE};
use crate::usercopy::MMAP_MIN_ADDR;
use alloc::sync::Arc;
use core::mem::size_of;
use core::sync::atomic::Ordering;
use mm::memory::FrameAllocator;
use mm::page_table::with_user_root_manager;
use x86_64::structures::paging::{Page, PageTableFlags, PhysFrame};
use x86_64::{PhysAddr, VirtAddr};

// Linux x86-64 ptrace request constants.
pub const PTRACE_TRACEME: i64 = 0;
pub const PTRACE_PEEKTEXT: i64 = 1;
pub const PTRACE_PEEKDATA: i64 = 2;
pub const PTRACE_PEEKUSER: i64 = 3;
pub const PTRACE_POKETEXT: i64 = 4;
pub const PTRACE_POKEDATA: i64 = 5;
pub const PTRACE_POKEUSER: i64 = 6;
pub const PTRACE_CONT: i64 = 7;
pub const PTRACE_KILL: i64 = 8;
pub const PTRACE_SINGLESTEP: i64 = 9;
pub const PTRACE_GETREGS: i64 = 12;
pub const PTRACE_SETREGS: i64 = 13;
pub const PTRACE_GETFPREGS: i64 = 14;
pub const PTRACE_SETFPREGS: i64 = 15;
pub const PTRACE_ATTACH: i64 = 16;
pub const PTRACE_DETACH: i64 = 17;
pub const PTRACE_SYSCALL: i64 = 24;
pub const PTRACE_SETOPTIONS: i64 = 0x4200;
pub const PTRACE_GETEVENTMSG: i64 = 0x4201;
pub const PTRACE_GETSIGINFO: i64 = 0x4202;
pub const PTRACE_SETSIGINFO: i64 = 0x4203;
pub const PTRACE_GETREGSET: i64 = 0x4204;
pub const PTRACE_SETREGSET: i64 = 0x4205;
pub const PTRACE_SEIZE: i64 = 0x4206;
pub const PTRACE_INTERRUPT: i64 = 0x4207;
pub const PTRACE_LISTEN: i64 = 0x4208;
pub const PTRACE_GET_SYSCALL_INFO: i64 = 0x420e;

/// Linux `ptrace_syscall_info.op` values (`<linux/ptrace.h>`).
pub const PTRACE_SYSCALL_INFO_NONE: u8 = 0;
pub const PTRACE_SYSCALL_INFO_ENTRY: u8 = 1;
pub const PTRACE_SYSCALL_INFO_EXIT: u8 = 2;
pub const PTRACE_SYSCALL_INFO_SECCOMP: u8 = 3;
/// Linux `AUDIT_ARCH_X86_64` (`__AUDIT_ARCH_64BIT | __AUDIT_ARCH_LE | EM_X86_64`).
const PTRACE_AUDIT_ARCH_X86_64: u32 = 0xc000_003e;
/// Total size of Linux x86-64 `struct ptrace_syscall_info` (88 bytes).
const PTRACE_SYSCALL_INFO_MAX_BYTES: usize = 88;
const PTRACE_SYSCALL_INFO_NONE_BYTES: usize = 24;
const PTRACE_SYSCALL_INFO_ENTRY_BYTES: usize = 80;
const PTRACE_SYSCALL_INFO_EXIT_BYTES: usize = 33;
const PTRACE_SYSCALL_INFO_SECCOMP_BYTES: usize = 84;

/// Linux ELF note types for `PTRACE_GETREGSET` / `PTRACE_SETREGSET`.
pub const NT_PRSTATUS: u64 = 1;
pub const NT_PRFPREG: u64 = 2;
pub const NT_X86_XSTATE: u64 = 0x202;

/// Architectural legacy FXSAVE area size (`struct user_fpregs_struct`, 512 bytes).
const FPREGS_BYTES: usize = crate::fpu::FXSAVE_LEGACY_SIZE;
/// Minimal x86-64 XSAVE area size (512-byte FXSAVE + 64-byte XSAVE header, x87 + SSE).
const XSTATE_MIN_BYTES: usize = crate::fpu::FXSAVE_LEGACY_SIZE + crate::fpu::XSAVE_HEADER_SIZE;
/// Full x86-64 XSAVE area size (512-byte FXSAVE + 64-byte header + 256-byte AVX YMM_Hi128).
const XSTATE_MAX_BYTES: usize = crate::fpu::FPU_STATE_SIZE;
/// Byte offset of `mxcsr` inside FXSAVE area (u32).
const FXSAVE_MXCSR_OFFSET: usize = 24;
/// Byte offset of `mxcsr_mask` inside FXSAVE area (u32).
const FXSAVE_MXCSR_MASK_OFFSET: usize = 28;
/// Byte offset of FXSAVE reserved tail `[416..512)` (after XMM15).
const FXSAVE_RESERVED_TAIL_OFFSET: usize = 416;
/// Byte offset of Linux ptrace `xcr0` software field inside `NT_X86_XSTATE` (`I386_LINUX_XSAVE_XCR0_OFFSET`).
const XSTATE_PTRACE_XCR0_OFFSET: usize = 464;
/// Architectural default MXCSR mask (clears reserved bits that would `#GP` on `fxrstor`/`xrstor`).
const MXCSR_SAFE_MASK: u32 = 0x0000_ffbf;
/// Baseline XCR0 feature mask (`XFEATURE_MASK_FP | XFEATURE_MASK_SSE`).
const BASELINE_XCR0_MASK: u64 = crate::fpu::XCR0_X87 | crate::fpu::XCR0_SSE;

#[inline]
fn active_ptrace_xcr0_and_len() -> (u64, usize) {
    let hw = crate::fpu::xcr0_mask() & crate::fpu::XCR0_SUPPORTED_MASK;
    if (hw & crate::fpu::XCR0_AVX) != 0 {
        (hw | BASELINE_XCR0_MASK, XSTATE_MAX_BYTES)
    } else {
        (BASELINE_XCR0_MASK, XSTATE_MIN_BYTES)
    }
}

/// Supported Linux `PTRACE_O_*` option bits (strictly wired event producers).
pub const PTRACE_O_TRACESYSGOOD: u64 = 0x0000_0001;
pub const PTRACE_O_TRACEFORK: u64 = 0x0000_0002;
pub const PTRACE_O_TRACEVFORK: u64 = 0x0000_0004;
pub const PTRACE_O_TRACECLONE: u64 = 0x0000_0008;
pub const PTRACE_O_TRACEEXEC: u64 = 0x0000_0010;
pub const PTRACE_O_TRACEVFORKDONE: u64 = 0x0000_0020;
pub const PTRACE_O_TRACEEXIT: u64 = 0x0000_0040;
pub const PTRACE_O_EXITKILL: u64 = 0x0010_0000;
/// Linux `PTRACE_EVENT_*` wait status event codes (`(event << 16) | (SIGTRAP << 8) | 0x7f`).
pub const PTRACE_EVENT_FORK: u8 = 1;
pub const PTRACE_EVENT_VFORK: u8 = 2;
pub const PTRACE_EVENT_CLONE: u8 = 3;
pub const PTRACE_EVENT_EXEC: u8 = 4;
pub const PTRACE_EVENT_VFORK_DONE: u8 = 5;
pub const PTRACE_EVENT_EXIT: u8 = 6;
pub const PTRACE_EVENT_SECCOMP: u8 = 7;
/// `PTRACE_EVENT_STOP` wait status event code (`(PTRACE_EVENT_STOP << 16) | (sig << 8) | 0x7f`).
pub const PTRACE_EVENT_STOP: u8 = 128;
/// Linux `PTRACE_GETEVENTMSG` values for syscall-enter and syscall-exit stops.
pub const PTRACE_EVENTMSG_SYSCALL_ENTRY: u64 = 1;
pub const PTRACE_EVENTMSG_SYSCALL_EXIT: u64 = 2;

/// Valid Linux `PTRACE_O_*` option mask limited strictly to wired event producers.
/// Unwired `PTRACE_O_TRACESECCOMP` (`0x80`) and `PTRACE_O_SUSPEND_SECCOMP` (`0x200000`)
/// remain excluded so callers receive `EINVAL`.
pub const PTRACE_O_MASK: u64 = PTRACE_O_TRACESYSGOOD
    | PTRACE_O_TRACEFORK
    | PTRACE_O_TRACEVFORK
    | PTRACE_O_TRACECLONE
    | PTRACE_O_TRACEEXEC
    | PTRACE_O_TRACEVFORKDONE
    | PTRACE_O_TRACEEXIT
    | PTRACE_O_EXITKILL;

/// Linux x86-64 ptrace ABI 64-bit Ring-3 segment selectors (`__USER_CS = 0x33`,
/// `__USER_DS = 0x2b`). GDB/lldb distinguish 64-bit `i386:x86-64` from 32-bit
/// compat `i386` (`__USER32_CS = 0x23`) by inspecting `user_regs_struct.cs`.
const USER_CS: u64 = 0x33;
const USER_SS: u64 = 0x2b;

/// User-modifiable x86-64 RFLAGS bits (CF, PF, AF, ZF, SF, TF, DF, OF, RF, AC, ID).
/// Never allows changing IOPL, IF, NT, VM, VIF, or VIP.
const USER_EFLAGS_MASK: u64 = 0x0025_0dd5;
const RFLAGS_TF: u64 = 0x0100;
const RFLAGS_BASE: u64 = 0x0202; // IF | reserved bit 1

/// `CAP_SYS_PTRACE` bit in POSIX effective capability mask.
const CAP_SYS_PTRACE_BIT: u64 = 1u64 << 19;

/// Exact Linux x86-64 `struct user_regs_struct` (27 × u64 = 216 bytes).
const USER_REGS_COUNT: usize = 27;
const USER_REGS_BYTES: usize = USER_REGS_COUNT * 8;
const USER_DEBUGREG_OFFSET: u64 = 848; // offsetof(struct user, u_debugreg) on Linux x86-64
const USER_DEBUGREG_COUNT: u64 = 8;
const USER_DEBUGREG_END: u64 = USER_DEBUGREG_OFFSET + USER_DEBUGREG_COUNT * 8; // 912
const USER_STRUCT_MAX_BYTES: u64 = USER_DEBUGREG_END;
const USER_DEBUG_SPACE_TOP: u64 = 0x0000_8000_0000_0000;
const RFLAGS_RF: u64 = 1 << 16;
const DR6_BS: u64 = 1 << 14;
const DR7_GD: u64 = 1 << 13;
const DR7_RESERVED_1: u64 = 1 << 10;

#[inline]
const fn debugreg_len_bytes(len_bits: u64) -> u64 {
    match len_bits & 0x3 {
        0b00 => 1,
        0b01 => 2,
        0b10 => 8, // Intel SDM Vol. 3B Table 18-1: 8-byte watchpoint in 64-bit mode
        _ => 4,
    }
}

/// Validate a Ring-3 hardware breakpoint/watchpoint address and slot control
/// fields against canonical user-space bounds (`[addr, addr + len) <= USER_DEBUG_SPACE_TOP`).
fn validate_debug_addr_and_slot(
    addr: u64,
    enabled: bool,
    rw: u64,
    len_bits: u64,
) -> Result<(), SyscallError> {
    if addr >= USER_DEBUG_SPACE_TOP {
        return Err(SyscallError::EIO);
    }
    if enabled {
        if rw == 0b10 {
            // I/O port breakpoints require CR4.DE and are forbidden for Ring 3.
            return Err(SyscallError::EIO);
        }
        if rw == 0b00 && (len_bits & 0x3) != 0b00 {
            // Intel SDM: instruction execution breakpoints require LEN == 00 (1 byte).
            return Err(SyscallError::EIO);
        }
        let len = debugreg_len_bytes(len_bits);
        let end = addr.checked_add(len).ok_or(SyscallError::EIO)?;
        if end > USER_DEBUG_SPACE_TOP {
            return Err(SyscallError::EIO);
        }
    }
    Ok(())
}

/// Validate and normalize a user-supplied `DR7` control value:
/// - Rejects upper 32 bits (`>= 2^32`) and `GD` (bit 13).
/// - Rejects I/O breakpoints (`RW == 10`) and invalid exec lengths (`RW == 00, LEN != 00`)
///   on any enabled slot.
/// - Normalizes global enables (`G0..G3`) to local enables (`L0..L3`) and strips
///   `LE`/`GE`/reserved bits, preserving `RW`/`LEN` fields and setting architectural bit 10
///   whenever any slot is enabled.
fn sanitize_dr7(raw: u64) -> Result<u64, SyscallError> {
    if (raw >> 32) != 0 || (raw & DR7_GD) != 0 {
        return Err(SyscallError::EIO);
    }
    let mut clean: u64 = 0;
    let mut any_enabled = false;
    for i in 0..4usize {
        let local = (raw >> (i * 2)) & 1;
        let global = (raw >> (i * 2 + 1)) & 1;
        let enabled = (local | global) != 0;
        let rw = (raw >> (16 + i * 4)) & 0x3;
        let len_bits = (raw >> (18 + i * 4)) & 0x3;
        if enabled {
            if rw == 0b10 {
                return Err(SyscallError::EIO);
            }
            if rw == 0b00 && len_bits != 0 {
                return Err(SyscallError::EIO);
            }
            clean |= 1u64 << (i * 2); // normalize G_i -> L_i
            any_enabled = true;
        }
        clean |= (rw << (16 + i * 4)) | (len_bits << (18 + i * 4));
    }
    if any_enabled {
        clean |= DR7_RESERVED_1;
    }
    Ok(clean)
}

fn peek_tracee_debugreg(t: &Process, dr_idx: usize) -> Result<u64, SyscallError> {
    if dr_idx == 4 || dr_idx == 5 || dr_idx >= 8 {
        return Err(SyscallError::EIO);
    }
    let Some(dr) = t.debug_regs.as_deref() else {
        return Ok(0);
    };
    match dr_idx {
        0..=3 => Ok(dr.dr[dr_idx]),
        6 => Ok(dr.dr6),
        7 => Ok(dr.dr7),
        _ => Err(SyscallError::EIO),
    }
}

fn poke_tracee_debugreg(t: &mut Process, dr_idx: usize, data: u64) -> Result<(), SyscallError> {
    if dr_idx == 4 || dr_idx == 5 || dr_idx >= 8 {
        return Err(SyscallError::EIO);
    }
    let mut next = t.debug_regs.as_deref().copied().unwrap_or_default();
    match dr_idx {
        0..=3 => {
            let enabled = ((next.dr7 >> (dr_idx * 2)) & 0x3) != 0;
            let rw = (next.dr7 >> (16 + dr_idx * 4)) & 0x3;
            let len_bits = (next.dr7 >> (18 + dr_idx * 4)) & 0x3;
            validate_debug_addr_and_slot(data, enabled, rw, len_bits)?;
            next.dr[dr_idx] = data;
        }
        6 => {
            if data > u32::MAX as u64 {
                return Err(SyscallError::EIO);
            }
            next.dr6 = data;
        }
        7 => {
            let clean_dr7 = sanitize_dr7(data)?;
            for i in 0..4usize {
                if ((clean_dr7 >> (i * 2)) & 0x3) != 0 {
                    let rw = (clean_dr7 >> (16 + i * 4)) & 0x3;
                    let len_bits = (clean_dr7 >> (18 + i * 4)) & 0x3;
                    validate_debug_addr_and_slot(next.dr[i], true, rw, len_bits)?;
                }
            }
            next.dr7 = clean_dr7;
        }
        _ => return Err(SyscallError::EIO),
    }
    if next == crate::process::DebugRegs::default() {
        t.debug_regs = None;
    } else if let Some(slot) = t.debug_regs.as_deref_mut() {
        *slot = next;
    } else {
        let boxed = alloc::boxed::Box::try_new(next).map_err(|_| SyscallError::ENOMEM)?;
        t.debug_regs = Some(boxed);
    }
    Ok(())
}

/// Filter hardware `DR6` status bits against enabled `DR7` slots (Intel SDM §18.2.3),
/// update `dr.dr6`, and return `Some((bp_addr, is_exec_bp))` if any enabled hardware
/// breakpoint/watchpoint fired.
fn classify_hw_debug_hit(dr: &mut crate::process::DebugRegs, raw_dr6: u64) -> Option<(u64, bool)> {
    let mut enabled_mask = 0u64;
    for i in 0..4usize {
        if ((dr.dr7 >> (i * 2)) & 0x3) != 0 {
            enabled_mask |= 1u64 << i;
        }
    }
    let matched_mask = (raw_dr6 & 0x0f) & enabled_mask;
    dr.dr6 = (raw_dr6 & DR6_BS) | matched_mask;
    if matched_mask == 0 {
        return None;
    }
    let slot = matched_mask.trailing_zeros() as usize;
    let mut any_exec = false;
    for i in 0..4usize {
        if (matched_mask & (1u64 << i)) != 0 {
            let rw = (dr.dr7 >> (16 + i * 4)) & 0x3;
            if rw == 0b00 {
                any_exec = true;
            }
        }
    }
    Some((dr.dr[slot], any_exec))
}

/// Linux `PTRACE_GETREGS` / `PTRACE_SETREGS` wire representation (`[u64; 27]`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct UserRegs {
    pub words: [u64; USER_REGS_COUNT],
}

impl UserRegs {
    pub fn to_le_bytes(self) -> [u8; USER_REGS_BYTES] {
        let mut out = [0u8; USER_REGS_BYTES];
        for (i, w) in self.words.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    pub fn from_le_bytes(bytes: &[u8; USER_REGS_BYTES]) -> Self {
        let mut words = [0u64; USER_REGS_COUNT];
        for (i, w) in words.iter_mut().enumerate() {
            let mut b = [0u8; 8];
            b.copy_from_slice(&bytes[i * 8..(i + 1) * 8]);
            *w = u64::from_le_bytes(b);
        }
        Self { words }
    }
}

/// Validate that a tracee's `saved_frame_ptr` points inside its own live kernel stack.
fn tracee_saved_frame_mut(proc: &Process) -> Option<*mut SyscallFrame> {
    if proc.saved_frame_ptr == 0 || proc.saved_frame_owner != proc.pid as u64 {
        return None;
    }
    let ptr = proc.saved_frame_ptr;
    let stack_lo = proc.kernel_stack.as_u64();
    let stack_hi = proc.kernel_stack_top.as_u64();
    if stack_lo == 0 || stack_hi <= stack_lo {
        return None;
    }
    if (ptr & 0x7) != 0 {
        return None;
    }
    let end = ptr.checked_add(size_of::<SyscallFrame>() as u64)?;
    if ptr < stack_lo || end > stack_hi {
        return None;
    }
    Some(ptr as *mut SyscallFrame)
}

/// Snapshot tracee registers in Linux x86-64 `user_regs_struct` order.
///
/// Security: ONLY reads from a verified Ring-3 `SyscallFrame` pinned on the
/// stopped tracee's kernel stack. Never falls back to `proc.context`, which
/// holds the scheduler's kernel RIP/RSP continuation when blocked in kernel.
pub(crate) fn read_tracee_regs(proc: &Process) -> Result<UserRegs, SyscallError> {
    let Some(frame_ptr) = tracee_saved_frame_mut(proc) else {
        return Err(SyscallError::EIO);
    };
    let mut r = UserRegs::default();
    // SAFETY: `tracee_saved_frame_mut` validated `saved_frame_owner == proc.pid`,
    // alignment, and bounds within this stopped tracee's live kernel stack while
    // holding `proc`'s PCB lock.
    let f = unsafe { *frame_ptr };
    r.words[0] = f.r15;
    r.words[1] = f.r14;
    r.words[2] = f.r13;
    r.words[3] = f.r12;
    r.words[4] = f.rbp;
    r.words[5] = f.rbx;
    r.words[6] = f.r11;
    r.words[7] = f.r10;
    r.words[8] = f.r9;
    r.words[9] = f.r8;
    r.words[10] = f.rax;
    r.words[11] = f.rcx;
    r.words[12] = f.rdx;
    r.words[13] = f.rsi;
    r.words[14] = f.rdi;
    r.words[15] = proc.ptrace_orig_rax;
    let (rip, rflags) = proc
        .ptrace_irq_rip_rflags
        .rip_rflags()
        .unwrap_or((f.rcx, f.r11));
    r.words[16] = rip; // user RIP (from IRQ/Syscall overlay, or RCX on SYSCALL)
    r.words[17] = USER_CS;
    r.words[18] = rflags; // user RFLAGS (from IRQ/Syscall overlay, or R11 on SYSCALL)
    r.words[19] = f.rsp;
    r.words[20] = USER_SS;
    r.words[21] = proc.fs_base;
    r.words[22] = proc.gs_base;
    Ok(r)
}

/// Sanitize and write Linux x86-64 `user_regs_struct` back to a stopped tracee.
///
/// Security: ONLY writes to a verified Ring-3 `SyscallFrame` pinned on the
/// stopped tracee's kernel stack; fails with `EIO` if no user frame is saved,
/// preventing modification of `proc.context` kernel continuations.
pub(crate) fn write_tracee_regs(
    proc: &mut Process,
    new_regs: &UserRegs,
) -> Result<(), SyscallError> {
    let Some(frame_ptr) = tracee_saved_frame_mut(proc) else {
        return Err(SyscallError::EIO);
    };
    let new_rip = new_regs.words[16];
    let new_cs = new_regs.words[17];
    let new_rsp = new_regs.words[19];
    let new_ss = new_regs.words[20];
    let new_fs_base = new_regs.words[21];
    let new_gs_base = new_regs.words[22];

    // Security & Linux x86-64 `putreg` ABI: validate all segment selectors BEFORE
    // mutating any register state, rejecting null/non-user CS/SS and unsupported
    // non-zero DS/ES/FS/GS values (covers both `PTRACE_SETREGS` and `PTRACE_POKEUSER`).
    if new_cs == 0
        || new_ss == 0
        || (new_cs & 3) != 3
        || (new_ss & 3) != 3
        || new_cs != USER_CS
        || new_ss != USER_SS
        || new_regs.words[23] != 0
        || new_regs.words[24] != 0
        || new_regs.words[25] != 0
        || new_regs.words[26] != 0
    {
        return Err(SyscallError::EIO);
    }

    // Security: strictly enforce canonical lower-half Ring-3 addresses so a tracer
    // cannot point RIP/RSP/FS_BASE/GS_BASE into kernel space or non-canonical holes.
    let user_top = USER_SPACE_TOP as u64;
    if new_rip >= user_top
        || new_rsp >= user_top
        || new_fs_base >= user_top
        || new_gs_base >= user_top
    {
        return Err(SyscallError::EIO);
    }

    // SAFETY: validated above under PCB lock on a stopped tracee.
    let f = unsafe { &mut *frame_ptr };
    f.r15 = new_regs.words[0];
    f.r14 = new_regs.words[1];
    f.r13 = new_regs.words[2];
    f.r12 = new_regs.words[3];
    f.rbp = new_regs.words[4];
    f.rbx = new_regs.words[5];
    f.r10 = new_regs.words[7];
    f.r9 = new_regs.words[8];
    f.r8 = new_regs.words[9];
    f.rax = new_regs.words[10];
    f.rdx = new_regs.words[12];
    f.rsi = new_regs.words[13];
    f.rdi = new_regs.words[14];
    f.rsp = new_rsp;
    let new_rcx = new_regs.words[11];
    let new_r11 = new_regs.words[6];
    let base_rflags = proc
        .ptrace_irq_rip_rflags
        .rip_rflags()
        .map(|(_, rf)| rf)
        .unwrap_or(f.r11);
    let safe_rflags =
        (base_rflags & !USER_EFLAGS_MASK) | (new_regs.words[18] & USER_EFLAGS_MASK) | RFLAGS_BASE;
    if (safe_rflags & RFLAGS_TF) == 0 {
        // Explicit TF clear via `PTRACE_SETREGS`/`PTRACE_POKEUSER` disarms any
        // kernel-forced TF ownership.
        proc.ptrace_forced_tf = false;
    }
    if let Some((ov_rip, ov_rflags)) = proc.ptrace_irq_rip_rflags.rip_rflags_mut() {
        // `#DB`/IRQ stop or already-divergent syscall stop: keep RCX/R11 GPRs
        // strictly separate from RIP/RFLAGS.
        *ov_rip = new_rip;
        *ov_rflags = safe_rflags;
        f.rcx = new_rcx;
        f.r11 = new_r11;
    } else if new_rcx != new_rip || new_r11 != safe_rflags || (safe_rflags & RFLAGS_TF) != 0 {
        // Syscall stop where tracer edited RCX/R11 independently from RIP/RFLAGS,
        // or set `RFLAGS.TF` (which requires `IRETQ` so x86-64 executes one user
        // instruction before `#DB` instead of trapping immediately at `RIP` on
        // `SYSRETQ`): promote to a `Syscall` overlay carrying the task-owned frame
        // pointer so immediate reads observe all four values and syscall exit
        // returns via `IRETQ` even across reschedules.
        f.rcx = new_rcx;
        f.r11 = new_r11;
        proc.ptrace_irq_rip_rflags
            .set_syscall(new_rip, safe_rflags, frame_ptr as u64);
        if current_pid() == Some(proc.pid) {
            cpu_local::current_cpu().set_syscall_iretq_pending(true);
        }
    } else {
        f.rcx = new_rip;
        f.r11 = safe_rflags;
    }
    proc.ptrace_orig_rax = new_regs.words[15];
    proc.fs_base = new_fs_base;
    proc.gs_base = new_gs_base;
    crate::probes::cancel_uprobe_step_if_rip_changed(proc.pid, new_rip);
    Ok(())
}

/// Read a stopped tracee's 512-byte architectural legacy FXSAVE area (`struct user_fpregs_struct`).
pub(crate) fn read_tracee_fpregs(proc: &Process) -> [u8; FPREGS_BYTES] {
    if !proc.fpu_used {
        let mut init = [0u8; FPREGS_BYTES];
        // Architectural x87/SSE reset defaults: FCW = 0x037f, MXCSR = 0x1f80, MXCSR_MASK = 0xffbf.
        init[0..2].copy_from_slice(&0x037fu16.to_le_bytes());
        init[FXSAVE_MXCSR_OFFSET..FXSAVE_MXCSR_OFFSET + 4]
            .copy_from_slice(&0x1f80u32.to_le_bytes());
        init[FXSAVE_MXCSR_MASK_OFFSET..FXSAVE_MXCSR_MASK_OFFSET + 4]
            .copy_from_slice(&MXCSR_SAFE_MASK.to_le_bytes());
        return init;
    }
    let mut out = [0u8; FPREGS_BYTES];
    out.copy_from_slice(&proc.context.fx.data[..FPREGS_BYTES]);
    if u32::from_le_bytes(
        out[FXSAVE_MXCSR_MASK_OFFSET..FXSAVE_MXCSR_MASK_OFFSET + 4]
            .try_into()
            .unwrap(),
    ) == 0
    {
        out[FXSAVE_MXCSR_MASK_OFFSET..FXSAVE_MXCSR_MASK_OFFSET + 4]
            .copy_from_slice(&MXCSR_SAFE_MASK.to_le_bytes());
    }
    out
}

/// Write a stopped tracee's 512-byte legacy FXSAVE area, sanitizing `MXCSR` and
/// XSAVE header so `fxrstor`/`xrstor` never `#GP`s and observes the updated x87/SSE state.
pub(crate) fn write_tracee_fpregs(proc: &mut Process, raw: &[u8; FPREGS_BYTES]) {
    let mut sanitized = *raw;
    let mxcsr = u32::from_le_bytes(
        sanitized[FXSAVE_MXCSR_OFFSET..FXSAVE_MXCSR_OFFSET + 4]
            .try_into()
            .unwrap(),
    ) & MXCSR_SAFE_MASK;
    sanitized[FXSAVE_MXCSR_OFFSET..FXSAVE_MXCSR_OFFSET + 4].copy_from_slice(&mxcsr.to_le_bytes());
    sanitized[FXSAVE_MXCSR_MASK_OFFSET..FXSAVE_MXCSR_MASK_OFFSET + 4]
        .copy_from_slice(&MXCSR_SAFE_MASK.to_le_bytes());
    // Scrub full FXSAVE reserved tail `[416..512)` in the stored FXSAVE buffer.
    sanitized[FXSAVE_RESERVED_TAIL_OFFSET..FPREGS_BYTES].fill(0);
    proc.context.fx.data[..FPREGS_BYTES].copy_from_slice(&sanitized);
    // Keep XSAVE header valid (standard format, xcomp_bv = 0, reserved = 0, x87|SSE active).
    let (active_xcr0, _) = active_ptrace_xcr0_and_len();
    let cur_xstate_bv = u64::from_le_bytes(
        proc.context.fx.data[FPREGS_BYTES..FPREGS_BYTES + 8]
            .try_into()
            .unwrap(),
    );
    let new_xstate_bv = (cur_xstate_bv & active_xcr0) | BASELINE_XCR0_MASK;
    proc.context.fx.data[FPREGS_BYTES..FPREGS_BYTES + 8]
        .copy_from_slice(&new_xstate_bv.to_le_bytes());
    proc.context.fx.data[FPREGS_BYTES + 8..XSTATE_MIN_BYTES].fill(0);
    proc.fpu_used = true;
    cpu_local::clear_fpu_owner_all_cpus(proc.pid);
}

/// Read a stopped tracee's Linux `NT_X86_XSTATE` XSAVE area (`(buf, active_len)`).
///
/// Linux exposes `xcr0` in the FXSAVE software-usable field at offset 464
/// (`I386_LINUX_XSAVE_XCR0_OFFSET`) and `xstate_bv` at offset 512.
pub(crate) fn read_tracee_xstate(proc: &Process) -> ([u8; XSTATE_MAX_BYTES], usize) {
    let (active_xcr0, xstate_len) = active_ptrace_xcr0_and_len();
    let mut out = [0u8; XSTATE_MAX_BYTES];
    let fpregs = read_tracee_fpregs(proc);
    out[..XSTATE_PTRACE_XCR0_OFFSET].copy_from_slice(&fpregs[..XSTATE_PTRACE_XCR0_OFFSET]);
    out[XSTATE_PTRACE_XCR0_OFFSET..XSTATE_PTRACE_XCR0_OFFSET + 8]
        .copy_from_slice(&active_xcr0.to_le_bytes());
    if proc.fpu_used {
        let bv = u64::from_le_bytes(
            proc.context.fx.data[FPREGS_BYTES..FPREGS_BYTES + 8]
                .try_into()
                .unwrap(),
        ) & active_xcr0;
        out[FPREGS_BYTES..FPREGS_BYTES + 8].copy_from_slice(&bv.to_le_bytes());
        // Only expose YMM_Hi128 when the AVX component is marked active in xstate_bv;
        // otherwise leave zeros (architectural init state) to avoid leaking stale YMM halves.
        if xstate_len > XSTATE_MIN_BYTES && (bv & crate::fpu::XCR0_AVX) != 0 {
            out[XSTATE_MIN_BYTES..xstate_len]
                .copy_from_slice(&proc.context.fx.data[XSTATE_MIN_BYTES..xstate_len]);
        }
    } else {
        out[FPREGS_BYTES..FPREGS_BYTES + 8].copy_from_slice(&BASELINE_XCR0_MASK.to_le_bytes());
    }
    (out, xstate_len)
}

/// Write a stopped tracee's Linux `NT_X86_XSTATE` XSAVE area, sanitizing `MXCSR`,
/// `xstate_bv`, `xcomp_bv`, and reserved header bytes so `xrstor` never `#GP`s.
pub(crate) fn write_tracee_xstate(proc: &mut Process, raw: &[u8], active_xcr0: u64) {
    let mut fpregs = read_tracee_fpregs(proc);
    let fx_copy = raw.len().min(XSTATE_PTRACE_XCR0_OFFSET);
    fpregs[..fx_copy].copy_from_slice(&raw[..fx_copy]);
    write_tracee_fpregs(proc, &fpregs);
    if raw.len() >= XSTATE_MIN_BYTES {
        let bv = u64::from_le_bytes(raw[FPREGS_BYTES..FPREGS_BYTES + 8].try_into().unwrap())
            & active_xcr0;
        proc.context.fx.data[FPREGS_BYTES..FPREGS_BYTES + 8].copy_from_slice(&bv.to_le_bytes());
        proc.context.fx.data[FPREGS_BYTES + 8..XSTATE_MIN_BYTES].fill(0);
        if (bv & crate::fpu::XCR0_AVX) == 0 {
            proc.context.fx.data[XSTATE_MIN_BYTES..XSTATE_MAX_BYTES].fill(0);
        } else if raw.len() > XSTATE_MIN_BYTES {
            let ymm_copy = raw.len().min(XSTATE_MAX_BYTES) - XSTATE_MIN_BYTES;
            proc.context.fx.data[XSTATE_MIN_BYTES..XSTATE_MIN_BYTES + ymm_copy]
                .copy_from_slice(&raw[XSTATE_MIN_BYTES..XSTATE_MIN_BYTES + ymm_copy]);
        }
    }
}

/// Set or clear `RFLAGS.TF` (single-step trap flag) on a stopped tracee's
/// verified user-mode frame. Never modifies kernel `proc.context`.
///
/// Mirrors Linux `user_enable_single_step` / `user_disable_single_step`
/// (`TIF_FORCED_TF`): sets `ptrace_forced_tf` ONLY when `PTRACE_SINGLESTEP`
/// actually introduces `TF` (i.e., `TF` was clear beforehand), and clears
/// `RFLAGS.TF` on disarm only when `ptrace_forced_tf` is set so pre-existing
/// user or `PTRACE_SETREGS` `TF` is preserved.
fn set_tracee_single_step(proc: &mut Process, enable: bool) -> Result<(), SyscallError> {
    if !enable {
        proc.ptrace_single_step = false;
        if proc.ptrace_forced_tf {
            proc.ptrace_forced_tf = false;
            if let Some((_, ov_rflags)) = proc.ptrace_irq_rip_rflags.rip_rflags_mut() {
                *ov_rflags &= !RFLAGS_TF;
            } else if let Some(frame_ptr) = tracee_saved_frame_mut(proc) {
                // SAFETY: validated inside tracee's kernel stack under PCB lock.
                unsafe {
                    (*frame_ptr).r11 &= !RFLAGS_TF;
                }
            }
        }
        // If `RFLAGS.TF` remains set on an ordinary syscall frame (e.g. user-owned
        // `TF` preserved across `PTRACE_CONT`), still select `IRETQ` so x86-64
        // executes the next user instruction before raising `#DB`.
        if proc.ptrace_irq_rip_rflags.is_none() {
            if let Some(frame_ptr) = tracee_saved_frame_mut(proc) {
                // SAFETY: validated inside tracee's kernel stack under PCB lock.
                let (rip, rflags) = unsafe { ((*frame_ptr).rcx, (*frame_ptr).r11) };
                if (rflags & RFLAGS_TF) != 0 {
                    proc.ptrace_irq_rip_rflags
                        .set_syscall(rip, rflags, frame_ptr as u64);
                    if current_pid() == Some(proc.pid) {
                        cpu_local::current_cpu().set_syscall_iretq_pending(true);
                    }
                }
            }
        }
        return Ok(());
    }

    if let Some((_, ov_rflags)) = proc.ptrace_irq_rip_rflags.rip_rflags_mut() {
        if (*ov_rflags & RFLAGS_TF) == 0 {
            *ov_rflags |= RFLAGS_TF;
            proc.ptrace_forced_tf = true;
        }
        proc.ptrace_single_step = true;
        Ok(())
    } else if let Some(frame_ptr) = tracee_saved_frame_mut(proc) {
        // SAFETY: validated inside tracee's kernel stack under PCB lock.
        let f = unsafe { &*frame_ptr };
        let new_rflags = if (f.r11 & RFLAGS_TF) == 0 {
            proc.ptrace_forced_tf = true;
            f.r11 | RFLAGS_TF
        } else {
            f.r11
        };
        // x86-64 `SYSRETQ` raises `#DB` immediately at `RIP` before executing
        // the next instruction when `TF=1`, whereas `IRETQ` steps one user
        // instruction first. Promote every `TF=1` syscall exit to `IRETQ`.
        proc.ptrace_irq_rip_rflags
            .set_syscall(f.rcx, new_rflags, frame_ptr as u64);
        if current_pid() == Some(proc.pid) {
            cpu_local::current_cpu().set_syscall_iretq_pending(true);
        }
        proc.ptrace_single_step = true;
        Ok(())
    } else {
        Err(SyscallError::EIO)
    }
}

/// Take any pending `PtraceRipRflags::Syscall` overlay `(rip, rflags, frame_ptr)`
/// on the current task so `arch::syscall::syscall_dispatcher_bridge` returns via
/// `IRETQ` instead of `SYSRETQ` whenever `RCX`/`R11` diverged from `RIP`/`RFLAGS`,
/// even if a reschedule (`sched_yield`/preemption) cleared the per-CPU frame slot.
pub fn take_current_syscall_iretq() -> Option<(u64, u64, u64)> {
    let Some(pid) = current_pid() else {
        cpu_local::current_cpu().set_syscall_iretq_pending(false);
        return None;
    };
    let Some(proc_arc) = get_process(pid) else {
        cpu_local::current_cpu().set_syscall_iretq_pending(false);
        return None;
    };
    let mut proc = proc_arc.lock();
    let taken = proc.ptrace_irq_rip_rflags.take_syscall();
    cpu_local::current_cpu().set_syscall_iretq_pending(false);
    taken
}

/// Non-blocking variant of [`take_current_syscall_iretq`] safe to call with
/// interrupts disabled (`IF=0`) at the final syscall-return boundary.
///
/// Returns `Ok(Some(...))` if an overlay was taken, `Ok(None)` if this task
/// has no pending syscall IRETQ overlay, or `Err(())` if `PROCESS_TABLE` or
/// the PCB lock was transiently contended (caller must briefly unmask IRQs and
/// retry).
pub fn try_take_current_syscall_iretq() -> Result<Option<(u64, u64, u64)>, ()> {
    let Some(pid) = current_pid() else {
        cpu_local::current_cpu().set_syscall_iretq_pending(false);
        return Ok(None);
    };
    match crate::process::try_with_process_ref(pid, |proc_arc| {
        let mut proc = proc_arc.try_lock().ok_or(())?;
        let taken = proc.ptrace_irq_rip_rflags.take_syscall();
        cpu_local::current_cpu().set_syscall_iretq_pending(false);
        Ok(taken)
    }) {
        Some(Some(res)) => res,
        Some(None) => {
            cpu_local::current_cpu().set_syscall_iretq_pending(false);
            Ok(None)
        }
        None => Err(()),
    }
}

/// Translate a sender's global PID (`sender_global_tgid`) into the tracee's
/// owning PID namespace, matching Linux `send_signal_locked` (`task_tgid_nr_ns`).
///
/// - When tracer and tracee share a PID namespace (root or nested), this returns
///   the sender's namespace-visible PID.
/// - When a tracer in an ancestor PID namespace signals a tracee in a child PID
///   namespace, the sender is not mapped in the child namespace, yielding `0`.
/// - If `target_pid_ns_chain` is empty (synthetic unit-test PCBs), falls back
///   to `sender_global_tgid`.
fn translate_pid_for_tracee_ns(
    target_pid_ns_chain: &[crate::pid_namespace::PidNamespaceMembership],
    sender_global_tgid: ProcessId,
) -> ProcessId {
    match crate::pid_namespace::owning_namespace(target_pid_ns_chain) {
        Some(target_ns) => {
            crate::pid_namespace::pid_in_namespace(&target_ns, sender_global_tgid).unwrap_or(0)
        }
        None => sender_global_tgid,
    }
}

/// Build a 128-byte Linux `siginfo_t` buffer for a synthetic ptrace stop signal
/// with an explicit `si_code` (e.g., `SI_USER = 0`, `SIGTRAP`, `SIGTRAP | 0x80`,
/// or `(PTRACE_EVENT_* << 8) | SIGTRAP`).
pub(crate) fn make_ptrace_siginfo_with_code(
    sig: u8,
    si_code: i32,
    sender_pid: ProcessId,
    sender_uid: u32,
) -> [u8; 128] {
    let mut buf = [0u8; 128];
    buf[0..4].copy_from_slice(&(sig as i32).to_le_bytes()); // si_signo
    buf[8..12].copy_from_slice(&si_code.to_le_bytes()); // si_code
    buf[16..20].copy_from_slice(&(sender_pid as i32).to_le_bytes()); // si_pid
    buf[20..24].copy_from_slice(&sender_uid.to_le_bytes()); // si_uid
    buf
}

/// Build a 128-byte Linux `siginfo_t` buffer for a synthetic ptrace stop signal
/// with `si_code = SI_USER (0)`.
pub(crate) fn make_ptrace_siginfo(sig: u8, sender_pid: ProcessId, sender_uid: u32) -> [u8; 128] {
    make_ptrace_siginfo_with_code(sig, 0, sender_pid, sender_uid)
}

/// Build a 128-byte Linux `siginfo_t` buffer for a `SIGTRAP` trap (`TRAP_BRKPT`
/// or `TRAP_TRACE`) encoding the architectural trap address in `_sigfault.si_addr`.
fn make_ptrace_trap_siginfo(si_code: i32, trap_addr: u64) -> [u8; 128] {
    let mut buf = [0u8; 128];
    crate::signal::SigInfo::for_trap(si_code, trap_addr).write_wire_bytes(&mut buf);
    buf
}

/// Encode a kernel `SigInfo` (including `SI_QUEUE`/`si_value` and `_sigfault.si_addr`)
/// into the 128-byte Linux x86-64 `siginfo_t` representation exposed via `PTRACE_GETSIGINFO`.
pub(crate) fn siginfo_to_ptrace_bytes(sig: Signal, si: &crate::signal::SigInfo) -> [u8; 128] {
    let mut normalized = *si;
    if normalized.signo == 0 {
        normalized.signo = sig.as_i32();
    }
    let mut buf = [0u8; 128];
    normalized.write_wire_bytes(&mut buf);
    buf
}

/// Decode a 128-byte Linux x86-64 `siginfo_t` buffer (including any edits made
/// via `PTRACE_SETSIGINFO`) back into a kernel `SigInfo` for handler delivery.
pub(crate) fn ptrace_bytes_to_siginfo(sig: Signal, buf: &[u8; 128]) -> crate::signal::SigInfo {
    crate::signal::SigInfo::from_wire_bytes(sig.as_i32(), buf)
}

/// Validate a user address range `[addr, addr + 8)` for `PTRACE_PEEK*`/`POKE*`.
#[inline]
fn validate_tracee_word_addr(addr: u64) -> Result<u64, SyscallError> {
    let end = addr.checked_add(8).ok_or(SyscallError::EIO)?;
    if addr < MMAP_MIN_ADDR as u64 || end > USER_SPACE_TOP as u64 {
        return Err(SyscallError::EIO);
    }
    Ok(addr)
}

/// Copy `len` bytes between direct-mapped physical page addresses and a kernel
/// buffer using an opaque x86-64 `rep movsb` instruction over raw pointers,
/// without constructing `&[u8]` or `&mut [u8]` references over pages that a
/// running `CLONE_VM` sibling or another process with a `MAP_SHARED` mapping
/// may concurrently read or write.
///
/// # Safety
///
/// Both `[src, src + len)` and `[dst, dst + len)` must be valid, non-overlapping
/// kernel-accessible virtual addresses pinned for the duration of the copy.
#[inline]
unsafe fn copy_tracee_direct_map_bytes(dst: *mut u8, src: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        core::arch::asm!(
            "rep movsb",
            inout("rdi") dst => _,
            inout("rsi") src => _,
            inout("rcx") len => _,
            options(nostack, preserves_flags),
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        for i in 0..len {
            let b = core::ptr::read_volatile(src.add(i));
            core::ptr::write_volatile(dst.add(i), b);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ElfDemandReadAction {
    /// Absent page lies wholly beyond `p_filesz` (pure anonymous BSS); synthesize zeros
    /// without materializing physical frames or charging the target's cgroup.
    FillZero,
    /// Page contains file-backed bytes; fault it in via `handle_elf_demand_page_fault_checked`.
    FaultIn,
}

#[inline]
fn classify_elf_demand_read(
    mm: &crate::process::MmState,
    page_base: usize,
) -> Option<ElfDemandReadAction> {
    let seg = mm.elf_demand_segments.as_deref().and_then(|segs| {
        segs.iter()
            .find(|s| page_base >= s.page_base && page_base < s.page_end)
    })?;
    if crate::elf_loader::compute_elf_page_slice(
        seg.seg_vaddr,
        seg.file_offset,
        seg.filesz,
        page_base,
    )
    .is_none()
    {
        Some(ElfDemandReadAction::FillZero)
    } else {
        Some(ElfDemandReadAction::FaultIn)
    }
}

/// Classify a write to an absent page against `MmState::elf_demand_segments`.
/// Returns `Some(Ok(enforce_write_perm))` to fault the page in, `Some(Err(EFAULT))`
/// when a non-forced write targets a read-only demand ELF segment, or `None` when
/// `page_base` is outside `elf_demand_segments`.
#[inline]
fn classify_elf_demand_write(
    mm: &crate::process::MmState,
    page_base: usize,
    force_write: bool,
) -> Option<Result<bool, SyscallError>> {
    let seg = mm.elf_demand_segments.as_deref().and_then(|segs| {
        segs.iter()
            .find(|s| page_base >= s.page_base && page_base < s.page_end)
    })?;
    if !seg.prot_write && !force_write {
        Some(Err(SyscallError::EFAULT))
    } else {
        Some(Ok(!force_write))
    }
}

/// Read an 8-byte word from a stopped tracee's address space.
/// Follows canonical `Process -> MmState -> (SharedAnonRegion | AS_PT_LOCKS)` lock ordering.
fn peek_tracee_word(
    target_arc: &ProcessArc,
    caller_pid: ProcessId,
    caller_gen: u64,
    caller_has_ptrace: bool,
    caller_user_ns: &Arc<crate::user_namespace::UserNamespace>,
    addr: u64,
) -> Result<u64, SyscallError> {
    validate_tracee_word_addr(addr)?;
    let mut out = [0u8; 8];
    let mut copied = 0usize;

    enum PeekPresent {
        Present,
        SwapPte(u64),
        NotPresent,
    }
    enum PeekStep {
        Advanced(usize),
        NeedsSwapIn(usize, u64),
        NeedsElfDemand(ProcessId, u64, usize, u64),
        Err(SyscallError),
    }

    while copied < 8 {
        let step = 'step: {
            let proc = target_arc.lock();
            if proc.tracer_pid != Some(caller_pid)
                || proc.tracer_generation != caller_gen
                || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
                || !proc.ptrace_stopped
            {
                break 'step PeekStep::Err(SyscallError::ESRCH);
            }
            let root_phys = proc.memory_space as u64;
            if root_phys == 0 {
                break 'step PeekStep::Err(SyscallError::EIO);
            }
            let mm_guard = proc.mm.lock();
            let caller_ns_covers_mm = Arc::ptr_eq(caller_user_ns, &mm_guard.user_ns)
                || crate::signal::user_namespace_is_strict_ancestor(
                    caller_user_ns,
                    &mm_guard.user_ns,
                );
            if !ptrace_mm_access_permits(mm_guard.dumpable, caller_has_ptrace, caller_ns_covers_mm)
            {
                break 'step PeekStep::Err(SyscallError::EIO);
            }

            let cur = addr + copied as u64;
            let page_base = (cur & !0xfff) as usize;
            let page = Page::containing_address(VirtAddr::new(cur));
            let page_off = (cur & 0xfff) as usize;
            let chunk = (8 - copied).min(4096 - page_off);

            // Step 1: Try present leaf PTE under `AS_PT_LOCK`.
            // SAFETY: `proc` and `proc.mm` locks pin `root_phys` alive; read-only walk.
            // Never touch direct-map-unmapped `memfd_secret(447)` regions from ptrace.
            if mm_guard.is_secret_page(page_base) {
                break 'step PeekStep::Err(SyscallError::EIO);
            }
            let present_res = unsafe {
                with_user_root_manager(root_phys, |mgr| -> Result<PeekPresent, SyscallError> {
                    match mgr.lookup_present_leaf_mut(page) {
                        Ok(leaf) => {
                            let flags = leaf.flags();
                            if !flags
                                .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
                            {
                                return Err(SyscallError::EIO);
                            }
                            let phys = leaf.frame().start_address() + page_off as u64;
                            let direct = mm::try_phys_to_virt(phys, chunk as u64)
                                .ok_or(SyscallError::EIO)?;
                            // SAFETY: `direct` is bounds-checked within the direct map of a present
                            // 4 KiB user frame pinned under `MmState` + `AS_PT_LOCK`; copy via raw
                            // addresses without constructing `&[u8]` over concurrently writable memory.
                            copy_tracee_direct_map_bytes(
                                out.as_mut_ptr().add(copied),
                                direct.as_ptr::<u8>(),
                                chunk,
                            );
                            Ok(PeekPresent::Present)
                        }
                        Err(_) => {
                            if let Some(mm::page_table::UserLeafEntry::Huge2M { frame, flags }) =
                                mgr.inspect_user_leaf(VirtAddr::new(cur))
                            {
                                if !flags.contains(
                                    PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE,
                                ) {
                                    return Err(SyscallError::EIO);
                                }
                                let huge_off = cur & ((mm::HUGE_PAGE_2M_SIZE as u64) - 1);
                                let phys = frame.start_address() + huge_off;
                                let direct = mm::try_phys_to_virt(phys, chunk as u64)
                                    .ok_or(SyscallError::EIO)?;
                                copy_tracee_direct_map_bytes(
                                    out.as_mut_ptr().add(copied),
                                    direct.as_ptr::<u8>(),
                                    chunk,
                                );
                                return Ok(PeekPresent::Present);
                            }
                            if let Some(raw) = mgr.read_raw_user_pte(VirtAddr::new(cur)) {
                                if mm::page_table::is_swap_pte(raw) {
                                    return Ok(PeekPresent::SwapPte(raw));
                                }
                            }
                            Ok(PeekPresent::NotPresent)
                        }
                    }
                })
            };
            let present_state = match present_res {
                Some(Ok(state)) => state,
                Some(Err(e)) => break 'step PeekStep::Err(e),
                None => break 'step PeekStep::Err(SyscallError::EIO),
            };
            match present_state {
                PeekPresent::Present => PeekStep::Advanced(chunk),
                PeekPresent::SwapPte(raw) => PeekStep::NeedsSwapIn(page_base, raw),
                PeekPresent::NotPresent => {
                    // Step 2 (outside `AS_PT_LOCK`): resolve nonresident `MAP_SHARED | MAP_ANONYMOUS`
                    // backing pages (reading from the shared physical frame if already materialized
                    // by a parent/sibling, or zeroes if untouched) and demand-paged private anon VMAs.
                    let shared_lookup = mm_guard
                        .shared_regions
                        .range(..=page_base)
                        .next_back()
                        .and_then(|(&region_base, region)| {
                            let index = (page_base - region_base) / 0x1000;
                            if index >= region.page_count {
                                return None;
                            }
                            let entry = mm_guard.mmap_regions.get(&region_base).copied()?;
                            if !entry.is_shared()
                                || entry.is_prot_none()
                                || entry.has_transient()
                                || entry.len() != region.page_count * 0x1000
                            {
                                return None;
                            }
                            Some((Arc::clone(region), index))
                        });
                    if let Some((region, index)) = shared_lookup {
                        let res = region.with_slot_ref(index, |slot| -> Result<(), SyscallError> {
                            if let Some(shared) = slot {
                                let phys = PhysAddr::new(shared.phys_addr as u64) + page_off as u64;
                                let direct = mm::try_phys_to_virt(phys, chunk as u64)
                                    .ok_or(SyscallError::EIO)?;
                                // SAFETY: `region.pages` lock + `mm_guard` pin `shared.phys_addr` alive;
                                // copy via raw addresses without constructing `&[u8]` over shared memory.
                                unsafe {
                                    copy_tracee_direct_map_bytes(
                                        out.as_mut_ptr().add(copied),
                                        direct.as_ptr::<u8>(),
                                        chunk,
                                    );
                                }
                            } else {
                                out[copied..copied + chunk].fill(0);
                            }
                            Ok(())
                        });
                        if let Err(e) = res {
                            break 'step PeekStep::Err(e);
                        }
                    } else if let Some(action) = classify_elf_demand_read(&mm_guard, page_base) {
                        match action {
                            ElfDemandReadAction::FillZero => {
                                out[copied..copied + chunk].fill(0);
                            }
                            ElfDemandReadAction::FaultIn => {
                                break 'step PeekStep::NeedsElfDemand(
                                    proc.pid,
                                    proc.generation,
                                    page_base,
                                    mm_guard.mm_exec_gen,
                                );
                            }
                        }
                    } else {
                        let is_lazy_zero =
                            mm_guard
                                .vma_containing(page_base)
                                .is_some_and(|(_, entry)| {
                                    let f = entry.flags();
                                    (f & super::memory::MMAP_REGION_FLAG_LAZY_ANON) != 0
                                        && (f & super::memory::MMAP_REGION_FLAG_PROT_NONE) == 0
                                        && (f & super::memory::MMAP_REGION_FLAG_TRANSIENT_MASK) == 0
                                });
                        if !is_lazy_zero {
                            break 'step PeekStep::Err(SyscallError::EIO);
                        }
                        out[copied..copied + chunk].fill(0);
                    }
                    PeekStep::Advanced(chunk)
                }
            }
        };

        match step {
            PeekStep::Advanced(n) => copied += n,
            PeekStep::NeedsSwapIn(page_base, raw) => {
                match crate::swap::swap_in_remote_page(target_arc, page_base, raw) {
                    Ok(_) => {}
                    Err(crate::swap::SwapInError::Retry) => {
                        if wait_should_abort(caller_pid) {
                            return Err(SyscallError::EINTR);
                        }
                        crate::force_reschedule();
                    }
                    Err(crate::swap::SwapInError::Fatal) => return Err(SyscallError::EIO),
                }
            }
            PeekStep::NeedsElfDemand(target_pid, target_gen, page_base, exec_gen) => {
                match crate::fork::handle_elf_demand_page_fault_checked(
                    target_pid, target_gen, page_base, exec_gen, false, false,
                ) {
                    Ok(_) => {}
                    Err(crate::fork::ElfDemandFaultError::DeferredIoThrottle) => {
                        return Err(SyscallError::EAGAIN);
                    }
                    Err(crate::fork::ElfDemandFaultError::Retry) => {
                        if wait_should_abort(caller_pid) {
                            return Err(SyscallError::EINTR);
                        }
                        crate::force_reschedule();
                    }
                    Err(crate::fork::ElfDemandFaultError::Interrupted) => {
                        return Err(SyscallError::EINTR);
                    }
                    Err(
                        crate::fork::ElfDemandFaultError::Bus
                        | crate::fork::ElfDemandFaultError::OutOfMemory
                        | crate::fork::ElfDemandFaultError::Fatal,
                    ) => return Err(SyscallError::EIO),
                }
            }
            PeekStep::Err(e) => return Err(e),
        }
    }
    Ok(u64::from_le_bytes(out))
}

/// Compute replacement leaf PTE flags when breaking CoW during `POKETEXT`/`POKEDATA`.
///
/// - Writable-intent CoW (`cow_flag()` set): remove both CoW bits and restore `WRITABLE`.
/// - Read-only private CoW (`cow_readonly_flag()` alone, e.g. fork-shared text):
///   remove both CoW bits while RETAINING the read-only user PTE (do not add `WRITABLE`).
#[inline]
pub(crate) fn ptrace_cow_broken_flags(flags: PageTableFlags) -> PageTableFlags {
    let is_writable_cow = flags.contains(cow_flag());
    let mut new_flags = flags;
    new_flags.remove(cow_flag());
    new_flags.remove(cow_readonly_flag());
    if is_writable_cow && !new_flags.contains(mm::page_table::PTE_UFFD_WP) {
        new_flags.insert(PageTableFlags::WRITABLE);
    }
    new_flags
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SharedCacheWrite {
    None,
    MarkDirty,
    Transient,
}

/// The direct-map store bypasses the user PTE. Carry its dirty bit into
/// the normal msync/munmap harvest only for a stable shared page-cache
/// mapping; reject mappings undergoing transient unmap/mprotect/mremap
/// teardown so a remote store can never race past dirty-bit harvest.
fn shared_cache_write_state(mm: &crate::process::MmState, va: usize) -> SharedCacheWrite {
    let is_shared_file = mm
        .file_regions
        .range(..=va)
        .next_back()
        .is_some_and(|(&base, fr)| va - base < fr.len && fr.shared && fr.shared_pages.is_some());
    if !is_shared_file {
        return SharedCacheWrite::None;
    }
    match mm.vma_containing(va) {
        Some((_, entry)) if !entry.has_transient() => SharedCacheWrite::MarkDirty,
        _ => SharedCacheWrite::Transient,
    }
}

/// Returns `true` when `page_base` / `frame` belongs to an internal or
/// read-only shared kernel mapping (`[vvar, vdso]`, `EXEC_STUB_VA`, or
/// `memfd_secret`) that ptrace / `process_vm_writev` must never overwrite.
#[inline]
fn is_protected_remote_write_page(
    mm: &crate::process::MmState,
    page_base: usize,
    frame: PhysFrame,
) -> bool {
    (mm.vvar_va != 0 && page_base == mm.vvar_va)
        || (mm.vdso_va != 0 && page_base == mm.vdso_va)
        || page_base == super::exec::EXEC_STUB_VA as usize
        || crate::vdso::is_shared_frame(frame)
        || mm.is_secret_page(page_base)
}

/// Write an 8-byte word into a stopped tracee's address space, breaking both
/// writable and read-only private CoW frames when needed, honoring concurrent
/// `fork_in_progress` reservations, charging newly allocated page tables to the
/// tracee's cgroup, resolving nonresident `MAP_SHARED | MAP_ANONYMOUS` backing
/// pages, and refusing writes into shared read-only mappings.
///
/// Safety: every replaced old frame keeps its `PAGE_REF_COUNT` reference alive
/// until AFTER the cross-CPU TLB shootdown completes on EVERY exit path
/// (including an error on the second page of a cross-page word).
fn poke_tracee_word(
    target_arc: &ProcessArc,
    caller_pid: ProcessId,
    caller_gen: u64,
    caller_has_ptrace: bool,
    caller_user_ns: &Arc<crate::user_namespace::UserNamespace>,
    addr: u64,
    val: u64,
) -> Result<(), SyscallError> {
    validate_tracee_word_addr(addr)?;
    let bytes = val.to_le_bytes();
    // Each entry holds `(old_phys, old_frame)` for a CoW replacement whose
    // `PAGE_REF_COUNT.release(old_phys)` MUST wait until after TLB shootdown.
    let mut deferred_release: [Option<(usize, PhysFrame)>; 2] = [None, None];
    let mut deferred_release_len = 0usize;
    let mut flush_root_phys: u64 = 0;
    let mut flush_start: usize = usize::MAX;
    let mut flush_end: usize = 0;
    let mut need_tlb_flush = false;
    let mut written = 0usize;

    enum ChunkOutcome {
        Advanced(usize),
        NeedsSwapIn(usize, u64),
        NeedsElfDemand(ProcessId, u64, usize, u64),
        NeedsHugeSplit(usize, alloc::sync::Arc<crate::process::MmLock>),
        Retry,
        Err(SyscallError),
    }

    let write_outcome: Result<(), SyscallError> = loop {
        if written >= 8 {
            break Ok(());
        }
        let step = 'step: {
            let proc = target_arc.lock();
            if proc.tracer_pid != Some(caller_pid)
                || proc.tracer_generation != caller_gen
                || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
                || !proc.ptrace_stopped
            {
                break 'step ChunkOutcome::Err(SyscallError::ESRCH);
            }
            let root_phys = proc.memory_space as u64;
            let user_root_phys = proc.user_memory_space as u64;
            let target_cgroup_id = proc.cgroup_id;
            if root_phys == 0 {
                break 'step ChunkOutcome::Err(SyscallError::EIO);
            }
            let mut mm_guard = proc.mm.lock();
            let caller_ns_covers_mm = Arc::ptr_eq(caller_user_ns, &mm_guard.user_ns)
                || crate::signal::user_namespace_is_strict_ancestor(
                    caller_user_ns,
                    &mm_guard.user_ns,
                );
            if !ptrace_mm_access_permits(mm_guard.dumpable, caller_has_ptrace, caller_ns_covers_mm)
            {
                break 'step ChunkOutcome::Err(SyscallError::EIO);
            }
            // Honor any sibling thread's active `fork_inner` reservation or
            // in-flight `swap_out_in_progress` snapshot before mutating page
            // tables or writing via the direct map (which bypasses user PTE
            // `PTE_SWAP_WP` and `DIRTY`).
            if mm_guard.fork_in_progress || mm_guard.swap_out_in_progress {
                ChunkOutcome::Retry
            } else {
                let cur = addr + written as u64;
                let page_base = (cur & !0xfff) as usize;
                let page = Page::containing_address(VirtAddr::new(cur));
                let page_off = (cur & 0xfff) as usize;
                let chunk = (8 - written).min(4096 - page_off);

                enum PresentCheck {
                    Handled,
                    SwapPte(u64),
                    Huge2M,
                    NotPresent,
                    Err(SyscallError),
                }

                // Never touch the internal `EXEC_STUB_VA` trampoline page or
                // direct-map-unmapped `memfd_secret(447)` regions from ptrace.
                if page_base == super::exec::EXEC_STUB_VA as usize
                    || mm_guard.is_secret_page(page_base)
                {
                    break 'step ChunkOutcome::Err(SyscallError::EIO);
                }

                // Step 1: Fast path for already-present leaf PTE under `AS_PT_LOCK`.
                let present_step = unsafe {
                    mm::page_table::with_user_root_manager_sync(
                        root_phys,
                        user_root_phys,
                        |mgr| -> (PresentCheck, bool) {
                            let mut frame_alloc = FrameAllocator::new();
                            let leaf = match mgr.lookup_present_leaf_mut(page) {
                                Ok(leaf) => leaf,
                                Err(_) => {
                                    if let Some(mm::page_table::UserLeafEntry::Huge2M {
                                        flags,
                                        ..
                                    }) = mgr.inspect_user_leaf(VirtAddr::new(cur))
                                    {
                                        if !flags.contains(
                                            PageTableFlags::PRESENT
                                                | PageTableFlags::USER_ACCESSIBLE,
                                        ) {
                                            return (PresentCheck::Err(SyscallError::EIO), false);
                                        }
                                        return (PresentCheck::Huge2M, false);
                                    }
                                    if let Some(raw) = mgr.read_raw_user_pte(VirtAddr::new(cur)) {
                                        if mm::page_table::is_swap_pte(raw) {
                                            return (PresentCheck::SwapPte(raw), false);
                                        }
                                    }
                                    return (PresentCheck::NotPresent, false);
                                }
                            };
                            let flags = leaf.flags();
                            if !flags
                                .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
                            {
                                return (PresentCheck::Err(SyscallError::EIO), false);
                            }
                            let mut frame_out = leaf.frame();
                            let mut dirty_leaf = None;

                            // Protect globally shared read-only `[vvar, vdso]` frames,
                            // the internal `EXEC_STUB_VA` trampoline page, and
                            // direct-map-unmapped `memfd_secret(447)` pages.
                            if is_protected_remote_write_page(&mm_guard, page_base, frame_out) {
                                return (PresentCheck::Err(SyscallError::EIO), false);
                            }

                            // Break BOTH writable-intent CoW (`cow_flag()`) and fork-shared
                            // read-only private text CoW (`cow_readonly_flag()` alone).
                            if flags.contains(cow_flag()) || flags.contains(cow_readonly_flag()) {
                                let old_frame = frame_out;
                                let old_phys = old_frame.start_address().as_u64() as usize;
                                let new_flags = ptrace_cow_broken_flags(flags);
                                match PAGE_REF_COUNT.claim_unique(old_phys) {
                                    CowUniqueClaim::Claimed => {
                                        if leaf.replace(old_frame, old_frame, new_flags).is_err() {
                                            let _ = PAGE_REF_COUNT.restore_unique_claim(old_phys);
                                            return (PresentCheck::Err(SyscallError::EIO), false);
                                        }
                                        if !PAGE_REF_COUNT.finish_unique_claim(old_phys) {
                                            let _ =
                                                mgr.replace_page(page, old_frame, old_frame, flags);
                                            let _ = PAGE_REF_COUNT.restore_unique_claim(old_phys);
                                            return (PresentCheck::Err(SyscallError::EIO), false);
                                        }
                                        flush_root_phys = root_phys;
                                        flush_start = flush_start.min(page_base);
                                        flush_end = flush_end.max(page_base.saturating_add(4096));
                                        need_tlb_flush = true;
                                    }
                                    CowUniqueClaim::Shared => {
                                        let Some(new_frame) = frame_alloc.allocate_frame() else {
                                            return (
                                                PresentCheck::Err(SyscallError::ENOMEM),
                                                false,
                                            );
                                        };
                                        let Some(old_v) =
                                            mm::try_phys_to_virt(old_frame.start_address(), 4096)
                                        else {
                                            frame_alloc.deallocate_frame(new_frame);
                                            return (PresentCheck::Err(SyscallError::EIO), false);
                                        };
                                        let Some(new_v) =
                                            mm::try_phys_to_virt(new_frame.start_address(), 4096)
                                        else {
                                            frame_alloc.deallocate_frame(new_frame);
                                            return (PresentCheck::Err(SyscallError::EIO), false);
                                        };
                                        // Copy the shared CoW source page via raw addresses without
                                        // constructing `&[u8]` over memory another task may access.
                                        copy_tracee_direct_map_bytes(
                                            new_v.as_mut_ptr::<u8>(),
                                            old_v.as_ptr::<u8>(),
                                            4096,
                                        );
                                        core::sync::atomic::compiler_fence(
                                            core::sync::atomic::Ordering::Release,
                                        );
                                        if leaf.replace(old_frame, new_frame, new_flags).is_err() {
                                            frame_alloc.deallocate_frame(new_frame);
                                            return (PresentCheck::Err(SyscallError::EIO), false);
                                        }
                                        if deferred_release_len < deferred_release.len() {
                                            deferred_release[deferred_release_len] =
                                                Some((old_phys, old_frame));
                                            deferred_release_len += 1;
                                        }
                                        frame_out = new_frame;
                                        flush_root_phys = root_phys;
                                        flush_start = flush_start.min(page_base);
                                        flush_end = flush_end.max(page_base.saturating_add(4096));
                                        need_tlb_flush = true;
                                    }
                                    CowUniqueClaim::Invalid => {
                                        return (PresentCheck::Err(SyscallError::EIO), false);
                                    }
                                }
                            } else if !flags.contains(PageTableFlags::WRITABLE) {
                                // Refuse writing through read-only shared mappings; allow private
                                // read-only text pages (Linux FOLL_FORCE breakpoint semantics).
                                let is_shared_ro =
                                    mm_guard
                                        .vma_containing(page_base)
                                        .is_some_and(|(_, entry)| {
                                            (entry.flags() & MMAP_REGION_FLAG_SHARED) != 0
                                        });
                                if is_shared_ro {
                                    return (PresentCheck::Err(SyscallError::EIO), false);
                                }
                            } else {
                                match shared_cache_write_state(&mm_guard, page_base) {
                                    SharedCacheWrite::MarkDirty => dirty_leaf = Some(leaf),
                                    SharedCacheWrite::Transient => {
                                        return (PresentCheck::Err(SyscallError::EIO), false);
                                    }
                                    SharedCacheWrite::None => {}
                                }
                            }

                            let phys = frame_out.start_address() + page_off as u64;
                            let Some(direct) = mm::try_phys_to_virt(phys, chunk as u64) else {
                                return (PresentCheck::Err(SyscallError::EIO), false);
                            };
                            // Copy via raw addresses without constructing `&mut [u8]` over a frame
                            // a running `CLONE_VM` sibling or `MAP_SHARED` mapping may access.
                            copy_tracee_direct_map_bytes(
                                direct.as_mut_ptr::<u8>(),
                                bytes.as_ptr().add(written),
                                chunk,
                            );
                            if let Some(leaf) = dirty_leaf {
                                leaf.mark_dirty();
                            }
                            (PresentCheck::Handled, false)
                        },
                    )
                };

                match present_step {
                    Some(PresentCheck::Handled) => ChunkOutcome::Advanced(chunk),
                    Some(PresentCheck::SwapPte(raw)) => ChunkOutcome::NeedsSwapIn(page_base, raw),
                    Some(PresentCheck::Huge2M) => {
                        ChunkOutcome::NeedsHugeSplit(page_base, Arc::clone(&proc.mm))
                    }
                    Some(PresentCheck::Err(e)) => ChunkOutcome::Err(e),
                    None => ChunkOutcome::Err(SyscallError::EIO),
                    Some(PresentCheck::NotPresent) => {
                        // Step 2 (outside `AS_PT_LOCK`, holding `Process -> MmState`):
                        // (a) Nonresident `MAP_SHARED | MAP_ANONYMOUS` backing page.
                        let shared_lookup = mm_guard
                            .shared_regions
                            .range(..=page_base)
                            .next_back()
                            .and_then(|(&region_base, region)| {
                                let index = (page_base - region_base) / 0x1000;
                                if index >= region.page_count {
                                    return None;
                                }
                                let entry = mm_guard.mmap_regions.get(&region_base).copied()?;
                                if !entry.is_shared()
                                    || entry.is_prot_none()
                                    || entry.has_transient()
                                    || entry.len() != region.page_count * 0x1000
                                {
                                    return None;
                                }
                                let writable = entry.prot_write() && (region.prot() & 2 != 0);
                                Some((Arc::clone(region), index, writable))
                            });
                        if let Some((region, index, writable)) = shared_lookup {
                            if !writable {
                                ChunkOutcome::Err(SyscallError::EIO)
                            } else {
                                region.with_slot_mut(index, |slot| {
                                    if let Some(shared) = *slot {
                                        let phys = PhysAddr::new(shared.phys_addr as u64)
                                            + page_off as u64;
                                        let Some(direct) = mm::try_phys_to_virt(phys, chunk as u64)
                                        else {
                                            return ChunkOutcome::Err(SyscallError::EIO);
                                        };
                                        // SAFETY: `region.pages` lock + `mm_guard` pin `shared.phys_addr`;
                                        // copy via raw addresses without `&mut [u8]` over shared memory.
                                        unsafe {
                                            copy_tracee_direct_map_bytes(
                                                direct.as_mut_ptr::<u8>(),
                                                bytes.as_ptr().add(written),
                                                chunk,
                                            );
                                        }
                                        ChunkOutcome::Advanced(chunk)
                                    } else {
                                        // First touch of a shared anonymous page: hard-charge the
                                        // 4 KiB data frame to the tracee's cgroup (matching
                                        // `SharedAnonRegion::drop`'s uncharge on `page.owner`).
                                        let charge = match FaultMemoryCharge::try_new(
                                            target_cgroup_id,
                                            4096,
                                        ) {
                                            Ok(c) => c,
                                            Err(FaultChargeError::Contended) => {
                                                return ChunkOutcome::Retry;
                                            }
                                            Err(
                                                FaultChargeError::LimitExceeded
                                                | FaultChargeError::Overflow,
                                            ) => return ChunkOutcome::Err(SyscallError::ENOMEM),
                                            Err(_) => return ChunkOutcome::Err(SyscallError::EIO),
                                        };
                                        let mut frame_alloc = FrameAllocator::new();
                                        let Some(new_frame) = frame_alloc.allocate_frame() else {
                                            return ChunkOutcome::Err(SyscallError::ENOMEM);
                                        };
                                        let Some(new_v) =
                                            mm::try_phys_to_virt(new_frame.start_address(), 4096)
                                        else {
                                            frame_alloc.deallocate_frame(new_frame);
                                            return ChunkOutcome::Err(SyscallError::EIO);
                                        };
                                        let phys_addr = new_frame.start_address().as_u64() as usize;
                                        if PAGE_REF_COUNT.track_shared_frame(phys_addr).is_err() {
                                            frame_alloc.deallocate_frame(new_frame);
                                            return ChunkOutcome::Err(SyscallError::EIO);
                                        }
                                        // SAFETY: `new_v` covers the freshly allocated 4 KiB frame.
                                        // lint-repr-c-copy: allow (zero-fill and write 4 KiB shared anon frame)
                                        let page_slice = unsafe {
                                            core::slice::from_raw_parts_mut(
                                                new_v.as_mut_ptr::<u8>(),
                                                4096,
                                            )
                                        };
                                        page_slice.fill(0);
                                        page_slice[page_off..page_off + chunk]
                                            .copy_from_slice(&bytes[written..written + chunk]);
                                        *slot = Some(SharedPage {
                                            phys_addr,
                                            owner: target_cgroup_id,
                                            secret_aliases: 0,
                                            is_alias: false,
                                        });
                                        charge.commit();
                                        ChunkOutcome::Advanced(chunk)
                                    }
                                })
                            }
                        } else if classify_elf_demand_write(&mm_guard, page_base, true).is_some() {
                            ChunkOutcome::NeedsElfDemand(
                                proc.pid,
                                proc.generation,
                                page_base,
                                mm_guard.mm_exec_gen,
                            )
                        } else {
                            // (b) Materialize a valid demand-paged private anonymous VMA
                            // (`MMAP_REGION_FLAG_LAZY_ANON`, non-PROT_NONE, non-transient),
                            // charging any newly linked page-table frames to the tracee's
                            // cgroup via `FaultMemoryCharge::try_new_soft_deferred`.
                            let lazy_vma =
                                mm_guard
                                    .vma_containing(page_base)
                                    .and_then(|(start, entry)| {
                                        let f = entry.flags();
                                        if (f & super::memory::MMAP_REGION_FLAG_LAZY_ANON) != 0
                                            && (f & super::memory::MMAP_REGION_FLAG_PROT_NONE) == 0
                                            && (f & super::memory::MMAP_REGION_FLAG_TRANSIENT_MASK)
                                                == 0
                                        {
                                            Some((start, mmap_region_len(entry), f))
                                        } else {
                                            None
                                        }
                                    });
                            let Some((vma_start, vma_len, vma_flags)) = lazy_vma else {
                                break 'step ChunkOutcome::Err(SyscallError::EIO);
                            };
                            let mut charge =
                                match FaultMemoryCharge::try_new_soft_deferred(target_cgroup_id) {
                                    Ok(c) => c,
                                    Err(FaultChargeError::Contended) => {
                                        break 'step ChunkOutcome::Retry;
                                    }
                                    Err(
                                        FaultChargeError::LimitExceeded
                                        | FaultChargeError::Overflow,
                                    ) => break 'step ChunkOutcome::Err(SyscallError::ENOMEM),
                                    Err(_) => break 'step ChunkOutcome::Err(SyscallError::EIO),
                                };
                            let mut frame_alloc = FrameAllocator::new();
                            let Some(new_frame) = frame_alloc.allocate_frame() else {
                                break 'step ChunkOutcome::Err(SyscallError::ENOMEM);
                            };
                            let Some(new_v) = mm::try_phys_to_virt(new_frame.start_address(), 4096)
                            else {
                                frame_alloc.deallocate_frame(new_frame);
                                break 'step ChunkOutcome::Err(SyscallError::EIO);
                            };
                            // SAFETY: `new_v` covers the freshly allocated 4 KiB frame.
                            // lint-repr-c-copy: allow (zero-fill and initialize 4 KiB anon frame)
                            let page_slice = unsafe {
                                core::slice::from_raw_parts_mut(new_v.as_mut_ptr::<u8>(), 4096)
                            };
                            page_slice.fill(0);
                            page_slice[page_off..page_off + chunk]
                                .copy_from_slice(&bytes[written..written + chunk]);

                            let mut pte_flags =
                                PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
                            if (vma_flags & super::memory::MMAP_REGION_FLAG_PROT_WRITE) != 0 {
                                pte_flags |= PageTableFlags::WRITABLE;
                            }
                            if (vma_flags & super::memory::MMAP_REGION_FLAG_PROT_EXEC) == 0 {
                                pte_flags |= PageTableFlags::NO_EXECUTE;
                            }
                            let mut used_tables: [Option<PhysFrame>; 3] = [None, None, None];
                            enum ExistingMapTry {
                                Mapped,
                                NeedTables(u8),
                                Failed,
                            }
                            let fast_try = unsafe {
                                mm::page_table::with_user_root_manager_sync(
                                    root_phys,
                                    user_root_phys,
                                    |mgr| match mgr.map_single_user_page_existing_pt_no_flush(
                                        page, new_frame, pte_flags,
                                    ) {
                                        Ok(pml4_mod) => (ExistingMapTry::Mapped, pml4_mod),
                                        Err(
                                            mm::page_table::SingleMapExistingError::NeedTables(
                                                missing,
                                            ),
                                        ) => (ExistingMapTry::NeedTables(missing), false),
                                        Err(_) => (ExistingMapTry::Failed, false),
                                    },
                                )
                            };
                            let map_res = match fast_try {
                                Some(ExistingMapTry::Mapped) => Some(Ok(0usize)),
                                Some(ExistingMapTry::Failed) => Some(Err(SyscallError::EIO)),
                                None => None,
                                Some(ExistingMapTry::NeedTables(missing)) => {
                                    let needed = (missing as usize).clamp(1, 3);
                                    let mut table_pool: [Option<PhysFrame>; 3] = [None, None, None];
                                    let mut pool_err: Option<SyscallError> = None;
                                    for slot in table_pool.iter_mut().take(needed) {
                                        let Some(tf) = frame_alloc.allocate_frame() else {
                                            pool_err = Some(SyscallError::ENOMEM);
                                            break;
                                        };
                                        if let Some(tv) =
                                            mm::try_phys_to_virt(tf.start_address(), 4096)
                                        {
                                            // SAFETY: `tv` covers the freshly allocated 4 KiB table frame.
                                            // lint-repr-c-copy: allow (zero-fill fresh 4 KiB page-table frame)
                                            unsafe {
                                                core::slice::from_raw_parts_mut(
                                                    tv.as_mut_ptr::<u8>(),
                                                    4096,
                                                )
                                                .fill(0);
                                            }
                                            *slot = Some(tf);
                                        } else {
                                            frame_alloc.deallocate_frame(tf);
                                            pool_err = Some(SyscallError::EIO);
                                            break;
                                        }
                                    }
                                    if let Some(err) = pool_err {
                                        for prev in table_pool.iter_mut().flatten() {
                                            frame_alloc.deallocate_frame(*prev);
                                        }
                                        frame_alloc.deallocate_frame(new_frame);
                                        break 'step ChunkOutcome::Err(err);
                                    }
                                    let res = unsafe {
                                        mm::page_table::with_user_root_manager_sync(
                                            root_phys,
                                            user_root_phys,
                                            |mgr| {
                                                match mgr
                                                .map_single_user_page_with_prezeroed_tables_no_flush(
                                                    page,
                                                    new_frame,
                                                    pte_flags,
                                                    &mut table_pool,
                                                    &mut used_tables,
                                                ) {
                                                Ok((used_count, pml4_mod)) => {
                                                    (Ok(used_count), pml4_mod)
                                                }
                                                Err(_) => (Err(SyscallError::EIO), false),
                                            }
                                            },
                                        )
                                    };
                                    for slot in table_pool.iter_mut() {
                                        if let Some(unused) = slot.take() {
                                            frame_alloc.deallocate_frame(unused);
                                        }
                                    }
                                    res
                                }
                            };
                            match map_res {
                                Some(Ok(used_count)) => {
                                    mm_guard.lazy_anon_resident_bytes =
                                        mm_guard.lazy_anon_resident_bytes.saturating_add(4096);
                                    let pt_bytes = (used_count as u64).saturating_mul(4096);
                                    if pt_bytes > 0 {
                                        let _ = charge.try_add_soft(pt_bytes);
                                        let committed_pt_bytes = charge.charged_bytes();
                                        mm_guard.record_shared_fault_pt_charge(
                                            &used_tables,
                                            committed_pt_bytes,
                                        );
                                    }
                                    charge.commit();
                                    if (vma_flags & super::memory::MMAP_REGION_FLAG_UNFAULTED) != 0
                                    {
                                        let cleared =
                                            vma_flags & !super::memory::MMAP_REGION_FLAG_UNFAULTED;
                                        let _ = mm_guard.mmap_regions.try_insert(
                                            vma_start,
                                            super::memory::MmapEntry::from_len_flags(
                                                vma_len, cleared,
                                            ),
                                        );
                                    }
                                    // Non-present -> present mapping on x86-64 needs no TLB flush.
                                    ChunkOutcome::Advanced(chunk)
                                }
                                _ => {
                                    frame_alloc.deallocate_frame(new_frame);
                                    ChunkOutcome::Err(SyscallError::EIO)
                                }
                            }
                        }
                    }
                }
            }
        };

        match step {
            ChunkOutcome::Advanced(n) => {
                written += n;
            }
            ChunkOutcome::NeedsSwapIn(page_base, raw) => {
                match crate::swap::swap_in_remote_page(target_arc, page_base, raw) {
                    Ok(_) => {}
                    Err(crate::swap::SwapInError::Retry) => {
                        if wait_should_abort(caller_pid) {
                            break Err(SyscallError::EINTR);
                        }
                        crate::force_reschedule();
                    }
                    Err(crate::swap::SwapInError::Fatal) => break Err(SyscallError::EIO),
                }
            }
            ChunkOutcome::NeedsElfDemand(target_pid, target_gen, page_base, exec_gen) => {
                match crate::fork::handle_elf_demand_page_fault_checked(
                    target_pid, target_gen, page_base, exec_gen, false, false,
                ) {
                    Ok(_) => {}
                    Err(crate::fork::ElfDemandFaultError::DeferredIoThrottle) => {
                        break Err(SyscallError::EAGAIN);
                    }
                    Err(crate::fork::ElfDemandFaultError::Retry) => {
                        if wait_should_abort(caller_pid) {
                            break Err(SyscallError::EINTR);
                        }
                        crate::force_reschedule();
                    }
                    Err(crate::fork::ElfDemandFaultError::Interrupted) => {
                        break Err(SyscallError::EINTR);
                    }
                    Err(
                        crate::fork::ElfDemandFaultError::Bus
                        | crate::fork::ElfDemandFaultError::OutOfMemory
                        | crate::fork::ElfDemandFaultError::Fatal,
                    ) => break Err(SyscallError::EIO),
                }
            }
            ChunkOutcome::NeedsHugeSplit(page_base, mm_arc) => {
                match super::memory::split_huge_pages_in_range(target_arc, &mm_arc, page_base, 4096)
                {
                    Ok(()) => {}
                    Err(SyscallError::EAGAIN) => {
                        if wait_should_abort(caller_pid) {
                            break Err(SyscallError::EINTR);
                        }
                        crate::force_reschedule();
                    }
                    Err(SyscallError::ENOMEM) => break Err(SyscallError::ENOMEM),
                    Err(_) => break Err(SyscallError::EIO),
                }
            }
            ChunkOutcome::Retry => {
                if wait_should_abort(caller_pid) {
                    break Err(SyscallError::EINTR);
                }
                crate::force_reschedule();
            }
            ChunkOutcome::Err(e) => break Err(e),
        }
    };

    // Unconditionally flush target address space TLB BEFORE releasing any
    // replaced old CoW frame references, even when a cross-page write failed.
    if need_tlb_flush {
        let flush_len = flush_end.saturating_sub(flush_start);
        if flush_root_phys != 0 && flush_len > 0 {
            mm::flush_address_space_range(
                PhysAddr::new(flush_root_phys),
                VirtAddr::new(flush_start as u64),
                flush_len,
            );
        } else {
            mm::flush_all_address_spaces();
        }
    }
    if deferred_release_len > 0 {
        let mut frame_alloc = FrameAllocator::new();
        for (old_phys, old_frame) in deferred_release.into_iter().flatten() {
            if matches!(PAGE_REF_COUNT.release(old_phys), CowPageRelease::Last) {
                frame_alloc.deallocate_frame(old_frame);
            }
        }
    }
    write_outcome
}

/// Resolve an executable file byte offset (`uprobe` offset) for `binary_path`
/// into a live user virtual address inside `target_pid` by validating
/// `proc.exe_path`, optional `(pid_gen, mm_exec_gen)` identity, and inspecting
/// both demand-loaded and eagerly-loaded ELF segments (P1-3 / A16-M6).
pub(crate) fn resolve_uprobe_user_va_for_pid_gen(
    target_pid: ProcessId,
    binary_path: &str,
    file_offset: u64,
    expected_target_gen: Option<(u64, u64)>,
) -> Option<u64> {
    if binary_path.is_empty() || !binary_path.starts_with('/') {
        return None;
    }
    let target_arc = get_process(target_pid)?;
    let proc = target_arc.lock();
    if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated) {
        return None;
    }
    if let Some((exp_pid_gen, exp_mm_exec_gen)) = expected_target_gen {
        if !proc.is_perf_target_eligible()
            || proc.generation != exp_pid_gen
            || proc.mm.exec_gen() != exp_mm_exec_gen
        {
            return None;
        }
    }
    let exe_matches = proc
        .exe_path
        .as_deref()
        .is_some_and(|e| e.as_str() == binary_path);
    if !exe_matches {
        return None;
    }
    let mm_guard = proc.mm.lock();
    if let Some((_, exp_mm_exec_gen)) = expected_target_gen {
        if mm_guard.mm_exec_gen != exp_mm_exec_gen {
            return None;
        }
    }
    if let Some(segs) = mm_guard.elf_demand_segments.as_deref() {
        for seg in segs {
            if !seg.prot_exec {
                continue;
            }
            let seg_end = seg.file_offset.saturating_add(seg.filesz as u64);
            if file_offset >= seg.file_offset && file_offset < seg_end {
                let va = (seg.seg_vaddr as u64).checked_add(file_offset - seg.file_offset)?;
                if va >= 0x1000 && va < 0x0000_8000_0000_0000 {
                    return Some(va);
                }
            }
        }
    }
    // Support eagerly-loaded ELF images (`mm_guard.elf_segments` stores `(base, len)`).
    if let Some(segs) = mm_guard.elf_segments.as_deref() {
        if let Some(&(seg_base, seg_len)) = segs.first() {
            if file_offset < seg_len as u64 {
                let va = (seg_base as u64).checked_add(file_offset)?;
                if va >= 0x1000 && va < 0x0000_8000_0000_0000 {
                    return Some(va);
                }
            }
        }
    }
    None
}

/// Patch a single instruction byte (`0xCC` or restored `orig_byte`) inside a
/// target process's private executable code page using private CoW splitting,
/// leaving the user PTE strictly `R-X` and synchronizing KPTI + TLB shootdown
/// before releasing any replaced CoW frame.
///
/// When `force_cow_restore` is `true` (used by `fork()` child strip), CoW is
/// unconditionally broken and `new_byte` is written even if the page currently
/// holds `orig_byte` (e.g. parent mid-single-step).
///
/// Returns `Ok((orig_byte, full_phys_addr))`.
#[cfg(target_os = "none")]
/// Patch or CoW-reclaim 1 byte in a target process's private executable user page
/// under `Process -> MmState -> AS_PT_LOCK`.
///
/// `on_atomic_commit(orig_byte, final_phys, root_phys, commit_pte_and_byte)` is
/// invoked inside `Process -> MmState -> AS_PT_LOCK` right around the non-blocking
/// PTE update and optional 1-byte atomic store, after any CoW frame allocation and
/// 4 KiB page copy have already completed. This lets uprobe install (P0-1) and
/// parent CoW reclaim (P0-3) wrap PTE replacement + slot publication/`pinned_phys`
/// update + `0xCC` patching inside a single leaf `(IF=0) slot.step_lock` critical
/// section while `Process -> MmState -> AS_PT_LOCK` excludes concurrent `fork`,
/// `munmap`, `mremap`, `execve`, and `exit`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn patch_user_uprobe_byte_cow_for_gen<F>(
    target_pid: ProcessId,
    user_va: u64,
    new_byte: Option<u8>,
    expected_existing_byte: Option<u8>,
    force_cow_restore: bool,
    expected_target_gen: Option<(u64, u64)>,
    mut on_atomic_commit: F,
) -> Result<(u8, u64), SyscallError>
where
    F: FnMut(
        u8,
        u64,
        u64,
        &mut dyn FnMut() -> Result<(), SyscallError>,
    ) -> Result<(), SyscallError>,
{
    if user_va < 0x1000 || user_va >= 0x0000_8000_0000_0000 {
        return Err(SyscallError::EINVAL);
    }
    let target_arc = get_process(target_pid).ok_or(SyscallError::ESRCH)?;
    let page_base = (user_va & !0xfff) as usize;
    let page = Page::containing_address(VirtAddr::new(user_va));
    let page_off = (user_va & 0xfff) as usize;

    let mut deferred_release: Option<(usize, PhysFrame)> = None;
    let mut flush_root_phys: u64 = 0;
    let mut need_tlb_flush = false;
    let mut tried_fault_in = false;
    let mut retries = 0usize;

    enum StepOutcome {
        Done(u8, u64),
        NotPresent,
        RetryFork,
        Err(SyscallError),
    }

    let result: Result<(u8, u64), SyscallError> = loop {
        let step = {
            let proc = target_arc.lock();
            if proc.teardown_claimed.load(Ordering::Acquire)
                || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
                || expected_target_gen.is_some_and(|(exp_pid_gen, exp_mm_exec_gen)| {
                    !proc.is_perf_target_eligible()
                        || proc.generation != exp_pid_gen
                        || proc.mm.exec_gen() != exp_mm_exec_gen
                })
            {
                StepOutcome::Err(SyscallError::ESRCH)
            } else if !force_cow_restore
                && expected_existing_byte.is_none()
                && proc.exec_in_progress
            {
                // Round-4 P0-1: Refuse installing a new uprobe while `execve()`
                // is swapping address spaces so post-swap exec cleanup cannot
                // leave an orphaned `0xCC` in the newly exec'd image.
                StepOutcome::Err(SyscallError::EBUSY)
            } else {
                let root_phys = proc.memory_space as u64;
                let user_root_phys = proc.user_memory_space as u64;
                if root_phys == 0 {
                    StepOutcome::Err(SyscallError::EIO)
                } else {
                    let mm_guard = proc.mm.lock();
                    if expected_target_gen
                        .is_some_and(|(_, exp_mm_exec_gen)| mm_guard.mm_exec_gen != exp_mm_exec_gen)
                    {
                        StepOutcome::Err(SyscallError::ESRCH)
                    } else if mm_guard.fork_in_progress {
                        StepOutcome::RetryFork
                    } else if mm_guard.is_secret_page(page_base)
                        || (mm_guard.vvar_va != 0 && page_base == mm_guard.vvar_va)
                        || (mm_guard.vdso_va != 0 && page_base == mm_guard.vdso_va)
                    {
                        StepOutcome::Err(SyscallError::EACCES)
                    } else {
                        let vma = mm_guard.vma_containing(page_base);
                        let is_shared_ro = vma.is_some_and(|(_, entry)| {
                            (entry.flags() & MMAP_REGION_FLAG_SHARED) != 0
                        });
                        // Refuse installing a brand-new uprobe into a VMA currently
                        // undergoing `munmap`, `mremap`, or `MAP_FIXED` eviction.
                        let is_transient_on_install = !force_cow_restore
                            && expected_existing_byte.is_none()
                            && vma.is_some_and(|(_, entry)| entry.has_transient());
                        if is_shared_ro {
                            StepOutcome::Err(SyscallError::EACCES)
                        } else if is_transient_on_install {
                            StepOutcome::Err(SyscallError::EBUSY)
                        } else {
                            let pt_res = unsafe {
                                mm::page_table::with_user_root_manager_sync(
                                    root_phys,
                                    user_root_phys,
                                    |mgr| -> (StepOutcome, bool) {
                                        let mut frame_alloc = FrameAllocator::new();
                                        let leaf = match mgr.lookup_present_leaf_mut(page) {
                                            Ok(leaf) => leaf,
                                            Err(_) => return (StepOutcome::NotPresent, false),
                                        };
                                        let flags = leaf.flags();
                                        if !flags.contains(
                                            PageTableFlags::PRESENT
                                                | PageTableFlags::USER_ACCESSIBLE,
                                        ) || flags.contains(PageTableFlags::NO_EXECUTE)
                                        {
                                            return (StepOutcome::Err(SyscallError::EACCES), false);
                                        }
                                        let mut frame_out = leaf.frame();
                                        if crate::vdso::is_shared_frame(frame_out) {
                                            return (StepOutcome::Err(SyscallError::EACCES), false);
                                        }

                                        // Read existing opcode byte(s) before mutating or breaking CoW.
                                        let check_phys =
                                            frame_out.start_address() + page_off as u64;
                                        let Some(check_va) = mm::try_phys_to_virt(check_phys, 1)
                                        else {
                                            return (StepOutcome::Err(SyscallError::EIO), false);
                                        };
                                        let orig_byte =
                                            core::ptr::read_volatile(check_va.as_ptr::<u8>());
                                        if !force_cow_restore {
                                            if let Some(exp) = expected_existing_byte {
                                                if orig_byte != exp {
                                                    return (
                                                        StepOutcome::Err(SyscallError::EINVAL),
                                                        false,
                                                    );
                                                }
                                            } else {
                                                if orig_byte == crate::probes::INT3_OPCODE {
                                                    return (
                                                        StepOutcome::Err(SyscallError::EBUSY),
                                                        false,
                                                    );
                                                }
                                                let mut opcode_buf = [0u8; 6];
                                                let mut opcode_len = 0usize;
                                                for i in 0..opcode_buf.len() {
                                                    if page_off + i >= 4096 {
                                                        break;
                                                    }
                                                    let Some(v) = mm::try_phys_to_virt(
                                                        frame_out.start_address()
                                                            + (page_off + i) as u64,
                                                        1,
                                                    ) else {
                                                        break;
                                                    };
                                                    opcode_buf[opcode_len] =
                                                        core::ptr::read_volatile(v.as_ptr::<u8>());
                                                    opcode_len += 1;
                                                }
                                                if !crate::probes::is_probe_opcode_safe(
                                                    &opcode_buf[..opcode_len],
                                                ) {
                                                    return (
                                                        StepOutcome::Err(SyscallError::EINVAL),
                                                        false,
                                                    );
                                                }
                                            }
                                        }

                                        // Prepare CoW split (allocation + 4 KiB copy) BEFORE
                                        // entering the caller's leaf `(IF=0) slot.step_lock`
                                        // commit hook (P0-1, P0-3).
                                        enum CowCommitPlan {
                                            None,
                                            ClaimUnique {
                                                old_frame: PhysFrame,
                                                old_phys: usize,
                                                old_flags: PageTableFlags,
                                                new_flags: PageTableFlags,
                                            },
                                            ReplaceFrame {
                                                old_frame: PhysFrame,
                                                old_phys: usize,
                                                new_frame: PhysFrame,
                                                new_flags: PageTableFlags,
                                            },
                                        }

                                        let mut cow_plan = CowCommitPlan::None;
                                        if flags.contains(cow_flag())
                                            || flags.contains(cow_readonly_flag())
                                        {
                                            let old_frame = frame_out;
                                            let old_phys =
                                                old_frame.start_address().as_u64() as usize;
                                            let new_flags = ptrace_cow_broken_flags(flags);
                                            match PAGE_REF_COUNT.claim_unique(old_phys) {
                                                CowUniqueClaim::Claimed => {
                                                    cow_plan = CowCommitPlan::ClaimUnique {
                                                        old_frame,
                                                        old_phys,
                                                        old_flags: flags,
                                                        new_flags,
                                                    };
                                                }
                                                CowUniqueClaim::Shared => {
                                                    let Some(new_frame) =
                                                        frame_alloc.allocate_frame()
                                                    else {
                                                        return (
                                                            StepOutcome::Err(SyscallError::ENOMEM),
                                                            false,
                                                        );
                                                    };
                                                    let Some(old_v) = mm::try_phys_to_virt(
                                                        old_frame.start_address(),
                                                        4096,
                                                    ) else {
                                                        frame_alloc.deallocate_frame(new_frame);
                                                        return (
                                                            StepOutcome::Err(SyscallError::EIO),
                                                            false,
                                                        );
                                                    };
                                                    let Some(new_v) = mm::try_phys_to_virt(
                                                        new_frame.start_address(),
                                                        4096,
                                                    ) else {
                                                        frame_alloc.deallocate_frame(new_frame);
                                                        return (
                                                            StepOutcome::Err(SyscallError::EIO),
                                                            false,
                                                        );
                                                    };
                                                    copy_tracee_direct_map_bytes(
                                                        new_v.as_mut_ptr::<u8>(),
                                                        old_v.as_ptr::<u8>(),
                                                        4096,
                                                    );
                                                    core::sync::atomic::compiler_fence(
                                                        core::sync::atomic::Ordering::Release,
                                                    );
                                                    frame_out = new_frame;
                                                    cow_plan = CowCommitPlan::ReplaceFrame {
                                                        old_frame,
                                                        old_phys,
                                                        new_frame,
                                                        new_flags,
                                                    };
                                                }
                                                CowUniqueClaim::Invalid => {
                                                    return (
                                                        StepOutcome::Err(SyscallError::EIO),
                                                        false,
                                                    );
                                                }
                                            }
                                        }

                                        let final_phys =
                                            frame_out.start_address() + page_off as u64;
                                        let direct_byte_va = if new_byte.is_some() {
                                            match mm::try_phys_to_virt(final_phys, 1) {
                                                Some(v) => Some(v),
                                                None => {
                                                    match cow_plan {
                                                        CowCommitPlan::ClaimUnique {
                                                            old_phys,
                                                            ..
                                                        } => {
                                                            let _ = PAGE_REF_COUNT
                                                                .restore_unique_claim(old_phys);
                                                        }
                                                        CowCommitPlan::ReplaceFrame {
                                                            new_frame,
                                                            ..
                                                        } => {
                                                            frame_alloc.deallocate_frame(new_frame);
                                                        }
                                                        CowCommitPlan::None => {}
                                                    }
                                                    return (
                                                        StepOutcome::Err(SyscallError::EIO),
                                                        false,
                                                    );
                                                }
                                            }
                                        } else {
                                            None
                                        };

                                        let mut pte_committed = false;
                                        let mut commit_fn = || -> Result<(), SyscallError> {
                                            match cow_plan {
                                                CowCommitPlan::None => {}
                                                CowCommitPlan::ClaimUnique {
                                                    old_frame,
                                                    old_phys,
                                                    old_flags,
                                                    new_flags,
                                                } => {
                                                    if mgr
                                                        .replace_page(
                                                            page, old_frame, old_frame, new_flags,
                                                        )
                                                        .is_err()
                                                    {
                                                        return Err(SyscallError::EIO);
                                                    }
                                                    if !PAGE_REF_COUNT.finish_unique_claim(old_phys)
                                                    {
                                                        let _ = mgr.replace_page(
                                                            page, old_frame, old_frame, old_flags,
                                                        );
                                                        return Err(SyscallError::EIO);
                                                    }
                                                    flush_root_phys = root_phys;
                                                    need_tlb_flush = true;
                                                }
                                                CowCommitPlan::ReplaceFrame {
                                                    old_frame,
                                                    old_phys,
                                                    new_frame,
                                                    new_flags,
                                                } => {
                                                    if mgr
                                                        .replace_page(
                                                            page, old_frame, new_frame, new_flags,
                                                        )
                                                        .is_err()
                                                    {
                                                        return Err(SyscallError::EIO);
                                                    }
                                                    deferred_release = Some((old_phys, old_frame));
                                                    flush_root_phys = root_phys;
                                                    need_tlb_flush = true;
                                                }
                                            }
                                            pte_committed = true;
                                            if let (Some(nb), Some(direct)) =
                                                (new_byte, direct_byte_va)
                                            {
                                                let byte_atom =
                                                    direct.as_ptr::<core::sync::atomic::AtomicU8>();
                                                (*byte_atom).store(
                                                    nb,
                                                    core::sync::atomic::Ordering::SeqCst,
                                                );
                                            }
                                            Ok(())
                                        };

                                        if let Err(err) = on_atomic_commit(
                                            orig_byte,
                                            final_phys.as_u64(),
                                            root_phys,
                                            &mut commit_fn,
                                        ) {
                                            if !pte_committed {
                                                match cow_plan {
                                                    CowCommitPlan::ClaimUnique {
                                                        old_phys, ..
                                                    } => {
                                                        let _ = PAGE_REF_COUNT
                                                            .restore_unique_claim(old_phys);
                                                    }
                                                    CowCommitPlan::ReplaceFrame {
                                                        new_frame,
                                                        ..
                                                    } => {
                                                        frame_alloc.deallocate_frame(new_frame);
                                                    }
                                                    CowCommitPlan::None => {}
                                                }
                                            }
                                            return (StepOutcome::Err(err), false);
                                        }
                                        (StepOutcome::Done(orig_byte, final_phys.as_u64()), false)
                                    },
                                )
                            };
                            pt_res.unwrap_or(StepOutcome::Err(SyscallError::EIO))
                        }
                    }
                }
            }
        };

        match step {
            StepOutcome::Done(orig, phys) => break Ok((orig, phys)),
            StepOutcome::Err(e) => break Err(e),
            StepOutcome::NotPresent => {
                if tried_fault_in {
                    break Err(SyscallError::EFAULT);
                }
                tried_fault_in = true;
                let faulted = crate::fork::try_fault_in_elf_demand_range_for_pid(
                    target_pid, page_base, 4096, false,
                );
                if faulted == 0 {
                    break Err(SyscallError::EFAULT);
                }
            }
            StepOutcome::RetryFork => {
                retries += 1;
                if retries >= 64 {
                    break Err(SyscallError::EAGAIN);
                }
                crate::reschedule_if_needed();
            }
        }
    };

    if need_tlb_flush {
        if flush_root_phys != 0 {
            mm::flush_address_space_page(
                PhysAddr::new(flush_root_phys),
                VirtAddr::new(page_base as u64),
            );
        } else {
            mm::flush_all_address_spaces();
        }
    }
    if let Some((old_phys, old_frame)) = deferred_release {
        if matches!(PAGE_REF_COUNT.release(old_phys), CowPageRelease::Last) {
            let mut frame_alloc = FrameAllocator::new();
            frame_alloc.deallocate_frame(old_frame);
        }
    }
    result
}

/// Snapshot of target authentication state for Phase-1 / Phase-2 TOCTOU re-verification.
struct PtraceTargetAuth {
    uid: u32,
    euid: u32,
    suid: u32,
    gid: u32,
    egid: u32,
    sgid: u32,
    cap_permitted: u64,
    user_ns: Arc<crate::user_namespace::UserNamespace>,
    mm_ptr: usize,
    mm_exec_gen: u64,
    mm_dumpable: bool,
    mm_user_ns: Arc<crate::user_namespace::UserNamespace>,
    privileged_override: bool,
}

/// Pure Linux `ptrace_may_access` DAC helper (unit-tested independently).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ptrace_dac_permits(
    has_cap_sys_ptrace: bool,
    ns_ancestor_or_same: bool,
    same_user_ns: bool,
    mm_dumpable: bool,
    caller_ruid: Option<u32>,
    caller_rgid: Option<u32>,
    caller_cap_permitted: u64,
    t_uid: Option<u32>,
    t_euid: Option<u32>,
    t_suid: Option<u32>,
    t_gid: Option<u32>,
    t_egid: Option<u32>,
    t_sgid: Option<u32>,
    t_cap_permitted: u64,
) -> (bool, bool) {
    if has_cap_sys_ptrace && ns_ancestor_or_same {
        return (true, true);
    }
    if !mm_dumpable || !same_user_ns {
        return (false, false);
    }
    let ids_match = caller_ruid.is_some()
        && caller_rgid.is_some()
        && caller_ruid == t_uid
        && caller_ruid == t_euid
        && caller_ruid == t_suid
        && caller_rgid == t_gid
        && caller_rgid == t_egid
        && caller_rgid == t_sgid;
    let caps_cover = (t_cap_permitted & !caller_cap_permitted) == 0;
    (ids_match && caps_cover, false)
}

/// Pure Linux `cap_ptrace_traceme` authorization helper for voluntary
/// `PTRACE_TRACEME` (unit-tested independently).
///
/// Unlike `PTRACE_ATTACH`, voluntary tracing does not require matching
/// real/effective/saved UID/GIDs or a dumpable `mm`: it succeeds when either
/// the parent holds `CAP_SYS_PTRACE` in a namespace covering the tracee's user
/// namespace (privileged override), or the parent shares the tracee's user
/// namespace and its permitted capability set covers the tracee's permitted set.
#[inline]
pub(crate) fn ptrace_traceme_permits(
    parent_has_cap_sys_ptrace: bool,
    parent_ns_covers_child_ns: bool,
    same_user_ns: bool,
    parent_cap_permitted: u64,
    child_cap_permitted: u64,
) -> (bool, bool) {
    if parent_has_cap_sys_ptrace && parent_ns_covers_child_ns {
        return (true, true);
    }
    if same_user_ns && (child_cap_permitted & !parent_cap_permitted) == 0 {
        return (true, false);
    }
    (false, false)
}

/// Pure Linux `ptrace_access_vm` per-access dumpability helper (unit-tested
/// independently). Accessing a nondumpable `mm` requires `CAP_SYS_PTRACE` (or
/// admin cap right) in a user namespace equal to or strictly ancestor of
/// `mm.user_ns`.
#[inline]
pub(crate) fn ptrace_mm_access_permits(
    mm_dumpable: bool,
    caller_has_cap_sys_ptrace: bool,
    caller_ns_covers_mm_ns: bool,
) -> bool {
    mm_dumpable || (caller_has_cap_sys_ptrace && caller_ns_covers_mm_ns)
}

/// Outcome of the syscall-entry ptrace stop hook.
pub(crate) enum PtraceSyscallEntryOutcome {
    /// Not traced or no syscall-entry stop occurred; keep existing syscall arguments.
    Continue,
    /// Tracer may have edited `orig_rax` and/or argument registers; re-evaluate
    /// seccomp, LSM, and dispatch with the updated `(syscall_num, args)`.
    Reload { syscall_num: u64, args: [u64; 6] },
    /// Tracer set `orig_rax` to a negative value to skip syscall execution and
    /// return `ret_val` directly.
    Skip(i64),
    /// A fatal signal killed the tracee while parked; caller must drop any
    /// remaining `Arc<Process>` references before calling `terminate_self_and_halt`.
    Fatal(i32),
}

/// Outcome of a ptrace signal-delivery-stop when the tracee wakes.
pub(crate) enum PtraceSignalDecision {
    /// Tracer resumed with `data == 0` (suppress the intercepted signal).
    Suppress,
    /// Tracer resumed with `data == sig` (deliver this signal on this exact thread).
    Deliver(Signal),
    /// A fatal signal killed the tracee while parked.
    Fatal(i32),
}

/// A blocked RT injection may still occupy the slot when its queue is full.
/// Leave it there for a later return rather than starting another stop.
pub(super) fn deliverable_injection(proc: &crate::process::Process) -> Option<Signal> {
    proc.ptrace_injected_sig
        .filter(|&sig| (proc.blocked & !crate::signal::uncatchable_mask()) & sig.bit() == 0)
}

/// Deliver a ptrace signal-delivery-stop on `pid` BEFORE applying the
/// intercepted signal's disposition, then report the tracer's resume decision.
pub(crate) fn deliver_ptrace_signal_stop(
    pid: ProcessId,
    sig: Signal,
    siginfo: crate::signal::SigInfo,
) -> PtraceSignalDecision {
    let si_bytes = siginfo_to_ptrace_bytes(sig, &siginfo);
    match park_tracee_in_ptrace_stop(pid, sig.as_u8(), 0, 0, false, Some(si_bytes), true) {
        PendingStopPark::Committed(Some(code)) => PtraceSignalDecision::Fatal(code),
        PendingStopPark::Committed(None) => {
            if let Some(proc_arc) = get_process(pid) {
                let proc = proc_arc.lock();
                if let Some(deliver_sig) = deliverable_injection(&proc) {
                    return PtraceSignalDecision::Deliver(deliver_sig);
                }
            }
            PtraceSignalDecision::Suppress
        }
        PendingStopPark::NotCommitted => {
            // The stop could not be published (e.g., tracer exited concurrently
            // or tracee is terminating). Preserve the already-consumed signal
            // and its siginfo so the caller delivers it normally instead of
            // silently dropping it.
            if let Some(proc_arc) = get_process(pid) {
                let mut proc = proc_arc.lock();
                if proc
                    .pending_kill
                    .load(core::sync::atomic::Ordering::Acquire)
                {
                    let code = proc
                        .pending_exit_code
                        .load(core::sync::atomic::Ordering::Acquire);
                    return PtraceSignalDecision::Fatal(if code != 0 { code } else { 128 + 9 });
                }
                proc.stage_ptrace_restored_signal(sig, siginfo);
            }
            PtraceSignalDecision::Deliver(sig)
        }
    }
}

/// Outcome of a Ring-3 `#DB`, `#BP`, or timer-IRQ ptrace stop hook.
pub enum PtraceTrapOutcome {
    /// Current task was not stopped by ptrace.
    NotHandled,
    /// Tracee stopped, was resumed by its tracer, and `frame`/`rip`/`rflags`
    /// contain the post-resume register state.
    Resumed,
    /// Tracee resumed with a tracer-approved caught signal ready for immediate
    /// user handler delivery via `try_deliver_signal_on_irq_return`.
    ResumedWithHandler,
    /// A fatal signal killed the tracee while parked or was approved for default
    /// termination; caller must terminate `(pid, exit_code)` with no `Arc<Process>`
    /// references held.
    Fatal(ProcessId, i32),
}

/// Tracee-side safe-point stop core: publishes a waitable ptrace stop AFTER
/// verifying the tracee's Ring-3 `SyscallFrame` is saved on its own kernel
/// stack, drops all `Arc<Process>` references, wakes the tracer, parks in
/// `wait_for_ptrace_resume`, and commits any tracer-edited TLS bases on this
/// CPU before returning.
fn park_tracee_in_ptrace_stop(
    pid: ProcessId,
    sig: u8,
    event_code: u8,
    eventmsg: u64,
    disarm_single_step: bool,
    siginfo: Option<[u8; 128]>,
    is_signal_stop: bool,
) -> PendingStopPark {
    let (tracer_pid, generation) = {
        let Some(proc_arc) = get_process(pid) else {
            return PendingStopPark::NotCommitted;
        };
        let mut proc = proc_arc.lock();
        let Some(tpid) = proc.tracer_pid else {
            return PendingStopPark::NotCommitted;
        };
        if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
            || proc
                .pending_kill
                .load(core::sync::atomic::Ordering::Acquire)
        {
            return PendingStopPark::NotCommitted;
        }
        // Ensure the live task-owned Ring-3 frame binding is published on the PCB
        // before making the stop visible to `wait4` / `PTRACE_GETREGS`.
        let (frame_ptr, owner) = current_syscall_frame_binding();
        if is_valid_frame_binding(frame_ptr, owner, pid) {
            proc.saved_frame_ptr = frame_ptr;
            proc.saved_frame_owner = owner;
        }
        let Some(fp) = tracee_saved_frame_mut(&proc) else {
            return PendingStopPark::NotCommitted;
        };
        if !crate::process::try_mark_ptrace_stopped_locked(&mut proc) {
            return PendingStopPark::NotCommitted;
        }
        if disarm_single_step {
            proc.ptrace_single_step = false;
            if proc.ptrace_forced_tf {
                proc.ptrace_forced_tf = false;
                if let Some((_, ov_rflags)) = proc.ptrace_irq_rip_rflags.rip_rflags_mut() {
                    *ov_rflags &= !RFLAGS_TF;
                } else {
                    // SAFETY: tracee's own live syscall frame under PCB lock; disarm
                    // kernel-forced `PTRACE_SINGLESTEP` TF atomically on stop commit.
                    unsafe {
                        (*fp).r11 &= !RFLAGS_TF;
                    }
                }
            }
        }
        proc.ptrace_irq_rip_rflags.clear_irq_only();
        proc.ptrace_in_signal_stop = is_signal_stop;
        proc.ptrace_stop_sig = sig;
        proc.ptrace_stop_event_code = event_code;
        proc.ptrace_eventmsg = eventmsg;
        proc.ptrace_stop_pending = true;
        proc.ptrace_stop_seq = proc.ptrace_stop_seq.wrapping_add(1);
        if let Some(si) = siginfo {
            proc.ptrace_siginfo = si;
            proc.ptrace_siginfo_valid = true;
            proc.ptrace_siginfo_uid_pending = false;
        }
        (tpid, proc.generation)
    };
    // All `Arc<Process>` handles are dropped before parking.
    notify_tracer_of_ptrace_event(tracer_pid, pid, sig, event_code);
    let fatal = crate::process::wait_for_ptrace_resume(pid, generation);
    if fatal.is_none() {
        // Apply any `fs_base`/`gs_base` edits performed via `PTRACE_SETREGS` on
        // this CPU even when the tracer resumed us before `switch_context` ran,
        // and clear the finished stop's event message unless a new stop is armed.
        if let Some(proc_arc) = get_process(pid) {
            let (fs_base, gs_base, active_dr) = {
                let mut proc = proc_arc.lock();
                if !proc.ptrace_stopped && proc.ptrace_request_stop_sig == 0 {
                    proc.ptrace_eventmsg = 0;
                }
                (proc.fs_base, proc.gs_base, proc.active_debug_regs())
            };
            stage_pending_tls_bases(fs_base, gs_base);
            sync_current_debug_regs(active_dr);
        }
    }
    PendingStopPark::Committed(fatal)
}

/// Result of attempting to commit and park a pending `ptrace_request_stop_sig`.
enum PendingStopPark {
    /// No pending stop request or frame/state was not committable (request left intact).
    NotCommitted,
    /// Stop was atomically published, parked, and resumed (`Some(code)` if killed).
    Committed(Option<i32>),
}

/// Atomically verify the live syscall frame, mark the tracee ptrace-stopped,
/// and consume `ptrace_request_stop_sig` ONLY when the stop is committed.
/// Leaves `ptrace_request_stop_sig` untouched if the frame is unavailable.
fn park_pending_ptrace_request_stop(
    pid: ProcessId,
    publish_ret_val: Option<i64>,
) -> (PendingStopPark, u8) {
    let (tracer_pid, generation, stop_sig, stop_event) = loop {
        let refresh_creds = {
            let Some(proc_arc) = get_process(pid) else {
                return (PendingStopPark::NotCommitted, 0);
            };
            let mut proc = proc_arc.lock();
            let Some(tpid) = proc.tracer_pid else {
                return (PendingStopPark::NotCommitted, 0);
            };
            if proc.ptrace_request_stop_sig == 0
                || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
                || proc
                    .pending_kill
                    .load(core::sync::atomic::Ordering::Acquire)
            {
                return (PendingStopPark::NotCommitted, 0);
            }
            if proc.ptrace_siginfo_uid_pending {
                if let Some(creds) = proc.shared_credentials().try_read() {
                    proc.ptrace_siginfo[20..24].copy_from_slice(&creds.uid.to_le_bytes());
                    proc.ptrace_siginfo_uid_pending = false;
                    None
                } else {
                    Some(proc.shared_credentials())
                }
            } else {
                let (frame_ptr, owner) = current_syscall_frame_binding();
                if is_valid_frame_binding(frame_ptr, owner, pid) {
                    proc.saved_frame_ptr = frame_ptr;
                    proc.saved_frame_owner = owner;
                }
                let Some(fp) = tracee_saved_frame_mut(&proc) else {
                    return (PendingStopPark::NotCommitted, 0);
                };
                if !crate::process::try_mark_ptrace_stopped_locked(&mut proc) {
                    return (PendingStopPark::NotCommitted, 0);
                }
                if !proc.ptrace_syscall_orig_valid {
                    // Capture the in-flight syscall number from the live frame BEFORE
                    // writing `publish_ret_val` into `rax` (covers first-time attach to
                    // a task that entered a blocking syscall via the fast cache).
                    // SAFETY: tracee's own live syscall frame under PCB lock.
                    proc.ptrace_orig_rax = unsafe { (*fp).rax };
                    proc.ptrace_syscall_orig_valid = true;
                }
                if let Some(rv) = publish_ret_val {
                    // SAFETY: tracee's own live syscall frame under PCB lock.
                    unsafe {
                        (*fp).rax = rv as u64;
                    }
                }
                let req_sig = core::mem::take(&mut proc.ptrace_request_stop_sig);
                let req_ev = core::mem::take(&mut proc.ptrace_stop_event_code);
                proc.ptrace_irq_rip_rflags.clear_irq_only();
                proc.ptrace_in_signal_stop = false;
                proc.ptrace_stop_sig = req_sig;
                proc.ptrace_stop_event_code = req_ev;
                proc.ptrace_stop_pending = true;
                proc.ptrace_stop_seq = proc.ptrace_stop_seq.wrapping_add(1);
                break (tpid, proc.generation, req_sig, req_ev);
            }
        };
        if let Some(creds_arc) = refresh_creds {
            let ruid = creds_arc.begin_authorization().read().uid;
            if let Some(proc_arc) = get_process(pid) {
                let mut proc = proc_arc.lock();
                if proc.ptrace_siginfo_uid_pending {
                    proc.ptrace_siginfo[20..24].copy_from_slice(&ruid.to_le_bytes());
                    proc.ptrace_siginfo_uid_pending = false;
                }
            }
        }
    };
    notify_tracer_of_ptrace_event(tracer_pid, pid, stop_sig, stop_event);
    let fatal = crate::process::wait_for_ptrace_resume(pid, generation);
    if fatal.is_none() {
        if let Some(proc_arc) = get_process(pid) {
            let (fs_base, gs_base, active_dr) = {
                let mut proc = proc_arc.lock();
                if !proc.ptrace_stopped && proc.ptrace_request_stop_sig == 0 {
                    proc.ptrace_eventmsg = 0;
                }
                (proc.fs_base, proc.gs_base, proc.active_debug_regs())
            };
            stage_pending_tls_bases(fs_base, gs_base);
            sync_current_debug_regs(active_dr);
        }
    }
    (PendingStopPark::Committed(fatal), stop_event)
}

/// Decision returned to interruptible syscall wait loops after checking for
/// pending ptrace attach/interrupt requests or ptrace signal-delivery stops.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum WaitPtraceAction {
    /// No ptrace stop occurred; continue normal wait logic.
    None,
    /// Handled a ptrace stop in place (resumed with no deliverable signal or
    /// after completing a job-control stop); continue waiting without spurious `EINTR`.
    ContinueWait,
    /// Unwind the wait with `EINTR` to `finish_syscall` (e.g., `PTRACE_INTERRUPT`
    /// under `PTRACE_SYSCALL`, a fatal kill, or a tracer-approved caught handler).
    AbortToSyscallExit,
}

/// Acknowledge a pending per-thread `PTRACE_ATTACH`, `PTRACE_INTERRUPT`, or
/// unblocked ptrace signal-delivery stop (including external `SIGSTOP` and
/// `SIG_IGN` signals) from an interruptible syscall wait loop (`rt_sigsuspend`,
/// `rt_sigtimedwait`, `nanosleep`, `clock_nanosleep`, `poll`, `epoll_wait`,
/// `wait4`, etc.) while preserving exact resume and syscall-restart semantics.
pub(crate) fn maybe_handle_ptrace_stop_in_wait(pid: ProcessId) -> WaitPtraceAction {
    if crate::process::active_ptrace_count() == 0 {
        return WaitPtraceAction::None;
    }

    enum WaitProbe {
        None,
        InterruptUnderSyscall,
        PendingRequest,
        PendingSignal(Signal, crate::signal::SigInfo),
    }

    let probe = {
        let Some(proc_arc) = get_process(pid) else {
            return WaitPtraceAction::None;
        };
        let mut proc = proc_arc.lock();
        if proc.tracer_pid.is_none()
            || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
            || proc
                .pending_kill
                .load(core::sync::atomic::Ordering::Acquire)
        {
            return WaitPtraceAction::None;
        }
        if proc.ptrace_request_stop_sig != 0 {
            if proc.ptrace_stop_event_code == PTRACE_EVENT_STOP && !proc.ptrace_in_group_stop {
                // Linux `PTRACE_INTERRUPT`: ALWAYS wake and unwind an in-progress
                // interruptible syscall (`-ERESTART*` / transparent restart) so
                // `PTRACE_INTERRUPT` immediately interrupts `nanosleep`/`pause`/`read`
                // and delivers `PTRACE_EVENT_STOP` at syscall exit instead of letting
                // the blocked syscall continue running after resume (#469).
                // Seized group-stops (`ptrace_in_group_stop == true`) keep the
                // ordinary `PendingRequest` stop path without unwinding.
                proc.ptrace_interrupt_restart = true;
                WaitProbe::InterruptUnderSyscall
            } else {
                WaitProbe::PendingRequest
            }
        } else if proc.wait_pending_bits() != 0 {
            let actions = *proc.sigactions.lock();
            let selected = crate::signal::select_for_delivery(
                proc.wait_pending_bits(),
                proc.blocked,
                &actions,
                crate::signal::DeliveryMode::AnyUnblocked,
            )
            .filter(|&s| s != Signal::SIGKILL);
            if let Some(sig) = selected {
                if proc.claim_pending(sig) {
                    let si = proc.peek_own_siginfo(sig);
                    proc.consume_own_pending(sig);
                    WaitProbe::PendingSignal(sig, si)
                } else {
                    WaitProbe::None
                }
            } else {
                WaitProbe::None
            }
        } else {
            WaitProbe::None
        }
    };

    match probe {
        WaitProbe::None => WaitPtraceAction::None,
        WaitProbe::InterruptUnderSyscall => WaitPtraceAction::AbortToSyscallExit,
        WaitProbe::PendingRequest => match park_pending_ptrace_request_stop(pid, None).0 {
            PendingStopPark::NotCommitted => WaitPtraceAction::None,
            PendingStopPark::Committed(Some(_fatal)) => WaitPtraceAction::AbortToSyscallExit,
            PendingStopPark::Committed(None) => finish_wait_after_ptrace_resume(pid),
        },
        WaitProbe::PendingSignal(sig, si) => match deliver_ptrace_signal_stop(pid, sig, si) {
            PtraceSignalDecision::Fatal(_) => WaitPtraceAction::AbortToSyscallExit,
            PtraceSignalDecision::Suppress => WaitPtraceAction::ContinueWait,
            PtraceSignalDecision::Deliver(_) => finish_wait_after_ptrace_resume(pid),
        },
    }
}

/// Non-blocking probe for spin/pre-park loops: returns `true` when `pid` has a
/// pending ptrace stop request or traced unblocked signal that should exit the
/// spin loop and be handled outside resource locks.
#[inline]
pub fn has_pending_ptrace_wait_stop(pid: ProcessId) -> bool {
    if crate::process::active_ptrace_count() == 0 {
        return false;
    }
    let Some(proc_arc) = get_process(pid) else {
        return false;
    };
    let proc = proc_arc.lock();
    if proc.tracer_pid.is_none() {
        return false;
    }
    if proc.ptrace_request_stop_sig != 0 {
        return true;
    }
    if proc.wait_pending_bits() == 0 {
        return false;
    }
    let actions = *proc.sigactions.lock();
    crate::signal::select_for_delivery(
        proc.wait_pending_bits(),
        proc.blocked,
        &actions,
        crate::signal::DeliveryMode::AnyUnblocked,
    )
    .is_some()
}

/// Unified blocking-wait interrupt check for WaitQueue loops (`pipe`, `socket`,
/// `eventfd`, `unix_socket`, `fifo`, `flock`, etc.) called strictly OUTSIDE
/// resource locks.
///
/// Consumes any pending `PTRACE_ATTACH`/`PTRACE_INTERRUPT` stop request or
/// unblocked ptrace signal-delivery stop in place before deciding whether the
/// caller should unwind with `EINTR` or keep waiting.
#[inline]
pub fn should_interrupt_blocking_wait(pid: ProcessId) -> bool {
    if crate::process::wait_should_abort(pid) {
        return true;
    }
    match maybe_handle_ptrace_stop_in_wait(pid) {
        WaitPtraceAction::AbortToSyscallExit => true,
        WaitPtraceAction::ContinueWait => false,
        WaitPtraceAction::None => crate::signal::has_deliverable_signal(pid),
    }
}

/// Complete any tracer-approved signal disposition after an in-wait ptrace stop
/// resumes: fatal signals abort the wait, job-control stops park in-place and
/// resume waiting after `SIGCONT`, ignored signals resume waiting with zero
/// spurious `EINTR`, and caught handlers unwind with `EINTR` for delivery.
fn finish_wait_after_ptrace_resume(pid: ProcessId) -> WaitPtraceAction {
    enum PostWait {
        ContinueWait,
        AbortToSyscallExit,
        JobStop(u64, u8, u64),
    }

    let (post, fatal_post) = {
        let Some(proc_arc) = get_process(pid) else {
            return WaitPtraceAction::ContinueWait;
        };
        let mut proc = proc_arc.lock();
        if proc
            .pending_kill
            .load(core::sync::atomic::Ordering::Acquire)
        {
            return WaitPtraceAction::AbortToSyscallExit;
        }
        let Some(deliver_sig) = proc.ptrace_injected_sig else {
            return WaitPtraceAction::ContinueWait;
        };
        if (proc.blocked & !crate::signal::uncatchable_mask()) & deliver_sig.bit() != 0 {
            let si = proc
                .ptrace_injected_siginfo
                .unwrap_or_else(|| crate::signal::SigInfo::default_for(deliver_sig));
            if proc.requeue_ptrace_blocked_signal(deliver_sig, si) {
                proc.consume_ptrace_injected();
            }
            return WaitPtraceAction::ContinueWait;
        }
        let actions = *proc.sigactions.lock();
        match crate::signal::resolve_disposition(&actions, deliver_sig) {
            crate::signal::Disposition::Default(crate::signal::SignalAction::Terminate) => {
                proc.consume_ptrace_injected();
                proc.group_fatal = true;
                proc.term_sig = deliver_sig.as_u8();
                let fp = crate::process::request_process_exit_locked(
                    &mut proc,
                    crate::signal::signal_exit_code(deliver_sig),
                    crate::get_ticks(),
                );
                (PostWait::AbortToSyscallExit, fp)
            }
            crate::signal::Disposition::Default(crate::signal::SignalAction::Stop) => {
                proc.consume_ptrace_injected();
                if crate::process::try_mark_job_control_stopped_locked(&mut proc) {
                    let seq = proc.thread_group.record_stop_event(deliver_sig.as_u8());
                    crate::process::queue_seized_group_stop_locked(&mut proc, deliver_sig.as_u8());
                    (
                        PostWait::JobStop(proc.generation, deliver_sig.as_u8(), seq),
                        crate::process::FatalExitPost::None,
                    )
                } else {
                    (PostWait::ContinueWait, crate::process::FatalExitPost::None)
                }
            }
            crate::signal::Disposition::Ignored
            | crate::signal::Disposition::Default(
                crate::signal::SignalAction::Ignore | crate::signal::SignalAction::Continue,
            ) => {
                proc.consume_ptrace_injected();
                (PostWait::ContinueWait, crate::process::FatalExitPost::None)
            }
            crate::signal::Disposition::Handler { .. } => (
                PostWait::AbortToSyscallExit,
                crate::process::FatalExitPost::None,
            ),
        }
    };
    let _ = crate::process::finish_process_exit_request(fatal_post);
    match post {
        PostWait::ContinueWait => WaitPtraceAction::ContinueWait,
        PostWait::AbortToSyscallExit => WaitPtraceAction::AbortToSyscallExit,
        PostWait::JobStop(gen, stop_sig, seq) => {
            let _ = crate::process::propagate_group_job_control(pid, false, Some(seq));
            crate::process::notify_parent_of_job_control_event(pid, true, stop_sig);
            // In-wait callers (e.g. `epoll_wait`, pipe/socket waits) own transient
            // guards and admitted `HeapClass::BlockingIo` buffers on the syscall
            // stack, so defer fatal termination back to syscall return instead of
            // halting directly inside the stop barrier.
            crate::process::wait_for_job_control_resume_opts(pid, gen, true);
            if crate::process::has_pending_process_exit(pid)
                || crate::process::wait_should_abort(pid)
            {
                WaitPtraceAction::AbortToSyscallExit
            } else {
                WaitPtraceAction::ContinueWait
            }
        }
    }
}

/// Save the original deadline of a relative timed wait that is unwinding due to
/// `PTRACE_INTERRUPT` under `PTRACE_SYSCALL` so the transparent restart does not
/// reset the timeout from scratch.
pub(crate) fn save_ptrace_restart_deadline(pid: ProcessId, syscall_key: u64, deadline: u64) {
    let Some(proc_arc) = get_process(pid) else {
        return;
    };
    let mut proc = proc_arc.lock();
    if !proc.ptrace_interrupt_restart {
        return;
    }
    let was_none = proc.ptrace_restart_deadline.is_none();
    proc.ptrace_restart_deadline = Some((syscall_key, deadline));
    if was_none {
        crate::process::inc_active_ptrace_restart_deadlines();
    }
}

/// Consume a preserved `PTRACE_INTERRUPT` restart deadline if one was saved for
/// `expected_key`. Zero-lock fast path when no task holds a restart deadline.
#[inline]
pub(crate) fn take_ptrace_restart_deadline(pid: ProcessId, expected_key: u64) -> Option<u64> {
    if crate::process::active_ptrace_restart_deadlines() == 0 {
        return None;
    }
    let proc_arc = get_process(pid)?;
    let mut proc = proc_arc.lock();
    let saved = proc.ptrace_restart_deadline.take()?;
    crate::process::dec_active_ptrace_restart_deadlines();
    if saved.0 == expected_key {
        Some(saved.1)
    } else {
        None
    }
}

/// Rewind user RIP by 2 bytes (`syscall`) and restore `orig_rax` when
/// `PTRACE_INTERRUPT` unwound an interruptible wait under `PTRACE_SYSCALL`
/// and neither the tracer nor a newly installed signal handler frame on this
/// syscall return altered execution.
pub(crate) fn maybe_commit_ptrace_interrupt_restart(
    pid: ProcessId,
    ret_val: &mut i64,
    installed_handler_frame: bool,
) {
    let Some(proc_arc) = get_process(pid) else {
        return;
    };
    let mut proc = proc_arc.lock();
    if !core::mem::take(&mut proc.ptrace_interrupt_restart) {
        if proc.ptrace_restart_deadline.take().is_some() {
            crate::process::dec_active_ptrace_restart_deadlines();
        }
        proc.ptrace_syscall_orig_valid = false;
        return;
    }
    if installed_handler_frame
        || *ret_val != SyscallError::EINTR.as_i64()
        || (proc.ptrace_orig_rax as i64) < 0
        || proc
            .pending_kill
            .load(core::sync::atomic::Ordering::Acquire)
    {
        if proc.ptrace_restart_deadline.take().is_some() {
            crate::process::dec_active_ptrace_restart_deadlines();
        }
        proc.ptrace_syscall_orig_valid = false;
        return;
    }
    let mut restarted = false;
    if let Some(fp) = tracee_saved_frame_mut(&proc) {
        if let Some((ov_rip, _)) = proc.ptrace_irq_rip_rflags.rip_rflags_mut() {
            let rip = *ov_rip;
            if rip >= 2 && crate::signal_frame::is_canonical_user_addr(rip - 2) {
                *ov_rip = rip - 2;
                *ret_val = proc.ptrace_orig_rax as i64;
                restarted = true;
            }
        } else {
            // SAFETY: tracee's own live syscall frame under PCB lock.
            unsafe {
                let rip = (*fp).rcx;
                if rip >= 2 && crate::signal_frame::is_canonical_user_addr(rip - 2) {
                    (*fp).rcx = rip - 2;
                    *ret_val = proc.ptrace_orig_rax as i64;
                    restarted = true;
                }
            }
        }
    }
    if !restarted && proc.ptrace_restart_deadline.take().is_some() {
        crate::process::dec_active_ptrace_restart_deadlines();
    }
    proc.ptrace_syscall_orig_valid = false;
}

/// Syscall-entry ptrace hook: records `orig_rax`, delivers any pending
/// `ATTACH`/`INTERRUPT` or `PTRACE_SYSCALL` entry stop, and reloads any
/// tracer-edited `orig_rax` / argument registers so seccomp, LSM, and dispatch
/// act on the modified syscall.
///
/// Caller MUST hold no `Arc<Process>` across this call (or drop it on `Fatal`).
pub(crate) fn maybe_ptrace_syscall_entry_stop(
    pid: ProcessId,
    syscall_num: u64,
) -> PtraceSyscallEntryOutcome {
    if crate::process::active_ptrace_count() == 0 {
        return PtraceSyscallEntryOutcome::Continue;
    }
    {
        let Some(proc_arc) = get_process(pid) else {
            return PtraceSyscallEntryOutcome::Continue;
        };
        let mut proc = proc_arc.lock();
        if proc.tracer_pid.is_none() {
            return PtraceSyscallEntryOutcome::Continue;
        }
        proc.ptrace_orig_rax = syscall_num;
        proc.ptrace_syscall_orig_valid = true;
        proc.ptrace_interrupt_restart = false;
    }

    let mut stopped = false;
    match park_pending_ptrace_request_stop(pid, None).0 {
        PendingStopPark::NotCommitted => {}
        PendingStopPark::Committed(Some(code)) => return PtraceSyscallEntryOutcome::Fatal(code),
        PendingStopPark::Committed(None) => stopped = true,
    }

    // Re-read the debugger's restart mode and options AFTER any preceding stop
    // so switching from `PTRACE_SYSCALL` to `PTRACE_CONT` takes effect immediately.
    let (syscall_sig, ruid, creds_fallback, self_ns_pid) = {
        let Some(proc_arc) = get_process(pid) else {
            return PtraceSyscallEntryOutcome::Continue;
        };
        let proc = proc_arc.lock();
        if proc.tracer_pid.is_none() || !proc.ptrace_syscall_stop {
            (0u8, 0u32, None, 0usize)
        } else {
            let creds_arc = proc.shared_credentials();
            let maybe_ruid = creds_arc.try_read().map(|c| c.uid);
            let (ruid, creds_fallback) = match maybe_ruid {
                Some(u) => (u, None),
                None => (0u32, Some(creds_arc)),
            };
            let sc_sig = if (proc.ptrace_options as u64 & PTRACE_O_TRACESYSGOOD) != 0 {
                Signal::SIGTRAP.as_u8() | 0x80
            } else {
                Signal::SIGTRAP.as_u8()
            };
            let ns_pid = crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain)
                .unwrap_or(proc.pid);
            (sc_sig, ruid, creds_fallback, ns_pid)
        }
    };
    if syscall_sig != 0 {
        let ruid = match creds_fallback {
            Some(creds_arc) => creds_arc.begin_authorization().read().uid,
            None => ruid,
        };
        // Linux x86-64 ABI (`entry_64.S`): expose `rax = -ENOSYS` at syscall-entry
        // stop while `orig_rax` holds the syscall number, so setting `orig_rax = -1`
        // skips the syscall and returns `-ENOSYS` unless the debugger sets `rax`.
        if let Some(proc_arc) = get_process(pid) {
            let proc = proc_arc.lock();
            if let Some(fp) = tracee_saved_frame_mut(&proc) {
                unsafe {
                    (*fp).rax = SyscallError::ENOSYS.as_i64() as u64;
                }
            }
        }
        let si = make_ptrace_siginfo_with_code(
            Signal::SIGTRAP.as_u8(),
            syscall_sig as i32,
            self_ns_pid,
            ruid,
        );
        match park_tracee_in_ptrace_stop(
            pid,
            syscall_sig,
            0,
            PTRACE_EVENTMSG_SYSCALL_ENTRY,
            false,
            Some(si),
            false,
        ) {
            PendingStopPark::Committed(Some(code)) => {
                return PtraceSyscallEntryOutcome::Fatal(code);
            }
            PendingStopPark::Committed(None) => {
                stopped = true;
            }
            PendingStopPark::NotCommitted => {
                if let Some(proc_arc) = get_process(pid) {
                    let proc = proc_arc.lock();
                    if let Some(fp) = tracee_saved_frame_mut(&proc) {
                        // SAFETY: restore original syscall number in `rax` when the
                        // entry stop was not committed.
                        unsafe {
                            (*fp).rax = proc.ptrace_orig_rax;
                        }
                    }
                }
            }
        }
    }
    if stopped {
        if let Some(proc_arc) = get_process(pid) {
            let proc = proc_arc.lock();
            if let Some(fp) = tracee_saved_frame_mut(&proc) {
                // SAFETY: reload syscall number and argument registers in case the
                // tracer modified them with `PTRACE_SETREGS` during the entry stop.
                let (new_nr, new_rax, new_args) = unsafe {
                    let f = *fp;
                    (
                        proc.ptrace_orig_rax,
                        f.rax,
                        [f.rdi, f.rsi, f.rdx, f.r10, f.r8, f.r9],
                    )
                };
                if (new_nr as i64) < 0 {
                    return PtraceSyscallEntryOutcome::Skip(new_rax as i64);
                }
                return PtraceSyscallEntryOutcome::Reload {
                    syscall_num: new_nr,
                    args: new_args,
                };
            }
        }
    }
    PtraceSyscallEntryOutcome::Continue
}

/// Syscall-exit ptrace hook: delivers any pending tracee-side stop (post-exec
/// `SIGTRAP`/`PTRACE_EVENT_EXEC`, `ATTACH` `SIGSTOP`, or `INTERRUPT` `SIGTRAP`)
/// and, if `PTRACE_SYSCALL` is active, delivers the syscall-exit stop with
/// `ret_val` visible/modifiable through `PTRACE_GETREGS`/`PTRACE_SETREGS`.
///
/// Re-checks `ptrace_syscall_stop` and `ptrace_options` AFTER any event stop
/// so switching to `PTRACE_CONT` at `PTRACE_EVENT_EXEC` never parks a second time.
///
/// Returns `Some(fatal_exit_code)` if a fatal signal arrived while parked so
/// callers can unwind/drop any `Arc<Process>` references before terminating.
pub(crate) fn maybe_ptrace_syscall_exit_stop(
    pid: ProcessId,
    ret_val: &mut i64,
    restart_nr: &mut Option<(u64, bool)>,
) -> Option<i32> {
    if crate::process::active_ptrace_count() == 0 {
        return None;
    }

    // If `PTRACE_INTERRUPT` unwound a blocked wait under `PTRACE_SYSCALL`, report
    // the syscall-exit stop FIRST (Linux ptrace(2)) and cancel transparent restart
    // if the tracer modifies `RAX` or `RIP`. Also record whether single-stepping
    // was active across this syscall so resuming a syscall-entry stop (or stepping
    // into `syscall`) with `PTRACE_SINGLESTEP` traps at syscall exit before the
    // next user instruction executes, without double-stopping after `PTRACE_EVENT_EXEC`.
    let (
        interrupt_syscall_first,
        entered_with_syscall_stop,
        mut entered_with_single_step,
        pre_req_rip,
    ) = {
        let Some(proc_arc) = get_process(pid) else {
            return None;
        };
        let mut proc = proc_arc.lock();
        if proc.tracer_pid.is_none() {
            return None;
        }
        let (frame_ptr, owner) = current_syscall_frame_binding();
        if is_valid_frame_binding(frame_ptr, owner, pid) {
            proc.saved_frame_ptr = frame_ptr;
            proc.saved_frame_owner = owner;
        }
        let pre_rip = proc
            .ptrace_irq_rip_rflags
            .rip_rflags()
            .map(|(r, _)| r)
            .or_else(|| {
                tracee_saved_frame_mut(&proc).map(|fp| {
                    // SAFETY: tracee's own live syscall frame under PCB lock.
                    unsafe { (*fp).rcx }
                })
            })
            .unwrap_or(0);
        (
            proc.ptrace_interrupt_restart && proc.ptrace_syscall_stop,
            proc.ptrace_syscall_stop,
            proc.ptrace_single_step,
            pre_rip,
        )
    };

    let mut request_stop_ran = false;
    let mut req_is_event_stop = false;
    if !interrupt_syscall_first {
        let pre_req_ret = *ret_val;
        match park_pending_ptrace_request_stop(pid, Some(*ret_val)) {
            (PendingStopPark::NotCommitted, _) => {}
            (PendingStopPark::Committed(Some(code)), _) => return Some(code),
            (PendingStopPark::Committed(None), committed_event) => {
                request_stop_ran = true;
                req_is_event_stop = committed_event == PTRACE_EVENT_STOP;
                // Resuming an exit-time event/interrupt stop with `PTRACE_SINGLESTEP`
                // steps the next user instruction rather than re-stopping here.
                entered_with_single_step = false;
                if let Some(proc_arc) = get_process(pid) {
                    let mut proc = proc_arc.lock();
                    if let Some(fp) = tracee_saved_frame_mut(&proc) {
                        // SAFETY: preserve any `rax` edit from the event stop and
                        // invalidate `SA_RESTART` if the tracer altered RAX or RIP.
                        let (post_rax, frame_rcx) = unsafe { ((*fp).rax as i64, (*fp).rcx) };
                        let post_rip = proc
                            .ptrace_irq_rip_rflags
                            .rip_rflags()
                            .map(|(r, _)| r)
                            .unwrap_or(frame_rcx);
                        *ret_val = post_rax;
                        let was_unconditional =
                            restart_nr.is_some_and(|(_, unconditional)| unconditional);
                        let expected_restart_rax = if was_unconditional {
                            SyscallError::ERESTARTNOINTR.as_i64()
                        } else {
                            SyscallError::EINTR.as_i64()
                        };
                        if post_rax != pre_req_ret
                            || post_rip != pre_req_rip
                            || post_rax != expected_restart_rax
                        {
                            *restart_nr = None;
                            if was_unconditional
                                && post_rax == SyscallError::ERESTARTNOINTR.as_i64()
                            {
                                *ret_val = SyscallError::EINTR.as_i64();
                                unsafe {
                                    (*fp).rax = *ret_val as u64;
                                }
                            }
                        }
                        if proc.ptrace_interrupt_restart
                            && (post_rax != pre_req_ret || post_rip != pre_req_rip)
                        {
                            proc.ptrace_interrupt_restart = false;
                            if proc.ptrace_restart_deadline.take().is_some() {
                                crate::process::dec_active_ptrace_restart_deadlines();
                            }
                        }
                    }
                }
            }
        }
    }

    enum ExitStopKind {
        None,
        Syscall {
            sig: u8,
            ruid: u32,
            creds_fallback: Option<alloc::sync::Arc<crate::process::SharedCredentials>>,
            pre_stop_rip: u64,
            self_ns_pid: ProcessId,
        },
        SingleStep {
            pre_stop_rip: u64,
        },
    }

    // Re-read the debugger's restart mode and options AFTER any preceding stop.
    let exit_stop = {
        let Some(proc_arc) = get_process(pid) else {
            return None;
        };
        let mut proc = proc_arc.lock();
        let allow_syscall_exit = proc.ptrace_syscall_stop
            && (!(request_stop_ran && req_is_event_stop) || entered_with_syscall_stop);
        if proc.tracer_pid.is_none()
            || (!allow_syscall_exit && !(entered_with_single_step && proc.ptrace_single_step))
        {
            ExitStopKind::None
        } else {
            let (frame_ptr, owner) = current_syscall_frame_binding();
            if is_valid_frame_binding(frame_ptr, owner, pid) {
                proc.saved_frame_ptr = frame_ptr;
                proc.saved_frame_owner = owner;
            }
            let pre_rip = if let Some(fp) = tracee_saved_frame_mut(&proc) {
                // SAFETY: tracee's own live syscall frame under PCB lock.
                let frame_rcx = unsafe {
                    (*fp).rax = *ret_val as u64;
                    (*fp).rcx
                };
                proc.ptrace_irq_rip_rflags
                    .rip_rflags()
                    .map(|(r, _)| r)
                    .unwrap_or(frame_rcx)
            } else {
                0
            };
            if allow_syscall_exit {
                let creds_arc = proc.shared_credentials();
                let maybe_ruid = creds_arc.try_read().map(|c| c.uid);
                let (ruid, creds_fallback) = match maybe_ruid {
                    Some(u) => (u, None),
                    None => (0u32, Some(creds_arc)),
                };
                let sc_sig = if (proc.ptrace_options as u64 & PTRACE_O_TRACESYSGOOD) != 0 {
                    Signal::SIGTRAP.as_u8() | 0x80
                } else {
                    Signal::SIGTRAP.as_u8()
                };
                let ns_pid = crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain)
                    .unwrap_or(proc.pid);
                ExitStopKind::Syscall {
                    sig: sc_sig,
                    ruid,
                    creds_fallback,
                    pre_stop_rip: pre_rip,
                    self_ns_pid: ns_pid,
                }
            } else {
                ExitStopKind::SingleStep {
                    pre_stop_rip: pre_rip,
                }
            }
        }
    };

    let pre_stop_rip = match exit_stop {
        ExitStopKind::None => return None,
        ExitStopKind::Syscall {
            sig: syscall_sig,
            ruid,
            creds_fallback,
            pre_stop_rip,
            self_ns_pid,
        } => {
            let ruid = match creds_fallback {
                Some(creds_arc) => creds_arc.begin_authorization().read().uid,
                None => ruid,
            };
            let si = make_ptrace_siginfo_with_code(
                Signal::SIGTRAP.as_u8(),
                syscall_sig as i32,
                self_ns_pid,
                ruid,
            );
            match park_tracee_in_ptrace_stop(
                pid,
                syscall_sig,
                0,
                PTRACE_EVENTMSG_SYSCALL_EXIT,
                false,
                Some(si),
                false,
            ) {
                PendingStopPark::Committed(Some(code)) => return Some(code),
                PendingStopPark::Committed(None) | PendingStopPark::NotCommitted => {}
            }
            pre_stop_rip
        }
        ExitStopKind::SingleStep { pre_stop_rip } => {
            let si = make_ptrace_trap_siginfo(TRAP_TRACE, pre_stop_rip);
            match park_tracee_in_ptrace_stop(
                pid,
                Signal::SIGTRAP.as_u8(),
                0,
                0,
                true,
                Some(si),
                false,
            ) {
                PendingStopPark::Committed(Some(code)) => return Some(code),
                PendingStopPark::Committed(None) | PendingStopPark::NotCommitted => {}
            }
            pre_stop_rip
        }
    };

    let pre_ret = *ret_val;
    if let Some(proc_arc) = get_process(pid) {
        let mut proc = proc_arc.lock();
        if let Some(fp) = tracee_saved_frame_mut(&proc) {
            // SAFETY: reload return value and RIP to detect tracer edits.
            let (post_rax, frame_rcx) = unsafe { ((*fp).rax as i64, (*fp).rcx) };
            let post_rip = proc
                .ptrace_irq_rip_rflags
                .rip_rflags()
                .map(|(r, _)| r)
                .unwrap_or(frame_rcx);
            *ret_val = post_rax;
            let was_unconditional = restart_nr.is_some_and(|(_, unconditional)| unconditional);
            let expected_restart_rax = if was_unconditional {
                SyscallError::ERESTARTNOINTR.as_i64()
            } else {
                SyscallError::EINTR.as_i64()
            };
            if post_rax != pre_ret || post_rip != pre_stop_rip || post_rax != expected_restart_rax {
                *restart_nr = None;
                if was_unconditional && post_rax == SyscallError::ERESTARTNOINTR.as_i64() {
                    *ret_val = SyscallError::EINTR.as_i64();
                    unsafe {
                        (*fp).rax = *ret_val as u64;
                    }
                }
            }
            if proc.ptrace_interrupt_restart && (post_rax != pre_ret || post_rip != pre_stop_rip) {
                proc.ptrace_interrupt_restart = false;
                if proc.ptrace_restart_deadline.take().is_some() {
                    crate::process::dec_active_ptrace_restart_deadlines();
                }
            }
        }
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ring3TrapKind {
    DebugSingleStep,
    HardwareBreakpoint {
        bp_addr: u64,
    },
    Breakpoint,
    Fault {
        sig: Signal,
        si_code: i32,
        fault_addr: u64,
    },
    TimerIrq,
}

/// Common Ring-3 trap/IRQ ptrace stop implementation keeping hardware `RIP`
/// and `RFLAGS` independent from user `RCX`/`R11` GPRs, preserving queued
/// `siginfo_t`, completing tracer-approved default actions at the safe point,
/// and dropping all `Arc<Process>` handles before parking.
fn park_ring3_interrupt_stop(
    frame: &mut SyscallFrame,
    rip: &mut u64,
    rflags: &mut u64,
    kind: Ring3TrapKind,
    enable_irqs_while_parked: bool,
) -> PtraceTrapOutcome {
    if crate::process::active_ptrace_count() == 0 {
        return PtraceTrapOutcome::NotHandled;
    }
    let Some(pid) = current_pid() else {
        return PtraceTrapOutcome::NotHandled;
    };

    enum IrqStep {
        NotHandled,
        Park {
            tracer_pid: ProcessId,
            generation: u64,
            stop_sig: u8,
            stop_event: u8,
            prev_frame_ptr: u64,
            prev_frame_owner: u64,
        },
        CompleteInjected {
            generation: u64,
            prev_frame_ptr: u64,
            prev_frame_owner: u64,
        },
    }

    let step = 'prep: {
        let Some(proc_arc) = get_process(pid) else {
            return PtraceTrapOutcome::NotHandled;
        };
        let mut proc = proc_arc.lock();
        let Some(tpid) = proc.tracer_pid else {
            return PtraceTrapOutcome::NotHandled;
        };
        if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
            || proc
                .pending_kill
                .load(core::sync::atomic::Ordering::Acquire)
        {
            return PtraceTrapOutcome::NotHandled;
        }
        let (stop_sig, stop_event, sig_override_info, is_signal_stop, dequeued_sig) = match kind {
            Ring3TrapKind::DebugSingleStep => {
                if !proc.ptrace_single_step && (*rflags & RFLAGS_TF) == 0 {
                    return PtraceTrapOutcome::NotHandled;
                }
                let was_kernel_single_step = proc.ptrace_single_step;
                let was_forced_tf = proc.ptrace_forced_tf;
                proc.ptrace_single_step = false;
                if was_forced_tf {
                    proc.ptrace_forced_tf = false;
                    *rflags &= !RFLAGS_TF;
                }
                (
                    Signal::SIGTRAP.as_u8(),
                    0u8,
                    Some(make_ptrace_trap_siginfo(TRAP_TRACE, *rip)),
                    !was_kernel_single_step,
                    None,
                )
            }
            Ring3TrapKind::HardwareBreakpoint { bp_addr } => {
                // If PTRACE_SINGLESTEP was simultaneously active over this
                // instruction, clear kernel-forced TF so resume doesn't keep
                // stepping unexpectedly.
                proc.ptrace_single_step = false;
                if proc.ptrace_forced_tf {
                    proc.ptrace_forced_tf = false;
                    *rflags &= !RFLAGS_TF;
                }
                (
                    Signal::SIGTRAP.as_u8(),
                    0u8,
                    Some(make_ptrace_trap_siginfo(TRAP_HWBKPT, bp_addr)),
                    false,
                    None,
                )
            }
            Ring3TrapKind::Breakpoint => {
                // Linux x86-64 `#BP` (`int3`): `force_sig(SIGTRAP)` sends
                // `si_code = SI_KERNEL` with a zeroed payload, while keeping
                // the post-`int3` RIP in the register frame.
                let si = crate::signal::SigInfo::from_sender(
                    Signal::SIGTRAP,
                    crate::signal::SI_KERNEL,
                    0,
                    0,
                );
                (
                    Signal::SIGTRAP.as_u8(),
                    0u8,
                    Some(siginfo_to_ptrace_bytes(Signal::SIGTRAP, &si)),
                    true,
                    None,
                )
            }
            Ring3TrapKind::Fault {
                sig,
                si_code,
                fault_addr,
            } => {
                let si = crate::signal::SigInfo::for_fault(sig, si_code, fault_addr);
                (
                    sig.as_u8(),
                    0u8,
                    Some(siginfo_to_ptrace_bytes(sig, &si)),
                    true,
                    None,
                )
            }
            Ring3TrapKind::TimerIrq => {
                if proc.ptrace_request_stop_sig != 0 {
                    if proc.ptrace_siginfo_uid_pending {
                        if let Some(creds) = proc.shared_credentials().try_read() {
                            proc.ptrace_siginfo[20..24].copy_from_slice(&creds.uid.to_le_bytes());
                            proc.ptrace_siginfo_uid_pending = false;
                        } else {
                            // Defer stop publication until the credential writer
                            // releases the lock so `PTRACE_GETSIGINFO` never sees
                            // a placeholder UID.
                            return PtraceTrapOutcome::NotHandled;
                        }
                    }
                    let req = core::mem::take(&mut proc.ptrace_request_stop_sig);
                    let ev = core::mem::take(&mut proc.ptrace_stop_event_code);
                    (req, ev, None, false, None)
                } else if proc.pending_bits() != 0 {
                    // Intercept ANY unblocked non-SIGKILL signal (including
                    // caught handlers and SIG_IGN) before applying disposition.
                    let actions = *proc.sigactions.lock();
                    let selected = crate::signal::select_for_delivery(
                        proc.pending_bits(),
                        proc.blocked,
                        &actions,
                        crate::signal::DeliveryMode::AnyUnblocked,
                    )
                    .filter(|&s| s != Signal::SIGKILL && proc.ptrace_injected_sig != Some(s));
                    if let Some(sig) = selected {
                        if !proc.claim_pending(sig) {
                            return PtraceTrapOutcome::NotHandled;
                        }
                        let si = proc.peek_own_siginfo(sig);
                        proc.consume_own_pending(sig);
                        let si_bytes = siginfo_to_ptrace_bytes(sig, &si);
                        (sig.as_u8(), 0u8, Some(si_bytes), true, Some((sig, si)))
                    } else if proc.ptrace_injected_sig.is_some_and(|s| {
                        (proc.blocked & !crate::signal::uncatchable_mask()) & s.bit() == 0
                    }) {
                        // A tracer-approved unblocked signal is already pending
                        // (e.g. reinjected default action from a prior stop); bind
                        // frame and finish its disposition after releasing locks.
                        let prev_ptr = proc.saved_frame_ptr;
                        let prev_owner = proc.saved_frame_owner;
                        proc.saved_frame_ptr = frame as *mut SyscallFrame as u64;
                        proc.saved_frame_owner = pid as u64;
                        proc.ptrace_irq_rip_rflags.set_irq(*rip, *rflags);
                        break 'prep IrqStep::CompleteInjected {
                            generation: proc.generation,
                            prev_frame_ptr: prev_ptr,
                            prev_frame_owner: prev_owner,
                        };
                    } else {
                        return PtraceTrapOutcome::NotHandled;
                    }
                } else if proc.ptrace_injected_sig.is_some_and(|s| {
                    (proc.blocked & !crate::signal::uncatchable_mask()) & s.bit() == 0
                }) {
                    let prev_ptr = proc.saved_frame_ptr;
                    let prev_owner = proc.saved_frame_owner;
                    proc.saved_frame_ptr = frame as *mut SyscallFrame as u64;
                    proc.saved_frame_owner = pid as u64;
                    proc.ptrace_irq_rip_rflags.set_irq(*rip, *rflags);
                    break 'prep IrqStep::CompleteInjected {
                        generation: proc.generation,
                        prev_frame_ptr: prev_ptr,
                        prev_frame_owner: prev_owner,
                    };
                } else {
                    return PtraceTrapOutcome::NotHandled;
                }
            }
        };
        let prev_ptr = proc.saved_frame_ptr;
        let prev_owner = proc.saved_frame_owner;
        let prev_orig_rax = proc.ptrace_orig_rax;
        proc.saved_frame_ptr = frame as *mut SyscallFrame as u64;
        proc.saved_frame_owner = pid as u64;
        // Linux x86-64 ABI: non-syscall interrupt/exception frames expose
        // `orig_rax = -1` so debuggers do not mistake a trap for a syscall.
        proc.ptrace_orig_rax = u64::MAX;
        proc.ptrace_syscall_orig_valid = false;
        proc.ptrace_irq_rip_rflags.set_irq(*rip, *rflags);
        if tracee_saved_frame_mut(&proc).is_none()
            || !crate::process::try_mark_ptrace_stopped_locked(&mut proc)
        {
            proc.saved_frame_ptr = prev_ptr;
            proc.saved_frame_owner = prev_owner;
            proc.ptrace_orig_rax = prev_orig_rax;
            proc.ptrace_irq_rip_rflags.clear_irq_only();
            if let Some((sig, si)) = dequeued_sig {
                if !proc.requeue_ptrace_blocked_signal(sig, si) {
                    proc.stage_ptrace_restored_signal(sig, si);
                }
            }
            IrqStep::NotHandled
        } else {
            proc.ptrace_in_signal_stop = is_signal_stop;
            proc.ptrace_stop_sig = stop_sig;
            proc.ptrace_stop_event_code = stop_event;
            proc.ptrace_stop_pending = true;
            proc.ptrace_stop_seq = proc.ptrace_stop_seq.wrapping_add(1);
            if let Some(si_bytes) = sig_override_info {
                proc.ptrace_siginfo = si_bytes;
                proc.ptrace_siginfo_valid = true;
                proc.ptrace_siginfo_uid_pending = false;
                proc.ptrace_eventmsg = 0;
            }
            IrqStep::Park {
                tracer_pid: tpid,
                generation: proc.generation,
                stop_sig,
                stop_event,
                prev_frame_ptr: prev_ptr,
                prev_frame_owner: prev_owner,
            }
        }
    };

    let (generation, prev_frame_ptr, prev_frame_owner) = match step {
        IrqStep::NotHandled => return PtraceTrapOutcome::NotHandled,
        IrqStep::CompleteInjected {
            generation,
            prev_frame_ptr,
            prev_frame_owner,
        } => (generation, prev_frame_ptr, prev_frame_owner),
        IrqStep::Park {
            tracer_pid,
            generation,
            stop_sig,
            stop_event,
            prev_frame_ptr,
            prev_frame_owner,
        } => {
            // All `Arc<Process>` handles are dropped before parking.
            #[cfg(target_os = "none")]
            if enable_irqs_while_parked {
                x86_64::instructions::interrupts::enable();
            }

            notify_tracer_of_ptrace_event(tracer_pid, pid, stop_sig, stop_event);
            let fatal_code = crate::process::wait_for_ptrace_resume(pid, generation);

            #[cfg(target_os = "none")]
            if enable_irqs_while_parked {
                x86_64::instructions::interrupts::disable();
            }

            if let Some(code) = fatal_code {
                if let Some(proc_arc) = get_process(pid) {
                    let mut proc = proc_arc.lock();
                    proc.saved_frame_ptr = prev_frame_ptr;
                    proc.saved_frame_owner = prev_frame_owner;
                    proc.ptrace_irq_rip_rflags.clear_irq_only();
                }
                return PtraceTrapOutcome::Fatal(pid, code);
            }
            (generation, prev_frame_ptr, prev_frame_owner)
        }
    };

    let forced_fault_sig = match kind {
        Ring3TrapKind::Fault { sig, .. } => Some(sig),
        _ => None,
    };

    finish_ring3_injected_signal(
        pid,
        generation,
        prev_frame_ptr,
        prev_frame_owner,
        rip,
        rflags,
        enable_irqs_while_parked,
        forced_fault_sig,
    )
}

/// Complete post-resume disposition for any signal approved/injected by the
/// tracer while parked at a Ring-3 `#DB`, `#BP`, `#PF`, or timer-IRQ stop.
#[allow(clippy::too_many_arguments)]
fn finish_ring3_injected_signal(
    pid: ProcessId,
    generation: u64,
    prev_frame_ptr: u64,
    prev_frame_owner: u64,
    rip: &mut u64,
    rflags: &mut u64,
    enable_irqs_while_parked: bool,
    forced_fault_sig: Option<Signal>,
) -> PtraceTrapOutcome {
    enum PostAction {
        None,
        Fatal(i32),
        JobStop(u8, u64),
        Handler,
    }

    let action = {
        let Some(proc_arc) = get_process(pid) else {
            return PtraceTrapOutcome::Resumed;
        };
        let mut proc = proc_arc.lock();
        if let Some(deliver_sig) = proc.ptrace_injected_sig {
            let is_forced_fault = forced_fault_sig == Some(deliver_sig);
            // Linux signal-delivery semantics: if the debugger substituted a
            // signal currently blocked by the tracee's signal mask (and not
            // uncatchable like SIGKILL/SIGSTOP), keep it pending with its
            // preserved `siginfo` until unblocked rather than executing now.
            // Exception: synchronous hardware fault signals (`force_sig_fault`)
            // cannot be blocked or ignored — force default termination instead
            // of infinitely re-executing the faulting instruction.
            if (proc.blocked & !crate::signal::uncatchable_mask()) & deliver_sig.bit() != 0 {
                if is_forced_fault {
                    proc.consume_ptrace_injected();
                    proc.group_fatal = true;
                    proc.term_sig = deliver_sig.as_u8();
                    proc.saved_frame_ptr = prev_frame_ptr;
                    proc.saved_frame_owner = prev_frame_owner;
                    proc.ptrace_irq_rip_rflags.clear_irq_only();
                    PostAction::Fatal(crate::signal::signal_exit_code(deliver_sig))
                } else {
                    // Requeue any blocked debugger substitution into the tracee's
                    // pending state (retaining it in `ptrace_injected_sig` only if
                    // `rt_sigqueue` is currently at capacity).
                    let si = proc
                        .ptrace_injected_siginfo
                        .unwrap_or_else(|| crate::signal::SigInfo::default_for(deliver_sig));
                    if proc.requeue_ptrace_blocked_signal(deliver_sig, si) {
                        proc.consume_ptrace_injected();
                    }
                    PostAction::None
                }
            } else {
                let actions = *proc.sigactions.lock();
                match crate::signal::resolve_disposition(&actions, deliver_sig) {
                    crate::signal::Disposition::Default(crate::signal::SignalAction::Terminate) => {
                        proc.consume_ptrace_injected();
                        proc.group_fatal = true;
                        proc.term_sig = deliver_sig.as_u8();
                        proc.saved_frame_ptr = prev_frame_ptr;
                        proc.saved_frame_owner = prev_frame_owner;
                        proc.ptrace_irq_rip_rflags.clear_irq_only();
                        PostAction::Fatal(crate::signal::signal_exit_code(deliver_sig))
                    }
                    crate::signal::Disposition::Default(crate::signal::SignalAction::Stop) => {
                        proc.consume_ptrace_injected();
                        if crate::process::try_mark_job_control_stopped_locked(&mut proc) {
                            let seq = proc.thread_group.record_stop_event(deliver_sig.as_u8());
                            crate::process::queue_seized_group_stop_locked(
                                &mut proc,
                                deliver_sig.as_u8(),
                            );
                            PostAction::JobStop(deliver_sig.as_u8(), seq)
                        } else {
                            PostAction::None
                        }
                    }
                    crate::signal::Disposition::Ignored
                    | crate::signal::Disposition::Default(
                        crate::signal::SignalAction::Ignore | crate::signal::SignalAction::Continue,
                    ) => {
                        proc.consume_ptrace_injected();
                        if is_forced_fault {
                            proc.group_fatal = true;
                            proc.term_sig = deliver_sig.as_u8();
                            proc.saved_frame_ptr = prev_frame_ptr;
                            proc.saved_frame_owner = prev_frame_owner;
                            proc.ptrace_irq_rip_rflags.clear_irq_only();
                            PostAction::Fatal(crate::signal::signal_exit_code(deliver_sig))
                        } else {
                            PostAction::None
                        }
                    }
                    crate::signal::Disposition::Handler { .. } => {
                        // Keep `ptrace_injected_sig` + `ptrace_injected_siginfo`
                        // separate from `pending_signals`/`RtSigQueue` so extra
                        // queued RT instances are never double-consumed.
                        PostAction::Handler
                    }
                }
            }
        } else {
            PostAction::None
        }
    };

    match action {
        PostAction::Fatal(code) => return PtraceTrapOutcome::Fatal(pid, code),
        PostAction::JobStop(stop_sig, seq) => {
            #[cfg(target_os = "none")]
            if enable_irqs_while_parked {
                x86_64::instructions::interrupts::enable();
            }
            // Propagate the job-control stop to sibling threads and wake any
            // parent waiting in `waitpid(WUNTRACED)` (matching `apply_default_at_safepoint`).
            let _ = crate::process::propagate_group_job_control(pid, false, Some(seq));
            crate::process::notify_parent_of_job_control_event(pid, true, stop_sig);
            crate::process::wait_for_job_control_resume(pid, generation);
            #[cfg(target_os = "none")]
            if enable_irqs_while_parked {
                x86_64::instructions::interrupts::disable();
            }
        }
        PostAction::None | PostAction::Handler => {}
    }

    let (fs_base, gs_base, active_dr, new_rip_rflags) = {
        let Some(proc_arc) = get_process(pid) else {
            return PtraceTrapOutcome::Resumed;
        };
        let mut proc = proc_arc.lock();
        proc.saved_frame_ptr = prev_frame_ptr;
        proc.saved_frame_owner = prev_frame_owner;
        let rr = proc.ptrace_irq_rip_rflags.take_irq();
        (proc.fs_base, proc.gs_base, proc.active_debug_regs(), rr)
    };
    if let Some((new_rip, new_rflags)) = new_rip_rflags {
        *rip = new_rip;
        *rflags = new_rflags;
    }
    stage_pending_tls_bases(fs_base, gs_base);
    sync_current_debug_regs(active_dr);
    if matches!(action, PostAction::Handler) {
        PtraceTrapOutcome::ResumedWithHandler
    } else {
        PtraceTrapOutcome::Resumed
    }
}

/// Handle a Ring-3 `#DB` trap (hardware breakpoint/watchpoint `DR0..DR3` or
/// `PTRACE_SINGLESTEP` `RFLAGS.TF`) on a traced task while preserving user
/// `RCX` and `R11` independently of hardware `RIP` and `RFLAGS`.
///
/// Caller (`debug_handler`) MUST enable interrupts before invoking so blocking
/// `PROCESS_TABLE`/`Process`/`sigactions` locks never spin with `IF == 0`.
pub fn handle_ptrace_debug_trap(
    raw_dr6: u64,
    frame: &mut SyscallFrame,
    rip: &mut u64,
    rflags: &mut u64,
) -> PtraceTrapOutcome {
    let mut hw_bp_hit: Option<u64> = None;
    let mut resync_dr: Option<Option<crate::process::ActiveDebugRegs>> = None;
    let mut handled_stale = false;
    let mut has_singlestep = false;
    if let Some(pid) = current_pid() {
        if let Some(proc_arc) = get_process(pid) {
            let mut proc = proc_arc.lock();
            if (*rflags & RFLAGS_TF) != 0 && core::mem::take(&mut proc.ptrace_disarm_tf) {
                *rflags &= !RFLAGS_TF;
                handled_stale = true;
            }
            if proc.tracer_pid.is_some() {
                if let Some(dr) = proc.debug_regs.as_deref_mut() {
                    if let Some((bp_addr, is_exec_bp)) = classify_hw_debug_hit(dr, raw_dr6) {
                        if is_exec_bp {
                            *rflags |= RFLAGS_RF;
                        }
                        hw_bp_hit = Some(bp_addr);
                    }
                }
            }
            if hw_bp_hit.is_none() && (raw_dr6 & 0x0f) != 0 {
                // Stale hardware breakpoint/watchpoint fired (e.g., prior tracer
                // exited/detached while tracee was running, even if another tracer
                // subsequently attached via PTRACE_SEIZE, or hardware reported a
                // disabled/stale DR slot). Resync HW DRs to the PCB's active set
                // and set RFLAGS.RF so Ring 3 cannot livelock on `#DB`.
                resync_dr = Some(if proc.tracer_pid.is_some() {
                    proc.active_debug_regs()
                } else {
                    None
                });
                *rflags |= RFLAGS_RF;
                handled_stale = true;
            }
            has_singlestep = proc.tracer_pid.is_some()
                && (proc.ptrace_single_step || (*rflags & RFLAGS_TF) != 0);
        }
    }
    if let Some(active) = resync_dr {
        sync_current_debug_regs(active);
    }
    if let Some(bp_addr) = hw_bp_hit {
        return park_ring3_interrupt_stop(
            frame,
            rip,
            rflags,
            Ring3TrapKind::HardwareBreakpoint { bp_addr },
            false,
        );
    }
    if handled_stale && !has_singlestep {
        return PtraceTrapOutcome::Resumed;
    }
    park_ring3_interrupt_stop(frame, rip, rflags, Ring3TrapKind::DebugSingleStep, false)
}

/// Handle a Ring-3 `#BP` (`int3` software breakpoint) trap on a traced task,
/// publishing `SIGTRAP` (`SI_KERNEL`, zero payload) and its live user registers
/// to the tracer.
///
/// Caller (`breakpoint_handler`) MUST enable interrupts before invoking so
/// blocking `PROCESS_TABLE`/`Process`/`sigactions` locks never spin with `IF == 0`.
pub fn handle_ptrace_breakpoint_trap(
    frame: &mut SyscallFrame,
    rip: &mut u64,
    rflags: &mut u64,
) -> PtraceTrapOutcome {
    park_ring3_interrupt_stop(frame, rip, rflags, Ring3TrapKind::Breakpoint, false)
}

/// Handle a Ring-3 unresolved `#PF` (`SIGSEGV`/`SIGBUS`) on a traced task,
/// delivering a ptrace signal-delivery stop before default termination or handler
/// redirection (matching Linux `force_sig_fault` -> `get_signal` -> `ptrace_signal`).
///
/// Caller (`page_fault_handler`) MUST enable interrupts before invoking so
/// blocking `PROCESS_TABLE`/`Process`/`MmState` locks never spin with `IF == 0`.
pub fn handle_ptrace_fault_trap(
    is_sigbus: bool,
    fault_addr: u64,
    raw_error_code: u64,
    frame: &mut SyscallFrame,
    rip: &mut u64,
    rflags: &mut u64,
) -> PtraceTrapOutcome {
    if crate::process::active_ptrace_count() == 0 {
        return PtraceTrapOutcome::NotHandled;
    }
    let (sig, si_code) = if is_sigbus {
        (Signal::SIGBUS, crate::signal::BUS_ADRERR)
    } else if (raw_error_code & 1) != 0 {
        (Signal::SIGSEGV, crate::signal::SEGV_ACCERR)
    } else {
        // Non-present PTE fault (`P == 0`) inside an existing VMA (e.g., `PROT_NONE`
        // guard/safepoint pages) reports `SEGV_ACCERR`, matching Linux `arch/x86/mm/fault.c`.
        let fa = fault_addr as usize;
        let in_vma = current_pid()
            .and_then(|pid| {
                crate::process::with_process_ref(pid, |proc_arc| {
                    let proc = proc_arc.lock();
                    let mm = proc.mm.lock();
                    let in_mmap = mm
                        .mmap_regions
                        .range(..=fa)
                        .next_back()
                        .is_some_and(|(&base, &entry)| fa < base.saturating_add(entry.len()));
                    let in_elf = mm
                        .elf_segments
                        .as_deref()
                        .is_some_and(|segs| segs.iter().any(|&(s, e)| fa >= s && fa < e));
                    in_mmap || in_elf
                })
            })
            .unwrap_or(false);
        let code = if in_vma {
            crate::signal::SEGV_ACCERR
        } else {
            crate::signal::SEGV_MAPERR
        };
        (Signal::SIGSEGV, code)
    };
    park_ring3_interrupt_stop(
        frame,
        rip,
        rflags,
        Ring3TrapKind::Fault {
            sig,
            si_code,
            fault_addr,
        },
        false,
    )
}

/// Consume a pending per-thread `PTRACE_ATTACH`, `PTRACE_INTERRUPT`, or pending
/// unblocked signal stop at a Ring-3 timer-IRQ safe point (interrupts already
/// enabled, `irq_count == 0`, FPU already restored) so CPU-bound userspace
/// tracees stop promptly and apply reinjected signal dispositions cleanly.
pub fn handle_ptrace_irq_stop(
    frame: &mut SyscallFrame,
    rip: &mut u64,
    rflags: &mut u64,
) -> PtraceTrapOutcome {
    park_ring3_interrupt_stop(frame, rip, rflags, Ring3TrapKind::TimerIrq, false)
}

/// Clone/fork/vfork ptrace plan returned by [`prepare_child_ptrace_auto_attach`]
/// before scheduler publication and consumed after commit to deliver parent-side
/// `PTRACE_EVENT_{FORK,VFORK,CLONE,VFORK_DONE}` stops.
#[derive(Clone)]
pub(crate) struct ClonePtracePlan {
    pub event_code: u8,
    pub child_tracer_view_pid: u64,
    pub auto_attached: bool,
    pub tracer_pid: ProcessId,
    pub tracer_gen: u64,
    pub tracer_group: Option<Arc<crate::process::ThreadGroup>>,
}

/// Pure Linux `kernel/fork.c` classification helper for fork/vfork/clone ptrace
/// events and child auto-attach (`(event_code, auto_attach)`).
///
/// - `CLONE_UNTRACED` suppresses both parent event stops and child auto-attach.
/// - `CLONE_VFORK` maps to `PTRACE_EVENT_VFORK` (`PTRACE_O_TRACEVFORK`).
/// - `CLONE_THREAD` or exit signal != `SIGCHLD` maps to `PTRACE_EVENT_CLONE`
///   (`PTRACE_O_TRACECLONE`).
/// - Otherwise maps to `PTRACE_EVENT_FORK` (`PTRACE_O_TRACEFORK`).
/// - Auto-attach occurs whenever the classified event is enabled OR `CLONE_PTRACE`
///   is set (unless suppressed by `CLONE_UNTRACED`).
#[inline]
pub(crate) fn classify_clone_ptrace_event(clone_flags: u64, parent_options: u32) -> (u8, bool) {
    const CLONE_PTRACE: u64 = 0x0000_2000;
    const CLONE_VFORK: u64 = 0x0000_4000;
    const CLONE_THREAD: u64 = 0x0001_0000;
    const CLONE_UNTRACED: u64 = 0x0080_0000;
    const CLONE_CSIGNAL_MASK: u64 = 0x0000_00ff;
    const CLONE_EXIT_SIGCHLD: u64 = 17;

    if (clone_flags & CLONE_UNTRACED) != 0 {
        return (0, false);
    }
    let opts = parent_options as u64;
    let event_code = if (clone_flags & CLONE_VFORK) != 0 {
        if (opts & PTRACE_O_TRACEVFORK) != 0 {
            PTRACE_EVENT_VFORK
        } else {
            0
        }
    } else if (clone_flags & CLONE_THREAD) != 0
        || (clone_flags & CLONE_CSIGNAL_MASK) != CLONE_EXIT_SIGCHLD
    {
        if (opts & PTRACE_O_TRACECLONE) != 0 {
            PTRACE_EVENT_CLONE
        } else {
            0
        }
    } else if (opts & PTRACE_O_TRACEFORK) != 0 {
        PTRACE_EVENT_FORK
    } else {
        0
    };
    let auto_attach = event_code != 0 || (clone_flags & CLONE_PTRACE) != 0;
    (event_code, auto_attach)
}

/// Pre-commit helper called right before scheduler publication of a newly
/// constructed child PCB.
///
/// Acquires at most ONE PCB lock at a time (parent -> tracer -> child -> tracer)
/// so it strictly obeys canonical lock ordering:
/// - Strips kernel-forced `RFLAGS.TF` from the child's initial context if the
///   parent was single-stepped (`parent.ptrace_forced_tf`).
/// - Pre-captures the child's PID as seen in the tracer's PID namespace.
/// - When auto-attaching (`PTRACE_O_TRACEFORK`/`VFORK`/`CLONE` or `CLONE_PTRACE`),
///   reserves a `PtraceExitReport` slot on the tracer, inherits `ptrace_options`
///   and `ptrace_seized`, arms the child's initial `SIGSTOP` (legacy) or
///   `PTRACE_EVENT_STOP` (seized) stop, and re-checks tracer liveness after
///   commit to prevent an orphaned attachment if the tracer exited concurrently.
pub(crate) fn prepare_child_ptrace_auto_attach(
    parent_arc: &ProcessArc,
    child_arc: &ProcessArc,
    child_pid: ProcessId,
    clone_flags: u64,
) -> Result<Option<ClonePtracePlan>, SyscallError> {
    if crate::process::active_ptrace_count() == 0 {
        return Ok(None);
    }
    let (tracer_pid, tracer_gen, options, seized, priv_attach, parent_forced_tf) = {
        let p = parent_arc.lock();
        (
            p.tracer_pid,
            p.tracer_generation,
            p.ptrace_options,
            p.ptrace_seized,
            p.ptrace_privileged_attach,
            p.ptrace_forced_tf,
        )
    };
    if parent_forced_tf {
        child_arc.lock().context.rflags &= !RFLAGS_TF;
    }
    let Some(tracer_pid) = tracer_pid else {
        return Ok(None);
    };
    let (event_code, auto_attach) = classify_clone_ptrace_event(clone_flags, options);
    let is_vfork = (clone_flags & 0x0000_4000) != 0;
    if !auto_attach && event_code == 0 && !is_vfork {
        return Ok(None);
    }

    let Some(tracer_arc) = get_process(tracer_pid) else {
        return Ok(None);
    };

    let (tracer_pid_ns, tracer_tgid, tracer_ruid, tracer_group) = {
        let mut tracer = tracer_arc.lock();
        if tracer.generation != tracer_gen
            || tracer.teardown_done.load(Ordering::Acquire)
            || matches!(
                tracer.state,
                ProcessState::Zombie | ProcessState::Terminated
            )
        {
            return Ok(None);
        }
        if auto_attach {
            crate::process::reserve_ptrace_report_slot_locked(&mut tracer)?;
            tracer.ptrace_attached_count = tracer.ptrace_attached_count.saturating_add(1);
        }
        let pid_ns = crate::pid_namespace::owning_namespace(&tracer.pid_ns_chain)
            .unwrap_or_else(|| Arc::clone(&crate::pid_namespace::ROOT_PID_NAMESPACE));
        let ruid = tracer
            .try_credentials_read()
            .and_then(|c| tracer.user_ns.map_uid_from_ns(c.uid));
        (pid_ns, tracer.tgid, ruid, Arc::clone(&tracer.thread_group))
    };

    let child_tracer_view_pid =
        crate::pid_namespace::pid_in_namespace(&tracer_pid_ns, child_pid).unwrap_or(0) as u64;

    if auto_attach {
        {
            let mut child = child_arc.lock();
            child.tracer_pid = Some(tracer_pid);
            child.tracer_generation = tracer_gen;
            child.ptrace_privileged_attach = priv_attach;
            child.ptrace_options = options;
            child.ptrace_seized = seized;
            child.ptrace_syscall_stop = false;
            child.ptrace_single_step = false;
            child.ptrace_forced_tf = false;
            child.ptrace_disarm_tf = false;
            child.ptrace_event_flags = 0;
            child.ptrace_orig_rax = u64::MAX;
            child.ptrace_syscall_orig_valid = false;
            child.ptrace_stopped = false;
            child.ptrace_stop_pending = false;
            child.ptrace_in_group_stop = false;
            child.ptrace_in_signal_stop = false;
            child.ptrace_listening = false;
            child.ptrace_interrupt_pending = false;
            child.ptrace_eventmsg = 0;
            if seized {
                let stop_sig = Signal::SIGTRAP.as_u8();
                let child_ns_tid =
                    crate::pid_namespace::pid_in_owning_namespace(&child.pid_ns_chain)
                        .unwrap_or(child.pid);
                let (child_ruid, uid_pending) = match child.try_credentials_read() {
                    Some(c) => (c.uid, false),
                    None => (65534, true),
                };
                child.ptrace_request_stop_sig = stop_sig;
                child.ptrace_stop_event_code = PTRACE_EVENT_STOP;
                child.ptrace_siginfo = make_ptrace_siginfo_with_code(
                    stop_sig,
                    ((PTRACE_EVENT_STOP as i32) << 8) | (stop_sig as i32),
                    child_ns_tid,
                    child_ruid,
                );
                child.ptrace_siginfo_valid = true;
                child.ptrace_siginfo_uid_pending = uid_pending;
            } else {
                let stop_sig = Signal::SIGSTOP.as_u8();
                let sender_ns_pid = translate_pid_for_tracee_ns(&child.pid_ns_chain, tracer_tgid);
                let sender_ns_uid = tracer_ruid
                    .and_then(|kuid| child.user_ns.map_uid_to_ns(kuid))
                    .unwrap_or(65534);
                child.ptrace_request_stop_sig = stop_sig;
                child.ptrace_stop_event_code = 0;
                child.ptrace_siginfo = make_ptrace_siginfo(stop_sig, sender_ns_pid, sender_ns_uid);
                child.ptrace_siginfo_valid = true;
                child.ptrace_siginfo_uid_pending = false;
            }
            inc_active_ptrace_count();
        }

        // Post-commit tracer liveness re-check: if the tracer entered exit
        // teardown between our pre-check and child installation, its
        // `detach_ptrace_tracees_on_tracer_exit` pass may have already scanned
        // `PROCESS_TABLE` before `child.tracer_pid` became visible. Roll back
        // cleanly (applying `PTRACE_O_EXITKILL` if configured).
        let tracer_alive = {
            let mut tracer = tracer_arc.lock();
            let alive = tracer.generation == tracer_gen
                && !tracer.teardown_done.load(Ordering::Acquire)
                && !matches!(
                    tracer.state,
                    ProcessState::Zombie | ProcessState::Terminated
                );
            if !alive
                && tracer.generation == tracer_gen
                && !tracer.teardown_done.load(Ordering::Acquire)
            {
                tracer.ptrace_attached_count = tracer.ptrace_attached_count.saturating_sub(1);
            }
            alive
        };
        if !tracer_alive {
            {
                let mut child = child_arc.lock();
                if child.tracer_pid == Some(tracer_pid) && child.tracer_generation == tracer_gen {
                    child.tracer_pid = None;
                    child.tracer_generation = 0;
                    child.ptrace_privileged_attach = false;
                    child.ptrace_options = 0;
                    child.ptrace_seized = false;
                    child.ptrace_request_stop_sig = 0;
                    child.ptrace_stop_event_code = 0;
                    child.ptrace_siginfo_valid = false;
                    child.ptrace_siginfo_uid_pending = false;
                    dec_active_ptrace_count();
                    if (options as u64 & PTRACE_O_EXITKILL) != 0 {
                        let _ = crate::process::request_deferred_sigkill_locked(
                            &mut child,
                            crate::get_ticks(),
                        );
                    }
                }
            }
            // Wake any tracer-group waiter (including surviving siblings) that
            // observed the provisional auto-attachment before tracer exit cleared it.
            crate::process::wake_thread_group_for_restored_wait_event(&tracer_group, child_pid);
            return Ok(None);
        }
        bump_syscall_slow_event_seq();
    }

    Ok(Some(ClonePtracePlan {
        event_code,
        child_tracer_view_pid,
        auto_attached: auto_attach,
        tracer_pid,
        tracer_gen,
        tracer_group: auto_attach.then_some(tracer_group),
    }))
}

/// Undo a pre-commit child ptrace auto-attachment when a subsequent fallible
/// clone step fails before scheduler publication.
///
/// Always returns the pinned tracer `ThreadGroup` when `plan.auto_attached` is
/// set—even if the tracer exited concurrently and already cleared
/// `child.tracer_pid`—so surviving sibling waiters in the tracer's thread group
/// are still woken after child rollback.
pub(crate) fn rollback_child_ptrace_auto_attach(
    child_arc: &ProcessArc,
    plan: Option<ClonePtracePlan>,
) -> Option<Arc<crate::process::ThreadGroup>> {
    let plan = plan?;
    if !plan.auto_attached {
        return None;
    }
    let detached = {
        let mut child = child_arc.lock();
        if child.tracer_pid == Some(plan.tracer_pid) && child.tracer_generation == plan.tracer_gen {
            child.tracer_pid = None;
            child.tracer_generation = 0;
            child.ptrace_privileged_attach = false;
            child.ptrace_options = 0;
            child.ptrace_seized = false;
            child.ptrace_request_stop_sig = 0;
            child.ptrace_stop_event_code = 0;
            child.ptrace_siginfo_valid = false;
            child.ptrace_siginfo_uid_pending = false;
            dec_active_ptrace_count();
            true
        } else {
            false
        }
    };
    if detached {
        if let Some(tracer_arc) = get_process(plan.tracer_pid) {
            let mut tracer = tracer_arc.lock();
            if tracer.generation == plan.tracer_gen && !tracer.teardown_done.load(Ordering::Acquire)
            {
                tracer.ptrace_attached_count = tracer.ptrace_attached_count.saturating_sub(1);
            }
        }
    }
    plan.tracer_group
}

/// Deliver a parent-side `PTRACE_EVENT_{FORK,VFORK,CLONE}` stop after the child
/// has been committed to the scheduler and all transient clone locks/permits
/// have been released.
pub(crate) fn deliver_ptrace_clone_event(parent_pid: ProcessId, plan: Option<ClonePtracePlan>) {
    let Some(plan) = plan else {
        return;
    };
    let event_code = plan.event_code;
    if event_code == 0 || crate::process::active_ptrace_count() == 0 {
        return;
    }
    let required_opt = match event_code {
        PTRACE_EVENT_FORK => PTRACE_O_TRACEFORK,
        PTRACE_EVENT_VFORK => PTRACE_O_TRACEVFORK,
        PTRACE_EVENT_CLONE => PTRACE_O_TRACECLONE,
        _ => return,
    };
    let (should_stop, ruid, creds_fallback, self_ns_pid) = {
        let Some(proc_arc) = get_process(parent_pid) else {
            return;
        };
        let proc = proc_arc.lock();
        if proc.tracer_pid != Some(plan.tracer_pid)
            || proc.tracer_generation != plan.tracer_gen
            || (proc.ptrace_options as u64 & required_opt) == 0
            || proc.pending_kill.load(Ordering::Acquire)
            || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
        {
            (false, 0u32, None, 0usize)
        } else {
            let creds_arc = proc.shared_credentials();
            let maybe_ruid = creds_arc.try_read().map(|c| c.uid);
            let (ruid, fallback) = match maybe_ruid {
                Some(u) => (u, None),
                None => (0u32, Some(creds_arc)),
            };
            let ns_pid = crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain)
                .unwrap_or(proc.pid);
            (true, ruid, fallback, ns_pid)
        }
    };
    if !should_stop {
        return;
    }
    let ruid = match creds_fallback {
        Some(creds_arc) => creds_arc.begin_authorization().read().uid,
        None => ruid,
    };
    let si = make_ptrace_siginfo_with_code(
        Signal::SIGTRAP.as_u8(),
        ((event_code as i32) << 8) | (Signal::SIGTRAP.as_u8() as i32),
        self_ns_pid,
        ruid,
    );
    let _ = park_tracee_in_ptrace_stop(
        parent_pid,
        Signal::SIGTRAP.as_u8(),
        event_code,
        plan.child_tracer_view_pid,
        false,
        Some(si),
        false,
    );
}

/// Deliver a parent-side `PTRACE_EVENT_VFORK_DONE` stop after a `CLONE_VFORK`
/// child exits or calls `execve`. Re-reads live `PTRACE_O_TRACEVFORKDONE` on
/// the parent so tracers enabling it during `PTRACE_EVENT_VFORK` observe the
/// stop, while using the pre-captured `child_tracer_view_pid`.
pub(crate) fn deliver_ptrace_vforkdone_event(parent_pid: ProcessId, plan: Option<ClonePtracePlan>) {
    let Some(plan) = plan else {
        return;
    };
    if crate::process::active_ptrace_count() == 0 {
        return;
    }
    let (should_stop, ruid, creds_fallback, self_ns_pid) = {
        let Some(proc_arc) = get_process(parent_pid) else {
            return;
        };
        let proc = proc_arc.lock();
        if proc.tracer_pid != Some(plan.tracer_pid)
            || proc.tracer_generation != plan.tracer_gen
            || (proc.ptrace_options as u64 & PTRACE_O_TRACEVFORKDONE) == 0
            || proc.pending_kill.load(Ordering::Acquire)
            || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
        {
            (false, 0u32, None, 0usize)
        } else {
            let creds_arc = proc.shared_credentials();
            let maybe_ruid = creds_arc.try_read().map(|c| c.uid);
            let (ruid, fallback) = match maybe_ruid {
                Some(u) => (u, None),
                None => (0u32, Some(creds_arc)),
            };
            let ns_pid = crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain)
                .unwrap_or(proc.pid);
            (true, ruid, fallback, ns_pid)
        }
    };
    if !should_stop {
        return;
    }
    let ruid = match creds_fallback {
        Some(creds_arc) => creds_arc.begin_authorization().read().uid,
        None => ruid,
    };
    let si = make_ptrace_siginfo_with_code(
        Signal::SIGTRAP.as_u8(),
        ((PTRACE_EVENT_VFORK_DONE as i32) << 8) | (Signal::SIGTRAP.as_u8() as i32),
        self_ns_pid,
        ruid,
    );
    let _ = park_tracee_in_ptrace_stop(
        parent_pid,
        Signal::SIGTRAP.as_u8(),
        PTRACE_EVENT_VFORK_DONE,
        plan.child_tracer_view_pid,
        false,
        Some(si),
        false,
    );
}

/// First-Ring-3-entry ptrace stop hook invoked from `switch_to_user`'s
/// post-switch tail (in task context with `IF=1` on the child's own kernel
/// stack) for freshly spawned auto-attached children or tasks killed before
/// their first user instruction.
pub fn handle_ptrace_first_user_entry_stop(
    frame: &mut SyscallFrame,
    rip: &mut u64,
    rflags: &mut u64,
) {
    let Some(pid) = current_pid() else {
        return;
    };

    // Check pre-existing fatal kill (e.g. `PTRACE_O_EXITKILL` before first run)
    // and resolve any deferred siginfo UID outside the PCB lock.
    let mut fatal_kill: Option<i32> = None;
    let mut refresh_creds: Option<Arc<crate::process::SharedCredentials>> = None;
    if let Some(proc_arc) = get_process(pid) {
        let mut proc = proc_arc.lock();
        if proc.pending_kill.load(Ordering::Acquire) {
            let code = proc.pending_exit_code.load(Ordering::Acquire);
            fatal_kill = Some(if code != 0 { code } else { 128 + 9 });
        } else if proc.ptrace_siginfo_uid_pending {
            if let Some(creds) = proc.shared_credentials().try_read() {
                proc.ptrace_siginfo[20..24].copy_from_slice(&creds.uid.to_le_bytes());
                proc.ptrace_siginfo_uid_pending = false;
            } else {
                refresh_creds = Some(proc.shared_credentials());
            }
        }
    }
    if let Some(code) = fatal_kill {
        crate::process::terminate_pending_exit_and_halt(pid, code);
    }
    if let Some(creds_arc) = refresh_creds {
        let ruid = creds_arc.begin_authorization().read().uid;
        if let Some(proc_arc) = get_process(pid) {
            let mut proc = proc_arc.lock();
            if proc.ptrace_siginfo_uid_pending {
                proc.ptrace_siginfo[20..24].copy_from_slice(&ruid.to_le_bytes());
                proc.ptrace_siginfo_uid_pending = false;
            }
        }
    }

    match park_ring3_interrupt_stop(frame, rip, rflags, Ring3TrapKind::TimerIrq, false) {
        PtraceTrapOutcome::Fatal(p, code) => {
            crate::process::terminate_pending_exit_and_halt(p, code);
        }
        PtraceTrapOutcome::ResumedWithHandler => {
            let mut fpu_state = if let Some(proc_arc) = get_process(pid) {
                let proc = proc_arc.lock();
                if proc.fpu_used {
                    proc.context.fx.data
                } else {
                    let mut buf = [0u8; crate::fpu::FPU_STATE_SIZE];
                    buf[..FPREGS_BYTES].copy_from_slice(&read_tracee_fpregs(&proc));
                    buf
                }
            } else {
                [0u8; crate::fpu::FPU_STATE_SIZE]
            };
            crate::signal_frame::sanitize_fxsave_for_export(&mut fpu_state);
            match crate::syscall::deliver_ptrace_handler_on_exception_return(
                pid as u64, *rip, frame.rsp, *rflags, frame.rax, frame.rbx, frame.rcx, frame.rdx,
                frame.rsi, frame.rdi, frame.rbp, frame.r8, frame.r9, frame.r10, frame.r11,
                frame.r12, frame.r13, frame.r14, frame.r15, &fpu_state, None,
            ) {
                crate::syscall::ExceptionSignalOutcome::Redirected(redir) => {
                    frame.rax = 0;
                    frame.rdi = redir.rdi;
                    frame.rsi = redir.rsi;
                    frame.rdx = redir.rdx;
                    frame.rsp = redir.handler_rsp;
                    *rip = redir.handler_rip;
                    *rflags = redir.new_rflags;
                }
                crate::syscall::ExceptionSignalOutcome::Fatal(code) => {
                    crate::process::terminate_group_self_and_halt(pid, code);
                }
                crate::syscall::ExceptionSignalOutcome::NotDeliverable => {}
            }
        }
        PtraceTrapOutcome::Resumed | PtraceTrapOutcome::NotHandled => {}
    }

    // Final pending_kill guard before returning into `switch_to_user`'s IRETQ.
    let post_fatal = get_process(pid).and_then(|proc_arc| {
        let proc = proc_arc.lock();
        if proc.pending_kill.load(Ordering::Acquire) {
            let code = proc.pending_exit_code.load(Ordering::Acquire);
            Some(if code != 0 { code } else { 128 + 9 })
        } else {
            None
        }
    });
    if let Some(code) = post_fatal {
        crate::process::terminate_pending_exit_and_halt(pid, code);
    }
}

/// Pure helper computing the Linux `PTRACE_EVENT_EXIT` wait status encoded for
/// `PTRACE_GETEVENTMSG`.
#[inline]
pub(crate) fn encode_ptrace_exit_eventmsg(exit_code: i32, term_sig: u8, core_dumped: bool) -> u64 {
    if term_sig != 0 {
        ((term_sig as u64) & 0x7f) | if core_dumped { 0x80 } else { 0 }
    } else {
        ((exit_code as u64) & 0xff) << 8
    }
}

/// Deliver `PTRACE_EVENT_EXIT` before `terminate_process(pid, exit_code)` runs
/// inside `terminate_self_and_halt`.
///
/// Runs with interrupts enabled in task context, drops all `Arc<Process>`
/// handles before parking, and works even on Ring-3 exception deaths where no
/// `SyscallFrame` is bound on the kernel stack.
pub(crate) fn maybe_deliver_ptrace_exit_event(pid: ProcessId, exit_code: i32) {
    if crate::process::active_ptrace_count() == 0 {
        return;
    }
    if current_pid() != Some(pid) {
        return;
    }

    // Phase 1: fast eligibility check + credential UID snapshot outside PCB lock if needed.
    let (eligible, initial_ruid, creds_fallback) = {
        let Some(proc_arc) = get_process(pid) else {
            return;
        };
        let proc = proc_arc.lock();
        if proc.tracer_pid.is_none()
            || (proc.ptrace_options as u64 & PTRACE_O_TRACEEXIT) == 0
            || (proc.ptrace_event_flags & crate::process::PTRACE_FLAG_EXIT_EVENT_DONE) != 0
            || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
            || proc.exec_handoff.is_some()
        {
            (false, 0u32, None)
        } else {
            let creds_arc = proc.shared_credentials();
            let maybe_ruid = creds_arc.try_read().map(|c| c.uid);
            match maybe_ruid {
                Some(u) => (true, u, None),
                None => (true, 0u32, Some(creds_arc)),
            }
        }
    };
    if !eligible {
        return;
    }
    let ruid = match creds_fallback {
        Some(creds_arc) => creds_arc.begin_authorization().read().uid,
        None => initial_ruid,
    };

    // Phase 2: commit `PTRACE_EVENT_EXIT` stop atomically under PCB lock, then
    // drop `Arc<Process>` before notifying tracer and parking.
    let committed = {
        let Some(proc_arc) = get_process(pid) else {
            return;
        };
        let mut proc = proc_arc.lock();
        let Some(tpid) = proc.tracer_pid else {
            return;
        };
        if (proc.ptrace_options as u64 & PTRACE_O_TRACEEXIT) == 0
            || (proc.ptrace_event_flags & crate::process::PTRACE_FLAG_EXIT_EVENT_DONE) != 0
            || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
            || proc.exec_handoff.is_some()
        {
            return;
        }
        proc.ptrace_event_flags |= crate::process::PTRACE_FLAG_EXIT_EVENT_DONE;
        let (frame_ptr, owner) = current_syscall_frame_binding();
        if is_valid_frame_binding(frame_ptr, owner, pid) {
            proc.saved_frame_ptr = frame_ptr;
            proc.saved_frame_owner = owner;
        } else {
            proc.saved_frame_ptr = 0;
            proc.saved_frame_owner = 0;
        }
        if !crate::process::try_mark_ptrace_stopped_for_exit_locked(&mut proc) {
            return;
        }
        let (saved_term_sig, saved_core_dumped) = (proc.term_sig, proc.core_dumped);
        let (mut term_sig, mut core_dumped) = (saved_term_sig, saved_core_dumped);
        if term_sig == 0 {
            let (grp_sig, grp_dumped) = proc.thread_group.coredump_outcome();
            if grp_sig != 0 {
                term_sig = grp_sig as u8;
                core_dumped = grp_dumped;
            }
        }
        let eventmsg = encode_ptrace_exit_eventmsg(exit_code, term_sig, core_dumped);
        let self_ns_pid =
            crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain).unwrap_or(proc.pid);
        proc.ptrace_irq_rip_rflags.clear_irq_only();
        proc.ptrace_in_signal_stop = false;
        proc.ptrace_in_group_stop = false;
        proc.ptrace_listening = false;
        proc.ptrace_stop_sig = Signal::SIGTRAP.as_u8();
        proc.ptrace_stop_event_code = PTRACE_EVENT_EXIT;
        proc.ptrace_eventmsg = eventmsg;
        proc.ptrace_stop_pending = true;
        proc.ptrace_stop_seq = proc.ptrace_stop_seq.wrapping_add(1);
        proc.ptrace_siginfo = make_ptrace_siginfo_with_code(
            Signal::SIGTRAP.as_u8(),
            ((PTRACE_EVENT_EXIT as i32) << 8) | (Signal::SIGTRAP.as_u8() as i32),
            self_ns_pid,
            ruid,
        );
        proc.ptrace_siginfo_valid = true;
        proc.ptrace_siginfo_uid_pending = false;
        (tpid, proc.generation, saved_term_sig, saved_core_dumped)
    };
    let (tracer_pid, generation, saved_term_sig, saved_core_dumped) = committed;
    notify_tracer_of_ptrace_event(tracer_pid, pid, Signal::SIGTRAP.as_u8(), PTRACE_EVENT_EXIT);
    let _ = crate::process::wait_for_ptrace_resume(pid, generation);
    // Preserve the already-committed exit status (`term_sig`/`core_dumped`)
    // even if `SIGKILL`/`PTRACE_KILL`/`PTRACE_O_EXITKILL` woke the tracee
    // while parked in `PTRACE_EVENT_EXIT` (preventing spurious `SIGKILL` or
    // impossible `SIGKILL | WCOREDUMP` status overwrites, while leaving
    // `group_fatal` intact for sibling threads).
    if let Some(proc_arc) = get_process(pid) {
        let mut proc = proc_arc.lock();
        proc.term_sig = saved_term_sig;
        proc.core_dumped = saved_core_dumped;
    }
}

/// Roll back a `PTRACE_TRACEME` attachment when the parent exited between
/// reservation and commit. Preserves any outstanding `ptrace_irq_rip_rflags`
/// syscall return overlay as well as any already-approved `ptrace_injected_sig`
/// / `ptrace_injected_siginfo` pending delivery on syscall return (matching
/// successful `PTRACE_TRACEME` and normal tracer-exit detach).
fn rollback_traceme_attachment_locked(p: &mut Process, ppid: ProcessId, parent_gen: u64) -> bool {
    if p.tracer_pid == Some(ppid) && p.tracer_generation == parent_gen {
        p.tracer_pid = None;
        p.tracer_generation = 0;
        p.ptrace_privileged_attach = false;
        p.ptrace_seized = false;
        p.ptrace_options = 0;
        p.ptrace_syscall_stop = false;
        p.ptrace_single_step = false;
        p.ptrace_forced_tf = false;
        p.ptrace_disarm_tf = false;
        p.ptrace_request_stop_sig = 0;
        p.ptrace_stop_event_code = 0;
        p.ptrace_stopped = false;
        p.ptrace_stop_pending = false;
        p.ptrace_stop_sig = 0;
        true
    } else {
        false
    }
}

/// Linux `ptrace(2)` (syscall 101): process tracing and debugging.
pub(super) fn sys_ptrace(request: i64, pid: i32, addr: u64, data: u64) -> SyscallResult {
    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let caller_arc = get_process(caller_pid).ok_or(SyscallError::ESRCH)?;

    // ------------------------------------------------------------------------
    // 1. PTRACE_TRACEME: mark caller as traced by its natural parent.
    // ------------------------------------------------------------------------
    if request == PTRACE_TRACEME {
        let (own_ppid, self_tgid, self_ctx, self_user_ns, self_cap_perm, self_domain) = {
            let p = caller_arc.lock();
            if p.tracer_pid.is_some() {
                return Err(SyscallError::EPERM);
            }
            let creds_arc = p.shared_credentials();
            let creds = creds_arc.try_read().ok_or(SyscallError::EAGAIN)?;
            let user_ns = Arc::clone(&p.user_ns);
            let cap_perm = creds.cap_permitted;
            drop(creds);
            (
                p.ppid,
                p.tgid,
                lsm_process_ctx_from(&p)?,
                user_ns,
                cap_perm,
                p.landlock_domain.clone(),
            )
        };
        // Non-leader CLONE_THREAD tasks record `ppid == 0` and inherit their
        // real parent from the thread-group leader (matching `sys_getppid`).
        let ppid = if self_tgid != caller_pid {
            get_process(self_tgid).map_or(own_ppid, |leader| leader.lock().ppid)
        } else {
            own_ppid
        };
        if ppid == 0 || ppid == caller_pid || ppid == self_tgid {
            return Err(SyscallError::EPERM);
        }
        let parent_arc = get_process(ppid).ok_or(SyscallError::EPERM)?;
        let (parent_gen, parent_ctx, _privileged_attach) = {
            let parent = parent_arc.lock();
            if matches!(
                parent.state,
                ProcessState::Zombie | ProcessState::Terminated
            ) {
                return Err(SyscallError::EPERM);
            }
            // TRACEME makes the parent the tracer, including at reservation.
            if !LandlockDomain::is_same_or_ancestor(
                parent.landlock_domain.as_ref(),
                self_domain.as_ref(),
            ) {
                return Err(SyscallError::EPERM);
            }
            let pcreds_arc = parent.shared_credentials();
            let pcreds = pcreds_arc.try_read().ok_or(SyscallError::EAGAIN)?;
            let same_user_ns = Arc::ptr_eq(&parent.user_ns, &self_user_ns);
            let ns_ok = same_user_ns
                || crate::signal::user_namespace_is_strict_ancestor(&parent.user_ns, &self_user_ns);
            let ns_has_cap = ns_ok && ((pcreds.cap_effective & CAP_SYS_PTRACE_BIT) != 0);
            let p_cap_perm = pcreds.cap_permitted;
            drop(pcreds);
            let (dac_ok, privileged) =
                ptrace_traceme_permits(ns_has_cap, ns_ok, same_user_ns, p_cap_perm, self_cap_perm);
            if !dac_ok {
                return Err(SyscallError::EPERM);
            }
            (
                parent.generation,
                lsm_process_ctx_from(&parent)?,
                privileged,
            )
        };

        // Mandatory LSM ptrace attach mediation outside all PCB locks.
        lsm::hook_ptrace(&parent_ctx, &self_ctx, lsm::ptrace_op::ATTACH)
            .map_err(lsm_error_to_syscall)?;

        // Re-verify parent liveness and capabilities before commit (TOCTOU guard),
        // reserve `ptrace_attached_count` while holding the parent's PCB lock so
        // any concurrent parent exit observes `had_ptrace_attachments = true`,
        // and capture the live parent authorization snapshot to re-validate
        // against the tracee's live credentials and user namespace at commit.
        let (parent_user_ns_final, p_cap_eff_final, p_cap_perm_final) = {
            let mut parent = parent_arc.lock();
            if parent.generation != parent_gen
                || parent.teardown_done.load(Ordering::Acquire)
                || matches!(
                    parent.state,
                    ProcessState::Zombie | ProcessState::Terminated
                )
            {
                return Err(SyscallError::EPERM);
            }
            // TRACEME makes the parent the tracer, including at reservation.
            if !LandlockDomain::is_same_or_ancestor(
                parent.landlock_domain.as_ref(),
                self_domain.as_ref(),
            ) {
                return Err(SyscallError::EPERM);
            }
            let pcreds_arc = parent.shared_credentials();
            let pcreds = pcreds_arc.try_read().ok_or(SyscallError::EAGAIN)?;
            let parent_user_ns = Arc::clone(&parent.user_ns);
            let same_user_ns = Arc::ptr_eq(&parent_user_ns, &self_user_ns);
            let ns_ok = same_user_ns
                || crate::signal::user_namespace_is_strict_ancestor(&parent_user_ns, &self_user_ns);
            let p_cap_eff = pcreds.cap_effective;
            let ns_has_cap = ns_ok && ((p_cap_eff & CAP_SYS_PTRACE_BIT) != 0);
            let p_cap_perm = pcreds.cap_permitted;
            drop(pcreds);
            let (dac_ok2, _priv2) =
                ptrace_traceme_permits(ns_has_cap, ns_ok, same_user_ns, p_cap_perm, self_cap_perm);
            if !dac_ok2 {
                return Err(SyscallError::EPERM);
            }
            // Reserve exit report capacity under the SAME parent PCB lock
            // immediately before incrementing `ptrace_attached_count` so
            // concurrent sibling TRACEME callers cannot race on capacity.
            crate::process::reserve_ptrace_report_slot_locked(&mut parent)?;
            parent.ptrace_attached_count = parent.ptrace_attached_count.saturating_add(1);
            (parent_user_ns, p_cap_eff, p_cap_perm)
        };

        let parent_still_matches = if self_tgid != caller_pid {
            get_process(self_tgid).is_some_and(|leader| leader.lock().ppid == ppid)
        } else {
            true
        };
        let attach_res: Result<(), SyscallError> = if !parent_still_matches {
            Err(SyscallError::EPERM)
        } else {
            let mut p = caller_arc.lock();
            let own_parent_ok = self_tgid != caller_pid || p.ppid == ppid;
            if p.tracer_pid.is_some() || !own_parent_ok {
                Err(SyscallError::EPERM)
            } else {
                // Re-read live tracee credentials and user namespace under the
                // tracee commit lock so a concurrent sibling credential change
                // after the LSM hook cannot bypass `cap_ptrace_traceme`.
                let live_creds_arc = p.shared_credentials();
                let live_check = match live_creds_arc.try_read() {
                    None => Err(SyscallError::EAGAIN),
                    Some(screds) => {
                        let live_user_ns = &p.user_ns;
                        let live_same_ns = Arc::ptr_eq(&parent_user_ns_final, live_user_ns);
                        let live_ns_ok = live_same_ns
                            || crate::signal::user_namespace_is_strict_ancestor(
                                &parent_user_ns_final,
                                live_user_ns,
                            );
                        let live_ns_has_cap =
                            live_ns_ok && ((p_cap_eff_final & CAP_SYS_PTRACE_BIT) != 0);
                        let (dac_live, priv_live) = ptrace_traceme_permits(
                            live_ns_has_cap,
                            live_ns_ok,
                            live_same_ns,
                            p_cap_perm_final,
                            screds.cap_permitted,
                        );
                        if dac_live {
                            Ok(priv_live)
                        } else {
                            Err(SyscallError::EPERM)
                        }
                    }
                };
                match live_check {
                    Ok(priv_live) => {
                        p.tracer_pid = Some(ppid);
                        p.tracer_generation = parent_gen;
                        p.ptrace_privileged_attach = priv_live;
                        p.ptrace_seized = false;
                        p.ptrace_options = 0;
                        p.ptrace_syscall_stop = false;
                        p.ptrace_single_step = false;
                        p.ptrace_forced_tf = false;
                        p.ptrace_disarm_tf = false;
                        p.ptrace_request_stop_sig = 0;
                        p.ptrace_stop_event_code = 0;
                        p.ptrace_in_signal_stop = false;
                        p.ptrace_stopped = false;
                        p.ptrace_stop_pending = false;
                        p.ptrace_stop_sig = 0;
                        // Preserve any in-flight `ptrace_irq_rip_rflags` or detach-injected
                        // signal payload until the tracee finishes consuming them.
                        inc_active_ptrace_count();
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
        };
        if let Err(err) = attach_res {
            let mut parent = parent_arc.lock();
            if parent.generation == parent_gen && !parent.teardown_done.load(Ordering::Acquire) {
                parent.ptrace_attached_count = parent.ptrace_attached_count.saturating_sub(1);
            }
            return Err(err);
        }

        // Post-commit liveness re-check under the parent's PCB lock: totally
        // ordered against `exit_process` on `parent_arc.lock()`.
        // - If the parent is still live here, both `ptrace_attached_count >= 1`
        //   and our `tracer_pid` are already visible before exit can start, so
        //   future parent exit is guaranteed to detach us.
        // - If the parent entered teardown between reservation and commit, its
        //   detach scan may have missed our `tracer_pid`; roll back our own
        //   attachment if still pointing at that dead parent.
        let parent_exited = {
            let parent = parent_arc.lock();
            parent.generation != parent_gen
                || parent.teardown_done.load(Ordering::Acquire)
                || matches!(
                    parent.state,
                    ProcessState::Zombie | ProcessState::Terminated
                )
        };
        if parent_exited {
            let mut p = caller_arc.lock();
            if rollback_traceme_attachment_locked(&mut p, ppid, parent_gen) {
                dec_active_ptrace_count();
            }
        }
        bump_syscall_slow_event_seq();
        return Ok(0);
    }

    // Snapshot caller identity + credentials for all other requests.
    let (
        caller_gen,
        caller_tgid,
        caller_domain,
        caller_pid_ns,
        caller_user_ns,
        caller_ruid,
        caller_rgid,
        caller_cap_effective,
        caller_cap_permitted,
    ) = {
        let p = caller_arc.lock();
        let creds_arc = p.shared_credentials();
        let creds = creds_arc.try_read().ok_or(SyscallError::EAGAIN)?;
        let pid_ns = crate::pid_namespace::owning_namespace(&p.pid_ns_chain)
            .unwrap_or_else(|| Arc::clone(&crate::pid_namespace::ROOT_PID_NAMESPACE));
        let user_ns = Arc::clone(&p.user_ns);
        let ruid = user_ns.map_uid_from_ns(creds.uid);
        let rgid = user_ns.map_gid_from_ns(creds.gid);
        let cap_eff = creds.cap_effective;
        let cap_perm = creds.cap_permitted;
        drop(creds);
        (
            p.generation,
            p.tgid,
            p.landlock_domain.clone(),
            pid_ns,
            user_ns,
            ruid,
            rgid,
            cap_eff,
            cap_perm,
        )
    };
    let caller_has_admin = current_has_cap_rights(cap::CapRights::ADMIN);

    if pid <= 0 {
        return Err(SyscallError::ESRCH);
    }
    let target_global_pid =
        crate::pid_namespace::resolve_pid_in_namespace(&caller_pid_ns, pid as ProcessId)
            .ok_or(SyscallError::ESRCH)?;
    let target_arc = get_process(target_global_pid).ok_or(SyscallError::ESRCH)?;

    // ------------------------------------------------------------------------
    // 2. PTRACE_ATTACH / PTRACE_SEIZE: authenticate, LSM-mediate, attach.
    // ------------------------------------------------------------------------
    if request == PTRACE_ATTACH || request == PTRACE_SEIZE {
        let is_seize = request == PTRACE_SEIZE;
        if is_seize && (addr != 0 || (data & !PTRACE_O_MASK) != 0) {
            return Err(SyscallError::EIO);
        }
        if target_global_pid == caller_pid || target_global_pid == 1 {
            return Err(SyscallError::EPERM);
        }

        let has_cap_sys_ptrace =
            (caller_cap_effective & CAP_SYS_PTRACE_BIT) != 0 || caller_has_admin;

        let capture_auth =
            |t: &Process,
             cur_caller_has_ptrace: bool,
             cur_caller_ruid: Option<u32>,
             cur_caller_rgid: Option<u32>,
             cur_caller_cap_perm: u64,
             cur_caller_user_ns: &Arc<crate::user_namespace::UserNamespace>|
             -> Result<(lsm::ProcessCtx, PtraceTargetAuth, bool), SyscallError> {
                if t.teardown_claimed.load(Ordering::Acquire)
                    || t.procfs_unpublished
                    || matches!(
                        t.state,
                        ProcessState::Provisioning
                            | ProcessState::Zombie
                            | ProcessState::Terminated
                    )
                {
                    return Err(SyscallError::ESRCH);
                }
                if t.exec_in_progress {
                    // Serialize ptrace attach with an in-flight execve so set-ID
                    // credential computation cannot race with tracer attachment.
                    return Err(SyscallError::EAGAIN);
                }
                if !LandlockDomain::is_same_or_ancestor(
                    caller_domain.as_ref(),
                    t.landlock_domain.as_ref(),
                ) {
                    return Err(SyscallError::EPERM);
                }
                if t.tgid == caller_tgid || t.memory_space == 0 || t.tracer_pid.is_some() {
                    return Err(SyscallError::EPERM);
                }
                let (uid, euid, suid, gid, egid, sgid, cap_permitted) = {
                    let tc_arc = t.shared_credentials();
                    let c = tc_arc.try_read().ok_or(SyscallError::EAGAIN)?;
                    (
                        c.uid,
                        c.euid,
                        c.suid,
                        c.gid,
                        c.egid,
                        c.sgid,
                        c.cap_permitted,
                    )
                };
                let target_ctx = lsm_process_ctx_from(t)?;
                let mm_ptr = Arc::as_ptr(&t.mm) as usize;
                let (mm_dumpable, mm_user_ns, mm_exec_gen) = {
                    let mm = t.mm.lock();
                    (mm.dumpable, Arc::clone(&mm.user_ns), mm.mm_exec_gen)
                };
                let same_user_ns = Arc::ptr_eq(cur_caller_user_ns, &t.user_ns)
                    && Arc::ptr_eq(cur_caller_user_ns, &mm_user_ns);
                let ns_ok = (Arc::ptr_eq(cur_caller_user_ns, &t.user_ns)
                    || crate::signal::user_namespace_is_strict_ancestor(
                        cur_caller_user_ns,
                        &t.user_ns,
                    ))
                    && (Arc::ptr_eq(cur_caller_user_ns, &mm_user_ns)
                        || crate::signal::user_namespace_is_strict_ancestor(
                            cur_caller_user_ns,
                            &mm_user_ns,
                        ));
                let (dac_ok, privileged_override) = ptrace_dac_permits(
                    cur_caller_has_ptrace,
                    ns_ok,
                    same_user_ns,
                    mm_dumpable,
                    cur_caller_ruid,
                    cur_caller_rgid,
                    cur_caller_cap_perm,
                    t.user_ns.map_uid_from_ns(uid),
                    t.user_ns.map_uid_from_ns(euid),
                    t.user_ns.map_uid_from_ns(suid),
                    t.user_ns.map_gid_from_ns(gid),
                    t.user_ns.map_gid_from_ns(egid),
                    t.user_ns.map_gid_from_ns(sgid),
                    cap_permitted,
                );
                Ok((
                    target_ctx,
                    PtraceTargetAuth {
                        uid,
                        euid,
                        suid,
                        gid,
                        egid,
                        sgid,
                        cap_permitted,
                        user_ns: Arc::clone(&t.user_ns),
                        mm_ptr,
                        mm_exec_gen,
                        mm_dumpable,
                        mm_user_ns,
                        privileged_override,
                    },
                    dac_ok,
                ))
            };

        // Phase 1: DAC & subject snapshot.
        let (target_ctx1, snap1, dac1) = {
            let t = target_arc.lock();
            capture_auth(
                &t,
                has_cap_sys_ptrace,
                caller_ruid,
                caller_rgid,
                caller_cap_permitted,
                &caller_user_ns,
            )?
        };
        if !dac1 {
            return Err(SyscallError::EPERM);
        }

        // Mandatory LSM ptrace attach mediation outside all PCB locks.
        let tracer_ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
        lsm::hook_ptrace(&tracer_ctx, &target_ctx1, lsm::ptrace_op::ATTACH)
            .map_err(lsm_error_to_syscall)?;

        // Re-snapshot caller's FULL coherent credential tuple (uid/gid/caps/user_ns),
        // pre-reserve one exit-report slot per outstanding attachment plus this
        // new attach, and reserve `ptrace_attached_count` BEFORE Phase-2 commit.
        let (caller_ruid2, caller_rgid2, caller_cap_eff2, caller_cap_perm2, caller_user_ns2) = {
            let mut p = caller_arc.lock();
            if p.teardown_done.load(Ordering::Acquire)
                || matches!(p.state, ProcessState::Zombie | ProcessState::Terminated)
            {
                return Err(SyscallError::ESRCH);
            }
            crate::process::reserve_ptrace_report_slot_locked(&mut p)?;
            let creds_arc = p.shared_credentials();
            let creds = creds_arc.try_read().ok_or(SyscallError::EAGAIN)?;
            let snap = (
                p.user_ns.map_uid_from_ns(creds.uid),
                p.user_ns.map_gid_from_ns(creds.gid),
                creds.cap_effective,
                creds.cap_permitted,
                Arc::clone(&p.user_ns),
            );
            drop(creds);
            p.ptrace_attached_count = p.ptrace_attached_count.saturating_add(1);
            snap
        };
        let has_cap_sys_ptrace2 = (caller_cap_eff2 & CAP_SYS_PTRACE_BIT) != 0 || caller_has_admin;

        // Phase 2: TOCTOU re-verification & atomic attach commit.
        enum AttachStopAction {
            None,
            KickTraceeOnly,
        }
        let stop_action_res: Result<AttachStopAction, SyscallError> = (|| {
            let mut t = target_arc.lock();
            let (target_ctx2, snap2, dac2) = capture_auth(
                &t,
                has_cap_sys_ptrace2,
                caller_ruid2,
                caller_rgid2,
                caller_cap_perm2,
                &caller_user_ns2,
            )?;
            if !dac2
                || snap2.uid != snap1.uid
                || snap2.euid != snap1.euid
                || snap2.suid != snap1.suid
                || snap2.gid != snap1.gid
                || snap2.egid != snap1.egid
                || snap2.sgid != snap1.sgid
                || snap2.cap_permitted != snap1.cap_permitted
                || snap2.mm_ptr != snap1.mm_ptr
                || snap2.mm_exec_gen != snap1.mm_exec_gen
                || snap2.mm_dumpable != snap1.mm_dumpable
                || !Arc::ptr_eq(&snap2.user_ns, &snap1.user_ns)
                || !Arc::ptr_eq(&snap2.mm_user_ns, &snap1.mm_user_ns)
                || target_ctx2.uid != target_ctx1.uid
                || target_ctx2.euid != target_ctx1.euid
                || target_ctx2.gid != target_ctx1.gid
                || target_ctx2.egid != target_ctx1.egid
            {
                return Err(SyscallError::EPERM);
            }
            t.tracer_pid = Some(caller_pid);
            t.tracer_generation = caller_gen;
            t.ptrace_privileged_attach = snap2.privileged_override;
            t.ptrace_seized = is_seize;
            t.ptrace_options = if is_seize { data as u32 } else { 0 };
            t.ptrace_syscall_stop = false;
            t.ptrace_single_step = false;
            t.ptrace_forced_tf = false;
            t.ptrace_disarm_tf = false;
            t.ptrace_stop_event_code = 0;
            // Preserve any pending `ptrace_irq_rip_rflags` or detach-approved
            // signal payload from a prior tracer until the tracee consumes them.
            inc_active_ptrace_count();
            if !is_seize {
                let sender_ns_pid = translate_pid_for_tracee_ns(&t.pid_ns_chain, caller_tgid);
                let sender_ns_uid = caller_ruid
                    .and_then(|kuid| t.user_ns.map_uid_to_ns(kuid))
                    .unwrap_or(65534);
                let si = make_ptrace_siginfo(Signal::SIGSTOP.as_u8(), sender_ns_pid, sender_ns_uid);
                t.ptrace_siginfo = si;
                t.ptrace_siginfo_valid = true;
                t.ptrace_siginfo_uid_pending = false;
                // Always request a per-thread tracee-side ptrace stop so the
                // tracee captures its exact current user registers. Wake both
                // Blocked AND job-control Stopped tasks so a task parked in
                // `wait_for_job_control_resume` immediately acknowledges the
                // debugger while keeping its `t.stopped` flag intact.
                t.ptrace_stopped = false;
                t.ptrace_request_stop_sig = Signal::SIGSTOP.as_u8();
                t.ptrace_stop_pending = false;
                if matches!(t.state, ProcessState::Blocked | ProcessState::Stopped) {
                    t.enter_ready_at(crate::get_ticks());
                } else if t.state == ProcessState::Ready && !t.on_cpu.load(Ordering::Acquire) {
                    crate::process::note_publication(t.pid);
                }
                Ok(AttachStopAction::KickTraceeOnly)
            } else if t.stopped {
                // Linux `ptrace_attach(PTRACE_SEIZE)` on a tracee already parked
                // in job-control stop: immediately queue `PTRACE_EVENT_STOP`
                // (`status >> 16 == 128`, `WSTOPSIG == group_stop_sig`) and wake
                // the stopped task so `wait_for_job_control_resume` delivers the
                // seized group-stop notification (#469).
                let stop_sig = if t.ptrace_group_stop_sig != 0 {
                    t.ptrace_group_stop_sig
                } else {
                    t.thread_group
                        .peek_stop_event()
                        .unwrap_or(Signal::SIGSTOP.as_u8())
                };
                t.ptrace_group_stop_sig = stop_sig;
                let self_ns_tid =
                    crate::pid_namespace::pid_in_owning_namespace(&t.pid_ns_chain).unwrap_or(t.pid);
                t.ptrace_stopped = false;
                t.ptrace_stop_pending = false;
                t.ptrace_request_stop_sig = stop_sig;
                t.ptrace_stop_event_code = PTRACE_EVENT_STOP;
                t.ptrace_in_group_stop = true;
                t.ptrace_listening = false;
                t.ptrace_siginfo = make_ptrace_siginfo_with_code(
                    stop_sig,
                    ((PTRACE_EVENT_STOP as i32) << 8) | (stop_sig as i32),
                    self_ns_tid,
                    65534,
                );
                t.ptrace_siginfo_valid = true;
                t.ptrace_siginfo_uid_pending = true;
                t.ptrace_eventmsg = 0;
                if matches!(t.state, ProcessState::Blocked | ProcessState::Stopped) {
                    t.enter_ready_at(crate::get_ticks());
                }
                Ok(AttachStopAction::KickTraceeOnly)
            } else {
                t.ptrace_stopped = false;
                t.ptrace_request_stop_sig = 0;
                Ok(AttachStopAction::None)
            }
        })();
        let stop_action = match stop_action_res {
            Ok(action) => action,
            Err(err) => {
                let mut caller = caller_arc.lock();
                if !caller.teardown_done.load(Ordering::Acquire) {
                    caller.ptrace_attached_count = caller.ptrace_attached_count.saturating_sub(1);
                }
                return Err(err);
            }
        };
        bump_syscall_slow_event_seq();
        match stop_action {
            AttachStopAction::None => {}
            AttachStopAction::KickTraceeOnly => {
                let _ = crate::signal::kernel_kick_published();
                let _ = crate::wait_kick::kick_broadcast();
            }
        }
        return Ok(0);
    }

    // ------------------------------------------------------------------------
    // 3. Post-attach operations on an owned tracee.
    // ------------------------------------------------------------------------
    match request {
        PTRACE_INTERRUPT => {
            let needs_kick = {
                let mut t = target_arc.lock();
                if t.tracer_pid != Some(caller_pid)
                    || t.tracer_generation != caller_gen
                    || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                {
                    return Err(SyscallError::ESRCH);
                }
                if !t.ptrace_seized {
                    return Err(SyscallError::EIO);
                }
                // Linux ptrace(2): if the tracee is already in a published
                // ptrace stop (signal-delivery, syscall, exec, etc.), preserve
                // its current stop state and record a separate pending interrupt
                // so a follow-up `PTRACE_EVENT_STOP` is delivered on resume.
                if t.ptrace_stopped {
                    t.ptrace_interrupt_pending = true;
                    false
                } else {
                    if t.ptrace_request_stop_sig == 0 {
                        let stop_sig = if t.stopped && t.ptrace_group_stop_sig != 0 {
                            t.ptrace_group_stop_sig
                        } else {
                            Signal::SIGTRAP.as_u8()
                        };
                        // Linux `do_jobctl_trap`: synthetic `PTRACE_EVENT_STOP`
                        // identifies the tracee itself (its virtual TID and live
                        // real UID resolved when the tracee publishes the stop).
                        let self_ns_tid =
                            crate::pid_namespace::pid_in_owning_namespace(&t.pid_ns_chain)
                                .unwrap_or(t.pid);
                        t.ptrace_siginfo = make_ptrace_siginfo_with_code(
                            stop_sig,
                            ((PTRACE_EVENT_STOP as i32) << 8) | (stop_sig as i32),
                            self_ns_tid,
                            65534,
                        );
                        t.ptrace_siginfo_valid = true;
                        t.ptrace_siginfo_uid_pending = true;
                        t.ptrace_eventmsg = 0;
                        t.ptrace_request_stop_sig = stop_sig;
                        t.ptrace_stop_event_code = PTRACE_EVENT_STOP;
                    }
                    t.ptrace_listening = false;
                    if t.stopped {
                        t.ptrace_in_group_stop = true;
                    }
                    // Wake Blocked AND job-control Stopped tasks so a task parked
                    // in `wait_for_job_control_resume` acknowledges the interrupt
                    // while preserving `t.stopped`.
                    if matches!(t.state, ProcessState::Blocked | ProcessState::Stopped) {
                        t.enter_ready_at(crate::get_ticks());
                    } else if t.state == ProcessState::Ready && !t.on_cpu.load(Ordering::Acquire) {
                        crate::process::note_publication(t.pid);
                    }
                    true
                }
            };
            if needs_kick {
                bump_syscall_slow_event_seq();
                let _ = crate::signal::kernel_kick_published();
                let _ = crate::wait_kick::kick_broadcast();
            }
            Ok(0)
        }

        PTRACE_LISTEN => {
            let needs_kick = {
                let mut t = target_arc.lock();
                if t.tracer_pid != Some(caller_pid)
                    || t.tracer_generation != caller_gen
                    || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                    || !t.ptrace_stopped
                {
                    return Err(SyscallError::ESRCH);
                }
                if !t.ptrace_seized || t.ptrace_stop_event_code != PTRACE_EVENT_STOP {
                    return Err(SyscallError::EIO);
                }
                let was_group_stop = t.ptrace_in_group_stop;
                let had_pending_interrupt = core::mem::take(&mut t.ptrace_interrupt_pending);
                let immediate_followup = had_pending_interrupt || (was_group_stop && !t.stopped);
                t.ptrace_stop_pending = false;
                t.ptrace_stop_sig = 0;
                t.ptrace_stop_event_code = 0;
                t.ptrace_eventmsg = 0;
                t.ptrace_request_stop_sig = 0;
                t.ptrace_syscall_stop = false;
                // Disarm any kernel-introduced `RFLAGS.TF` in the saved frame
                // before leaving the stop (e.g. when a pending `PTRACE_INTERRUPT`
                // re-stopped the tracee right after `PTRACE_SINGLESTEP`), while
                // preserving pre-existing user/`PTRACE_SETREGS` `TF`.
                let _ = set_tracee_single_step(&mut t, false);
                t.ptrace_in_group_stop = false;
                t.ptrace_in_signal_stop = false;
                t.ptrace_stopped = false;
                t.ptrace_siginfo_valid = false;
                t.ptrace_siginfo_uid_pending = false;
                if !immediate_followup {
                    // Remain stopped in `wait_for_job_control_resume` or
                    // `wait_for_ptrace_resume` until `SIGCONT` or
                    // `PTRACE_INTERRUPT` triggers the next `PTRACE_EVENT_STOP`.
                    t.ptrace_listening = true;
                    false
                } else {
                    // Either `SIGCONT` already cleared `t.stopped` while we
                    // were parked in a group-stop, or a pending `PTRACE_INTERRUPT`
                    // arrived while stopped: queue the follow-up `PTRACE_EVENT_STOP`
                    // and wake the tracee so the tracer is notified.
                    let stop_sig = if t.stopped && t.ptrace_group_stop_sig != 0 {
                        t.ptrace_group_stop_sig
                    } else {
                        Signal::SIGTRAP.as_u8()
                    };
                    let self_ns_tid =
                        crate::pid_namespace::pid_in_owning_namespace(&t.pid_ns_chain)
                            .unwrap_or(t.pid);
                    t.ptrace_siginfo = make_ptrace_siginfo_with_code(
                        stop_sig,
                        ((PTRACE_EVENT_STOP as i32) << 8) | (stop_sig as i32),
                        self_ns_tid,
                        65534,
                    );
                    t.ptrace_siginfo_valid = true;
                    t.ptrace_siginfo_uid_pending = true;
                    t.ptrace_request_stop_sig = stop_sig;
                    t.ptrace_stop_event_code = PTRACE_EVENT_STOP;
                    t.ptrace_listening = false;
                    if t.stopped {
                        t.ptrace_in_group_stop = true;
                    }
                    if matches!(t.state, ProcessState::Blocked | ProcessState::Stopped) {
                        t.enter_ready_at(crate::get_ticks());
                    } else if t.state == ProcessState::Ready && !t.on_cpu.load(Ordering::Acquire) {
                        crate::process::note_publication(t.pid);
                    }
                    true
                }
            };
            if needs_kick {
                bump_syscall_slow_event_seq();
                let _ = crate::signal::kernel_kick_published();
            }
            Ok(0)
        }

        PTRACE_SETOPTIONS => {
            // Check tracer ownership & stopped state BEFORE validating `data`
            // so `ESRCH` takes precedence over `EINVAL` (matching Linux `ptrace_check_attach`).
            let mut t = target_arc.lock();
            if t.tracer_pid != Some(caller_pid)
                || t.tracer_generation != caller_gen
                || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                || !t.ptrace_stopped
            {
                return Err(SyscallError::ESRCH);
            }
            if (data & !PTRACE_O_MASK) != 0 {
                return Err(SyscallError::EINVAL);
            }
            t.ptrace_options = data as u32;
            Ok(0)
        }

        PTRACE_GETEVENTMSG => {
            validate_user_ptr(data as *const u8, 8)?;
            let msg = {
                let t = target_arc.lock();
                if t.tracer_pid != Some(caller_pid)
                    || t.tracer_generation != caller_gen
                    || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                    || !t.ptrace_stopped
                {
                    return Err(SyscallError::ESRCH);
                }
                t.ptrace_eventmsg
            };
            copy_to_user(data as *mut u8, &msg.to_le_bytes())?;
            Ok(0)
        }

        PTRACE_GETSIGINFO => {
            validate_user_ptr(data as *const u8, 128)?;
            let siginfo = {
                let t = target_arc.lock();
                if t.tracer_pid != Some(caller_pid)
                    || t.tracer_generation != caller_gen
                    || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                    || !t.ptrace_stopped
                {
                    return Err(SyscallError::ESRCH);
                }
                if !t.ptrace_siginfo_valid {
                    return Err(SyscallError::EINVAL);
                }
                t.ptrace_siginfo
            };
            copy_to_user(data as *mut u8, &siginfo)?;
            Ok(0)
        }

        PTRACE_SETSIGINFO => {
            validate_user_ptr(data as *const u8, 128)?;
            let mut siginfo = [0u8; 128];
            crate::usercopy::copy_from_user_safe(&mut siginfo, data as *const u8)
                .map_err(|_| SyscallError::EFAULT)?;
            let mut t = target_arc.lock();
            if t.tracer_pid != Some(caller_pid)
                || t.tracer_generation != caller_gen
                || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                || !t.ptrace_stopped
            {
                return Err(SyscallError::ESRCH);
            }
            if !t.ptrace_siginfo_valid {
                return Err(SyscallError::EINVAL);
            }
            t.ptrace_siginfo = siginfo;
            t.ptrace_siginfo_uid_pending = false;
            Ok(0)
        }

        PTRACE_GETREGS => {
            validate_user_ptr(data as *const u8, USER_REGS_BYTES)?;
            let regs = {
                let t = target_arc.lock();
                if t.tracer_pid != Some(caller_pid)
                    || t.tracer_generation != caller_gen
                    || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                    || !t.ptrace_stopped
                {
                    return Err(SyscallError::ESRCH);
                }
                read_tracee_regs(&t)?
            };
            let wire = regs.to_le_bytes();
            copy_to_user(data as *mut u8, &wire)?;
            Ok(0)
        }

        PTRACE_SETREGS => {
            validate_user_ptr(data as *const u8, USER_REGS_BYTES)?;
            let mut wire = [0u8; USER_REGS_BYTES];
            crate::usercopy::copy_from_user_safe(&mut wire, data as *const u8)
                .map_err(|_| SyscallError::EFAULT)?;
            let regs = UserRegs::from_le_bytes(&wire);
            let mut t = target_arc.lock();
            if t.tracer_pid != Some(caller_pid)
                || t.tracer_generation != caller_gen
                || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                || !t.ptrace_stopped
            {
                return Err(SyscallError::ESRCH);
            }
            write_tracee_regs(&mut t, &regs)?;
            Ok(0)
        }

        PTRACE_GETFPREGS => {
            validate_user_ptr(data as *const u8, FPREGS_BYTES)?;
            let fpregs = {
                let t = target_arc.lock();
                if t.tracer_pid != Some(caller_pid)
                    || t.tracer_generation != caller_gen
                    || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                    || !t.ptrace_stopped
                {
                    return Err(SyscallError::ESRCH);
                }
                read_tracee_fpregs(&t)
            };
            copy_to_user(data as *mut u8, &fpregs)?;
            Ok(0)
        }

        PTRACE_SETFPREGS => {
            validate_user_ptr(data as *const u8, FPREGS_BYTES)?;
            let mut fpregs = [0u8; FPREGS_BYTES];
            crate::usercopy::copy_from_user_safe(&mut fpregs, data as *const u8)
                .map_err(|_| SyscallError::EFAULT)?;
            let mut t = target_arc.lock();
            if t.tracer_pid != Some(caller_pid)
                || t.tracer_generation != caller_gen
                || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                || !t.ptrace_stopped
            {
                return Err(SyscallError::ESRCH);
            }
            write_tracee_fpregs(&mut t, &fpregs);
            Ok(0)
        }

        PTRACE_GETREGSET => {
            // Check tracer ownership & stopped state BEFORE validating `addr` or reading `iov`
            // (matching Linux `ptrace_check_attach` returning `ESRCH` before `EINVAL`/`EFAULT`).
            {
                let t = target_arc.lock();
                if t.tracer_pid != Some(caller_pid)
                    || t.tracer_generation != caller_gen
                    || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                    || !t.ptrace_stopped
                {
                    return Err(SyscallError::ESRCH);
                }
            }
            validate_user_ptr(data as *const u8, 16)?;
            let mut iov_raw = [0u8; 16];
            crate::usercopy::copy_from_user_safe(&mut iov_raw, data as *const u8)
                .map_err(|_| SyscallError::EFAULT)?;
            let iov_base = u64::from_le_bytes(iov_raw[0..8].try_into().unwrap());
            let iov_len = u64::from_le_bytes(iov_raw[8..16].try_into().unwrap()) as usize;

            match addr {
                NT_PRSTATUS => {
                    let regs = {
                        let t = target_arc.lock();
                        if t.tracer_pid != Some(caller_pid)
                            || t.tracer_generation != caller_gen
                            || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                            || !t.ptrace_stopped
                        {
                            return Err(SyscallError::ESRCH);
                        }
                        read_tracee_regs(&t)?
                    };
                    let wire = regs.to_le_bytes();
                    let copy_len = iov_len.min(wire.len());
                    if copy_len > 0 {
                        validate_user_ptr(iov_base as *const u8, copy_len)?;
                        copy_to_user(iov_base as *mut u8, &wire[..copy_len])?;
                    }
                    let new_len = (copy_len as u64).to_le_bytes();
                    copy_to_user((data + 8) as *mut u8, &new_len)?;
                    Ok(0)
                }
                NT_PRFPREG => {
                    let fpregs = {
                        let t = target_arc.lock();
                        if t.tracer_pid != Some(caller_pid)
                            || t.tracer_generation != caller_gen
                            || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                            || !t.ptrace_stopped
                        {
                            return Err(SyscallError::ESRCH);
                        }
                        read_tracee_fpregs(&t)
                    };
                    let copy_len = iov_len.min(fpregs.len());
                    if copy_len > 0 {
                        validate_user_ptr(iov_base as *const u8, copy_len)?;
                        copy_to_user(iov_base as *mut u8, &fpregs[..copy_len])?;
                    }
                    let new_len = (copy_len as u64).to_le_bytes();
                    copy_to_user((data + 8) as *mut u8, &new_len)?;
                    Ok(0)
                }
                NT_X86_XSTATE => {
                    let (xstate, xstate_len) = {
                        let t = target_arc.lock();
                        if t.tracer_pid != Some(caller_pid)
                            || t.tracer_generation != caller_gen
                            || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                            || !t.ptrace_stopped
                        {
                            return Err(SyscallError::ESRCH);
                        }
                        read_tracee_xstate(&t)
                    };
                    let copy_len = iov_len.min(xstate_len);
                    if copy_len > 0 {
                        validate_user_ptr(iov_base as *const u8, copy_len)?;
                        copy_to_user(iov_base as *mut u8, &xstate[..copy_len])?;
                    }
                    let new_len = (copy_len as u64).to_le_bytes();
                    copy_to_user((data + 8) as *mut u8, &new_len)?;
                    Ok(0)
                }
                _ => Err(SyscallError::EINVAL),
            }
        }

        PTRACE_SETREGSET => {
            {
                let t = target_arc.lock();
                if t.tracer_pid != Some(caller_pid)
                    || t.tracer_generation != caller_gen
                    || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                    || !t.ptrace_stopped
                {
                    return Err(SyscallError::ESRCH);
                }
            }
            validate_user_ptr(data as *const u8, 16)?;
            let mut iov_raw = [0u8; 16];
            crate::usercopy::copy_from_user_safe(&mut iov_raw, data as *const u8)
                .map_err(|_| SyscallError::EFAULT)?;
            let iov_base = u64::from_le_bytes(iov_raw[0..8].try_into().unwrap());
            let iov_len = u64::from_le_bytes(iov_raw[8..16].try_into().unwrap()) as usize;

            match addr {
                NT_PRSTATUS => {
                    // Linux `ptrace_regset` requires `iov_len` aligned to regset element size (8).
                    if (iov_len & 7) != 0 {
                        return Err(SyscallError::EINVAL);
                    }
                    let copy_len = iov_len.min(USER_REGS_BYTES);
                    let mut partial = [0u8; USER_REGS_BYTES];
                    if copy_len > 0 {
                        validate_user_ptr(iov_base as *const u8, copy_len)?;
                        crate::usercopy::copy_from_user_safe(
                            &mut partial[..copy_len],
                            iov_base as *const u8,
                        )
                        .map_err(|_| SyscallError::EFAULT)?;
                    }
                    {
                        let mut t = target_arc.lock();
                        if t.tracer_pid != Some(caller_pid)
                            || t.tracer_generation != caller_gen
                            || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                            || !t.ptrace_stopped
                        {
                            return Err(SyscallError::ESRCH);
                        }
                        let mut wire = read_tracee_regs(&t)?.to_le_bytes();
                        wire[..copy_len].copy_from_slice(&partial[..copy_len]);
                        let regs = UserRegs::from_le_bytes(&wire);
                        write_tracee_regs(&mut t, &regs)?;
                    }
                    let new_len = (copy_len as u64).to_le_bytes();
                    copy_to_user((data + 8) as *mut u8, &new_len)?;
                    Ok(0)
                }
                NT_PRFPREG => {
                    let copy_len = iov_len.min(FPREGS_BYTES);
                    let mut partial = [0u8; FPREGS_BYTES];
                    if copy_len > 0 {
                        validate_user_ptr(iov_base as *const u8, copy_len)?;
                        crate::usercopy::copy_from_user_safe(
                            &mut partial[..copy_len],
                            iov_base as *const u8,
                        )
                        .map_err(|_| SyscallError::EFAULT)?;
                    }
                    {
                        let mut t = target_arc.lock();
                        if t.tracer_pid != Some(caller_pid)
                            || t.tracer_generation != caller_gen
                            || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                            || !t.ptrace_stopped
                        {
                            return Err(SyscallError::ESRCH);
                        }
                        let mut fpregs = read_tracee_fpregs(&t);
                        fpregs[..copy_len].copy_from_slice(&partial[..copy_len]);
                        write_tracee_fpregs(&mut t, &fpregs);
                    }
                    let new_len = (copy_len as u64).to_le_bytes();
                    copy_to_user((data + 8) as *mut u8, &new_len)?;
                    Ok(0)
                }
                NT_X86_XSTATE => {
                    let (active_xcr0, xstate_len) = active_ptrace_xcr0_and_len();
                    let copy_len = iov_len.min(xstate_len);
                    // Reject partial XSAVE headers (512 < copy_len < 576): either write legacy
                    // FXSAVE prefix (<= 512) or include the complete 64-byte XSAVE header (>= 576).
                    if copy_len > FPREGS_BYTES && copy_len < XSTATE_MIN_BYTES {
                        return Err(SyscallError::EINVAL);
                    }
                    let mut partial = [0u8; XSTATE_MAX_BYTES];
                    if copy_len > 0 {
                        validate_user_ptr(iov_base as *const u8, copy_len)?;
                        crate::usercopy::copy_from_user_safe(
                            &mut partial[..copy_len],
                            iov_base as *const u8,
                        )
                        .map_err(|_| SyscallError::EFAULT)?;
                    }
                    if copy_len >= XSTATE_MIN_BYTES {
                        // Linux `validate_user_xstate_header`: reject unsupported `xfeatures`,
                        // non-zero `xcomp_bv`, or any non-zero reserved byte in `[520..576)`.
                        let hdr_xfeatures = u64::from_le_bytes(
                            partial[FPREGS_BYTES..FPREGS_BYTES + 8].try_into().unwrap(),
                        );
                        if (hdr_xfeatures & !active_xcr0) != 0
                            || partial[FPREGS_BYTES + 8..XSTATE_MIN_BYTES]
                                .iter()
                                .any(|&b| b != 0)
                        {
                            return Err(SyscallError::EINVAL);
                        }
                    }
                    {
                        let mut t = target_arc.lock();
                        if t.tracer_pid != Some(caller_pid)
                            || t.tracer_generation != caller_gen
                            || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                            || !t.ptrace_stopped
                        {
                            return Err(SyscallError::ESRCH);
                        }
                        write_tracee_xstate(&mut t, &partial[..copy_len], active_xcr0);
                    }
                    let new_len = (copy_len as u64).to_le_bytes();
                    copy_to_user((data + 8) as *mut u8, &new_len)?;
                    Ok(0)
                }
                _ => Err(SyscallError::EINVAL),
            }
        }

        PTRACE_PEEKUSER => {
            if (addr & 0x7) != 0 || addr >= USER_STRUCT_MAX_BYTES {
                return Err(SyscallError::EIO);
            }
            validate_user_ptr(data as *const u8, 8)?;
            let word = {
                let t = target_arc.lock();
                if t.tracer_pid != Some(caller_pid)
                    || t.tracer_generation != caller_gen
                    || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                    || !t.ptrace_stopped
                {
                    return Err(SyscallError::ESRCH);
                }
                if addr >= USER_DEBUGREG_OFFSET && addr < USER_DEBUGREG_END {
                    let dr_idx = ((addr - USER_DEBUGREG_OFFSET) / 8) as usize;
                    peek_tracee_debugreg(&t, dr_idx)?
                } else {
                    let idx = (addr / 8) as usize;
                    if idx < USER_REGS_COUNT {
                        read_tracee_regs(&t)?.words[idx]
                    } else {
                        0
                    }
                }
            };
            copy_to_user(data as *mut u8, &word.to_le_bytes())?;
            Ok(0)
        }

        PTRACE_POKEUSER => {
            if (addr & 0x7) != 0 {
                return Err(SyscallError::EIO);
            }
            let is_gpr = addr < USER_REGS_BYTES as u64;
            let is_debugreg = addr >= USER_DEBUGREG_OFFSET && addr < USER_DEBUGREG_END;
            if !is_gpr && !is_debugreg {
                return Err(SyscallError::EIO);
            }
            let mut t = target_arc.lock();
            if t.tracer_pid != Some(caller_pid)
                || t.tracer_generation != caller_gen
                || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                || !t.ptrace_stopped
            {
                return Err(SyscallError::ESRCH);
            }
            if is_debugreg {
                let dr_idx = ((addr - USER_DEBUGREG_OFFSET) / 8) as usize;
                poke_tracee_debugreg(&mut t, dr_idx, data)?;
            } else {
                let idx = (addr / 8) as usize;
                let mut regs = read_tracee_regs(&t)?;
                regs.words[idx] = data;
                write_tracee_regs(&mut t, &regs)?;
            }
            Ok(0)
        }

        PTRACE_PEEKTEXT | PTRACE_PEEKDATA => {
            validate_user_ptr(data as *const u8, 8)?;
            let caller_has_ptrace =
                (caller_cap_effective & CAP_SYS_PTRACE_BIT) != 0 || caller_has_admin;
            let word = peek_tracee_word(
                &target_arc,
                caller_pid,
                caller_gen,
                caller_has_ptrace,
                &caller_user_ns,
                addr,
            )?;
            copy_to_user(data as *mut u8, &word.to_le_bytes())?;
            Ok(0)
        }

        PTRACE_POKETEXT | PTRACE_POKEDATA => {
            let caller_has_ptrace =
                (caller_cap_effective & CAP_SYS_PTRACE_BIT) != 0 || caller_has_admin;
            poke_tracee_word(
                &target_arc,
                caller_pid,
                caller_gen,
                caller_has_ptrace,
                &caller_user_ns,
                addr,
                data,
            )?;
            Ok(0)
        }

        PTRACE_CONT | PTRACE_SYSCALL | PTRACE_SINGLESTEP | PTRACE_DETACH => {
            if data > 64 {
                return Err(SyscallError::EIO);
            }
            let deliver_sig = if data == 0 {
                None
            } else {
                Some(Signal::from_raw(data as i32).map_err(|_| SyscallError::EIO)?)
            };
            let is_detach = request == PTRACE_DETACH;
            let is_singlestep = request == PTRACE_SINGLESTEP;
            let is_syscall = request == PTRACE_SYSCALL;

            let (needs_kick, fatal_post) = {
                let mut t = target_arc.lock();
                if t.tracer_pid != Some(caller_pid)
                    || t.tracer_generation != caller_gen
                    || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                    || !t.ptrace_stopped
                {
                    return Err(SyscallError::ESRCH);
                }
                let t_pid = t.pid;
                let t_gen = t.generation;
                let is_exit_event_stop = t.ptrace_stop_event_code == PTRACE_EVENT_EXIT;
                // Pre-check that the tracee frame exists before staging any
                // signal substitution so `set_tracee_single_step` cannot fail
                // after a requeue commits. `PTRACE_EVENT_EXIT` stops on exception
                // deaths have no `SyscallFrame` and simply resume into teardown.
                if !is_exit_event_stop
                    && t.ptrace_irq_rip_rflags.is_none()
                    && tracee_saved_frame_mut(&t).is_none()
                {
                    return Err(SyscallError::EIO);
                }
                // Stage any non-SIGKILL signal substitution BEFORE committing the
                // restart (`set_tracee_single_step`, clearing stop flags, or waking
                // the tracee). If the private RT queue cannot accept the new blocked
                // instance or preserve an already-occupied `ptrace_injected_sig`,
                // fail with `EAGAIN` while leaving the stop and earlier payload intact.
                if !is_exit_event_stop {
                    if let Some(sig) = deliver_sig {
                        if sig != Signal::SIGKILL {
                            let edited_signo = i32::from_le_bytes([
                                t.ptrace_siginfo[0],
                                t.ptrace_siginfo[1],
                                t.ptrace_siginfo[2],
                                t.ptrace_siginfo[3],
                            ]);
                            let injected_si = if sig.as_i32() == edited_signo {
                                ptrace_bytes_to_siginfo(sig, &t.ptrace_siginfo)
                            } else {
                                let sender_ns_pid =
                                    translate_pid_for_tracee_ns(&t.pid_ns_chain, caller_tgid);
                                let sender_ns_uid = caller_ruid
                                    .and_then(|kuid| t.user_ns.map_uid_to_ns(kuid))
                                    .unwrap_or(65534);
                                crate::signal::SigInfo {
                                    signo: sig.as_i32(),
                                    errno: 0,
                                    code: crate::signal::SI_USER,
                                    pid: sender_ns_pid as i32,
                                    uid: sender_ns_uid,
                                    value: 0,
                                    addr: 0,
                                }
                            };
                            let new_is_blocked =
                                (t.blocked & !crate::signal::uncatchable_mask()) & sig.bit() != 0;
                            t.drain_ptrace_deferred_signal();
                            if t.ptrace_deferred_sig.is_some() {
                                return Err(SyscallError::EAGAIN);
                            }
                            if new_is_blocked {
                                if !t.requeue_ptrace_blocked_signal(sig, injected_si) {
                                    if let Some(prev_sig) = t.ptrace_injected_sig {
                                        let prev_si =
                                            t.ptrace_injected_siginfo.unwrap_or_else(|| {
                                                crate::signal::SigInfo::default_for(prev_sig)
                                            });
                                        if !t.requeue_ptrace_blocked_signal(prev_sig, prev_si) {
                                            return Err(SyscallError::EAGAIN);
                                        }
                                    }
                                    t.ptrace_injected_sig = Some(sig);
                                    t.ptrace_injected_siginfo = Some(injected_si);
                                }
                            } else {
                                if let Some(prev_sig) = t.ptrace_injected_sig {
                                    let prev_si = t.ptrace_injected_siginfo.unwrap_or_else(|| {
                                        crate::signal::SigInfo::default_for(prev_sig)
                                    });
                                    if !t.requeue_ptrace_blocked_signal(prev_sig, prev_si) {
                                        return Err(SyscallError::EAGAIN);
                                    }
                                }
                                t.ptrace_injected_sig = Some(sig);
                                t.ptrace_injected_siginfo = Some(injected_si);
                            }
                        }
                    } else {
                        t.drain_ptrace_deferred_signal();
                        if let Some(prev_sig) = t.ptrace_injected_sig {
                            // Resuming an unrelated stop with `data == 0`: keep any
                            // previously approved deferred signal intact; if blocked,
                            // opportunistically migrate it into `pending_signals`/`rt_sigqueue`.
                            if (t.blocked & !crate::signal::uncatchable_mask()) & prev_sig.bit()
                                != 0
                            {
                                let prev_si = t.ptrace_injected_siginfo.unwrap_or_else(|| {
                                    crate::signal::SigInfo::default_for(prev_sig)
                                });
                                if t.requeue_ptrace_blocked_signal(prev_sig, prev_si) {
                                    t.consume_ptrace_injected();
                                }
                            }
                        }
                    }
                    set_tracee_single_step(&mut t, is_singlestep)?;
                } else {
                    t.ptrace_single_step = false;
                    t.ptrace_forced_tf = false;
                }
                let had_pending_interrupt = core::mem::take(&mut t.ptrace_interrupt_pending);
                t.ptrace_stop_pending = false;
                t.ptrace_stop_sig = 0;
                t.ptrace_stop_event_code = 0;
                t.ptrace_eventmsg = 0;
                t.ptrace_request_stop_sig = 0;
                t.ptrace_in_group_stop = false;
                t.ptrace_in_signal_stop = false;
                t.ptrace_listening = false;
                t.ptrace_interrupt_pending = false;
                t.ptrace_siginfo_valid = false;
                t.ptrace_siginfo_uid_pending = false;
                let mut fatal = crate::process::FatalExitPost::None;
                if deliver_sig == Some(Signal::SIGKILL) && !is_exit_event_stop {
                    // SIGKILL is process-wide (group-fatal).
                    t.ptrace_injected_sig = None;
                    t.ptrace_injected_siginfo = None;
                    t.ptrace_deferred_sig = None;
                    fatal =
                        crate::process::request_deferred_sigkill_locked(&mut t, crate::get_ticks());
                }
                let mut queued_interrupt = false;
                if is_detach {
                    t.tracer_pid = None;
                    t.tracer_generation = 0;
                    t.ptrace_privileged_attach = false;
                    t.ptrace_options = 0;
                    t.ptrace_seized = false;
                    t.ptrace_syscall_stop = false;
                    t.ptrace_single_step = false;
                    t.ptrace_forced_tf = false;
                    t.ptrace_group_stop_sig = 0;
                    t.debug_regs = None;
                    dec_active_ptrace_count();
                } else {
                    t.ptrace_syscall_stop = is_syscall;
                    if had_pending_interrupt
                        && !is_exit_event_stop
                        && deliver_sig != Some(Signal::SIGKILL)
                    {
                        let stop_sig = if t.stopped && t.ptrace_group_stop_sig != 0 {
                            t.ptrace_group_stop_sig
                        } else {
                            Signal::SIGTRAP.as_u8()
                        };
                        let self_ns_tid =
                            crate::pid_namespace::pid_in_owning_namespace(&t.pid_ns_chain)
                                .unwrap_or(t.pid);
                        t.ptrace_siginfo = make_ptrace_siginfo_with_code(
                            stop_sig,
                            ((PTRACE_EVENT_STOP as i32) << 8) | (stop_sig as i32),
                            self_ns_tid,
                            65534,
                        );
                        t.ptrace_siginfo_valid = true;
                        t.ptrace_siginfo_uid_pending = true;
                        t.ptrace_request_stop_sig = stop_sig;
                        t.ptrace_stop_event_code = PTRACE_EVENT_STOP;
                        if t.stopped {
                            t.ptrace_in_group_stop = true;
                        }
                        queued_interrupt = true;
                    }
                }
                let mut kick = crate::process::resume_ptrace_stop_locked(&mut t, t_pid, t_gen);
                if queued_interrupt {
                    if matches!(t.state, ProcessState::Blocked | ProcessState::Stopped) {
                        t.enter_ready_at(crate::get_ticks());
                        kick = true;
                    } else if t.state == ProcessState::Ready && !t.on_cpu.load(Ordering::Acquire) {
                        crate::process::note_publication(t.pid);
                        kick = true;
                    }
                }
                (kick, fatal)
            };
            if is_detach {
                {
                    let mut caller = caller_arc.lock();
                    caller.ptrace_attached_count = caller.ptrace_attached_count.saturating_sub(1);
                }
                bump_syscall_slow_event_seq();
            }
            if let Some(sig) = deliver_sig {
                if crate::event_fd::has_active_signalfds() {
                    crate::event_fd::notify_signalfds_for_signal(sig);
                }
            }
            let kicked_by_fatal = crate::process::finish_process_exit_request(fatal_post);
            if needs_kick && !kicked_by_fatal {
                let _ = crate::signal::kernel_kick_published();
            }
            Ok(0)
        }

        PTRACE_KILL => {
            let (needs_kick, fatal_post) = {
                let mut t = target_arc.lock();
                if t.tracer_pid != Some(caller_pid)
                    || t.tracer_generation != caller_gen
                    || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                {
                    return Err(SyscallError::ESRCH);
                }
                let t_pid = t.pid;
                let t_gen = t.generation;
                t.ptrace_stop_pending = false;
                t.ptrace_stop_sig = 0;
                t.ptrace_stop_event_code = 0;
                t.ptrace_eventmsg = 0;
                t.ptrace_request_stop_sig = 0;
                t.ptrace_in_group_stop = false;
                t.ptrace_in_signal_stop = false;
                t.ptrace_listening = false;
                t.ptrace_interrupt_pending = false;
                t.ptrace_siginfo_valid = false;
                t.ptrace_siginfo_uid_pending = false;
                t.ptrace_injected_sig = None;
                t.ptrace_injected_siginfo = None;
                t.ptrace_deferred_sig = None;
                let fatal =
                    crate::process::request_deferred_sigkill_locked(&mut t, crate::get_ticks());
                let kick = crate::process::resume_ptrace_stop_locked(&mut t, t_pid, t_gen);
                (kick, fatal)
            };
            let kicked_by_fatal = crate::process::finish_process_exit_request(fatal_post);
            if needs_kick && !kicked_by_fatal {
                let _ = crate::signal::kernel_kick_published();
            }
            Ok(0)
        }

        PTRACE_GET_SYSCALL_INFO => {
            let user_size = addr as usize;
            let (buf, actual_size) = {
                let t = target_arc.lock();
                if t.tracer_pid != Some(caller_pid)
                    || t.tracer_generation != caller_gen
                    || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                    || !t.ptrace_stopped
                {
                    return Err(SyscallError::ESRCH);
                }
                build_ptrace_syscall_info(&t)?
            };
            let copy_len = user_size.min(actual_size);
            if copy_len > 0 {
                copy_to_user(data as *mut u8, &buf[..copy_len])?;
            }
            Ok(actual_size)
        }

        _ => Err(SyscallError::EIO),
    }
}

/// Build the Linux x86-64 `struct ptrace_syscall_info` payload (up to 88 bytes)
/// and its exact `offsetofend` return length (`24` NONE, `80` ENTRY, `33` EXIT,
/// `84` SECCOMP) for `PTRACE_GET_SYSCALL_INFO` (`0x420e`, #469).
fn build_ptrace_syscall_info(
    t: &Process,
) -> Result<([u8; PTRACE_SYSCALL_INFO_MAX_BYTES], usize), SyscallError> {
    let regs = read_tracee_regs(t)?;
    // Linux `ptrace_get_syscall_info`: `ENTRY`/`EXIT` require
    // `si_code == (SIGTRAP | 0x80)` (`PTRACE_O_TRACESYSGOOD`); plain `SIGTRAP`
    // without bit 0x80 reports `PTRACE_SYSCALL_INFO_NONE`.
    let is_syscall_sig = t.ptrace_stop_sig == (Signal::SIGTRAP.as_u8() | 0x80);
    let op = if t.ptrace_stop_event_code == PTRACE_EVENT_SECCOMP {
        PTRACE_SYSCALL_INFO_SECCOMP
    } else if !t.ptrace_in_signal_stop && t.ptrace_stop_event_code == 0 && is_syscall_sig {
        match t.ptrace_eventmsg {
            PTRACE_EVENTMSG_SYSCALL_ENTRY => PTRACE_SYSCALL_INFO_ENTRY,
            PTRACE_EVENTMSG_SYSCALL_EXIT => PTRACE_SYSCALL_INFO_EXIT,
            _ => PTRACE_SYSCALL_INFO_NONE,
        }
    } else {
        PTRACE_SYSCALL_INFO_NONE
    };

    let mut buf = [0u8; PTRACE_SYSCALL_INFO_MAX_BYTES];
    buf[0] = op;
    buf[4..8].copy_from_slice(&PTRACE_AUDIT_ARCH_X86_64.to_le_bytes());
    buf[8..16].copy_from_slice(&regs.words[16].to_le_bytes()); // instruction_pointer (rip)
    buf[16..24].copy_from_slice(&regs.words[19].to_le_bytes()); // stack_pointer (rsp)

    let actual_size = match op {
        PTRACE_SYSCALL_INFO_ENTRY => {
            buf[24..32].copy_from_slice(&regs.words[15].to_le_bytes()); // orig_rax (nr)
            let args = [
                regs.words[14], // rdi
                regs.words[13], // rsi
                regs.words[12], // rdx
                regs.words[7],  // r10
                regs.words[9],  // r8
                regs.words[8],  // r9
            ];
            for (idx, arg) in args.iter().enumerate() {
                let off = 32 + idx * 8;
                buf[off..off + 8].copy_from_slice(&arg.to_le_bytes());
            }
            PTRACE_SYSCALL_INFO_ENTRY_BYTES
        }
        PTRACE_SYSCALL_INFO_EXIT => {
            let rval = regs.words[10] as i64; // rax
            let is_error = u8::from((-4095..0).contains(&rval));
            buf[24..32].copy_from_slice(&rval.to_le_bytes());
            buf[32] = is_error;
            PTRACE_SYSCALL_INFO_EXIT_BYTES
        }
        PTRACE_SYSCALL_INFO_SECCOMP => {
            buf[24..32].copy_from_slice(&regs.words[15].to_le_bytes());
            let args = [
                regs.words[14],
                regs.words[13],
                regs.words[12],
                regs.words[7],
                regs.words[9],
                regs.words[8],
            ];
            for (idx, arg) in args.iter().enumerate() {
                let off = 32 + idx * 8;
                buf[off..off + 8].copy_from_slice(&arg.to_le_bytes());
            }
            let ret_data = (t.ptrace_eventmsg as u32).to_le_bytes();
            buf[80..84].copy_from_slice(&ret_data);
            PTRACE_SYSCALL_INFO_SECCOMP_BYTES
        }
        _ => PTRACE_SYSCALL_INFO_NONE_BYTES,
    };
    Ok((buf, actual_size))
}

// ============================================================================
// process_vm_readv(310) / process_vm_writev(311)
// ============================================================================

/// Maximum `iovec` entries accepted by Linux `process_vm_readv`/`writev` (`UIO_MAXIOV`).
const PROCESS_VM_IOV_MAX: usize = 1024;

/// Copy and validate a Linux `struct iovec[count]` array from caller userspace.
fn copy_user_iovecs(
    iov_ptr: *const u8,
    iovcnt: usize,
) -> Result<mm::AdmittedVec<(usize, usize)>, SyscallError> {
    if iovcnt > PROCESS_VM_IOV_MAX {
        return Err(SyscallError::EINVAL);
    }
    let mut out = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    if iovcnt == 0 {
        return Ok(out);
    }
    if iov_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    out.try_reserve(iovcnt).map_err(|_| SyscallError::ENOMEM)?;
    let mut total = 0usize;
    let mut raw = [0u8; 16];
    for idx in 0..iovcnt {
        let src = (iov_ptr as usize)
            .checked_add(idx.checked_mul(16).ok_or(SyscallError::EFAULT)?)
            .ok_or(SyscallError::EFAULT)? as *const u8;
        crate::usercopy::copy_from_user_safe(&mut raw, src).map_err(|_| SyscallError::EFAULT)?;
        let base = usize::from_ne_bytes(raw[0..8].try_into().unwrap());
        let len = usize::from_ne_bytes(raw[8..16].try_into().unwrap());
        if len > isize::MAX as usize {
            return Err(SyscallError::EINVAL);
        }
        total = total.checked_add(len).ok_or(SyscallError::EINVAL)?;
        if total > isize::MAX as usize {
            return Err(SyscallError::EINVAL);
        }
        out.try_push((base, len))
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    Ok(out)
}

#[inline]
pub(super) fn validate_remote_user_span(addr: usize, len: usize) -> Result<(), SyscallError> {
    if len == 0 {
        return Ok(());
    }
    let end = addr.checked_add(len).ok_or(SyscallError::EFAULT)?;
    if end > USER_SPACE_TOP {
        return Err(SyscallError::EFAULT);
    }
    // Allow live user-stack and vDSO addresses (unmapped guard pages and
    // read-only vDSO writes are rejected per-page by the PTE walk), while
    // keeping the internal `EXEC_STUB_VA` trampoline page above
    // `USER_STACK_TOP` unreachable via `process_vm_*` and `/proc/<pid>/mem`
    // (#469).
    let exec_stub_start = super::exec::EXEC_STUB_VA as usize;
    let exec_stub_end = exec_stub_start.saturating_add(4096);
    if addr < exec_stub_end && end > exec_stub_start {
        return Err(SyscallError::EFAULT);
    }
    Ok(())
}

fn check_vm_target(
    target: &Process,
    expected_generation: Option<u64>,
    is_self: bool,
) -> Result<(), SyscallError> {
    if matches!(
        target.state,
        ProcessState::Zombie | ProcessState::Terminated
    ) || expected_generation.is_some_and(|g| target.generation != g)
    {
        return Err(SyscallError::ESRCH);
    }
    if !is_self && target.exec_in_progress {
        return Err(SyscallError::EAGAIN);
    }
    Ok(())
}

/// Revalidate the task and the image on every page, including retries
/// after dropping locks for swap-in or a huge-page split.
fn lock_vm_target(
    target: &Process,
    expected_mm_ptr: usize,
    expected_root_phys: u64,
    expected_target_gen: Option<u64>,
    expected_mm_exec_gen: Option<u64>,
    is_self: bool,
) -> Result<crate::process::MmLockGuard<'_>, SyscallError> {
    check_vm_target(target, expected_target_gen, is_self)?;
    if target.memory_space == 0
        || target.memory_space as u64 != expected_root_phys
        || Arc::as_ptr(&target.mm) as usize != expected_mm_ptr
    {
        return Err(SyscallError::ESRCH);
    }
    let mm = target.mm.lock();
    if expected_mm_exec_gen.is_some_and(|eg| mm.mm_exec_gen != eg) {
        return Err(SyscallError::ESRCH);
    }
    Ok(mm)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RemoteVmMode {
    RealCreds,
    FsCreds,
}

/// Caller state captured before acquiring the target PCB. VFS open already
/// owns a reader on the caller's credential gate. Both snapshots must use
/// nonblocking admission, even for two distinct credential identities.
struct RemoteVmCaller {
    mode: RemoteVmMode,
    pid: ProcessId,
    tgid: ProcessId,
    mm_ptr: usize,
    domain: Option<Arc<LandlockDomain>>,
    user_ns: Arc<crate::user_namespace::UserNamespace>,
    uid: Option<u32>,
    gid: Option<u32>,
    cap_permitted: u64,
    has_ptrace: bool,
}

impl RemoteVmCaller {
    fn capture(caller: &Process, mode: RemoteVmMode) -> Result<Self, SyscallError> {
        let creds = caller.try_credentials_read().ok_or(SyscallError::EAGAIN)?;
        let (uid, gid) = match mode {
            RemoteVmMode::RealCreds => (creds.uid, creds.gid),
            RemoteVmMode::FsCreds => (creds.fsuid, creds.fsgid),
        };
        let cap_permitted = creds.cap_permitted;
        let ptrace_cap = creds.cap_effective & CAP_SYS_PTRACE_BIT != 0;
        drop(creds);
        Ok(Self {
            mode,
            pid: caller.pid,
            tgid: caller.tgid,
            mm_ptr: Arc::as_ptr(&caller.mm) as usize,
            domain: caller.landlock_domain.clone(),
            user_ns: Arc::clone(&caller.user_ns),
            uid: caller.user_ns.map_uid_from_ns(uid),
            gid: caller.user_ns.map_gid_from_ns(gid),
            cap_permitted,
            has_ptrace: ptrace_cap
                || (caller.user_ns.is_root() && caller.has_cap_rights(cap::CapRights::ADMIN)),
        })
    }

    /// Bind DAC, the LSM object and both generations to one target snapshot.
    /// Call the LSM hook only after dropping the target PCB.
    fn authorize(
        &self,
        target: &Process,
        target_pid: ProcessId,
        target_gen: Option<u64>,
    ) -> Result<(ProcMemSnapshot, Option<lsm::ProcessCtx>), SyscallError> {
        if target.pid != target_pid {
            return Err(SyscallError::ESRCH);
        }
        let is_self = target.pid == self.pid;
        check_vm_target(target, target_gen, is_self)?;
        if target.memory_space == 0 {
            return Err(match self.mode {
                RemoteVmMode::FsCreds => SyscallError::EIO,
                RemoteVmMode::RealCreds if is_self => SyscallError::EFAULT,
                RemoteVmMode::RealCreds => SyscallError::EPERM,
            });
        }
        if !LandlockDomain::is_same_or_ancestor(
            self.domain.as_ref(),
            target.landlock_domain.as_ref(),
        ) {
            return Err(SyscallError::EPERM);
        }
        let mm_ptr = Arc::as_ptr(&target.mm) as usize;
        // /proc/[pid]/mem permits same-group access to the shared mm.
        let same_mm =
            self.mode == RemoteVmMode::FsCreds && target.tgid == self.tgid && mm_ptr == self.mm_ptr;
        let target_creds = if is_self || same_mm {
            None
        } else {
            Some(target.try_credentials_read().ok_or(SyscallError::EAGAIN)?)
        };
        let (dumpable, mm_user_ns, mm_exec_gen) = {
            let mm = target.mm.lock();
            (mm.dumpable, Arc::clone(&mm.user_ns), mm.mm_exec_gen)
        };
        let snapshot = ProcMemSnapshot {
            target_pid,
            target_gen: target.generation,
            expected_mm_ptr: mm_ptr,
            expected_root_phys: target.memory_space as u64,
            expected_mm_exec_gen: mm_exec_gen,
        };
        let Some(creds) = target_creds else {
            return Ok((snapshot, None));
        };
        let target_ns = &target.user_ns;
        let same_user_ns =
            Arc::ptr_eq(&self.user_ns, target_ns) && Arc::ptr_eq(&self.user_ns, &mm_user_ns);
        let ns_ok = (Arc::ptr_eq(&self.user_ns, target_ns)
            || crate::signal::user_namespace_is_strict_ancestor(&self.user_ns, target_ns))
            && (Arc::ptr_eq(&self.user_ns, &mm_user_ns)
                || crate::signal::user_namespace_is_strict_ancestor(&self.user_ns, &mm_user_ns));
        let (dac_ok, _) = ptrace_dac_permits(
            self.has_ptrace,
            ns_ok,
            same_user_ns,
            dumpable,
            self.uid,
            self.gid,
            self.cap_permitted,
            target_ns.map_uid_from_ns(creds.uid),
            target_ns.map_uid_from_ns(creds.euid),
            target_ns.map_uid_from_ns(creds.suid),
            target_ns.map_gid_from_ns(creds.gid),
            target_ns.map_gid_from_ns(creds.egid),
            target_ns.map_gid_from_ns(creds.sgid),
            creds.cap_permitted,
        );
        if !dac_ok {
            return Err(match self.mode {
                RemoteVmMode::RealCreds => SyscallError::EPERM,
                RemoteVmMode::FsCreds => SyscallError::EACCES,
            });
        }
        Ok((
            snapshot,
            Some(lsm_process_ctx_from_credentials(target, &creds)),
        ))
    }
}

/// Read up to `out.len()` bytes from `target_arc` at `remote_addr`, returning
/// the number of bytes read (may be partial if a later page faults).
#[allow(clippy::too_many_arguments)]
fn read_remote_vm_chunk(
    target_arc: &ProcessArc,
    expected_mm_ptr: usize,
    expected_root_phys: u64,
    expected_target_gen: Option<u64>,
    expected_mm_exec_gen: Option<u64>,
    remote_addr: usize,
    out: &mut [u8],
    caller_has_ptrace: bool,
    caller_user_ns: &Arc<crate::user_namespace::UserNamespace>,
    is_self: bool,
) -> Result<usize, SyscallError> {
    if out.is_empty() {
        return Ok(0);
    }
    validate_remote_user_span(remote_addr, out.len())?;

    enum ReadPresent {
        Present,
        SwapPte(u64),
        NotPresent,
    }
    enum ReadStep {
        Advanced(usize),
        NeedsSwapIn(usize, u64),
        NeedsElfDemand(ProcessId, u64, usize, u64),
        Err(SyscallError),
    }

    let mut copied = 0usize;
    while copied < out.len() {
        let step = 'step: {
            let proc = target_arc.lock();
            let mm_guard = match lock_vm_target(
                &proc,
                expected_mm_ptr,
                expected_root_phys,
                expected_target_gen,
                expected_mm_exec_gen,
                is_self,
            ) {
                Ok(mm) => mm,
                Err(e) => break 'step ReadStep::Err(e),
            };
            let root_phys = proc.memory_space as u64;
            if !is_self {
                let caller_ns_covers_mm = Arc::ptr_eq(caller_user_ns, &mm_guard.user_ns)
                    || crate::signal::user_namespace_is_strict_ancestor(
                        caller_user_ns,
                        &mm_guard.user_ns,
                    );
                if !ptrace_mm_access_permits(
                    mm_guard.dumpable,
                    caller_has_ptrace,
                    caller_ns_covers_mm,
                ) {
                    break 'step ReadStep::Err(SyscallError::EPERM);
                }
            }

            let cur = remote_addr + copied;
            let page_base = cur & !0xfff;
            let page = Page::containing_address(VirtAddr::new(cur as u64));
            let page_off = cur & 0xfff;
            let chunk = (out.len() - copied).min(4096 - page_off);

            // Never touch direct-map-unmapped `memfd_secret(447)` pages via process_vm_readv.
            if mm_guard.is_secret_page(page_base) {
                break 'step ReadStep::Err(SyscallError::EFAULT);
            }
            // SAFETY: `proc` and `mm_guard` pin `root_phys` alive; read-only walk.
            let present_res = unsafe {
                with_user_root_manager(root_phys, |mgr| -> Result<ReadPresent, SyscallError> {
                    match mgr.lookup_present_leaf_mut(page) {
                        Ok(leaf) => {
                            let flags = leaf.flags();
                            if !flags
                                .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
                            {
                                return Err(SyscallError::EFAULT);
                            }
                            let phys = leaf.frame().start_address() + page_off as u64;
                            let direct = mm::try_phys_to_virt(phys, chunk as u64)
                                .ok_or(SyscallError::EFAULT)?;
                            copy_tracee_direct_map_bytes(
                                out.as_mut_ptr().add(copied),
                                direct.as_ptr::<u8>(),
                                chunk,
                            );
                            Ok(ReadPresent::Present)
                        }
                        Err(_) => {
                            if let Some(mm::page_table::UserLeafEntry::Huge2M { frame, flags }) =
                                mgr.inspect_user_leaf(VirtAddr::new(cur as u64))
                            {
                                if !flags.contains(
                                    PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE,
                                ) {
                                    return Err(SyscallError::EFAULT);
                                }
                                let huge_off = (cur & (mm::HUGE_PAGE_2M_SIZE - 1)) as u64;
                                let phys = frame.start_address() + huge_off;
                                let direct = mm::try_phys_to_virt(phys, chunk as u64)
                                    .ok_or(SyscallError::EFAULT)?;
                                copy_tracee_direct_map_bytes(
                                    out.as_mut_ptr().add(copied),
                                    direct.as_ptr::<u8>(),
                                    chunk,
                                );
                                return Ok(ReadPresent::Present);
                            }
                            if let Some(raw) = mgr.read_raw_user_pte(VirtAddr::new(cur as u64)) {
                                if mm::page_table::is_swap_pte(raw) {
                                    return Ok(ReadPresent::SwapPte(raw));
                                }
                            }
                            Ok(ReadPresent::NotPresent)
                        }
                    }
                })
            };
            let present_state = match present_res {
                Some(Ok(v)) => v,
                Some(Err(e)) => break 'step ReadStep::Err(e),
                None => break 'step ReadStep::Err(SyscallError::EFAULT),
            };
            match present_state {
                ReadPresent::Present => ReadStep::Advanced(chunk),
                ReadPresent::SwapPte(raw) => ReadStep::NeedsSwapIn(page_base, raw),
                ReadPresent::NotPresent => {
                    let shared_lookup = mm_guard
                        .shared_regions
                        .range(..=page_base)
                        .next_back()
                        .and_then(|(&region_base, region)| {
                            let index = (page_base - region_base) / 0x1000;
                            if index >= region.page_count {
                                return None;
                            }
                            let entry = mm_guard.mmap_regions.get(&region_base).copied()?;
                            if !entry.is_shared()
                                || entry.is_prot_none()
                                || entry.has_transient()
                                || entry.len() != region.page_count * 0x1000
                            {
                                return None;
                            }
                            Some((Arc::clone(region), index))
                        });
                    if let Some((region, index)) = shared_lookup {
                        let res = region.with_slot_ref(index, |slot| -> Result<(), SyscallError> {
                            if let Some(shared) = slot {
                                let phys = PhysAddr::new(shared.phys_addr as u64) + page_off as u64;
                                let direct = mm::try_phys_to_virt(phys, chunk as u64)
                                    .ok_or(SyscallError::EFAULT)?;
                                unsafe {
                                    copy_tracee_direct_map_bytes(
                                        out.as_mut_ptr().add(copied),
                                        direct.as_ptr::<u8>(),
                                        chunk,
                                    );
                                }
                            } else {
                                out[copied..copied + chunk].fill(0);
                            }
                            Ok(())
                        });
                        if let Err(e) = res {
                            break 'step ReadStep::Err(e);
                        }
                    } else if let Some(action) = classify_elf_demand_read(&mm_guard, page_base) {
                        match action {
                            ElfDemandReadAction::FillZero => {
                                out[copied..copied + chunk].fill(0);
                            }
                            ElfDemandReadAction::FaultIn => {
                                break 'step ReadStep::NeedsElfDemand(
                                    proc.pid,
                                    proc.generation,
                                    page_base,
                                    mm_guard.mm_exec_gen,
                                );
                            }
                        }
                    } else {
                        let is_lazy_zero =
                            mm_guard
                                .vma_containing(page_base)
                                .is_some_and(|(_, entry)| {
                                    let f = entry.flags();
                                    (f & super::memory::MMAP_REGION_FLAG_LAZY_ANON) != 0
                                        && (f & super::memory::MMAP_REGION_FLAG_PROT_NONE) == 0
                                        && (f & super::memory::MMAP_REGION_FLAG_TRANSIENT_MASK) == 0
                                });
                        if !is_lazy_zero {
                            break 'step ReadStep::Err(SyscallError::EFAULT);
                        }
                        out[copied..copied + chunk].fill(0);
                    }
                    ReadStep::Advanced(chunk)
                }
            }
        };

        match step {
            ReadStep::Advanced(n) => copied += n,
            ReadStep::NeedsSwapIn(page_base, raw) => {
                match crate::swap::swap_in_remote_page(target_arc, page_base, raw) {
                    Ok(_) => {}
                    Err(crate::swap::SwapInError::Retry) => {
                        if let Some(pid) = current_pid() {
                            if wait_should_abort(pid) {
                                return if copied > 0 {
                                    Ok(copied)
                                } else {
                                    Err(SyscallError::EINTR)
                                };
                            }
                        }
                        crate::force_reschedule();
                    }
                    Err(crate::swap::SwapInError::Fatal) => {
                        return if copied > 0 {
                            Ok(copied)
                        } else {
                            Err(SyscallError::EFAULT)
                        };
                    }
                }
            }
            ReadStep::NeedsElfDemand(target_pid, target_gen, page_base, exec_gen) => {
                match crate::fork::handle_elf_demand_page_fault_checked(
                    target_pid, target_gen, page_base, exec_gen, false, false,
                ) {
                    Ok(_) => {}
                    Err(crate::fork::ElfDemandFaultError::DeferredIoThrottle) => {
                        crate::cgroup::note_nonblocking_io_throttle_user_range(
                            page_base, 4096, false,
                        );
                        return Err(SyscallError::EAGAIN);
                    }
                    Err(crate::fork::ElfDemandFaultError::Retry) => {
                        if let Some(pid) = current_pid() {
                            if wait_should_abort(pid) {
                                return if copied > 0 {
                                    Ok(copied)
                                } else {
                                    Err(SyscallError::EINTR)
                                };
                            }
                        }
                        crate::force_reschedule();
                    }
                    Err(crate::fork::ElfDemandFaultError::Interrupted) => {
                        return if copied > 0 {
                            Ok(copied)
                        } else {
                            Err(SyscallError::EINTR)
                        };
                    }
                    Err(
                        crate::fork::ElfDemandFaultError::Bus
                        | crate::fork::ElfDemandFaultError::OutOfMemory
                        | crate::fork::ElfDemandFaultError::Fatal,
                    ) => {
                        return if copied > 0 {
                            Ok(copied)
                        } else {
                            Err(SyscallError::EFAULT)
                        };
                    }
                }
            }
            ReadStep::Err(e) => {
                return if copied > 0 && !matches!(e, SyscallError::ESRCH | SyscallError::EPERM) {
                    Ok(copied)
                } else {
                    Err(e)
                };
            }
        }
    }
    Ok(copied)
}

/// Batches CoW TLB flushes and deferred old-frame releases across pages and
/// bounce chunks so multi-page `process_vm_writev` / remote writes emit one
/// targeted range shootdown per batch rather than one IPI per chunk/page.
///
/// `Drop` guarantees pending TLB invalidations always execute before old CoW
/// frames are released, even on early error returns.
const REMOTE_COW_FLUSH_BATCH_CAP: usize = 16;

struct RemoteCowFlushBatch {
    deferred: [Option<(usize, PhysFrame)>; REMOTE_COW_FLUSH_BATCH_CAP],
    deferred_len: usize,
    root_phys: u64,
    flush_start: usize,
    flush_end: usize,
    need_tlb_flush: bool,
}

impl RemoteCowFlushBatch {
    fn new() -> Self {
        Self {
            deferred: [None; REMOTE_COW_FLUSH_BATCH_CAP],
            deferred_len: 0,
            root_phys: 0,
            flush_start: usize::MAX,
            flush_end: 0,
            need_tlb_flush: false,
        }
    }

    fn has_pending(&self) -> bool {
        self.need_tlb_flush || self.deferred_len > 0
    }

    fn record(
        &mut self,
        step_root_phys: u64,
        step_page_base: usize,
        deferred_release: Option<(usize, PhysFrame)>,
    ) {
        if self.need_tlb_flush
            && ((self.root_phys != 0 && step_root_phys != self.root_phys)
                || (self.root_phys == 0 && step_root_phys != 0)
                || self.deferred_len >= REMOTE_COW_FLUSH_BATCH_CAP)
        {
            self.flush();
        }
        if !self.need_tlb_flush {
            self.root_phys = step_root_phys;
        } else if step_root_phys == 0 {
            self.root_phys = 0;
        }
        self.flush_start = self.flush_start.min(step_page_base);
        self.flush_end = self.flush_end.max(step_page_base.saturating_add(4096));
        self.need_tlb_flush = true;
        if let Some(old_entry) = deferred_release {
            self.deferred[self.deferred_len] = Some(old_entry);
            self.deferred_len += 1;
        }
        if self.deferred_len >= REMOTE_COW_FLUSH_BATCH_CAP {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if self.need_tlb_flush {
            let flush_len = self.flush_end.saturating_sub(self.flush_start);
            if self.root_phys != 0 && flush_len > 0 {
                mm::flush_address_space_range(
                    PhysAddr::new(self.root_phys),
                    VirtAddr::new(self.flush_start as u64),
                    flush_len,
                );
            } else {
                mm::flush_all_address_spaces();
            }
            self.need_tlb_flush = false;
            self.root_phys = 0;
            self.flush_start = usize::MAX;
            self.flush_end = 0;
        }
        if self.deferred_len > 0 {
            let mut frame_alloc = FrameAllocator::new();
            for slot in self.deferred.iter_mut().take(self.deferred_len) {
                if let Some((old_phys, old_frame)) = slot.take() {
                    if matches!(PAGE_REF_COUNT.release(old_phys), CowPageRelease::Last) {
                        frame_alloc.deallocate_frame(old_frame);
                    }
                }
            }
            self.deferred_len = 0;
        }
    }
}

impl Drop for RemoteCowFlushBatch {
    fn drop(&mut self) {
        self.flush();
    }
}

/// Write up to `src.len()` bytes into `target_arc` at `remote_addr`, respecting
/// user write permissions (or `FOLL_FORCE` on private RO mappings when `force_write`
/// is true for `/proc/[pid]/mem`), breaking CoW safely, and recording any TLB
/// shootdowns / replaced CoW frames in `cow_batch` so callers can amortize
/// shootdowns across bounce chunks.
#[allow(clippy::too_many_arguments)]
fn write_remote_vm_chunk(
    target_arc: &ProcessArc,
    expected_mm_ptr: usize,
    expected_root_phys: u64,
    expected_target_gen: Option<u64>,
    expected_mm_exec_gen: Option<u64>,
    caller_pid: ProcessId,
    remote_addr: usize,
    src: &[u8],
    caller_has_ptrace: bool,
    caller_user_ns: &Arc<crate::user_namespace::UserNamespace>,
    is_self: bool,
    force_write: bool,
    cow_batch: &mut RemoteCowFlushBatch,
) -> Result<usize, SyscallError> {
    if src.is_empty() {
        return Ok(0);
    }
    validate_remote_user_span(remote_addr, src.len())?;

    let mut written = 0usize;
    let mut loop_outcome: Result<usize, SyscallError> = Ok(0);
    while written < src.len() {
        let mut deferred_release: Option<(usize, PhysFrame)> = None;
        let mut need_tlb_flush = false;
        let mut step_root_phys: u64 = 0;
        let mut step_page_base: usize = 0;

        enum StepRes {
            Advanced(usize),
            NeedsSwapIn(usize, u64),
            NeedsElfDemand(ProcessId, u64, usize, u64, bool),
            NeedsHugeSplit(usize, alloc::sync::Arc<crate::process::MmLock>),
            Retry,
            Err(SyscallError),
        }

        let step = 'step: {
            let proc = target_arc.lock();
            let mut mm_guard = match lock_vm_target(
                &proc,
                expected_mm_ptr,
                expected_root_phys,
                expected_target_gen,
                expected_mm_exec_gen,
                is_self,
            ) {
                Ok(mm) => mm,
                Err(e) => break 'step StepRes::Err(e),
            };
            let root_phys = proc.memory_space as u64;
            let user_root_phys = proc.user_memory_space as u64;
            let target_cgroup_id = proc.cgroup_id;
            if !is_self {
                let caller_ns_covers_mm = Arc::ptr_eq(caller_user_ns, &mm_guard.user_ns)
                    || crate::signal::user_namespace_is_strict_ancestor(
                        caller_user_ns,
                        &mm_guard.user_ns,
                    );
                if !ptrace_mm_access_permits(
                    mm_guard.dumpable,
                    caller_has_ptrace,
                    caller_ns_covers_mm,
                ) {
                    break 'step StepRes::Err(SyscallError::EPERM);
                }
            }
            if mm_guard.fork_in_progress || mm_guard.swap_out_in_progress {
                break 'step StepRes::Retry;
            }

            let cur = remote_addr + written;
            let page_base = cur & !0xfff;
            let page = Page::containing_address(VirtAddr::new(cur as u64));
            let page_off = cur & 0xfff;
            let chunk = (src.len() - written).min(4096 - page_off);

            enum PresentCheck {
                Handled,
                SwapPte(u64),
                Huge2M,
                NotPresent,
                Err(SyscallError),
            }

            // Never touch direct-map-unmapped `memfd_secret(447)` pages via process_vm_writev.
            if mm_guard.is_secret_page(page_base) {
                break 'step StepRes::Err(SyscallError::EFAULT);
            }

            let present_step = unsafe {
                mm::page_table::with_user_root_manager_sync(
                    root_phys,
                    user_root_phys,
                    |mgr| -> (PresentCheck, bool) {
                        let mut frame_alloc = FrameAllocator::new();
                        let leaf = match mgr.lookup_present_leaf_mut(page) {
                            Ok(leaf) => leaf,
                            Err(_) => {
                                if let Some(mm::page_table::UserLeafEntry::Huge2M {
                                    flags, ..
                                }) = mgr.inspect_user_leaf(VirtAddr::new(cur as u64))
                                {
                                    if !flags.contains(
                                        PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE,
                                    ) {
                                        return (PresentCheck::Err(SyscallError::EFAULT), false);
                                    }
                                    return (PresentCheck::Huge2M, false);
                                }
                                if let Some(raw) = mgr.read_raw_user_pte(VirtAddr::new(cur as u64))
                                {
                                    if mm::page_table::is_swap_pte(raw) {
                                        return (PresentCheck::SwapPte(raw), false);
                                    }
                                }
                                return (PresentCheck::NotPresent, false);
                            }
                        };
                        let flags = leaf.flags();
                        if !flags
                            .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
                        {
                            return (PresentCheck::Err(SyscallError::EFAULT), false);
                        }
                        let mut frame_out = leaf.frame();
                        let mut dirty_leaf = None;
                        if is_protected_remote_write_page(&mm_guard, page_base, frame_out) {
                            return (PresentCheck::Err(SyscallError::EFAULT), false);
                        }
                        let is_shared_mapping = mm_guard
                            .mmap_regions
                            .range(..=page_base)
                            .next_back()
                            .is_some_and(|(&base, &entry)| {
                                page_base < base.saturating_add(entry.len()) && entry.is_shared()
                            });
                        let is_ro_force_cow = force_write
                            && !flags.contains(PageTableFlags::WRITABLE)
                            && !is_shared_mapping
                            && flags.contains(cow_readonly_flag());
                        if flags.contains(cow_flag()) || is_ro_force_cow {
                            let old_frame = frame_out;
                            let old_phys = old_frame.start_address().as_u64() as usize;
                            let new_flags = ptrace_cow_broken_flags(flags);
                            match PAGE_REF_COUNT.claim_unique(old_phys) {
                                CowUniqueClaim::Claimed => {
                                    if leaf.replace(old_frame, old_frame, new_flags).is_err() {
                                        let _ = PAGE_REF_COUNT.restore_unique_claim(old_phys);
                                        return (PresentCheck::Err(SyscallError::EFAULT), false);
                                    }
                                    if !PAGE_REF_COUNT.finish_unique_claim(old_phys) {
                                        let _ = mgr.replace_page(page, old_frame, old_frame, flags);
                                        let _ = PAGE_REF_COUNT.restore_unique_claim(old_phys);
                                        return (PresentCheck::Err(SyscallError::EFAULT), false);
                                    }
                                    step_root_phys = root_phys;
                                    step_page_base = page_base;
                                    need_tlb_flush = true;
                                }
                                CowUniqueClaim::Shared => {
                                    let Some(new_frame) = frame_alloc.allocate_frame() else {
                                        return (PresentCheck::Err(SyscallError::ENOMEM), false);
                                    };
                                    let Some(old_v) =
                                        mm::try_phys_to_virt(old_frame.start_address(), 4096)
                                    else {
                                        frame_alloc.deallocate_frame(new_frame);
                                        return (PresentCheck::Err(SyscallError::EFAULT), false);
                                    };
                                    let Some(new_v) =
                                        mm::try_phys_to_virt(new_frame.start_address(), 4096)
                                    else {
                                        frame_alloc.deallocate_frame(new_frame);
                                        return (PresentCheck::Err(SyscallError::EFAULT), false);
                                    };
                                    copy_tracee_direct_map_bytes(
                                        new_v.as_mut_ptr::<u8>(),
                                        old_v.as_ptr::<u8>(),
                                        4096,
                                    );
                                    core::sync::atomic::compiler_fence(
                                        core::sync::atomic::Ordering::Release,
                                    );
                                    if leaf.replace(old_frame, new_frame, new_flags).is_err() {
                                        frame_alloc.deallocate_frame(new_frame);
                                        return (PresentCheck::Err(SyscallError::EFAULT), false);
                                    }
                                    deferred_release = Some((old_phys, old_frame));
                                    frame_out = new_frame;
                                    step_root_phys = root_phys;
                                    step_page_base = page_base;
                                    need_tlb_flush = true;
                                }
                                CowUniqueClaim::Invalid => {
                                    return (PresentCheck::Err(SyscallError::EFAULT), false);
                                }
                            }
                        } else if !flags.contains(PageTableFlags::WRITABLE) {
                            // Never allow FOLL_FORCE to mutate a read-only MAP_SHARED mapping.
                            if !force_write || is_shared_mapping {
                                return (PresentCheck::Err(SyscallError::EFAULT), false);
                            }
                        } else {
                            match shared_cache_write_state(&mm_guard, page_base) {
                                SharedCacheWrite::MarkDirty => dirty_leaf = Some(leaf),
                                SharedCacheWrite::Transient => {
                                    return (PresentCheck::Err(SyscallError::EFAULT), false);
                                }
                                SharedCacheWrite::None => {}
                            }
                        }

                        let phys = frame_out.start_address() + page_off as u64;
                        let Some(direct) = mm::try_phys_to_virt(phys, chunk as u64) else {
                            return (PresentCheck::Err(SyscallError::EFAULT), false);
                        };
                        copy_tracee_direct_map_bytes(
                            direct.as_mut_ptr::<u8>(),
                            src.as_ptr().add(written),
                            chunk,
                        );
                        if let Some(leaf) = dirty_leaf {
                            leaf.mark_dirty();
                        }
                        (PresentCheck::Handled, false)
                    },
                )
            };

            match present_step {
                Some(PresentCheck::Handled) => StepRes::Advanced(chunk),
                Some(PresentCheck::SwapPte(raw)) => StepRes::NeedsSwapIn(page_base, raw),
                Some(PresentCheck::Huge2M) => {
                    StepRes::NeedsHugeSplit(page_base, Arc::clone(&proc.mm))
                }
                Some(PresentCheck::Err(e)) => StepRes::Err(e),
                None => StepRes::Err(SyscallError::EFAULT),
                Some(PresentCheck::NotPresent) => {
                    let shared_lookup = mm_guard
                        .shared_regions
                        .range(..=page_base)
                        .next_back()
                        .and_then(|(&region_base, region)| {
                            let index = (page_base - region_base) / 0x1000;
                            if index >= region.page_count {
                                return None;
                            }
                            let entry = mm_guard.mmap_regions.get(&region_base).copied()?;
                            if !entry.is_shared()
                                || entry.is_prot_none()
                                || entry.has_transient()
                                || entry.len() != region.page_count * 0x1000
                            {
                                return None;
                            }
                            let writable = entry.prot_write() && (region.prot() & 2 != 0);
                            Some((Arc::clone(region), index, writable))
                        });
                    if let Some((region, index, writable)) = shared_lookup {
                        if !writable {
                            StepRes::Err(SyscallError::EFAULT)
                        } else {
                            region.with_slot_mut(index, |slot| {
                                if let Some(shared) = *slot {
                                    let phys =
                                        PhysAddr::new(shared.phys_addr as u64) + page_off as u64;
                                    let Some(direct) = mm::try_phys_to_virt(phys, chunk as u64)
                                    else {
                                        return StepRes::Err(SyscallError::EFAULT);
                                    };
                                    unsafe {
                                        copy_tracee_direct_map_bytes(
                                            direct.as_mut_ptr::<u8>(),
                                            src.as_ptr().add(written),
                                            chunk,
                                        );
                                    }
                                    StepRes::Advanced(chunk)
                                } else {
                                    let charge =
                                        match FaultMemoryCharge::try_new(target_cgroup_id, 4096) {
                                            Ok(c) => c,
                                            Err(FaultChargeError::Contended) => {
                                                return StepRes::Retry
                                            }
                                            Err(
                                                FaultChargeError::LimitExceeded
                                                | FaultChargeError::Overflow,
                                            ) => return StepRes::Err(SyscallError::ENOMEM),
                                            Err(_) => return StepRes::Err(SyscallError::EFAULT),
                                        };
                                    let mut frame_alloc = FrameAllocator::new();
                                    let Some(new_frame) = frame_alloc.allocate_frame() else {
                                        return StepRes::Err(SyscallError::ENOMEM);
                                    };
                                    let Some(new_v) =
                                        mm::try_phys_to_virt(new_frame.start_address(), 4096)
                                    else {
                                        frame_alloc.deallocate_frame(new_frame);
                                        return StepRes::Err(SyscallError::EFAULT);
                                    };
                                    let phys_addr = new_frame.start_address().as_u64() as usize;
                                    if PAGE_REF_COUNT.track_shared_frame(phys_addr).is_err() {
                                        frame_alloc.deallocate_frame(new_frame);
                                        return StepRes::Err(SyscallError::EFAULT);
                                    }
                                    // lint-repr-c-copy: allow (zero-fill and write 4 KiB shared anon frame)
                                    let page_slice = unsafe {
                                        core::slice::from_raw_parts_mut(
                                            new_v.as_mut_ptr::<u8>(),
                                            4096,
                                        )
                                    };
                                    page_slice.fill(0);
                                    page_slice[page_off..page_off + chunk]
                                        .copy_from_slice(&src[written..written + chunk]);
                                    *slot = Some(SharedPage {
                                        phys_addr,
                                        owner: target_cgroup_id,
                                        secret_aliases: 0,
                                        is_alias: false,
                                    });
                                    charge.commit();
                                    StepRes::Advanced(chunk)
                                }
                            })
                        }
                    } else if let Some(write_res) =
                        classify_elf_demand_write(&mm_guard, page_base, force_write)
                    {
                        match write_res {
                            Err(e) => break 'step StepRes::Err(e),
                            Ok(enforce_write) => StepRes::NeedsElfDemand(
                                proc.pid,
                                proc.generation,
                                page_base,
                                mm_guard.mm_exec_gen,
                                enforce_write,
                            ),
                        }
                    } else {
                        let lazy_vma =
                            mm_guard
                                .vma_containing(page_base)
                                .and_then(|(start, entry)| {
                                    let f = entry.flags();
                                    let write_ok = (f & super::memory::MMAP_REGION_FLAG_PROT_WRITE)
                                        != 0
                                        || force_write;
                                    if (f & super::memory::MMAP_REGION_FLAG_LAZY_ANON) != 0
                                        && write_ok
                                        && (f & super::memory::MMAP_REGION_FLAG_PROT_NONE) == 0
                                        && (f & super::memory::MMAP_REGION_FLAG_TRANSIENT_MASK) == 0
                                    {
                                        Some((start, mmap_region_len(entry), f))
                                    } else {
                                        None
                                    }
                                });
                        let Some((vma_start, vma_len, vma_flags)) = lazy_vma else {
                            break 'step StepRes::Err(SyscallError::EFAULT);
                        };
                        let mut charge =
                            match FaultMemoryCharge::try_new_soft_deferred(target_cgroup_id) {
                                Ok(c) => c,
                                Err(FaultChargeError::Contended) => break 'step StepRes::Retry,
                                Err(
                                    FaultChargeError::LimitExceeded | FaultChargeError::Overflow,
                                ) => break 'step StepRes::Err(SyscallError::ENOMEM),
                                Err(_) => break 'step StepRes::Err(SyscallError::EFAULT),
                            };
                        let mut frame_alloc = FrameAllocator::new();
                        let Some(new_frame) = frame_alloc.allocate_frame() else {
                            break 'step StepRes::Err(SyscallError::ENOMEM);
                        };
                        let Some(new_v) = mm::try_phys_to_virt(new_frame.start_address(), 4096)
                        else {
                            frame_alloc.deallocate_frame(new_frame);
                            break 'step StepRes::Err(SyscallError::EFAULT);
                        };
                        // lint-repr-c-copy: allow (zero-fill and initialize 4 KiB anon frame)
                        let page_slice = unsafe {
                            core::slice::from_raw_parts_mut(new_v.as_mut_ptr::<u8>(), 4096)
                        };
                        page_slice.fill(0);
                        page_slice[page_off..page_off + chunk]
                            .copy_from_slice(&src[written..written + chunk]);

                        let mut pte_flags =
                            PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
                        // Preserve W^X: only set WRITABLE if the VMA itself has PROT_WRITE.
                        if (vma_flags & super::memory::MMAP_REGION_FLAG_PROT_WRITE) != 0 {
                            pte_flags |= PageTableFlags::WRITABLE;
                        }
                        if (vma_flags & super::memory::MMAP_REGION_FLAG_PROT_EXEC) == 0 {
                            pte_flags |= PageTableFlags::NO_EXECUTE;
                        }
                        let mut used_tables: [Option<PhysFrame>; 3] = [None, None, None];
                        enum ExistingMapTry {
                            Mapped,
                            NeedTables(u8),
                            Failed,
                        }
                        let fast_try = unsafe {
                            mm::page_table::with_user_root_manager_sync(
                                root_phys,
                                user_root_phys,
                                |mgr| match mgr.map_single_user_page_existing_pt_no_flush(
                                    page, new_frame, pte_flags,
                                ) {
                                    Ok(pml4_mod) => (ExistingMapTry::Mapped, pml4_mod),
                                    Err(mm::page_table::SingleMapExistingError::NeedTables(
                                        missing,
                                    )) => (ExistingMapTry::NeedTables(missing), false),
                                    Err(_) => (ExistingMapTry::Failed, false),
                                },
                            )
                        };
                        let map_res = match fast_try {
                            Some(ExistingMapTry::Mapped) => Some(Ok(0usize)),
                            Some(ExistingMapTry::Failed) => Some(Err(SyscallError::EFAULT)),
                            None => None,
                            Some(ExistingMapTry::NeedTables(missing)) => {
                                let needed = (missing as usize).clamp(1, 3);
                                let mut table_pool: [Option<PhysFrame>; 3] = [None, None, None];
                                let mut pool_err: Option<SyscallError> = None;
                                for slot in table_pool.iter_mut().take(needed) {
                                    let Some(tf) = frame_alloc.allocate_frame() else {
                                        pool_err = Some(SyscallError::ENOMEM);
                                        break;
                                    };
                                    if let Some(tv) = mm::try_phys_to_virt(tf.start_address(), 4096)
                                    {
                                        // lint-repr-c-copy: allow (zero-fill fresh 4 KiB page-table frame)
                                        unsafe {
                                            core::slice::from_raw_parts_mut(
                                                tv.as_mut_ptr::<u8>(),
                                                4096,
                                            )
                                            .fill(0);
                                        }
                                        *slot = Some(tf);
                                    } else {
                                        frame_alloc.deallocate_frame(tf);
                                        pool_err = Some(SyscallError::EFAULT);
                                        break;
                                    }
                                }
                                if let Some(err) = pool_err {
                                    for prev in table_pool.iter_mut().flatten() {
                                        frame_alloc.deallocate_frame(*prev);
                                    }
                                    frame_alloc.deallocate_frame(new_frame);
                                    break 'step StepRes::Err(err);
                                }
                                let res = unsafe {
                                    mm::page_table::with_user_root_manager_sync(
                                        root_phys,
                                        user_root_phys,
                                        |mgr| match mgr
                                            .map_single_user_page_with_prezeroed_tables_no_flush(
                                                page,
                                                new_frame,
                                                pte_flags,
                                                &mut table_pool,
                                                &mut used_tables,
                                            ) {
                                            Ok((used_n, pml4_mod)) => (Ok(used_n), pml4_mod),
                                            Err(_) => (Err(SyscallError::EFAULT), false),
                                        },
                                    )
                                };
                                for leftover in table_pool.iter_mut().flatten() {
                                    frame_alloc.deallocate_frame(*leftover);
                                }
                                res
                            }
                        };
                        match map_res {
                            Some(Ok(used_n)) => {
                                mm_guard.lazy_anon_resident_bytes =
                                    mm_guard.lazy_anon_resident_bytes.saturating_add(4096);
                                let pt_bytes = (used_n as u64).saturating_mul(4096);
                                if pt_bytes > 0 {
                                    let _ = charge.try_add_soft(pt_bytes);
                                    let committed_pt_bytes = charge.charged_bytes();
                                    mm_guard.record_shared_fault_pt_charge(
                                        &used_tables,
                                        committed_pt_bytes,
                                    );
                                }
                                charge.commit();
                                if (vma_flags & super::memory::MMAP_REGION_FLAG_UNFAULTED) != 0 {
                                    let cleared =
                                        vma_flags & !super::memory::MMAP_REGION_FLAG_UNFAULTED;
                                    let _ = mm_guard.mmap_regions.try_insert(
                                        vma_start,
                                        super::memory::MmapEntry::from_len_flags(vma_len, cleared),
                                    );
                                }
                                // Non-present -> present mapping on x86-64 needs no TLB flush.
                                StepRes::Advanced(chunk)
                            }
                            _ => {
                                frame_alloc.deallocate_frame(new_frame);
                                StepRes::Err(SyscallError::EFAULT)
                            }
                        }
                    }
                }
            }
        };

        if need_tlb_flush {
            cow_batch.record(step_root_phys, step_page_base, deferred_release);
        }

        match step {
            StepRes::Advanced(n) => {
                written += n;
            }
            StepRes::NeedsSwapIn(page_base, raw) => {
                cow_batch.flush();
                match crate::swap::swap_in_remote_page(target_arc, page_base, raw) {
                    Ok(_) => {}
                    Err(crate::swap::SwapInError::Retry) => {
                        if wait_should_abort(caller_pid) {
                            loop_outcome = if written > 0 {
                                Ok(written)
                            } else {
                                Err(SyscallError::EINTR)
                            };
                            break;
                        }
                        crate::force_reschedule();
                    }
                    Err(crate::swap::SwapInError::Fatal) => {
                        loop_outcome = if written > 0 {
                            Ok(written)
                        } else {
                            Err(SyscallError::EFAULT)
                        };
                        break;
                    }
                }
            }
            StepRes::NeedsElfDemand(target_pid, target_gen, page_base, exec_gen, req_write) => {
                cow_batch.flush();
                match crate::fork::handle_elf_demand_page_fault_checked(
                    target_pid, target_gen, page_base, exec_gen, req_write, false,
                ) {
                    Ok(_) => {}
                    Err(crate::fork::ElfDemandFaultError::DeferredIoThrottle) => {
                        crate::cgroup::note_nonblocking_io_throttle_remote_user_range(
                            target_pid, target_gen, exec_gen, page_base, 4096, req_write,
                        );
                        loop_outcome = Err(SyscallError::EAGAIN);
                        break;
                    }
                    Err(crate::fork::ElfDemandFaultError::Retry) => {
                        if wait_should_abort(caller_pid) {
                            loop_outcome = if written > 0 {
                                Ok(written)
                            } else {
                                Err(SyscallError::EINTR)
                            };
                            break;
                        }
                        crate::force_reschedule();
                    }
                    Err(crate::fork::ElfDemandFaultError::Interrupted) => {
                        loop_outcome = if written > 0 {
                            Ok(written)
                        } else {
                            Err(SyscallError::EINTR)
                        };
                        break;
                    }
                    Err(
                        crate::fork::ElfDemandFaultError::Bus
                        | crate::fork::ElfDemandFaultError::OutOfMemory
                        | crate::fork::ElfDemandFaultError::Fatal,
                    ) => {
                        loop_outcome = if written > 0 {
                            Ok(written)
                        } else {
                            Err(SyscallError::EFAULT)
                        };
                        break;
                    }
                }
            }
            StepRes::NeedsHugeSplit(page_base, mm_arc) => {
                cow_batch.flush();
                match super::memory::split_huge_pages_in_range_gen(
                    target_arc,
                    &mm_arc,
                    page_base,
                    4096,
                    expected_mm_exec_gen,
                ) {
                    Ok(()) => {}
                    Err(SyscallError::EAGAIN) => {
                        if wait_should_abort(caller_pid) {
                            loop_outcome = if written > 0 {
                                Ok(written)
                            } else {
                                Err(SyscallError::EINTR)
                            };
                            break;
                        }
                        crate::force_reschedule();
                    }
                    Err(err) => {
                        loop_outcome = if written > 0 { Ok(written) } else { Err(err) };
                        break;
                    }
                }
            }
            StepRes::Retry => {
                cow_batch.flush();
                if wait_should_abort(caller_pid) {
                    loop_outcome = if written > 0 {
                        Ok(written)
                    } else {
                        Err(SyscallError::EINTR)
                    };
                    break;
                }
                crate::force_reschedule();
            }
            StepRes::Err(e) => {
                loop_outcome = if written > 0 { Ok(written) } else { Err(e) };
                break;
            }
        }
        loop_outcome = Ok(written);
    }
    loop_outcome
}

/// Copy `out.len()` bytes from `remote_addr` in `target_arc`'s verified address
/// space into kernel slice `out` (safe from kthread / `io-wq` / `SQPOLL` context
/// without switching CR3; honors user-page read permissions and fails closed on
/// exit/exec).
#[allow(clippy::too_many_arguments)]
pub(super) fn copy_from_process_vm(
    target_arc: &ProcessArc,
    expected_mm_ptr: usize,
    expected_root_phys: u64,
    expected_mm_exec_gen: Option<u64>,
    user_ns: &Arc<crate::user_namespace::UserNamespace>,
    remote_addr: usize,
    out: &mut [u8],
) -> Result<(), SyscallError> {
    if out.is_empty() {
        return Ok(());
    }
    let mut off = 0usize;
    while off < out.len() {
        let addr = remote_addr.checked_add(off).ok_or(SyscallError::EFAULT)?;
        let n = read_remote_vm_chunk(
            target_arc,
            expected_mm_ptr,
            expected_root_phys,
            None,
            expected_mm_exec_gen,
            addr,
            &mut out[off..],
            false,
            user_ns,
            true,
        )?;
        if n == 0 {
            return Err(SyscallError::EFAULT);
        }
        off += n;
    }
    Ok(())
}

/// Copy `src.len()` bytes from kernel slice `src` into `remote_addr` in
/// `target_arc`'s verified address space (safe from kthread / `io-wq` / `SQPOLL`
/// context; handles demand faults and CoW breaks under normal write permissions).
#[allow(clippy::too_many_arguments)]
pub(super) fn copy_to_process_vm(
    target_arc: &ProcessArc,
    expected_mm_ptr: usize,
    expected_root_phys: u64,
    expected_mm_exec_gen: Option<u64>,
    caller_pid: ProcessId,
    user_ns: &Arc<crate::user_namespace::UserNamespace>,
    remote_addr: usize,
    src: &[u8],
) -> Result<(), SyscallError> {
    if src.is_empty() {
        return Ok(());
    }
    let mut off = 0usize;
    let mut cow_batch = RemoteCowFlushBatch::new();
    while off < src.len() {
        let addr = remote_addr.checked_add(off).ok_or(SyscallError::EFAULT)?;
        let n = write_remote_vm_chunk(
            target_arc,
            expected_mm_ptr,
            expected_root_phys,
            None,
            expected_mm_exec_gen,
            caller_pid,
            addr,
            &src[off..],
            false,
            user_ns,
            true,
            false,
            &mut cow_batch,
        )?;
        if n == 0 {
            return Err(SyscallError::EFAULT);
        }
        off += n;
    }
    cow_batch.flush();
    Ok(())
}

/// Shared implementation for `process_vm_readv(310)` and `process_vm_writev(311)`.
fn process_vm_rw_inner<F>(
    pid: i32,
    local_iov_ptr: *const u8,
    liovcnt: usize,
    remote_iov_ptr: *const u8,
    riovcnt: usize,
    flags: usize,
    is_write: bool,
    lsm_check: F,
) -> SyscallResult
where
    F: FnOnce(&lsm::ProcessCtx, &lsm::ProcessCtx) -> Result<(), SyscallError>,
{
    if flags != 0 {
        return Err(SyscallError::EINVAL);
    }
    let local_iovs = copy_user_iovecs(local_iov_ptr, liovcnt)?;
    let remote_iovs = copy_user_iovecs(remote_iov_ptr, riovcnt)?;

    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let caller_arc = get_process(caller_pid).ok_or(SyscallError::ESRCH)?;
    let (caller_pid_ns, caller_mm_ptr, caller) = {
        let p = caller_arc.lock();
        let pid_ns = crate::pid_namespace::owning_namespace(&p.pid_ns_chain)
            .unwrap_or_else(|| Arc::clone(&crate::pid_namespace::ROOT_PID_NAMESPACE));
        (
            pid_ns,
            Arc::as_ptr(&p.mm) as usize,
            RemoteVmCaller::capture(&p, RemoteVmMode::RealCreds)?,
        )
    };

    if pid <= 0 {
        return Err(SyscallError::ESRCH);
    }
    let target_global_pid =
        crate::pid_namespace::resolve_pid_in_namespace(&caller_pid_ns, pid as ProcessId)
            .ok_or(SyscallError::ESRCH)?;
    let target_arc = get_process(target_global_pid).ok_or(SyscallError::ESRCH)?;
    let (snap, target_ctx) = caller.authorize(&target_arc.lock(), target_global_pid, None)?;
    if let Some(target_ctx) = target_ctx {
        let caller_ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
        lsm_check(&caller_ctx, &target_ctx)?;
    }
    let is_self = target_global_pid == caller_pid;
    let same_address_space = is_self || caller_mm_ptr == snap.expected_mm_ptr;

    if local_iovs.is_empty() || remote_iovs.is_empty() {
        return Ok(0);
    }

    let mut l_idx = 0usize;
    let mut l_off = 0usize;
    let mut r_idx = 0usize;
    let mut r_off = 0usize;
    let mut total = 0usize;
    let mut bounce = [0u8; 1024];
    let mut cow_batch = RemoteCowFlushBatch::new();

    while l_idx < local_iovs.len() && r_idx < remote_iovs.len() {
        let (l_base, l_len) = local_iovs.as_slice()[l_idx];
        if l_off >= l_len {
            l_idx += 1;
            l_off = 0;
            continue;
        }
        let (r_base, r_len) = remote_iovs.as_slice()[r_idx];
        if r_off >= r_len {
            r_idx += 1;
            r_off = 0;
            continue;
        }
        let chunk = (l_len - l_off).min(r_len - r_off).min(bounce.len());
        let l_addr = match l_base.checked_add(l_off) {
            Some(a) => a,
            None => {
                return if total > 0 {
                    Ok(total)
                } else {
                    Err(SyscallError::EFAULT)
                }
            }
        };
        let r_addr = match r_base.checked_add(r_off) {
            Some(a) => a,
            None => {
                return if total > 0 {
                    Ok(total)
                } else {
                    Err(SyscallError::EFAULT)
                }
            }
        };

        if !is_write {
            let n = match read_remote_vm_chunk(
                &target_arc,
                snap.expected_mm_ptr,
                snap.expected_root_phys,
                Some(snap.target_gen),
                Some(snap.expected_mm_exec_gen),
                r_addr,
                &mut bounce[..chunk],
                caller.has_ptrace,
                &caller.user_ns,
                is_self,
            ) {
                Ok(n) => n,
                Err(e) => return if total > 0 { Ok(total) } else { Err(e) },
            };
            if crate::usercopy::copy_to_user_safe(l_addr as *mut u8, &bounce[..n]).is_err() {
                return if total > 0 {
                    Ok(total)
                } else {
                    Err(SyscallError::EFAULT)
                };
            }
            total += n;
            l_off += n;
            r_off += n;
            if n < chunk {
                break;
            }
        } else {
            if same_address_space && cow_batch.has_pending() {
                // Flush before reading our own address space in case a later
                // local iovec overlaps a CoW-replaced page we just wrote.
                cow_batch.flush();
            }
            if crate::usercopy::copy_from_user_safe(&mut bounce[..chunk], l_addr as *const u8)
                .is_err()
            {
                return if total > 0 {
                    Ok(total)
                } else {
                    Err(SyscallError::EFAULT)
                };
            }
            let n = match write_remote_vm_chunk(
                &target_arc,
                snap.expected_mm_ptr,
                snap.expected_root_phys,
                Some(snap.target_gen),
                Some(snap.expected_mm_exec_gen),
                caller_pid,
                r_addr,
                &bounce[..chunk],
                caller.has_ptrace,
                &caller.user_ns,
                is_self,
                false,
                &mut cow_batch,
            ) {
                Ok(n) => n,
                Err(e) => return if total > 0 { Ok(total) } else { Err(e) },
            };
            total += n;
            l_off += n;
            r_off += n;
            if n < chunk {
                break;
            }
        }
    }

    cow_batch.flush();
    Ok(total)
}

/// Fast-leaf same-process `process_vm_readv(310)` / `process_vm_writev(311)` for
/// a single local/remote iovec totaling `<= 4 KiB` without page-table walks or heap allocs.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_process_vm_rw_self_fast_on_cpu(
    target_pid: i32,
    self_ns_tgid: u64,
    local_iov: *const u8,
    liovcnt: usize,
    remote_iov: *const u8,
    riovcnt: usize,
    flags: usize,
    is_write: bool,
) -> Option<SyscallResult> {
    if crate::fork::has_active_secretmem()
        || flags != 0
        || target_pid <= 0
        || target_pid as u64 != self_ns_tgid
        || liovcnt != 1
        || riovcnt != 1
        || local_iov.is_null()
        || remote_iov.is_null()
    {
        return None;
    }
    let mut raw_l = [0u8; 16];
    let mut raw_r = [0u8; 16];
    if copy_from_user(&mut raw_l, local_iov).is_err()
        || copy_from_user(&mut raw_r, remote_iov).is_err()
    {
        return Some(Err(SyscallError::EFAULT));
    }
    let lbase = usize::from_ne_bytes(raw_l[0..8].try_into().unwrap());
    let llen = usize::from_ne_bytes(raw_l[8..16].try_into().unwrap());
    let rbase = usize::from_ne_bytes(raw_r[0..8].try_into().unwrap());
    let rlen = usize::from_ne_bytes(raw_r[8..16].try_into().unwrap());
    let to_copy = llen.min(rlen);
    if to_copy == 0 {
        return Some(Ok(0));
    }
    if to_copy > 4096 {
        return None;
    }
    let (src_addr, dst_addr) = if is_write {
        (lbase, rbase)
    } else {
        (rbase, lbase)
    };
    if validate_user_ptr(src_addr as *const u8, to_copy).is_err()
        || validate_user_ptr_mut(dst_addr as *mut u8, to_copy).is_err()
    {
        return Some(Err(SyscallError::EFAULT));
    }
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 4096];
    if crate::usercopy::copy_from_user_uninit(&mut stack[..to_copy], src_addr as *const u8).is_err()
    {
        return Some(Err(SyscallError::EFAULT));
    }
    // SAFETY: `copy_from_user_uninit` initialized `stack[..to_copy]`.
    // lint-repr-c-copy: allow (raw initialized byte buffer, no struct padding)
    let bytes = unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), to_copy) };
    if crate::usercopy::copy_to_user_safe(dst_addr as *mut u8, bytes).is_err() {
        return Some(Err(SyscallError::EFAULT));
    }
    Some(Ok(to_copy))
}

/// process_vm_readv(310) - read from another process's address space.
pub(super) fn sys_process_vm_readv(
    pid: i32,
    local_iov: *const u8,
    liovcnt: usize,
    remote_iov: *const u8,
    riovcnt: usize,
    flags: usize,
) -> SyscallResult {
    process_vm_rw_inner(
        pid,
        local_iov,
        liovcnt,
        remote_iov,
        riovcnt,
        flags,
        false,
        |caller_ctx, target_ctx| {
            lsm::hook_ptrace(caller_ctx, target_ctx, lsm::ptrace_op::ATTACH)
                .map_err(lsm_error_to_syscall)
        },
    )
}

/// process_vm_writev(311) - write to another process's address space.
pub(super) fn sys_process_vm_writev(
    pid: i32,
    local_iov: *const u8,
    liovcnt: usize,
    remote_iov: *const u8,
    riovcnt: usize,
    flags: usize,
) -> SyscallResult {
    process_vm_rw_inner(
        pid,
        local_iov,
        liovcnt,
        remote_iov,
        riovcnt,
        flags,
        true,
        |caller_ctx, target_ctx| {
            lsm::hook_ptrace(caller_ctx, target_ctx, lsm::ptrace_op::ATTACH)
                .map_err(lsm_error_to_syscall)
        },
    )
}

// ============================================================================
// /proc/[pid]/mem (PTRACE_MODE_ATTACH_FSCREDS + open-time mm pinning)
// ============================================================================

/// Address-space identity pinned by process_vm or an open `/proc/[pid]/mem` descriptor.
///
/// Mirrors Linux's `mm_access` pinning at `open()` time so an `execve()` after
/// `open()` cannot expose the replacement (potentially privileged) address space
/// (`CVE-2012-0056`).
#[derive(Clone, Copy, Debug)]
pub struct ProcMemSnapshot {
    pub target_pid: ProcessId,
    pub target_gen: u64,
    pub expected_mm_ptr: usize,
    pub expected_root_phys: u64,
    pub expected_mm_exec_gen: u64,
}

fn check_proc_mem_access(
    caller_pid: ProcessId,
    target_arc: &ProcessArc,
    target_pid: ProcessId,
    target_gen: u64,
) -> Result<
    (
        bool,
        bool,
        Arc<crate::user_namespace::UserNamespace>,
        usize,
        u64,
        u64,
    ),
    SyscallError,
> {
    let caller_arc = get_process(caller_pid).ok_or(SyscallError::ESRCH)?;
    let caller = RemoteVmCaller::capture(&caller_arc.lock(), RemoteVmMode::FsCreds)?;
    let (snap, target_ctx) = caller.authorize(&target_arc.lock(), target_pid, Some(target_gen))?;
    if let Some(target_ctx) = target_ctx {
        let caller_ctx = lsm_current_process_ctx().ok_or(SyscallError::EACCES)?;
        lsm::hook_ptrace(&caller_ctx, &target_ctx, lsm::ptrace_op::ATTACH)
            .map_err(lsm_error_to_syscall)?;
    }
    Ok((
        target_ctx.is_none(),
        caller.has_ptrace,
        caller.user_ns,
        snap.expected_mm_ptr,
        snap.expected_root_phys,
        snap.expected_mm_exec_gen,
    ))
}

/// Authorize opening `/proc/[pid]/mem` (`PTRACE_MODE_ATTACH_FSCREDS`) and capture
/// the open-time `mm` identity snapshot.
pub fn proc_mem_open_snapshot(
    target_pid: ProcessId,
    target_gen: u64,
) -> Result<ProcMemSnapshot, SyscallError> {
    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let target_arc = get_process(target_pid).ok_or(SyscallError::ESRCH)?;
    let (_, _, _, mm_ptr, root_phys, mm_exec_gen) =
        check_proc_mem_access(caller_pid, &target_arc, target_pid, target_gen)?;
    Ok(ProcMemSnapshot {
        target_pid,
        target_gen,
        expected_mm_ptr: mm_ptr,
        expected_root_phys: root_phys,
        expected_mm_exec_gen: mm_exec_gen,
    })
}

/// Read target virtual memory via an open `/proc/[pid]/mem` descriptor.
pub fn proc_mem_read(
    snap: &ProcMemSnapshot,
    addr: u64,
    out: &mut [u8],
) -> Result<usize, SyscallError> {
    if out.is_empty() {
        return Ok(0);
    }
    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let Some(target_arc) = get_process(snap.target_pid) else {
        return Ok(0);
    };
    let (is_self, has_cap_sys_ptrace, caller_user_ns, mm_ptr, root_phys, mm_exec_gen) =
        match check_proc_mem_access(caller_pid, &target_arc, snap.target_pid, snap.target_gen) {
            Ok(v) => v,
            Err(SyscallError::ESRCH) => return Ok(0),
            Err(e) => return Err(e),
        };
    if mm_ptr != snap.expected_mm_ptr
        || root_phys != snap.expected_root_phys
        || mm_exec_gen != snap.expected_mm_exec_gen
    {
        return Ok(0);
    }
    let addr_usize = usize::try_from(addr).map_err(|_| SyscallError::EIO)?;
    validate_remote_user_span(addr_usize, out.len()).map_err(|_| SyscallError::EIO)?;
    // Fault in any lazy ELF demand-paged pages covering [addr, addr + len) with
    // pinned target_gen + mm_exec_gen across arbitrary transfer lengths.
    let _ = crate::fork::try_fault_in_elf_demand_range_checked(
        snap.target_pid,
        snap.target_gen,
        snap.expected_mm_exec_gen,
        addr_usize,
        out.len(),
        false,
    );
    match read_remote_vm_chunk(
        &target_arc,
        snap.expected_mm_ptr,
        snap.expected_root_phys,
        Some(snap.target_gen),
        Some(snap.expected_mm_exec_gen),
        addr_usize,
        out,
        has_cap_sys_ptrace,
        &caller_user_ns,
        is_self,
    ) {
        Ok(n) => Ok(n),
        Err(SyscallError::ESRCH) => Ok(0),
        Err(SyscallError::EFAULT) => Err(SyscallError::EIO),
        Err(e) => Err(e),
    }
}

/// Write target virtual memory via an open `/proc/[pid]/mem` descriptor (`FOLL_FORCE`
/// on private read-only pages, preserving W^X and breaking CoW cleanly).
pub fn proc_mem_write(
    snap: &ProcMemSnapshot,
    addr: u64,
    src: &[u8],
) -> Result<usize, SyscallError> {
    if src.is_empty() {
        return Ok(0);
    }
    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let target_arc = get_process(snap.target_pid).ok_or(SyscallError::EIO)?;
    let (is_self, has_cap_sys_ptrace, caller_user_ns, mm_ptr, root_phys, mm_exec_gen) =
        match check_proc_mem_access(caller_pid, &target_arc, snap.target_pid, snap.target_gen) {
            Ok(v) => v,
            Err(SyscallError::ESRCH) => return Err(SyscallError::EIO),
            Err(e) => return Err(e),
        };
    if mm_ptr != snap.expected_mm_ptr
        || root_phys != snap.expected_root_phys
        || mm_exec_gen != snap.expected_mm_exec_gen
    {
        return Err(SyscallError::EIO);
    }
    let addr_usize = usize::try_from(addr).map_err(|_| SyscallError::EIO)?;
    validate_remote_user_span(addr_usize, src.len()).map_err(|_| SyscallError::EIO)?;
    let _ = crate::fork::try_fault_in_elf_demand_range_checked(
        snap.target_pid,
        snap.target_gen,
        snap.expected_mm_exec_gen,
        addr_usize,
        src.len(),
        false,
    );
    let mut cow_batch = RemoteCowFlushBatch::new();
    match write_remote_vm_chunk(
        &target_arc,
        snap.expected_mm_ptr,
        snap.expected_root_phys,
        Some(snap.target_gen),
        Some(snap.expected_mm_exec_gen),
        caller_pid,
        addr_usize,
        src,
        has_cap_sys_ptrace,
        &caller_user_ns,
        is_self,
        true,
        &mut cow_batch,
    ) {
        Ok(n) => {
            cow_batch.flush();
            Ok(n)
        }
        Err(SyscallError::ESRCH | SyscallError::EFAULT) => Err(SyscallError::EIO),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod ptrace_tests {
    use super::*;
    use crate::process::set_current_pid;
    use alloc::string::String;

    fn remote_vm_task(pid: ProcessId) -> ProcessArc {
        mm::publish_heap_budgets();
        let task = Process::try_new_pcb(
            pid,
            1,
            crate::process::ProcessNameSnapshot::from_parts("vm-access", ""),
            120,
        )
        .expect("test PCB");
        {
            let mut p = task.lock();
            p.state = ProcessState::Running;
            p.memory_space = 0x1000;
        }
        task
    }

    #[test]
    fn proc_mem_open_never_waits_on_a_second_credential_gate() {
        let caller = remote_vm_task(7741);
        let target = remote_vm_task(7742);
        let caller_creds = caller.lock().shared_credentials();
        let target_creds = target.lock().shared_credentials();
        assert!(!Arc::ptr_eq(&caller_creds, &target_creds));
        let _open = caller_creds.begin_authorization();
        let caller = RemoteVmCaller::capture(&caller.lock(), RemoteVmMode::FsCreds).unwrap();
        let target = target.lock();
        let authorize = || caller.authorize(&target, target.pid, Some(target.generation));
        assert!(authorize().is_ok());
        target_creds.with_hosted_pending_writer(|| {
            assert!(matches!(authorize(), Err(SyscallError::EAGAIN)));
        });
        assert!(authorize().is_ok());
    }

    #[test]
    fn remote_vm_binds_exec_generation_and_checks_domain_before_capabilities() {
        let caller = remote_vm_task(7743);
        let target = remote_vm_task(7744);
        let domain = LandlockDomain::try_new(
            None,
            1,
            super::super::uring_security::LandlockLayer {
                handled_access_fs: 0,
                handled_access_net: 1,
                path_rules: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                net_rules: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            },
        )
        .unwrap();
        for mode in [RemoteVmMode::RealCreds, RemoteVmMode::FsCreds] {
            let mut subject = RemoteVmCaller::capture(&caller.lock(), mode).unwrap();
            let mut target = target.lock();
            let (snap, _) = subject.authorize(&target, target.pid, None).unwrap();
            assert_eq!(snap.target_gen, target.generation);
            assert_eq!(snap.expected_mm_exec_gen, target.mm.exec_gen());
            let check_chunk = |p: &Process| {
                lock_vm_target(
                    p,
                    snap.expected_mm_ptr,
                    snap.expected_root_phys,
                    Some(snap.target_gen),
                    Some(snap.expected_mm_exec_gen),
                    false,
                )
                .map(drop)
            };
            assert_eq!(check_chunk(&target), Ok(()));
            target.exec_in_progress = true;
            assert_eq!(check_chunk(&target), Err(SyscallError::EAGAIN));
            assert!(matches!(
                subject.authorize(&target, target.pid, Some(snap.target_gen)),
                Err(SyscallError::EAGAIN)
            ));
            target.mm.lock().apply_exec_access(false, &target.user_ns);
            target.exec_in_progress = false;
            let (next, _) = subject.authorize(&target, target.pid, None).unwrap();
            assert_ne!(next.expected_mm_exec_gen, snap.expected_mm_exec_gen);
            assert_eq!(check_chunk(&target), Err(SyscallError::ESRCH));
            assert_eq!(next.expected_root_phys, snap.expected_root_phys);
            assert_eq!(next.expected_mm_ptr, snap.expected_mm_ptr);
            subject.has_ptrace = true;
            subject.domain = Some(Arc::clone(&domain));
            assert!(matches!(
                subject.authorize(&target, target.pid, None),
                Err(SyscallError::EPERM)
            ));
            target.landlock_domain = Some(Arc::clone(&domain));
            assert!(subject.authorize(&target, target.pid, None).is_ok());
            target.landlock_domain = None;
        }
    }

    #[test]
    fn fpregs_and_xstate_layout_and_mxcsr_sanitization() {
        let mut proc = Process::new(7701, 1, String::from("fpregs-test"), 120);
        // Uninitialized FPU exposes architectural defaults (FCW=0x037f, MXCSR=0x1f80).
        let init = read_tracee_fpregs(&proc);
        assert_eq!(init.len(), 512);
        assert_eq!(u16::from_le_bytes([init[0], init[1]]), 0x037f);
        assert_eq!(
            u32::from_le_bytes(
                init[FXSAVE_MXCSR_OFFSET..FXSAVE_MXCSR_OFFSET + 4]
                    .try_into()
                    .unwrap()
            ),
            0x1f80
        );

        // Writing reserved MXCSR bits must be masked to MXCSR_SAFE_MASK so fxrstor/xrstor never #GPs.
        let mut dirty = [0u8; FPREGS_BYTES];
        dirty[FXSAVE_MXCSR_OFFSET..FXSAVE_MXCSR_OFFSET + 4]
            .copy_from_slice(&0xffff_ffffu32.to_le_bytes());
        dirty[160] = 0x5a; // XMM0 low byte
        dirty[500] = 0xde; // Reserved tail must be scrubbed
        write_tracee_fpregs(&mut proc, &dirty);
        assert!(proc.fpu_used);
        let after = read_tracee_fpregs(&proc);
        assert_eq!(
            u32::from_le_bytes(
                after[FXSAVE_MXCSR_OFFSET..FXSAVE_MXCSR_OFFSET + 4]
                    .try_into()
                    .unwrap()
            ),
            MXCSR_SAFE_MASK
        );
        assert_eq!(after[160], 0x5a);
        assert_eq!(after[500], 0);

        // NT_X86_XSTATE exposes XCR0 at offset 464 and XSTATE_BV at offset 512.
        let (xstate, xstate_len) = read_tracee_xstate(&proc);
        let (expected_xcr0, expected_len) = active_ptrace_xcr0_and_len();
        assert_eq!(xstate_len, expected_len);
        assert_eq!(xstate[160], 0x5a);
        assert_eq!(
            u64::from_le_bytes(
                xstate[XSTATE_PTRACE_XCR0_OFFSET..XSTATE_PTRACE_XCR0_OFFSET + 8]
                    .try_into()
                    .unwrap()
            ),
            expected_xcr0
        );
        assert_eq!(
            u64::from_le_bytes(xstate[FPREGS_BYTES..FPREGS_BYTES + 8].try_into().unwrap()),
            BASELINE_XCR0_MASK
        );
        assert_eq!(
            u64::from_le_bytes(
                xstate[FPREGS_BYTES + 8..FPREGS_BYTES + 16]
                    .try_into()
                    .unwrap()
            ),
            0
        );
    }

    fn bind_test_user_frame(proc: &mut Process, frame: &mut SyscallFrame) {
        let base = frame as *mut SyscallFrame as u64;
        proc.kernel_stack = VirtAddr::new(base);
        proc.kernel_stack_top = VirtAddr::new(base + size_of::<SyscallFrame>() as u64 + 64);
        proc.saved_frame_ptr = base;
        proc.saved_frame_owner = proc.pid as u64;
    }

    #[test]
    fn user_regs_wire_roundtrip_is_216_bytes_and_sanitizes_privileged_fields() {
        assert_eq!(USER_REGS_BYTES, 216);
        let mut proc = Process::new(0x4001, 1, String::from("ptrace-regs"), 120);
        // Without a verified user frame, register access must fail closed and
        // never expose or overwrite kernel `proc.context`.
        proc.context.rip = 0xffff_ffff_8000_abcd;
        proc.context.rsp = 0xffff_ffff_8000_ef00;
        assert_eq!(read_tracee_regs(&proc).err(), Some(SyscallError::EIO));

        let mut frame = SyscallFrame {
            rax: 0,
            rcx: 0x40_0000,
            rdx: 0,
            rbx: 0,
            rsp: 0x7fff_ff00_0000,
            rbp: 0,
            rsi: 0,
            rdi: 0,
            r8: 0,
            r9: 0,
            r10: 0,
            r11: RFLAGS_BASE,
            r12: 0,
            r13: 0,
            r14: 0,
            r15: 0,
        };
        bind_test_user_frame(&mut proc, &mut frame);

        let mut regs = UserRegs::default();
        regs.words[0] = 0x1111_2222_3333_4444; // r15
        regs.words[10] = 0xaaaa_bbbb_cccc_dddd; // rax
        regs.words[15] = 39; // orig_rax (getpid)
        regs.words[16] = 0x0000_0000_0040_1234; // rip
        regs.words[17] = USER_CS;
        regs.words[18] = 0x3000 | RFLAGS_TF | 0x0041; // attempted IOPL=3 + TF + ZF + CF
        regs.words[19] = 0x0000_7fff_ffff_e000; // rsp
        regs.words[20] = USER_SS;
        regs.words[21] = 0x0000_7f00_0000_1000; // fs_base
        regs.words[22] = 0x0000_0000_0000_0000; // gs_base

        let wire = regs.to_le_bytes();
        let decoded = UserRegs::from_le_bytes(&wire);
        assert_eq!(decoded.words, regs.words);

        // Reject invalid CS/SS and unsupported non-zero DS/ES/FS/GS BEFORE mutating frame.
        for &(slot, bad_sel) in &[
            (17usize, 0u64),
            (17, 0x08),
            (20, 0),
            (20, 0x10),
            (23, 0x10),
            (24, USER_SS),
            (25, 0x10),
            (26, USER_SS),
        ] {
            let mut bad = decoded;
            bad.words[slot] = bad_sel;
            assert_eq!(
                write_tracee_regs(&mut proc, &bad),
                Err(SyscallError::EIO),
                "invalid selector {bad_sel:#x} in slot {slot} must fail"
            );
            assert_eq!(frame.rax, 0, "failed selector check must not mutate frame");
        }

        write_tracee_regs(&mut proc, &decoded).expect("valid user regs accepted");
        assert_eq!(frame.r15, 0x1111_2222_3333_4444);
        assert_eq!(frame.rax, 0xaaaa_bbbb_cccc_dddd);
        assert_eq!(frame.rcx, 0, "RCX GPR must remain independent of RIP");
        assert_eq!(frame.r11, 0, "R11 GPR must remain independent of RFLAGS");
        assert_eq!(frame.rsp, 0x0000_7fff_ffff_e000);
        let (ov_rip, ov_rflags) = proc
            .ptrace_irq_rip_rflags
            .rip_rflags()
            .expect("divergent RCX/R11 vs RIP/RFLAGS promotes to Syscall IRETQ overlay");
        assert!(proc.ptrace_irq_rip_rflags.is_syscall());
        assert_eq!(ov_rip, 0x0000_0000_0040_1234);
        assert_eq!(ov_rflags & 0x3000, 0, "IOPL must not be writable by ptrace");
        assert_eq!(ov_rflags & RFLAGS_BASE, RFLAGS_BASE, "IF must stay set");
        assert_ne!(ov_rflags & RFLAGS_TF, 0, "TF must be settable");
        assert_eq!(proc.fs_base, 0x0000_7f00_0000_1000);
        // Kernel context continuation must remain completely untouched.
        assert_eq!(proc.context.rip, 0xffff_ffff_8000_abcd);
        assert_eq!(proc.context.rsp, 0xffff_ffff_8000_ef00);

        let readback = read_tracee_regs(&proc).expect("readback succeeds with live frame");
        assert_eq!(readback.words[11], 0, "RCX readback matches written RCX");
        assert_eq!(readback.words[6], 0, "R11 readback matches written R11");
        assert_eq!(readback.words[16], 0x0000_0000_0040_1234);
        assert_eq!(readback.words[18], ov_rflags);
        assert_eq!(readback.words[15], 39);
        assert_eq!(readback.words[17], USER_CS);
        assert_eq!(readback.words[20], USER_SS);
        proc.ptrace_irq_rip_rflags.clear();

        // Reject kernel-half RIP, RSP, FS_BASE, GS_BASE.
        for bad_idx in [16usize, 19, 21, 22] {
            let mut bad = decoded;
            bad.words[bad_idx] = 0xffff_ffff_8000_1000;
            assert_eq!(
                write_tracee_regs(&mut proc, &bad),
                Err(SyscallError::EIO),
                "kernel address in reg slot {bad_idx} must fail"
            );
        }
    }

    #[test]
    fn ptrace_word_addr_validation_rejects_null_and_kernel_boundaries() {
        assert_eq!(validate_tracee_word_addr(0), Err(SyscallError::EIO));
        assert_eq!(
            validate_tracee_word_addr((MMAP_MIN_ADDR - 1) as u64),
            Err(SyscallError::EIO)
        );
        assert_eq!(
            validate_tracee_word_addr(USER_SPACE_TOP as u64 - 4),
            Err(SyscallError::EIO)
        );
        assert_eq!(
            validate_tracee_word_addr(u64::MAX - 3),
            Err(SyscallError::EIO)
        );
        assert!(validate_tracee_word_addr(MMAP_MIN_ADDR as u64).is_ok());
        assert!(validate_tracee_word_addr((USER_SPACE_TOP - 8) as u64).is_ok());
    }

    #[test]
    fn ptrace_single_step_options_cow_and_dac_enforced() {
        // All wired PTRACE_O_TRACE* event options are accepted; unwired seccomp
        // ptrace options remain excluded.
        assert_ne!(PTRACE_O_MASK & PTRACE_O_TRACESYSGOOD, 0);
        assert_ne!(PTRACE_O_MASK & PTRACE_O_TRACEFORK, 0);
        assert_ne!(PTRACE_O_MASK & PTRACE_O_TRACEVFORK, 0);
        assert_ne!(PTRACE_O_MASK & PTRACE_O_TRACECLONE, 0);
        assert_ne!(PTRACE_O_MASK & PTRACE_O_TRACEEXEC, 0);
        assert_ne!(PTRACE_O_MASK & PTRACE_O_TRACEVFORKDONE, 0);
        assert_ne!(PTRACE_O_MASK & PTRACE_O_TRACEEXIT, 0);
        assert_ne!(PTRACE_O_MASK & PTRACE_O_EXITKILL, 0);
        assert_eq!(PTRACE_O_MASK & 0x0000_0080, 0); // PTRACE_O_TRACESECCOMP
        assert_eq!(PTRACE_O_MASK & 0x0020_0000, 0); // PTRACE_O_SUSPEND_SECCOMP

        // Read-only private CoW retains read-only user PTE after breaking CoW.
        let ro_cow =
            PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | cow_readonly_flag();
        let ro_broken = ptrace_cow_broken_flags(ro_cow);
        assert!(!ro_broken.contains(cow_readonly_flag()));
        assert!(!ro_broken.contains(cow_flag()));
        assert!(!ro_broken.contains(PageTableFlags::WRITABLE));

        // Writable CoW restores WRITABLE after breaking CoW.
        let rw_cow = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | cow_flag();
        let rw_broken = ptrace_cow_broken_flags(rw_cow);
        assert!(!rw_broken.contains(cow_flag()));
        assert!(rw_broken.contains(PageTableFlags::WRITABLE));

        // DAC: matching UIDs with strict subset of permitted capabilities MUST fail,
        // even for uid=0 once capabilities were dropped.
        assert_eq!(
            ptrace_dac_permits(
                false,
                true,
                true,
                true,
                Some(0),
                Some(0),
                0,
                Some(0),
                Some(0),
                Some(0),
                Some(0),
                Some(0),
                Some(0),
                1 << 12,
            ),
            (false, false)
        );
        // Superset of permitted caps in same user_ns + dumpable succeeds (unprivileged).
        assert_eq!(
            ptrace_dac_permits(
                false,
                true,
                true,
                true,
                Some(1000),
                Some(1000),
                0b11,
                Some(1000),
                Some(1000),
                Some(1000),
                Some(1000),
                Some(1000),
                Some(1000),
                0b01,
            ),
            (true, false)
        );
        // Namespaced CAP_SYS_PTRACE override succeeds with privileged=true.
        assert_eq!(
            ptrace_dac_permits(
                true,
                true,
                false,
                false,
                Some(0),
                Some(0),
                0,
                Some(1000),
                Some(1000),
                Some(1000),
                Some(1000),
                Some(1000),
                Some(1000),
                u64::MAX,
            ),
            (true, true)
        );

        let mut proc = Process::new(0x4002, 1, String::from("ptrace-step"), 120);
        assert_eq!(
            set_tracee_single_step(&mut proc, true),
            Err(SyscallError::EIO),
            "single-step without verified user frame must fail"
        );
        let mut frame = SyscallFrame {
            rax: 0,
            rcx: 0x40_0000,
            rdx: 0,
            rbx: 0,
            rsp: 0x7fff_ff00_0000,
            rbp: 0,
            rsi: 0,
            rdi: 0,
            r8: 0,
            r9: 0,
            r10: 0,
            r11: RFLAGS_BASE,
            r12: 0,
            r13: 0,
            r14: 0,
            r15: 0,
        };
        bind_test_user_frame(&mut proc, &mut frame);
        set_tracee_single_step(&mut proc, true).expect("set TF on live frame");
        assert!(
            proc.ptrace_irq_rip_rflags.is_syscall(),
            "SINGLESTEP on syscall frame must select IRETQ return path"
        );
        assert_ne!(
            proc.ptrace_irq_rip_rflags.rip_rflags().unwrap().1 & RFLAGS_TF,
            0
        );
        assert!(proc.ptrace_single_step);
        assert!(
            proc.ptrace_forced_tf,
            "SINGLESTEP introducing TF must mark ptrace_forced_tf"
        );
        set_tracee_single_step(&mut proc, false).expect("clear TF on live frame");
        assert_eq!(
            proc.ptrace_irq_rip_rflags.rip_rflags().unwrap().1 & RFLAGS_TF,
            0
        );
        assert!(!proc.ptrace_single_step);
        assert!(!proc.ptrace_forced_tf);
        proc.ptrace_irq_rip_rflags.clear();

        // Pre-existing TF (e.g. set via PTRACE_SETREGS before PTRACE_SINGLESTEP)
        // MUST NOT be marked forced and MUST stay set (on the IRETQ overlay)
        // when disarming single-step.
        let mut with_tf = read_tracee_regs(&proc).expect("readbase");
        with_tf.words[18] |= RFLAGS_TF;
        with_tf.words[6] = with_tf.words[18];
        write_tracee_regs(&mut proc, &with_tf).expect("SETREGS TF=1");
        assert!(
            proc.ptrace_irq_rip_rflags.is_syscall(),
            "SETREGS with TF=1 must select IRETQ return path even when RCX==RIP and R11==RFLAGS"
        );
        assert_ne!(
            proc.ptrace_irq_rip_rflags.rip_rflags().unwrap().1 & RFLAGS_TF,
            0
        );
        assert!(!proc.ptrace_forced_tf);
        set_tracee_single_step(&mut proc, true).expect("SINGLESTEP with TF already set");
        assert!(proc.ptrace_single_step);
        assert!(
            !proc.ptrace_forced_tf,
            "SINGLESTEP must NOT claim ownership of pre-existing TF"
        );
        set_tracee_single_step(&mut proc, false).expect("CONT after SINGLESTEP");
        assert!(!proc.ptrace_single_step);
        assert_ne!(
            proc.ptrace_irq_rip_rflags.rip_rflags().unwrap().1 & RFLAGS_TF,
            0,
            "pre-existing TF must remain set for GETREGS and subsequent CONT"
        );
        proc.ptrace_irq_rip_rflags.clear();
        frame.r11 = RFLAGS_BASE;

        // At a syscall-exit stop, PTRACE_POKEUSER on RCX (slot 11) and R11 (slot 6)
        // MUST update RCX/R11 independently of RIP (slot 16) and RFLAGS (slot 18),
        // read back immediately, and stage an IRETQ exit overlay preserving all four.
        frame.rcx = 0x40_1000;
        frame.r11 = RFLAGS_BASE;
        proc.ptrace_irq_rip_rflags.clear();
        let after_rcx = {
            let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
            cpu_local::current_cpu().set_syscall_iretq_pending(false);
            let mut poke_rcx = read_tracee_regs(&proc).expect("read syscall regs");
            poke_rcx.words[11] = 0x1111_2222_3333_4444; // POKEUSER(RCX, ...)
            write_tracee_regs(&mut proc, &poke_rcx).expect("POKEUSER RCX at syscall stop");
            let after_rcx = read_tracee_regs(&proc).expect("PEEKUSER after RCX edit");
            assert_eq!(after_rcx.words[11], 0x1111_2222_3333_4444, "RCX preserved");
            assert_eq!(after_rcx.words[16], 0x40_1000, "RIP unchanged");
            assert!(proc.ptrace_irq_rip_rflags.is_syscall());
            assert!(
                !crate::process::has_pending_syscall_iretq(),
                "off-CPU tracee IRETQ overlay must not set current CPU's syscall_iretq_pending"
            );
            // When the tracee resumes immediately on its CPU without a context switch,
            // `sync_current_cpu_iretq_pending_locked` must arm `has_pending_syscall_iretq`.
            crate::process::sync_current_cpu_iretq_pending_locked(&proc);
            assert!(
                crate::process::has_pending_syscall_iretq(),
                "immediate ptrace resume must arm current CPU's syscall_iretq_pending"
            );
            cpu_local::current_cpu().set_syscall_iretq_pending(false);
            after_rcx
        };
        let mut poke_r11 = after_rcx;
        poke_r11.words[6] = 0x5555_6666_7777_8888; // POKEUSER(R11, ...)
        write_tracee_regs(&mut proc, &poke_r11).expect("POKEUSER R11 at syscall stop");
        let after_r11 = read_tracee_regs(&proc).expect("PEEKUSER after R11 edit");
        assert_eq!(after_r11.words[6], 0x5555_6666_7777_8888, "R11 preserved");
        assert_eq!(after_r11.words[18], RFLAGS_BASE, "RFLAGS unchanged");
        let expected_fp = &frame as *const SyscallFrame as u64;
        assert_eq!(
            proc.ptrace_irq_rip_rflags.take_syscall(),
            Some((0x40_1000, RFLAGS_BASE, expected_fp))
        );
        assert_eq!(frame.rcx, 0x1111_2222_3333_4444);
        assert_eq!(frame.r11, 0x5555_6666_7777_8888);

        // Rolling back a `PTRACE_TRACEME` attachment after parent exit must
        // clear tracer state while preserving an outstanding syscall IRETQ
        // overlay and any detach-approved injected signal + siginfo.
        proc.tracer_pid = Some(1);
        proc.tracer_generation = 77;
        proc.ptrace_stopped = true;
        proc.ptrace_irq_rip_rflags
            .set_syscall(0x40_1234, RFLAGS_BASE, expected_fp);
        let injected_si = crate::signal::SigInfo {
            signo: Signal::SIGUSR1.as_i32(),
            errno: 0,
            code: 0,
            pid: 1,
            uid: 0,
            value: 0x1234_5678,
            addr: 0,
        };
        proc.ptrace_injected_sig = Some(Signal::SIGUSR1);
        proc.ptrace_injected_siginfo = Some(injected_si);
        assert!(rollback_traceme_attachment_locked(&mut proc, 1, 77));
        assert_eq!(proc.tracer_pid, None);
        assert!(!proc.ptrace_stopped);
        assert_eq!(
            proc.ptrace_irq_rip_rflags.take_syscall(),
            Some((0x40_1234, RFLAGS_BASE, expected_fp)),
            "TRACEME rollback must preserve outstanding syscall IRETQ overlay"
        );
        assert_eq!(
            proc.ptrace_injected_sig,
            Some(Signal::SIGUSR1),
            "TRACEME rollback must preserve pending detach-injected signal"
        );
        assert_eq!(
            proc.ptrace_injected_siginfo,
            Some(injected_si),
            "TRACEME rollback must preserve pending detach-injected siginfo"
        );
        proc.ptrace_injected_sig = None;
        proc.ptrace_injected_siginfo = None;

        // On `#DB` / IRQ stops, `ptrace_irq_rip_rflags` keeps user RCX and R11
        // completely separate from hardware RIP and RFLAGS across GETREGS/SETREGS/TF.
        frame.rcx = 0x1234_5678_9abc_def0;
        frame.r11 = 0x0fed_cba9_8765_4321;
        proc.ptrace_irq_rip_rflags.set_irq(0x40_2000, RFLAGS_BASE);
        let irq_regs = read_tracee_regs(&proc).expect("readback on #DB/IRQ stop");
        assert_eq!(irq_regs.words[11], 0x1234_5678_9abc_def0, "true user RCX");
        assert_eq!(irq_regs.words[6], 0x0fed_cba9_8765_4321, "true user R11");
        assert_eq!(irq_regs.words[16], 0x40_2000, "hardware RIP");
        assert_eq!(irq_regs.words[18], RFLAGS_BASE, "hardware RFLAGS");
        let mut edited_irq = irq_regs;
        edited_irq.words[11] = 0xdead_beef_cafe_0001; // RCX
        edited_irq.words[6] = 0xdead_beef_cafe_0002;
        edited_irq.words[16] = 0x40_3000; // RIP
        edited_irq.words[18] = RFLAGS_BASE | 0x41; // RFLAGS
        write_tracee_regs(&mut proc, &edited_irq).expect("write #DB/IRQ regs");
        assert_eq!(frame.rcx, 0xdead_beef_cafe_0001);
        assert_eq!(frame.r11, 0xdead_beef_cafe_0002);
        assert_eq!(
            proc.ptrace_irq_rip_rflags.rip_rflags(),
            Some((0x40_3000, RFLAGS_BASE | 0x41))
        );
        set_tracee_single_step(&mut proc, true).expect("set TF on #DB/IRQ rflags");
        assert_ne!(
            proc.ptrace_irq_rip_rflags.rip_rflags().unwrap().1 & RFLAGS_TF,
            0
        );
        assert_eq!(
            frame.r11, 0xdead_beef_cafe_0002,
            "TF must not clobber user R11"
        );
        proc.ptrace_irq_rip_rflags.clear();
        proc.ptrace_single_step = false;
        proc.ptrace_forced_tf = false;

        // Ordinary SIGCONT (`resume_job_control_locked`) MUST NOT release a
        // debugger-owned `ptrace_stopped` tracee; `resume_ptrace_stop_locked` MUST.
        proc.state = ProcessState::Stopped;
        proc.stopped = false;
        proc.ptrace_stopped = true;
        let t_pid = proc.pid;
        let t_gen = proc.generation;
        assert!(!crate::process::resume_job_control_locked(
            &mut proc, t_pid, t_gen
        ));
        assert!(proc.ptrace_stopped, "SIGCONT must not clear ptrace_stopped");
        assert!(crate::process::resume_ptrace_stop_locked(
            &mut proc, t_pid, t_gen
        ));
        assert!(!proc.ptrace_stopped);

        // When both job-control `stopped` and `ptrace_stopped` are active,
        // releasing ptrace must leave job-control `stopped` intact until SIGCONT.
        proc.state = ProcessState::Stopped;
        proc.stopped = true;
        proc.ptrace_stopped = true;
        assert!(!crate::process::resume_ptrace_stop_locked(
            &mut proc, t_pid, t_gen
        ));
        assert!(!proc.ptrace_stopped);
        assert!(proc.stopped, "job-control stop must survive ptrace resume");
        assert_eq!(proc.state, ProcessState::Stopped);
        assert!(crate::process::resume_job_control_locked(
            &mut proc, t_pid, t_gen
        ));
        assert!(!proc.stopped);

        // Tracer exit-report reservation scales with attached tracee count.
        proc.ptrace_attached_count = 0;
        for _ in 0..10 {
            crate::process::reserve_ptrace_report_slot_locked(&mut proc)
                .expect("reserve report slot");
            proc.ptrace_attached_count += 1;
        }
        assert!(
            proc.ptrace_exit_reports.capacity() >= 10,
            "capacity should cover all attached tracees"
        );
        assert_eq!(PTRACE_EVENT_STOP, 128);

        let si = make_ptrace_siginfo(Signal::SIGSTOP.as_u8(), 42, 1000);
        assert_eq!(
            i32::from_le_bytes([si[0], si[1], si[2], si[3]]),
            Signal::SIGSTOP.as_u8() as i32
        );
        assert_eq!(i32::from_le_bytes([si[16], si[17], si[18], si[19]]), 42);
        assert_eq!(u32::from_le_bytes([si[20], si[21], si[22], si[23]]), 1000);

        // Lossless SigInfo round-trip (preserving SI_QUEUE and 64-bit si_value
        // across signal-delivery stops and PTRACE_SETSIGINFO edits).
        let queued = crate::signal::SigInfo {
            signo: Signal::SIGUSR1.as_i32(),
            errno: 5,
            code: -1, // SI_QUEUE
            pid: 77,
            uid: 1001,
            value: 0xdead_beef_cafe_babe,
            addr: 0,
        };
        let raw = siginfo_to_ptrace_bytes(Signal::SIGUSR1, &queued);
        let roundtrip = ptrace_bytes_to_siginfo(Signal::SIGUSR1, &raw);
        assert_eq!(roundtrip, queued);
        let brk = make_ptrace_trap_siginfo(crate::signal::TRAP_BRKPT, 0x0040_1234);
        assert_eq!(
            i32::from_le_bytes([brk[8], brk[9], brk[10], brk[11]]),
            crate::signal::TRAP_BRKPT
        );
        assert_eq!(
            u64::from_le_bytes(brk[16..24].try_into().unwrap()),
            0x0040_1234
        );
        assert_eq!(
            ptrace_bytes_to_siginfo(Signal::SIGTRAP, &brk).addr,
            0x0040_1234
        );
        let int3_si =
            crate::signal::SigInfo::from_sender(Signal::SIGTRAP, crate::signal::SI_KERNEL, 0, 0);
        let int3_wire = siginfo_to_ptrace_bytes(Signal::SIGTRAP, &int3_si);
        assert_eq!(
            i32::from_le_bytes(int3_wire[0..4].try_into().unwrap()),
            Signal::SIGTRAP.as_i32()
        );
        assert_eq!(
            i32::from_le_bytes(int3_wire[8..12].try_into().unwrap()),
            crate::signal::SI_KERNEL
        );
        assert!(int3_wire[16..].iter().all(|&b| b == 0));

        // Implicit tracer-exit detach during a signal-delivery stop preserves
        // the intercepted signal and its (possibly edited) siginfo, while
        // non-signal stops (syscall/event) or explicit `PTRACE_CONT(0)` do not.
        proc.ptrace_stopped = true;
        proc.ptrace_injected_sig = None;
        proc.ptrace_injected_siginfo = None;
        crate::process::restore_signal_stop_on_implicit_detach_locked(
            &mut proc,
            false,
            Signal::SIGTRAP.as_u8(),
            true,
            &brk,
        );
        assert_eq!(proc.ptrace_injected_sig, None);
        assert_eq!(proc.ptrace_injected_siginfo, None);

        let term_si = crate::signal::SigInfo {
            signo: Signal::SIGTERM.as_i32(),
            errno: 0,
            code: -1, // SI_QUEUE
            pid: 88,
            uid: 1002,
            value: 0x1234_5678_9abc_def0,
            addr: 0,
        };
        let term_raw = siginfo_to_ptrace_bytes(Signal::SIGTERM, &term_si);
        crate::process::restore_signal_stop_on_implicit_detach_locked(
            &mut proc,
            true,
            Signal::SIGTERM.as_u8(),
            true,
            &term_raw,
        );
        assert_eq!(proc.ptrace_injected_sig, Some(Signal::SIGTERM));
        assert_eq!(proc.ptrace_injected_siginfo, Some(term_si));
        proc.ptrace_stopped = false;
        proc.ptrace_injected_sig = None;
        proc.ptrace_injected_siginfo = None;

        // Per-access mm dumpability check (`ptrace_access_vm`).
        assert!(ptrace_mm_access_permits(true, false, false));
        assert!(!ptrace_mm_access_permits(false, false, true));
        assert!(!ptrace_mm_access_permits(false, true, false));
        assert!(ptrace_mm_access_permits(false, true, true));

        // Voluntary `PTRACE_TRACEME` (`cap_ptrace_traceme`): permits a child with
        // dropped EUID / nondumpable mm when same-namespace parent covers its
        // permitted capability set, rejects extra child permitted caps, and
        // honors ancestor-namespace `CAP_SYS_PTRACE`.
        assert_eq!(
            ptrace_traceme_permits(false, true, true, 0b101, 0b001),
            (true, false)
        );
        assert_eq!(
            ptrace_traceme_permits(false, true, true, 0, 0),
            (true, false)
        );
        assert_eq!(
            ptrace_traceme_permits(false, true, true, 0b001, 0b011),
            (false, false)
        );
        assert_eq!(
            ptrace_traceme_permits(false, true, false, u64::MAX, 0),
            (false, false)
        );
        assert_eq!(
            ptrace_traceme_permits(true, true, false, 0, u64::MAX),
            (true, true)
        );
        assert_eq!(
            ptrace_traceme_permits(true, false, false, u64::MAX, 0),
            (false, false)
        );

        // Deferred blocked RT signal in `ptrace_injected_sig` MUST survive when
        // `rt_sigqueue` is full and an unblocked signal is restored on `NotCommitted`
        // or implicit tracer exit, then automatically promote back on consume.
        let rt_fill = Signal::from_raw(35).expect("SIGRTMIN+3");
        let rt_deferred = Signal::from_raw(36).expect("SIGRTMIN+4");
        for i in 0..crate::signal::MAX_QUEUED_RT_SIGNALS {
            let fill_si = crate::signal::SigInfo {
                signo: rt_fill.as_i32(),
                errno: 0,
                code: -1,
                pid: 10,
                uid: 0,
                value: i as u64,
                addr: 0,
            };
            assert!(proc.rt_sigqueue.push(fill_si).is_ok());
        }
        let deferred_si = crate::signal::SigInfo {
            signo: rt_deferred.as_i32(),
            errno: 0,
            code: -1,
            pid: 99,
            uid: 1000,
            value: 0x0bad_c0de_cafe_beef,
            addr: 0,
        };
        proc.blocked |= rt_deferred.bit();
        proc.ptrace_injected_sig = Some(rt_deferred);
        proc.ptrace_injected_siginfo = Some(deferred_si);
        assert_eq!(deliverable_injection(&proc), None);
        proc.blocked &= !rt_deferred.bit();
        assert_eq!(deliverable_injection(&proc), Some(rt_deferred));
        proc.blocked |= rt_deferred.bit();
        proc.stage_ptrace_restored_signal(Signal::SIGTERM, term_si);
        assert_eq!(proc.ptrace_injected_sig, Some(Signal::SIGTERM));
        assert_eq!(proc.ptrace_injected_siginfo, Some(term_si));
        assert_eq!(proc.ptrace_deferred_sig, Some((rt_deferred, deferred_si)));
        assert_ne!(proc.pending_bits_with_ptrace() & rt_deferred.bit(), 0);
        // Once SIGTERM is consumed, the deferred RT signal promotes back cleanly.
        proc.consume_ptrace_injected();
        assert_eq!(proc.ptrace_deferred_sig, None);
        assert_eq!(proc.ptrace_injected_sig, Some(rt_deferred));
        assert_eq!(proc.ptrace_injected_siginfo, Some(deferred_si));
    }

    #[test]
    fn ptrace_event_classification_and_exit_eventmsg_contract() {
        const CLONE_PTRACE: u64 = 0x0000_2000;
        const CLONE_VFORK: u64 = 0x0000_4000;
        const CLONE_THREAD: u64 = 0x0001_0000;
        const CLONE_UNTRACED: u64 = 0x0080_0000;
        const SIGCHLD: u64 = 17;

        let all_opts = (PTRACE_O_TRACEFORK
            | PTRACE_O_TRACEVFORK
            | PTRACE_O_TRACECLONE
            | PTRACE_O_TRACEVFORKDONE
            | PTRACE_O_TRACEEXIT) as u32;

        // Plain fork -> PTRACE_EVENT_FORK + auto-attach.
        assert_eq!(
            classify_clone_ptrace_event(SIGCHLD, PTRACE_O_TRACEFORK as u32),
            (PTRACE_EVENT_FORK, true)
        );
        assert_eq!(
            classify_clone_ptrace_event(SIGCHLD, PTRACE_O_TRACECLONE as u32),
            (0, false)
        );

        // vfork -> PTRACE_EVENT_VFORK + auto-attach; TRACEVFORKDONE alone does NOT auto-attach.
        assert_eq!(
            classify_clone_ptrace_event(CLONE_VFORK | SIGCHLD, PTRACE_O_TRACEVFORK as u32),
            (PTRACE_EVENT_VFORK, true)
        );
        assert_eq!(
            classify_clone_ptrace_event(CLONE_VFORK | SIGCHLD, PTRACE_O_TRACEVFORKDONE as u32),
            (0, false)
        );

        // Thread clone / non-SIGCHLD clone -> PTRACE_EVENT_CLONE + auto-attach.
        assert_eq!(
            classify_clone_ptrace_event(CLONE_THREAD, PTRACE_O_TRACECLONE as u32),
            (PTRACE_EVENT_CLONE, true)
        );
        assert_eq!(
            classify_clone_ptrace_event(0, PTRACE_O_TRACECLONE as u32),
            (PTRACE_EVENT_CLONE, true)
        );
        assert_eq!(
            classify_clone_ptrace_event(CLONE_THREAD | SIGCHLD, PTRACE_O_TRACECLONE as u32),
            (PTRACE_EVENT_CLONE, true)
        );

        // CLONE_PTRACE auto-attaches even with no PTRACE_O_TRACE* options,
        // without emitting a parent event stop.
        assert_eq!(
            classify_clone_ptrace_event(SIGCHLD | CLONE_PTRACE, 0),
            (0, true)
        );

        // CLONE_UNTRACED suppresses both parent event stops and child auto-attach,
        // even when CLONE_PTRACE and all PTRACE_O_TRACE* options are set.
        assert_eq!(
            classify_clone_ptrace_event(SIGCHLD | CLONE_PTRACE | CLONE_UNTRACED, all_opts),
            (0, false)
        );
        assert_eq!(
            classify_clone_ptrace_event(CLONE_VFORK | SIGCHLD | CLONE_UNTRACED, all_opts),
            (0, false)
        );

        // PTRACE_EVENT_EXIT wait status encoding for PTRACE_GETEVENTMSG.
        assert_eq!(encode_ptrace_exit_eventmsg(0, 0, false), 0);
        assert_eq!(encode_ptrace_exit_eventmsg(42, 0, false), 42 << 8);
        assert_eq!(encode_ptrace_exit_eventmsg(0x1ff, 0, false), 0xff << 8);
        assert_eq!(encode_ptrace_exit_eventmsg(128 + 15, 15, false), 15);
        assert_eq!(encode_ptrace_exit_eventmsg(128 + 11, 11, true), 11 | 0x80);

        // `try_mark_ptrace_stopped_for_exit_locked` must clear a pre-existing
        // `pending_kill` that initiated termination so `wait_for_ptrace_resume`
        // actually parks until the tracer resumes or a fresh SIGKILL arrives.
        let mut proc = Process::new(77, 1, "exit-tracee".into(), 100);
        proc.tracer_pid = Some(1);
        proc.pending_kill.store(true, Ordering::Release);
        assert!(crate::process::try_mark_ptrace_stopped_for_exit_locked(
            &mut proc
        ));
        assert!(proc.ptrace_stopped);
        assert!(!proc.pending_kill.load(Ordering::Acquire));

        // Verify PCB size stays within the 3776-byte budget.
        assert!(core::mem::size_of::<Process>() <= 3776);
    }

    #[test]
    fn ptrace_debugreg_peek_poke_validation_and_atomicity() {
        let mut proc = Process::new(88, 1, "dr-tracee".into(), 100);
        assert!(proc.debug_regs.is_none());
        assert_eq!(proc.active_debug_regs(), None);
        assert_eq!(peek_tracee_debugreg(&proc, 0), Ok(0));
        assert_eq!(peek_tracee_debugreg(&proc, 6), Ok(0));
        assert_eq!(peek_tracee_debugreg(&proc, 7), Ok(0));

        // DR4 and DR5 are reserved and must always return EIO.
        assert_eq!(peek_tracee_debugreg(&proc, 4), Err(SyscallError::EIO));
        assert_eq!(peek_tracee_debugreg(&proc, 5), Err(SyscallError::EIO));
        assert_eq!(
            poke_tracee_debugreg(&mut proc, 4, 0),
            Err(SyscallError::EIO)
        );
        assert_eq!(
            poke_tracee_debugreg(&mut proc, 5, 0),
            Err(SyscallError::EIO)
        );

        // Reject kernel-half and non-canonical addresses in DR0..DR3.
        assert_eq!(
            poke_tracee_debugreg(&mut proc, 0, USER_DEBUG_SPACE_TOP),
            Err(SyscallError::EIO)
        );
        assert_eq!(
            poke_tracee_debugreg(&mut proc, 0, 0xffff_8000_0000_1000),
            Err(SyscallError::EIO)
        );
        assert!(proc.debug_regs.is_none());

        // Write valid watchpoint address to DR0, then arm 8-byte RW watchpoint via DR7
        // using G0 (bit 1) + LE/GE (bits 8..9): G0 normalizes to L0, LE/GE stripped, bit 10 set.
        let wp_addr = 0x0000_0000_0040_2000u64;
        assert_eq!(poke_tracee_debugreg(&mut proc, 0, wp_addr), Ok(()));
        // Slot 0: G0=1 (bit 1), LE|GE=0x300, RW0=11 (read/write, bits 16..17), LEN0=10 (8B, bits 18..19).
        let raw_dr7 = (1u64 << 1) | 0x300 | (0b11 << 16) | (0b10 << 18);
        assert_eq!(poke_tracee_debugreg(&mut proc, 7, raw_dr7), Ok(()));
        let expected_dr7 = (1u64 << 0) | DR7_RESERVED_1 | (0b11 << 16) | (0b10 << 18);
        assert_eq!(peek_tracee_debugreg(&proc, 7), Ok(expected_dr7));
        let active = proc.active_debug_regs().expect("active watchpoint");
        assert_eq!(active.dr[0], wp_addr);
        assert_eq!(active.dr7, expected_dr7);

        // Order-independent range wrap check:
        // 1) With DR7 armed for 8 bytes on slot 0, poking USER_DEBUG_SPACE_TOP - 4 fails atomically.
        assert_eq!(
            poke_tracee_debugreg(&mut proc, 0, USER_DEBUG_SPACE_TOP - 4),
            Err(SyscallError::EIO)
        );
        assert_eq!(peek_tracee_debugreg(&proc, 0), Ok(wp_addr));
        // 2) Setting DR1 = USER_DEBUG_SPACE_TOP - 2 while disabled succeeds, then enabling 4-byte
        //    watchpoint on slot 1 via DR7 fails atomically without disturbing slot 0.
        assert_eq!(
            poke_tracee_debugreg(&mut proc, 1, USER_DEBUG_SPACE_TOP - 2),
            Ok(())
        );
        let bad_wrap_dr7 = expected_dr7 | (1u64 << 2) | (0b01 << 20) | (0b11 << 22);
        assert_eq!(
            poke_tracee_debugreg(&mut proc, 7, bad_wrap_dr7),
            Err(SyscallError::EIO)
        );
        assert_eq!(peek_tracee_debugreg(&proc, 7), Ok(expected_dr7));

        // Reject GD (bit 13), upper 32 bits, I/O breakpoint (RW=10), and exec with LEN!=00.
        assert_eq!(
            poke_tracee_debugreg(&mut proc, 7, expected_dr7 | DR7_GD),
            Err(SyscallError::EIO)
        );
        assert_eq!(
            poke_tracee_debugreg(&mut proc, 7, expected_dr7 | (1u64 << 32)),
            Err(SyscallError::EIO)
        );
        assert_eq!(
            poke_tracee_debugreg(&mut proc, 7, (1u64 << 0) | (0b10 << 16)),
            Err(SyscallError::EIO)
        );
        assert_eq!(
            poke_tracee_debugreg(&mut proc, 7, (1u64 << 0) | (0b00 << 16) | (0b11 << 18)),
            Err(SyscallError::EIO)
        );

        // Reject DR6 > u32::MAX; accept valid u32 virtual DR6.
        assert_eq!(
            poke_tracee_debugreg(&mut proc, 6, (u32::MAX as u64) + 1),
            Err(SyscallError::EIO)
        );
        assert_eq!(poke_tracee_debugreg(&mut proc, 6, 0x01), Ok(()));
        assert_eq!(peek_tracee_debugreg(&proc, 6), Ok(0x01));

        // Clearing all registers to 0 drops the lazily allocated Box.
        assert_eq!(poke_tracee_debugreg(&mut proc, 7, 0), Ok(()));
        assert_eq!(poke_tracee_debugreg(&mut proc, 6, 0), Ok(()));
        assert_eq!(poke_tracee_debugreg(&mut proc, 0, 0), Ok(()));
        assert_eq!(poke_tracee_debugreg(&mut proc, 1, 0), Ok(()));
        assert!(proc.debug_regs.is_none());
    }

    #[test]
    fn ptrace_debug_hit_filters_disabled_slots_and_sets_rf_only_for_exec() {
        let mut dr = crate::process::DebugRegs::default();
        dr.dr[0] = 0x401000;
        dr.dr[1] = 0x602000;
        // Enable slot 0 as exec breakpoint (L0=1, RW0=00, LEN0=00); leave slot 1 disabled.
        dr.dr7 = sanitize_dr7(1u64 << 0).unwrap();

        // Hardware reports B1 (disabled slot 1) only -> must be filtered out (None).
        assert_eq!(classify_hw_debug_hit(&mut dr, 1u64 << 1), None);
        assert_eq!(dr.dr6, 0);

        // Hardware reports B0 (enabled exec slot 0) + B1 (disabled) + BS -> returns exec hit.
        assert_eq!(
            classify_hw_debug_hit(&mut dr, (1u64 << 0) | (1u64 << 1) | DR6_BS),
            Some((0x401000, true))
        );
        assert_eq!(dr.dr6, (1u64 << 0) | DR6_BS);

        // Enable slot 1 as 4-byte write watchpoint (L1=1, RW1=01, LEN1=11) -> non-exec hit.
        dr.dr7 = sanitize_dr7((1u64 << 2) | (0b01 << 20) | (0b11 << 22)).unwrap();
        assert_eq!(
            classify_hw_debug_hit(&mut dr, 1u64 << 1),
            Some((0x602000, false))
        );
        assert_eq!(dr.dr6, 1u64 << 1);

        // Verify TRAP_HWBKPT siginfo wire round-trip preserves si_addr.
        let si_bytes = make_ptrace_trap_siginfo(TRAP_HWBKPT, 0x602000);
        let parsed = crate::signal::SigInfo::from_wire_bytes(Signal::SIGTRAP.as_i32(), &si_bytes);
        assert_eq!(parsed.code, TRAP_HWBKPT);
        assert_eq!(parsed.addr, 0x602000);
    }

    #[test]
    fn shared_cache_write_state_rejects_transient_unmap_and_mprotect() {
        struct DummySharedBacking;
        impl crate::process::MmapFileBacking for DummySharedBacking {
            fn dev_ino(&self) -> (u64, u64) {
                (7, 7)
            }
            fn file_size(&self) -> Result<u64, SyscallError> {
                Ok(0x2000)
            }
            fn read_at(&self, _off: u64, _dst: &mut [u8]) -> Result<usize, SyscallError> {
                Ok(0)
            }
            fn is_writable(&self) -> bool {
                true
            }
        }

        let mut mm = crate::process::MmState::new(0x1000);
        let va = 0x5000_0000usize;
        assert_eq!(shared_cache_write_state(&mm, va), SharedCacheWrite::None);

        let backing: Arc<dyn crate::process::MmapFileBacking> =
            Arc::try_new(DummySharedBacking).unwrap();
        let sfp =
            crate::process::SharedFilePages::try_new(Arc::clone(&backing), true, 0, 1).unwrap();
        let fr =
            crate::process::FileMmapRegion::new(backing, 0, 0x1000, true, 0x1000, Some(sfp), false);
        mm.file_regions.try_insert(va, fr).unwrap();

        // Missing VMA entry fails closed as Transient.
        assert_eq!(
            shared_cache_write_state(&mm, va),
            SharedCacheWrite::Transient
        );

        let base_flags = super::memory::MMAP_REGION_FLAG_SHARED
            | super::memory::MMAP_REGION_FLAG_FILE
            | super::memory::MMAP_REGION_FLAG_PROT_READ
            | super::memory::MMAP_REGION_FLAG_PROT_WRITE;
        let stable = super::memory::MmapEntry::from_len_flags(0x1000, base_flags);
        mm.mmap_regions.try_insert(va, stable).unwrap();
        assert_eq!(
            shared_cache_write_state(&mm, va),
            SharedCacheWrite::MarkDirty
        );

        // Concurrent munmap / mprotect / mremap marks transient before harvesting dirty PTEs.
        mm.mmap_regions
            .try_insert(va, stable.with_pending_unmap())
            .unwrap();
        assert_eq!(
            shared_cache_write_state(&mm, va),
            SharedCacheWrite::Transient
        );

        let mut mprotect_entry = stable;
        mprotect_entry.set_pending_mprotect();
        mm.mmap_regions.try_insert(va, mprotect_entry).unwrap();
        assert_eq!(
            shared_cache_write_state(&mm, va),
            SharedCacheWrite::Transient
        );
    }

    #[test]
    fn ptrace_and_remote_vm_classify_demand_elf_and_bss_pages() {
        struct DummyDemandBacking;
        impl crate::process::MmapFileBacking for DummyDemandBacking {
            fn dev_ino(&self) -> (u64, u64) {
                (9, 9)
            }
            fn file_size(&self) -> Result<u64, SyscallError> {
                Ok(0x2000)
            }
            fn read_at(&self, _off: u64, _dst: &mut [u8]) -> Result<usize, SyscallError> {
                Ok(0)
            }
            fn is_writable(&self) -> bool {
                false
            }
        }

        let _counter_guard = crate::elf_loader::DEMAND_ELF_COUNTER_TEST_LOCK.lock();
        let mut mm = crate::process::MmState::new(0x1000_0000);
        let backing: Arc<dyn crate::process::MmapFileBacking> =
            Arc::try_new(DummyDemandBacking).unwrap();
        let file_base = 0x0040_0000usize;
        let bss_base = 0x0041_0000usize;

        mm.elf_demand_segments = Some(Arc::new(alloc::vec![
            // Read-only file-backed demand segment spanning 3 pages with 0x1200 file bytes
            // (page 0 and page 1 have file bytes; page 2 is pure BSS tail).
            crate::elf_loader::DemandElfSegment::new(
                file_base,
                file_base + 0x3000,
                file_base,
                0,
                0x1200,
                true,
                false,
                true,
                Arc::clone(&backing),
            ),
            // Writable pure anonymous BSS tail (filesz == 0).
            crate::elf_loader::DemandElfSegment::new(
                bss_base,
                bss_base + 0x2000,
                bss_base,
                0,
                0,
                true,
                true,
                false,
                Arc::clone(&backing),
            ),
        ]));

        // Reads: file-backed / partial pages fault in; pure BSS pages synthesize zeros.
        assert_eq!(
            classify_elf_demand_read(&mm, file_base),
            Some(ElfDemandReadAction::FaultIn)
        );
        assert_eq!(
            classify_elf_demand_read(&mm, file_base + 0x1000),
            Some(ElfDemandReadAction::FaultIn)
        );
        assert_eq!(
            classify_elf_demand_read(&mm, file_base + 0x2000),
            Some(ElfDemandReadAction::FillZero)
        );
        assert_eq!(
            classify_elf_demand_read(&mm, bss_base),
            Some(ElfDemandReadAction::FillZero)
        );
        assert_eq!(classify_elf_demand_read(&mm, bss_base + 0x2000), None);

        // Writes: non-forced write to RO segment fails EFAULT; forced ptrace poke faults in
        // with enforce_write = false; writable BSS faults in with enforce_write = !force_write.
        assert_eq!(
            classify_elf_demand_write(&mm, file_base, false),
            Some(Err(SyscallError::EFAULT))
        );
        assert_eq!(
            classify_elf_demand_write(&mm, file_base, true),
            Some(Ok(false))
        );
        assert_eq!(
            classify_elf_demand_write(&mm, bss_base, false),
            Some(Ok(true))
        );
        assert_eq!(
            classify_elf_demand_write(&mm, bss_base, true),
            Some(Ok(false))
        );
        assert_eq!(
            classify_elf_demand_write(&mm, bss_base + 0x2000, false),
            None
        );
    }

    #[test]
    fn try_take_current_syscall_iretq_clears_or_preserves_pending_flag() {
        use crate::process::{
            current_pid, force_init_current_pid, set_current_pid, Process, ProcessNameSnapshot,
            PtraceRipRflags, PROCESS_TABLE,
        };

        struct IretqFixture {
            pid: Option<ProcessId>,
            saved_pid: Option<ProcessId>,
            saved_iretq: bool,
        }
        impl Drop for IretqFixture {
            fn drop(&mut self) {
                let removed = self.pid.and_then(|pid| {
                    let mut table = PROCESS_TABLE.lock();
                    if pid < table.len() {
                        table[pid].take()
                    } else {
                        None
                    }
                });
                drop(removed);
                set_current_pid(self.saved_pid);
                cpu_local::current_cpu().set_syscall_iretq_pending(self.saved_iretq);
            }
        }

        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        force_init_current_pid();
        let saved_pid = current_pid();
        let saved_iretq = cpu_local::current_cpu().has_syscall_iretq_pending();
        let mut fixture = IretqFixture {
            pid: None,
            saved_pid,
            saved_iretq,
        };

        let [pid] = crate::process::reserve_test_pids::<1>();
        fixture.pid = Some(pid);
        let pcb = Process::try_new_pcb(
            pid,
            0,
            ProcessNameSnapshot::from_parts("iretq_try", ""),
            120,
        )
        .expect("iretq test pcb");
        pcb.lock().ptrace_irq_rip_rflags = PtraceRipRflags::Syscall {
            rip: 0x401000,
            rflags: 0x202,
            frame_ptr: 0x7fff_0000,
        };
        let prev_placeholder = {
            let mut table = PROCESS_TABLE.lock();
            table[pid].replace(pcb)
        };
        drop(prev_placeholder);

        set_current_pid(Some(pid));
        cpu_local::current_cpu().set_syscall_iretq_pending(true);

        // 1. PCB contention returns Err(()) and preserves `syscall_iretq_pending`.
        {
            let pcb = crate::process::get_process(pid).expect("pcb present");
            let _held = pcb.lock();
            assert_eq!(try_take_current_syscall_iretq(), Err(()));
            assert!(
                cpu_local::current_cpu().has_syscall_iretq_pending(),
                "contention must preserve syscall_iretq_pending for retry"
            );
        }

        // 2. Uncontended consumption returns Ok(Some(...)) and clears `syscall_iretq_pending`.
        let taken = crate::retry_hosted_contention(|| match try_take_current_syscall_iretq() {
            Err(()) => {
                assert!(cpu_local::current_cpu().has_syscall_iretq_pending());
                None
            }
            Ok(val) => Some(val),
        });
        assert_eq!(taken, Some((0x401000, 0x202, 0x7fff_0000)));
        assert!(
            !cpu_local::current_cpu().has_syscall_iretq_pending(),
            "Ok(Some) must clear per-CPU syscall_iretq_pending"
        );

        // 3. Repeated call with flag re-armed returns Ok(None) and clears `syscall_iretq_pending`.
        cpu_local::current_cpu().set_syscall_iretq_pending(true);
        let second = crate::retry_hosted_contention(|| match try_take_current_syscall_iretq() {
            Err(()) => {
                assert!(cpu_local::current_cpu().has_syscall_iretq_pending());
                None
            }
            Ok(val) => Some(val),
        });
        assert_eq!(second, None);
        assert!(
            !cpu_local::current_cpu().has_syscall_iretq_pending(),
            "Ok(None) must clear per-CPU syscall_iretq_pending"
        );
    }

    #[test]
    fn in_wait_ptrace_job_stop_fatal_abort_unwinds_epoll_waiter_and_blocking_io_admission() {
        use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use mm::heap_admission::{set_current_owner, HeapOwner};
        use mm::HeapClass;

        let _epoll_lock = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _cpu_lock = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        struct OwnerGuard;
        impl Drop for OwnerGuard {
            fn drop(&mut self) {
                set_current_owner(None);
            }
        }
        struct CurrentPidGuard(Option<ProcessId>);
        impl Drop for CurrentPidGuard {
            fn drop(&mut self) {
                crate::process::set_current_pid(self.0);
            }
        }
        struct JobStopHookGuard(usize);
        impl Drop for JobStopHookGuard {
            fn drop(&mut self) {
                let _ = crate::process::swap_job_stop_hook_for_test(self.0);
            }
        }
        struct EmergencyPidGuard {
            pid: ProcessId,
            was_set: bool,
        }
        impl Drop for EmergencyPidGuard {
            fn drop(&mut self) {
                if !self.was_set {
                    crate::process::unregister_emergency_alloc_pid(self.pid);
                }
            }
        }
        struct OwnedSlotGuard(ProcessId);
        impl Drop for OwnedSlotGuard {
            fn drop(&mut self) {
                let taken = {
                    let mut table = crate::process::PROCESS_TABLE.lock();
                    table.get_mut(self.0).and_then(Option::take)
                };
                drop(taken);
            }
        }

        let [pid] = crate::process::reserve_test_pids::<1>();
        // Install slot and emergency-bitmap cleanup guards IMMEDIATELY so any
        // subsequent allocation failure cannot strand the reserved slot.
        let _slot_guard = OwnedSlotGuard(pid);
        let _emerg_guard = EmergencyPidGuard {
            pid,
            was_set: crate::process::is_emergency_alloc_pid(pid),
        };
        let task = remote_vm_task(pid);
        {
            let mut p = task.lock();
            p.ptrace_injected_sig = Some(Signal::SIGSTOP);
        }
        let prev_placeholder = {
            let mut table = crate::process::PROCESS_TABLE.lock();
            table[pid].replace(Arc::clone(&task))
        };
        drop(prev_placeholder);
        let _pid_guard = CurrentPidGuard(current_pid());
        crate::process::set_current_pid(Some(pid));

        // Hook `notify_job_stopped` to inject a fatal SIGKILL when the task
        // enters the job-control stop barrier inside `finish_wait_after_ptrace_resume`.
        static TARGET_PID: AtomicUsize = AtomicUsize::new(0);
        static FIRED: AtomicBool = AtomicBool::new(false);
        fn inject_sigkill_on_job_stop(stopped_pid: ProcessId) {
            if stopped_pid == TARGET_PID.load(Ordering::Acquire)
                && !FIRED.swap(true, Ordering::AcqRel)
            {
                if let Some(proc_arc) = get_process(stopped_pid) {
                    let mut p = proc_arc.lock();
                    let _ = crate::process::request_deferred_sigkill_locked(&mut p, 1);
                }
            }
        }
        TARGET_PID.store(pid, Ordering::Release);
        FIRED.store(false, Ordering::Release);
        let prev_hook = crate::process::swap_job_stop_hook_for_test(
            inject_sigkill_on_job_stop as *const () as usize,
        );
        let _hook_guard = JobStopHookGuard(prev_hook);

        let owner = HeapOwner::try_new().expect("private heap owner");
        set_current_owner(Some(Arc::clone(&owner)));
        let _owner_guard = OwnerGuard;
        assert!(owner.is_empty());

        let waiters_before = crate::wait_key::active_epoll_waiters_for_test();
        let action = {
            let _buf = crate::syscall::helpers::try_admitted_vec::<u64>(HeapClass::BlockingIo, 64)
                .expect("admitted BlockingIo buffer");
            let _waiter_guard = crate::wait_key::enter_epoll_wait();
            assert!(!owner.is_empty(), "BlockingIo admission must be active");
            assert_eq!(
                crate::wait_key::active_epoll_waiters_for_test(),
                waiters_before + 1
            );
            finish_wait_after_ptrace_resume(pid)
        };

        assert!(
            matches!(action, WaitPtraceAction::AbortToSyscallExit),
            "fatal SIGKILL during in-wait ptrace job-control stop must unwind to syscall exit"
        );
        assert!(FIRED.load(Ordering::Acquire));
        assert_eq!(
            crate::wait_key::active_epoll_waiters_for_test(),
            waiters_before,
            "EpollWaiterGuard must drop and restore ACTIVE_EPOLL_WAITERS"
        );
        assert!(
            owner.is_empty(),
            "admitted HeapClass::BlockingIo buffer must drop and release admission"
        );
        assert!(
            crate::process::has_pending_process_exit(pid),
            "pending fatal exit must remain queued for syscall-return consumption"
        );
        assert_eq!(
            crate::process::take_pending_process_exit(pid),
            Some(128 + 9)
        );
        assert_eq!(task.lock().thread_group.coredump_outcome(), (9, false));
    }

    /// Regression test for #469 / PR #850: `poke_tracee_word` and
    /// `write_remote_vm_chunk` must reject writes targeting the internal
    /// `EXEC_STUB_VA` trampoline page fail-closed (`EIO` / `EFAULT`), and
    /// `is_protected_remote_write_page` must classify `EXEC_STUB_VA` as protected.
    #[test]
    fn poke_tracee_word_and_write_remote_vm_chunk_reject_exec_stub_va() {
        let caller_pid: ProcessId = 7790;
        let caller_gen: u64 = 42;
        let target = remote_vm_task(7791);
        let root_ns = Arc::clone(&crate::user_namespace::ROOT_USER_NAMESPACE);
        let exec_stub_va = super::super::exec::EXEC_STUB_VA;

        // 1. Untraced target fails with ESRCH before reaching EXEC_STUB_VA.
        assert_eq!(
            poke_tracee_word(
                &target,
                caller_pid,
                caller_gen,
                true,
                &root_ns,
                exec_stub_va,
                0xdead_beef,
            ),
            Err(SyscallError::ESRCH)
        );

        // Attach tracer and mark target ptrace-stopped with valid mm_root.
        {
            let mut p = target.lock();
            p.tracer_pid = Some(caller_pid);
            p.tracer_generation = caller_gen;
            p.ptrace_stopped = true;
            p.state = ProcessState::Stopped;
            p.memory_space = 0x1000;
            let mut mm = p.mm.lock();
            mm.dumpable = true;
            mm.vvar_va = 0x7fff_f000_0000;
            mm.vdso_va = 0x7fff_f000_1000;
        }

        // 2. `poke_tracee_word` rejects writes at `EXEC_STUB_VA` and within that page with `EIO`.
        assert_eq!(
            poke_tracee_word(
                &target,
                caller_pid,
                caller_gen,
                true,
                &root_ns,
                exec_stub_va,
                0x9090_9090_9090_9090,
            ),
            Err(SyscallError::EIO)
        );
        assert_eq!(
            poke_tracee_word(
                &target,
                caller_pid,
                caller_gen,
                true,
                &root_ns,
                exec_stub_va + 0xff8,
                0x1122_3344_5566_7788,
            ),
            Err(SyscallError::EIO)
        );

        // 3. `write_remote_vm_chunk` rejects direct and straddling writes into
        //    `EXEC_STUB_VA` with `EFAULT` (even with `expected_mm_ptr == 0`,
        //    which would return `ESRCH` if the span guard had not fired first).
        let payload = [0xAAu8; 8];
        let mut cow_batch = RemoteCowFlushBatch::new();
        for addr in [
            exec_stub_va as usize,
            (exec_stub_va as usize) + 0x100,
            (exec_stub_va as usize) - 4,
        ] {
            assert_eq!(
                write_remote_vm_chunk(
                    &target,
                    0,
                    0,
                    None,
                    None,
                    caller_pid,
                    addr,
                    &payload,
                    true,
                    &root_ns,
                    false,
                    false,
                    &mut cow_batch,
                ),
                Err(SyscallError::EFAULT),
                "write_remote_vm_chunk must reject EXEC_STUB_VA addr {:#x} with EFAULT",
                addr
            );
        }

        // 4. Per-page protection helper protects EXEC_STUB_VA, vvar, vdso,
        //    while allowing ordinary user stack/code pages.
        let proc_guard = target.lock();
        let mm = proc_guard.mm.lock();
        let dummy_frame = PhysFrame::containing_address(PhysAddr::new(0x10_0000));
        assert!(is_protected_remote_write_page(
            &mm,
            exec_stub_va as usize,
            dummy_frame
        ));
        assert!(is_protected_remote_write_page(
            &mm,
            0x7fff_f000_0000,
            dummy_frame
        ));
        assert!(is_protected_remote_write_page(
            &mm,
            0x7fff_f000_1000,
            dummy_frame
        ));
        assert!(!is_protected_remote_write_page(
            &mm,
            (exec_stub_va as usize) - 0x1000,
            dummy_frame
        ));
        assert!(!is_protected_remote_write_page(&mm, 0x40_0000, dummy_frame));
    }

    #[test]
    fn ptrace_get_syscall_info_entry_exit_and_none() {
        let [pid] = crate::process::reserve_test_pids::<1>();
        let task = remote_vm_task(pid);
        let mut proc = task.lock();

        // Allocate a properly aligned fake kernel stack holding a valid
        // `SyscallFrame` so `tracee_saved_frame_mut` / `read_tracee_regs`
        // succeeds in hosted tests without misaligned pointer UB.
        let mut fake_stack = alloc::vec![0u64; 512];
        let stack_lo = fake_stack.as_mut_ptr() as usize;
        let frame_ptr = (stack_lo + 1024) as *mut crate::SyscallFrame;
        unsafe {
            core::ptr::write(
                frame_ptr,
                crate::SyscallFrame {
                    r15: 0,
                    r14: 0,
                    r13: 0,
                    r12: 0,
                    rbp: 0,
                    rbx: 0,
                    r11: 0x202,
                    r10: 0x4444,
                    r9: 0x6666,
                    r8: 0x5555,
                    rax: (-38i64) as u64,  // -ENOSYS on entry
                    rcx: 0x0000_0040_1234, // user RIP
                    rdx: 0x3333,
                    rsi: 0x2222,
                    rdi: 0x1111,
                    rsp: 0x0000_7fff_f000,
                },
            );
        }
        proc.kernel_stack = x86_64::VirtAddr::new(stack_lo as u64);
        proc.kernel_stack_top = x86_64::VirtAddr::new((stack_lo + 4096) as u64);
        proc.saved_frame_ptr = frame_ptr as u64;
        proc.saved_frame_owner = proc.pid as u64;
        proc.ptrace_orig_rax = 1; // SYS_write

        // 1. Syscall-entry stop -> op=ENTRY, size=80, nr=1, args[0..6].
        proc.ptrace_stopped = true;
        proc.ptrace_in_signal_stop = false;
        proc.ptrace_stop_event_code = 0;
        proc.ptrace_stop_sig = Signal::SIGTRAP.as_u8() | 0x80;
        proc.ptrace_eventmsg = PTRACE_EVENTMSG_SYSCALL_ENTRY;
        let (buf, sz) = build_ptrace_syscall_info(&proc).expect("entry info");
        assert_eq!(sz, PTRACE_SYSCALL_INFO_ENTRY_BYTES);
        assert_eq!(buf[0], PTRACE_SYSCALL_INFO_ENTRY);
        assert_eq!(
            u32::from_le_bytes(buf[4..8].try_into().unwrap()),
            PTRACE_AUDIT_ARCH_X86_64
        );
        assert_eq!(
            u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            0x0000_0040_1234
        );
        assert_eq!(
            u64::from_le_bytes(buf[16..24].try_into().unwrap()),
            0x0000_7fff_f000
        );
        assert_eq!(u64::from_le_bytes(buf[24..32].try_into().unwrap()), 1);
        assert_eq!(u64::from_le_bytes(buf[32..40].try_into().unwrap()), 0x1111);
        assert_eq!(u64::from_le_bytes(buf[40..48].try_into().unwrap()), 0x2222);
        assert_eq!(u64::from_le_bytes(buf[48..56].try_into().unwrap()), 0x3333);
        assert_eq!(u64::from_le_bytes(buf[56..64].try_into().unwrap()), 0x4444);
        assert_eq!(u64::from_le_bytes(buf[64..72].try_into().unwrap()), 0x5555);
        assert_eq!(u64::from_le_bytes(buf[72..80].try_into().unwrap()), 0x6666);

        // 2. Syscall-exit stop (error -ENOENT = -2) -> op=EXIT, size=33, is_error=1.
        unsafe {
            (*frame_ptr).rax = (-2i64) as u64;
        }
        proc.ptrace_eventmsg = PTRACE_EVENTMSG_SYSCALL_EXIT;
        let (buf_err, sz_err) = build_ptrace_syscall_info(&proc).expect("exit err info");
        assert_eq!(sz_err, PTRACE_SYSCALL_INFO_EXIT_BYTES);
        assert_eq!(buf_err[0], PTRACE_SYSCALL_INFO_EXIT);
        assert_eq!(i64::from_le_bytes(buf_err[24..32].try_into().unwrap()), -2);
        assert_eq!(buf_err[32], 1);

        // 3. Syscall-exit stop (success 9) -> op=EXIT, size=33, is_error=0.
        unsafe {
            (*frame_ptr).rax = 9;
        }
        let (buf_ok, sz_ok) = build_ptrace_syscall_info(&proc).expect("exit ok info");
        assert_eq!(sz_ok, PTRACE_SYSCALL_INFO_EXIT_BYTES);
        assert_eq!(buf_ok[0], PTRACE_SYSCALL_INFO_EXIT);
        assert_eq!(i64::from_le_bytes(buf_ok[24..32].try_into().unwrap()), 9);
        assert_eq!(buf_ok[32], 0);

        // 4. Plain SIGTRAP (without PTRACE_O_TRACESYSGOOD 0x80) -> op=NONE, size=24.
        proc.ptrace_stop_event_code = 0;
        proc.ptrace_stop_sig = Signal::SIGTRAP.as_u8();
        proc.ptrace_eventmsg = PTRACE_EVENTMSG_SYSCALL_ENTRY;
        let (buf_plain, sz_plain) = build_ptrace_syscall_info(&proc).expect("plain trap info");
        assert_eq!(sz_plain, PTRACE_SYSCALL_INFO_NONE_BYTES);
        assert_eq!(buf_plain[0], PTRACE_SYSCALL_INFO_NONE);

        // 5. PTRACE_EVENT_STOP -> op=NONE, size=24.
        proc.ptrace_stop_event_code = PTRACE_EVENT_STOP;
        proc.ptrace_stop_sig = Signal::SIGTRAP.as_u8();
        proc.ptrace_eventmsg = 0;
        let (buf_none, sz_none) = build_ptrace_syscall_info(&proc).expect("event_stop info");
        assert_eq!(sz_none, PTRACE_SYSCALL_INFO_NONE_BYTES);
        assert_eq!(buf_none[0], PTRACE_SYSCALL_INFO_NONE);

        // 6. PTRACE_EVENT_SECCOMP -> op=SECCOMP, size=84, ret_data=0x1337.
        proc.ptrace_stop_event_code = PTRACE_EVENT_SECCOMP;
        proc.ptrace_stop_sig = Signal::SIGTRAP.as_u8();
        proc.ptrace_eventmsg = 0x1337;
        let (buf_sec, sz_sec) = build_ptrace_syscall_info(&proc).expect("seccomp info");
        assert_eq!(sz_sec, PTRACE_SYSCALL_INFO_SECCOMP_BYTES);
        assert_eq!(buf_sec[0], PTRACE_SYSCALL_INFO_SECCOMP);
        assert_eq!(
            u32::from_le_bytes(buf_sec[80..84].try_into().unwrap()),
            0x1337
        );
    }

    #[test]
    fn ptrace_interrupt_unwinds_blocked_wait_without_syscall_stop() {
        let [pid] = crate::process::reserve_test_pids::<1>();
        let task = remote_vm_task(pid);
        crate::process::insert_process_for_test(pid, Arc::clone(&task));
        struct Cleanup(ProcessId, crate::process::ProcessArc);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                dec_active_ptrace_count();
                crate::process::remove_process_for_test(self.0, &self.1);
            }
        }
        inc_active_ptrace_count();
        let _cleanup = Cleanup(pid, Arc::clone(&task));

        {
            let mut p = task.lock();
            p.tracer_pid = Some(999);
            p.ptrace_seized = true;
            p.ptrace_syscall_stop = false; // NOT in PTRACE_SYSCALL yet!
            p.ptrace_request_stop_sig = Signal::SIGTRAP.as_u8();
            p.ptrace_stop_event_code = PTRACE_EVENT_STOP;
        }

        // `PTRACE_INTERRUPT` must unwind the interruptible wait immediately and
        // arm `ptrace_interrupt_restart` even when `ptrace_syscall_stop == false`.
        let act = maybe_handle_ptrace_stop_in_wait(pid);
        assert!(matches!(act, WaitPtraceAction::AbortToSyscallExit));
        assert!(task.lock().ptrace_interrupt_restart);
    }

    #[test]
    fn ptrace_get_syscall_info_syscall_dispatch_errors_and_signal_stop_none() {
        let _cpu_lock = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        struct Cleanup {
            saved_pid: Option<ProcessId>,
            pids: [(ProcessId, ProcessArc); 3],
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                set_current_pid(self.saved_pid);
                for (pid, arc) in &self.pids {
                    let chain = core::mem::replace(
                        &mut arc.lock().pid_ns_chain,
                        mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                    );
                    crate::pid_namespace::detach_pid_chain(chain.as_slice(), *pid);
                    crate::process::remove_process_for_test(*pid, arc);
                }
            }
        }

        let [tracer_pid, other_tracer_pid, tracee_pid] = crate::process::reserve_test_pids::<3>();
        let tracer = remote_vm_task(tracer_pid);
        let other_tracer = remote_vm_task(other_tracer_pid);
        let tracee = remote_vm_task(tracee_pid);
        crate::process::insert_process_for_test(tracer_pid, Arc::clone(&tracer));
        crate::process::insert_process_for_test(other_tracer_pid, Arc::clone(&other_tracer));
        crate::process::insert_process_for_test(tracee_pid, Arc::clone(&tracee));
        let _cleanup = Cleanup {
            saved_pid: current_pid(),
            pids: [
                (tracer_pid, Arc::clone(&tracer)),
                (other_tracer_pid, Arc::clone(&other_tracer)),
                (tracee_pid, Arc::clone(&tracee)),
            ],
        };
        tracee.lock().pid_ns_chain = crate::pid_namespace::assign_pid_chain(
            crate::pid_namespace::ROOT_PID_NAMESPACE.clone(),
            tracee_pid,
        )
        .expect("assign tracee root pid chain");

        let mut fake_stack = alloc::vec![0u8; 4096];
        let stack_lo = fake_stack.as_mut_ptr() as usize;
        let frame_ptr = (stack_lo + 1024) as *mut crate::SyscallFrame;
        unsafe {
            core::ptr::write(
                frame_ptr,
                crate::SyscallFrame {
                    r15: 0,
                    r14: 0,
                    r13: 0,
                    r12: 0,
                    rbp: 0,
                    rbx: 0,
                    r11: 0x202,
                    r10: 0x44,
                    r9: 0x66,
                    r8: 0x55,
                    rax: (-38i64) as u64,
                    rcx: 0x0000_0040_2000,
                    rdx: 0x33,
                    rsi: 0x22,
                    rdi: 0x11,
                    rsp: 0x0000_7fff_e000,
                },
            );
        }

        let tracer_gen = tracer.lock().generation;
        {
            let mut t = tracee.lock();
            t.kernel_stack = x86_64::VirtAddr::new(stack_lo as u64);
            t.kernel_stack_top = x86_64::VirtAddr::new((stack_lo + 4096) as u64);
            t.saved_frame_ptr = frame_ptr as u64;
            t.saved_frame_owner = t.pid as u64;
            t.tracer_pid = Some(tracer_pid);
            t.tracer_generation = tracer_gen;
            t.ptrace_orig_rax = 39; // SYS_getpid
            t.ptrace_stopped = true;
            t.ptrace_in_signal_stop = false;
            t.ptrace_stop_event_code = 0;
            t.ptrace_stop_sig = Signal::SIGTRAP.as_u8() | 0x80;
            t.ptrace_eventmsg = PTRACE_EVENTMSG_SYSCALL_ENTRY;
        }

        // 1. Stopped at syscall-entry with user_size=0 returns Ok(80).
        set_current_pid(Some(tracer_pid));
        assert_eq!(
            sys_ptrace(PTRACE_GET_SYSCALL_INFO, tracee_pid as i32, 0, 0),
            Ok(PTRACE_SYSCALL_INFO_ENTRY_BYTES)
        );

        // 2. Not ptrace_stopped -> ESRCH.
        tracee.lock().ptrace_stopped = false;
        assert_eq!(
            sys_ptrace(PTRACE_GET_SYSCALL_INFO, tracee_pid as i32, 0, 0),
            Err(SyscallError::ESRCH)
        );
        tracee.lock().ptrace_stopped = true;

        // 3. Wrong tracer -> ESRCH.
        set_current_pid(Some(other_tracer_pid));
        assert_eq!(
            sys_ptrace(PTRACE_GET_SYSCALL_INFO, tracee_pid as i32, 0, 0),
            Err(SyscallError::ESRCH)
        );

        // 4. ptrace_in_signal_stop == true must return PTRACE_SYSCALL_INFO_NONE (24B)
        //    even when stop_sig is SIGTRAP and eventmsg is PTRACE_EVENTMSG_SYSCALL_ENTRY.
        set_current_pid(Some(tracer_pid));
        {
            let mut t = tracee.lock();
            t.ptrace_in_signal_stop = true;
            t.ptrace_stop_event_code = 0;
            t.ptrace_stop_sig = Signal::SIGTRAP.as_u8();
            t.ptrace_eventmsg = PTRACE_EVENTMSG_SYSCALL_ENTRY;
            let (buf, sz) = build_ptrace_syscall_info(&t).expect("signal-stop info");
            assert_eq!(sz, PTRACE_SYSCALL_INFO_NONE_BYTES);
            assert_eq!(buf[0], PTRACE_SYSCALL_INFO_NONE);
        }
        assert_eq!(
            sys_ptrace(PTRACE_GET_SYSCALL_INFO, tracee_pid as i32, 0, 0),
            Ok(PTRACE_SYSCALL_INFO_NONE_BYTES)
        );
    }

    #[test]
    fn ptrace_seize_on_job_control_stopped_tracee_queues_event_stop() {
        let _cpu_lock = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        lsm::init();
        lsm::register_context_provider(
            crate::lsm_get_pid,
            crate::lsm_get_credentials,
            crate::lsm_get_ticks,
        );
        lsm::register_tgid_provider(crate::lsm_get_tgid);
        lsm::register_subject_provider(crate::lsm_get_subject);

        struct Cleanup {
            saved_pid: Option<ProcessId>,
            tracer: (ProcessId, ProcessArc),
            tracee: (ProcessId, ProcessArc),
            attached: bool,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                set_current_pid(self.saved_pid);
                if self.attached {
                    dec_active_ptrace_count();
                }
                for (pid, arc) in [&self.tracee, &self.tracer] {
                    let chain = core::mem::replace(
                        &mut arc.lock().pid_ns_chain,
                        mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                    );
                    crate::pid_namespace::detach_pid_chain(chain.as_slice(), *pid);
                }
                crate::process::remove_process_for_test(self.tracee.0, &self.tracee.1);
                crate::process::remove_process_for_test(self.tracer.0, &self.tracer.1);
            }
        }

        let [tracer_pid, tracee_pid] = crate::process::reserve_test_pids::<2>();
        let tracer = remote_vm_task(tracer_pid);
        let tracee = remote_vm_task(tracee_pid);
        crate::process::insert_process_for_test(tracer_pid, Arc::clone(&tracer));
        crate::process::insert_process_for_test(tracee_pid, Arc::clone(&tracee));
        let mut cleanup = Cleanup {
            saved_pid: current_pid(),
            tracer: (tracer_pid, Arc::clone(&tracer)),
            tracee: (tracee_pid, Arc::clone(&tracee)),
            attached: false,
        };
        tracee.lock().pid_ns_chain = crate::pid_namespace::assign_pid_chain(
            crate::pid_namespace::ROOT_PID_NAMESPACE.clone(),
            tracee_pid,
        )
        .expect("assign tracee root pid chain");

        {
            let mut t = tracee.lock();
            t.stopped = true;
            t.state = ProcessState::Stopped;
            t.ptrace_group_stop_sig = Signal::SIGSTOP.as_u8();
        }

        set_current_pid(Some(tracer_pid));
        assert_eq!(sys_ptrace(PTRACE_SEIZE, tracee_pid as i32, 0, 0), Ok(0));
        cleanup.attached = true;

        let t = tracee.lock();
        assert_eq!(t.tracer_pid, Some(tracer_pid));
        assert!(t.ptrace_seized);
        assert!(t.ptrace_in_group_stop);
        assert_eq!(t.ptrace_stop_event_code, PTRACE_EVENT_STOP);
        assert_eq!(t.ptrace_request_stop_sig, Signal::SIGSTOP.as_u8());
        let expected_si_code = ((PTRACE_EVENT_STOP as i32) << 8) | (Signal::SIGSTOP.as_u8() as i32);
        assert_eq!(
            i32::from_le_bytes(t.ptrace_siginfo[8..12].try_into().unwrap()),
            expected_si_code
        );
        assert!(t.ptrace_siginfo_valid);
        assert!(t.ptrace_siginfo_uid_pending);
        assert_eq!(t.state, ProcessState::Ready);
    }

    #[test]
    fn maybe_ptrace_syscall_exit_stop_suppresses_spurious_exit_after_request_stop() {
        use core::sync::atomic::{AtomicUsize, Ordering};

        let _cpu_lock = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        struct Cleanup {
            saved_pid: Option<ProcessId>,
            prev_hook: usize,
            tracer: (ProcessId, ProcessArc),
            tracee: (ProcessId, ProcessArc),
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = crate::process::swap_job_stop_hook_for_test(self.prev_hook);
                set_current_pid(self.saved_pid);
                dec_active_ptrace_count();
                crate::process::remove_process_for_test(self.tracee.0, &self.tracee.1);
                crate::process::remove_process_for_test(self.tracer.0, &self.tracer.1);
            }
        }

        let [tracer_pid, tracee_pid] = crate::process::reserve_test_pids::<2>();
        let tracer = remote_vm_task(tracer_pid);
        let tracee = remote_vm_task(tracee_pid);
        crate::process::insert_process_for_test(tracer_pid, Arc::clone(&tracer));
        crate::process::insert_process_for_test(tracee_pid, Arc::clone(&tracee));
        inc_active_ptrace_count();

        static HOOK_TARGET_PID: AtomicUsize = AtomicUsize::new(0);
        static STOP_COUNT: AtomicUsize = AtomicUsize::new(0);
        static SECOND_STOP_EVENTMSG: AtomicUsize = AtomicUsize::new(0);

        fn resume_with_ptrace_syscall(stopped_pid: ProcessId) {
            if stopped_pid != HOOK_TARGET_PID.load(Ordering::Acquire) {
                return;
            }
            let prev = STOP_COUNT.load(Ordering::Acquire);
            STOP_COUNT.store(prev + 1, Ordering::Release);
            if let Some(arc) = get_process(stopped_pid) {
                let mut p = arc.lock();
                if prev == 1 {
                    SECOND_STOP_EVENTMSG.store(p.ptrace_eventmsg as usize, Ordering::Release);
                }
                // Simulate tracer resuming from stop via PTRACE_SYSCALL.
                p.ptrace_syscall_stop = true;
                p.ptrace_stopped = false;
                p.ptrace_listening = false;
                p.state = ProcessState::Running;
            }
        }

        HOOK_TARGET_PID.store(tracee_pid, Ordering::Release);
        STOP_COUNT.store(0, Ordering::Release);
        SECOND_STOP_EVENTMSG.store(0, Ordering::Release);
        let prev_hook = crate::process::swap_job_stop_hook_for_test(
            resume_with_ptrace_syscall as *const () as usize,
        );
        let _cleanup = Cleanup {
            saved_pid: current_pid(),
            prev_hook,
            tracer: (tracer_pid, Arc::clone(&tracer)),
            tracee: (tracee_pid, Arc::clone(&tracee)),
        };

        let mut fake_stack = alloc::vec![0u8; 4096];
        let stack_lo = fake_stack.as_mut_ptr() as usize;
        let frame_ptr = (stack_lo + 1024) as *mut crate::SyscallFrame;
        unsafe {
            core::ptr::write(
                frame_ptr,
                crate::SyscallFrame {
                    r15: 0,
                    r14: 0,
                    r13: 0,
                    r12: 0,
                    rbp: 0,
                    rbx: 0,
                    r11: 0x202,
                    r10: 0,
                    r9: 0,
                    r8: 0,
                    rax: 35, // SYS_nanosleep
                    rcx: 0x0000_0040_3000,
                    rdx: 0,
                    rsi: 0,
                    rdi: 0,
                    rsp: 0x0000_7fff_d000,
                },
            );
        }

        let tracer_gen = tracer.lock().generation;
        {
            let mut t = tracee.lock();
            t.kernel_stack = x86_64::VirtAddr::new(stack_lo as u64);
            t.kernel_stack_top = x86_64::VirtAddr::new((stack_lo + 4096) as u64);
            t.saved_frame_ptr = frame_ptr as u64;
            t.saved_frame_owner = t.pid as u64;
            t.tracer_pid = Some(tracer_pid);
            t.tracer_generation = tracer_gen;
            t.ptrace_seized = true;
            t.ptrace_syscall_stop = false; // entered_with_syscall_stop == false
            t.ptrace_interrupt_restart = true;
            t.ptrace_request_stop_sig = Signal::SIGTRAP.as_u8();
            t.ptrace_stop_event_code = PTRACE_EVENT_STOP;
        }
        set_current_pid(Some(tracee_pid));

        // 1. Entering exit without `ptrace_syscall_stop`: request stop runs and
        //    resuming sets `ptrace_syscall_stop = true`, yet no spurious second
        //    syscall-exit stop may occur for this syscall.
        let mut ret_val = SyscallError::EINTR.as_i64();
        let mut restart_nr = Some((35u64, false));
        assert_eq!(
            maybe_ptrace_syscall_exit_stop(tracee_pid, &mut ret_val, &mut restart_nr),
            None
        );
        assert_eq!(
            STOP_COUNT.load(Ordering::Acquire),
            1,
            "resuming request stop with PTRACE_SYSCALL must not trigger a spurious syscall-exit stop when entered_with_syscall_stop == false"
        );
        assert!(tracee.lock().ptrace_syscall_stop);

        // 2. Positive control: when entered_with_syscall_stop == true (and not
        //    interrupt_syscall_first), a request stop followed by PTRACE_SYSCALL
        //    resume DOES still deliver the syscall-exit stop.
        STOP_COUNT.store(0, Ordering::Release);
        SECOND_STOP_EVENTMSG.store(0, Ordering::Release);
        {
            let mut t = tracee.lock();
            t.ptrace_syscall_stop = true;
            t.ptrace_interrupt_restart = false;
            t.ptrace_request_stop_sig = Signal::SIGTRAP.as_u8();
            t.ptrace_stop_event_code = PTRACE_EVENT_STOP;
        }
        let mut ret_val2 = 0i64;
        let mut restart_nr2 = None;
        assert_eq!(
            maybe_ptrace_syscall_exit_stop(tracee_pid, &mut ret_val2, &mut restart_nr2),
            None
        );
        assert_eq!(STOP_COUNT.load(Ordering::Acquire), 2);
        assert_eq!(
            SECOND_STOP_EVENTMSG.load(Ordering::Acquire),
            PTRACE_EVENTMSG_SYSCALL_EXIT as usize
        );
    }

    #[test]
    fn ptrace_seized_group_stop_does_not_unwind_wait_and_listen_sigcont_wakes() {
        let [pid] = crate::process::reserve_test_pids::<1>();
        let task = remote_vm_task(pid);
        crate::process::insert_process_for_test(pid, Arc::clone(&task));
        struct Cleanup(ProcessId, crate::process::ProcessArc);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                dec_active_ptrace_count();
                crate::process::remove_process_for_test(self.0, &self.1);
            }
        }
        inc_active_ptrace_count();
        let _cleanup = Cleanup(pid, Arc::clone(&task));

        // 1. Seized group-stop (`ptrace_in_group_stop == true`) must NOT arm
        //    `ptrace_interrupt_restart` as an interrupt unwind.
        {
            let mut p = task.lock();
            p.tracer_pid = Some(999);
            p.ptrace_seized = true;
            p.ptrace_in_group_stop = true;
            p.ptrace_request_stop_sig = Signal::SIGSTOP.as_u8();
            p.ptrace_stop_event_code = PTRACE_EVENT_STOP;
        }
        let act = maybe_handle_ptrace_stop_in_wait(pid);
        assert!(!matches!(act, WaitPtraceAction::AbortToSyscallExit));
        assert!(!task.lock().ptrace_interrupt_restart);

        // 2. SMP `PTRACE_LISTEN` + `SIGCONT` race while task is still `Ready`
        //    and `!stopped` must still clear `ptrace_listening` and queue
        //    `PTRACE_EVENT_STOP`.
        {
            let mut p = task.lock();
            let gen = p.generation;
            p.state = ProcessState::Ready;
            p.stopped = false;
            p.ptrace_stopped = false;
            p.ptrace_listening = true;
            p.ptrace_request_stop_sig = 0;
            p.ptrace_stop_event_code = 0;
            let woke = crate::process::resume_job_control_locked(&mut p, pid, gen);
            assert!(woke);
            assert!(!p.ptrace_listening);
            assert_eq!(p.ptrace_request_stop_sig, Signal::SIGTRAP.as_u8());
            assert_eq!(p.ptrace_stop_event_code, PTRACE_EVENT_STOP);
        }
    }
}
