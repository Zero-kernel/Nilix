//! Linux `ptrace(2)` (syscall 101) process tracing implementation.
//!
//! Enforces Linux `PTRACE_MODE_ATTACH_REALCREDS` DAC authorization, dumpable &
//! user-namespace boundary checks, Phase-2 TOCTOU re-verification under the
//! target PCB lock, and mandatory `lsm::hook_ptrace(..., ATTACH)` mediation
//! outside all PCB locks.

use super::*;
use crate::fork::{cow_flag, cow_readonly_flag, CowPageRelease, CowUniqueClaim, PAGE_REF_COUNT};
use crate::process::{
    bump_syscall_slow_event_seq, current_pid, dec_active_ptrace_count, get_process,
    inc_active_ptrace_count, notify_tracer_of_ptrace_event, resume_job_control_locked,
    try_mark_job_control_stopped_locked, Process, ProcessArc, ProcessId, ProcessState,
};
use crate::signal::Signal;
use crate::usercopy::MMAP_MIN_ADDR;
use alloc::sync::Arc;
use core::mem::size_of;
use mm::memory::FrameAllocator;
use mm::page_table::with_user_root_manager;
use x86_64::structures::paging::{Page, PageTableFlags, PhysFrame};
use x86_64::VirtAddr;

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
pub const PTRACE_ATTACH: i64 = 16;
pub const PTRACE_DETACH: i64 = 17;
pub const PTRACE_SYSCALL: i64 = 24;
pub const PTRACE_SETOPTIONS: i64 = 0x4200;
pub const PTRACE_GETEVENTMSG: i64 = 0x4201;
pub const PTRACE_GETSIGINFO: i64 = 0x4202;
pub const PTRACE_SETSIGINFO: i64 = 0x4203;
pub const PTRACE_SEIZE: i64 = 0x4206;
pub const PTRACE_INTERRUPT: i64 = 0x4207;
pub const PTRACE_LISTEN: i64 = 0x4208;

/// Valid Linux `PTRACE_O_*` option mask.
pub const PTRACE_O_MASK: u64 = 0x0030_00ff;

/// Ring-3 segment selectors (matching `arch/gdt.rs`).
const USER_CS: u64 = 0x23;
const USER_SS: u64 = 0x1b;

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
const USER_STRUCT_MAX_BYTES: u64 = 912;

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
fn read_tracee_regs(proc: &Process) -> UserRegs {
    let mut r = UserRegs::default();
    if let Some(frame_ptr) = tracee_saved_frame_mut(proc) {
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
        r.words[15] = f.rax; // orig_rax
        r.words[16] = f.rcx; // user RIP saved in RCX by SYSCALL
        r.words[17] = USER_CS;
        r.words[18] = f.r11; // user RFLAGS saved in R11 by SYSCALL
        r.words[19] = f.rsp;
        r.words[20] = USER_SS;
    } else {
        let c = &proc.context;
        r.words[0] = c.r15;
        r.words[1] = c.r14;
        r.words[2] = c.r13;
        r.words[3] = c.r12;
        r.words[4] = c.rbp;
        r.words[5] = c.rbx;
        r.words[6] = c.r11;
        r.words[7] = c.r10;
        r.words[8] = c.r9;
        r.words[9] = c.r8;
        r.words[10] = c.rax;
        r.words[11] = c.rcx;
        r.words[12] = c.rdx;
        r.words[13] = c.rsi;
        r.words[14] = c.rdi;
        r.words[15] = c.rax;
        r.words[16] = c.rip;
        r.words[17] = if c.cs != 0 { c.cs } else { USER_CS };
        r.words[18] = c.rflags;
        r.words[19] = c.rsp;
        r.words[20] = if c.ss != 0 { c.ss } else { USER_SS };
    }
    r.words[21] = proc.fs_base;
    r.words[22] = proc.gs_base;
    r
}

/// Sanitize and write Linux x86-64 `user_regs_struct` back to a stopped tracee.
pub(crate) fn write_tracee_regs(
    proc: &mut Process,
    new_regs: &UserRegs,
) -> Result<(), SyscallError> {
    let new_rip = new_regs.words[16];
    let new_rsp = new_regs.words[19];
    let new_fs_base = new_regs.words[21];
    let new_gs_base = new_regs.words[22];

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

    let prev_rflags = if let Some(frame_ptr) = tracee_saved_frame_mut(proc) {
        // SAFETY: validated above under PCB lock.
        unsafe { (*frame_ptr).r11 }
    } else {
        proc.context.rflags
    };
    let safe_rflags =
        (prev_rflags & !USER_EFLAGS_MASK) | (new_regs.words[18] & USER_EFLAGS_MASK) | RFLAGS_BASE;

    if let Some(frame_ptr) = tracee_saved_frame_mut(proc) {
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
        f.rcx = new_rip;
        f.r11 = safe_rflags;
        f.rsp = new_rsp;
    } else {
        let c = &mut proc.context;
        c.r15 = new_regs.words[0];
        c.r14 = new_regs.words[1];
        c.r13 = new_regs.words[2];
        c.r12 = new_regs.words[3];
        c.rbp = new_regs.words[4];
        c.rbx = new_regs.words[5];
        c.r11 = new_regs.words[6];
        c.r10 = new_regs.words[7];
        c.r9 = new_regs.words[8];
        c.r8 = new_regs.words[9];
        c.rax = new_regs.words[10];
        c.rcx = new_regs.words[11];
        c.rdx = new_regs.words[12];
        c.rsi = new_regs.words[13];
        c.rdi = new_regs.words[14];
        c.rip = new_rip;
        c.rflags = safe_rflags;
        c.rsp = new_rsp;
        c.cs = USER_CS;
        c.ss = USER_SS;
    }
    proc.fs_base = new_fs_base;
    proc.gs_base = new_gs_base;
    Ok(())
}

/// Set or clear `RFLAGS.TF` (single-step trap flag) on a stopped tracee.
fn set_tracee_single_step(proc: &mut Process, enable: bool) {
    if let Some(frame_ptr) = tracee_saved_frame_mut(proc) {
        // SAFETY: validated inside tracee's kernel stack under PCB lock.
        let f = unsafe { &mut *frame_ptr };
        if enable {
            f.r11 |= RFLAGS_TF;
        } else {
            f.r11 &= !RFLAGS_TF;
        }
    } else if enable {
        proc.context.rflags |= RFLAGS_TF;
    } else {
        proc.context.rflags &= !RFLAGS_TF;
    }
}

/// Build a 128-byte Linux `siginfo_t` buffer for a ptrace stop signal.
fn make_ptrace_siginfo(sig: u8, sender_pid: ProcessId, sender_uid: u32) -> [u8; 128] {
    let mut buf = [0u8; 128];
    buf[0..4].copy_from_slice(&(sig as i32).to_le_bytes()); // si_signo
    buf[8..12].copy_from_slice(&(0i32).to_le_bytes()); // si_code = SI_USER
    buf[16..20].copy_from_slice(&(sender_pid as i32).to_le_bytes()); // si_pid
    buf[20..24].copy_from_slice(&sender_uid.to_le_bytes()); // si_uid
    buf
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

/// Read an 8-byte word from a stopped tracee's address space.
/// Follows canonical `Process -> MmState -> AS_PT_LOCKS` lock ordering.
fn peek_tracee_word(
    target_arc: &ProcessArc,
    caller_pid: ProcessId,
    caller_gen: u64,
    addr: u64,
) -> Result<u64, SyscallError> {
    validate_tracee_word_addr(addr)?;
    let bytes = {
        let proc = target_arc.lock();
        if proc.tracer_pid != Some(caller_pid)
            || proc.tracer_generation != caller_gen
            || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
            || (!proc.stopped && proc.state != ProcessState::Stopped)
        {
            return Err(SyscallError::ESRCH);
        }
        let root_phys = proc.memory_space as u64;
        if root_phys == 0 {
            return Err(SyscallError::EIO);
        }
        let _mm_guard = proc.mm.lock();
        // SAFETY: `proc` and `proc.mm` locks pin `root_phys` alive; read-only walk.
        let read_res = unsafe {
            with_user_root_manager(root_phys, |mgr| -> Result<[u8; 8], SyscallError> {
                let mut out = [0u8; 8];
                let mut copied = 0usize;
                while copied < 8 {
                    let cur = addr + copied as u64;
                    let page = Page::containing_address(VirtAddr::new(cur));
                    let page_off = (cur & 0xfff) as usize;
                    let chunk = (8 - copied).min(4096 - page_off);
                    let leaf = mgr
                        .lookup_present_leaf_mut(page)
                        .map_err(|_| SyscallError::EIO)?;
                    let flags = leaf.flags();
                    if !flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE) {
                        return Err(SyscallError::EIO);
                    }
                    let phys = leaf.frame().start_address() + page_off as u64;
                    let direct =
                        mm::try_phys_to_virt(phys, chunk as u64).ok_or(SyscallError::EIO)?;
                    // SAFETY: `direct` is bounds-checked within the direct map of a present
                    // 4 KiB user frame pinned under `MmState` + `AS_PT_LOCK`.
                    // lint-repr-c-copy: allow (raw byte slice over direct-mapped user page)
                    let src = core::slice::from_raw_parts(direct.as_ptr::<u8>(), chunk);
                    out[copied..copied + chunk].copy_from_slice(src);
                    copied += chunk;
                }
                Ok(out)
            })
        };
        read_res.ok_or(SyscallError::EIO)??
    };
    Ok(u64::from_le_bytes(bytes))
}

/// Write an 8-byte word into a stopped tracee's address space, breaking CoW
/// frames when needed and refusing writes into shared read-only mappings.
fn poke_tracee_word(
    target_arc: &ProcessArc,
    caller_pid: ProcessId,
    caller_gen: u64,
    addr: u64,
    val: u64,
) -> Result<(), SyscallError> {
    validate_tracee_word_addr(addr)?;
    let bytes = val.to_le_bytes();
    let mut deferred_free: [Option<PhysFrame>; 2] = [None, None];
    let mut deferred_free_len = 0usize;
    let need_tlb_flush = {
        let proc = target_arc.lock();
        if proc.tracer_pid != Some(caller_pid)
            || proc.tracer_generation != caller_gen
            || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
            || (!proc.stopped && proc.state != ProcessState::Stopped)
        {
            return Err(SyscallError::ESRCH);
        }
        let root_phys = proc.memory_space as u64;
        if root_phys == 0 {
            return Err(SyscallError::EIO);
        }
        let mm_guard = proc.mm.lock();
        // SAFETY: `proc` and `proc.mm` locks pin `root_phys` alive; only 4 KiB leaf
        // PTEs are updated (never PML4 entries).
        let write_res = unsafe {
            with_user_root_manager(root_phys, |mgr| -> Result<bool, SyscallError> {
                let mut flushed = false;
                let mut written = 0usize;
                let mut frame_alloc = FrameAllocator::new();
                while written < 8 {
                    let cur = addr + written as u64;
                    let page_base = (cur & !0xfff) as usize;
                    let page = Page::containing_address(VirtAddr::new(cur));
                    let page_off = (cur & 0xfff) as usize;
                    let chunk = (8 - written).min(4096 - page_off);
                    let leaf = mgr
                        .lookup_present_leaf_mut(page)
                        .map_err(|_| SyscallError::EIO)?;
                    let flags = leaf.flags();
                    if !flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE) {
                        return Err(SyscallError::EIO);
                    }
                    let mut target_frame = leaf.frame();

                    if flags.contains(cow_flag()) {
                        let old_frame = target_frame;
                        let old_phys = old_frame.start_address().as_u64() as usize;
                        match PAGE_REF_COUNT.claim_unique(old_phys) {
                            CowUniqueClaim::Claimed => {
                                let mut new_flags = flags;
                                new_flags.remove(cow_flag());
                                new_flags.remove(cow_readonly_flag());
                                new_flags.insert(PageTableFlags::WRITABLE);
                                if leaf.replace(old_frame, old_frame, new_flags).is_err() {
                                    let _ = PAGE_REF_COUNT.restore_unique_claim(old_phys);
                                    return Err(SyscallError::EIO);
                                }
                                if !PAGE_REF_COUNT.finish_unique_claim(old_phys) {
                                    let _ = mgr.replace_page(page, old_frame, old_frame, flags);
                                    let _ = PAGE_REF_COUNT.restore_unique_claim(old_phys);
                                    return Err(SyscallError::EIO);
                                }
                                flushed = true;
                            }
                            CowUniqueClaim::Shared => {
                                let new_frame =
                                    frame_alloc.allocate_frame().ok_or(SyscallError::ENOMEM)?;
                                let old_v = mm::try_phys_to_virt(old_frame.start_address(), 4096)
                                    .ok_or_else(|| {
                                    frame_alloc.deallocate_frame(new_frame);
                                    SyscallError::EIO
                                })?;
                                let new_v = mm::try_phys_to_virt(new_frame.start_address(), 4096)
                                    .ok_or_else(|| {
                                    frame_alloc.deallocate_frame(new_frame);
                                    SyscallError::EIO
                                })?;
                                // lint-repr-c-copy: allow (raw byte slice copy for 4 KiB CoW frame)
                                let src_page =
                                    core::slice::from_raw_parts(old_v.as_ptr::<u8>(), 4096);
                                // lint-repr-c-copy: allow (raw byte slice copy for 4 KiB CoW frame)
                                let dst_page =
                                    core::slice::from_raw_parts_mut(new_v.as_mut_ptr::<u8>(), 4096);
                                dst_page.copy_from_slice(src_page);
                                core::sync::atomic::compiler_fence(
                                    core::sync::atomic::Ordering::Release,
                                );
                                let mut new_flags = flags;
                                new_flags.remove(cow_flag());
                                new_flags.remove(cow_readonly_flag());
                                new_flags.insert(PageTableFlags::WRITABLE);
                                if leaf.replace(old_frame, new_frame, new_flags).is_err() {
                                    frame_alloc.deallocate_frame(new_frame);
                                    return Err(SyscallError::EIO);
                                }
                                if matches!(PAGE_REF_COUNT.release(old_phys), CowPageRelease::Last)
                                    && deferred_free_len < deferred_free.len()
                                {
                                    deferred_free[deferred_free_len] = Some(old_frame);
                                    deferred_free_len += 1;
                                }
                                target_frame = new_frame;
                                flushed = true;
                            }
                            CowUniqueClaim::Invalid => return Err(SyscallError::EIO),
                        }
                    } else if !flags.contains(PageTableFlags::WRITABLE) {
                        // Refuse writing through read-only shared mappings; allow private
                        // read-only text pages (Linux FOLL_FORCE breakpoint semantics).
                        let is_shared_ro = mm_guard.mmap_regions.iter().any(|(&start, entry)| {
                            let len = mmap_region_len(*entry);
                            let end = start.saturating_add(len);
                            page_base >= start
                                && page_base < end
                                && (entry.flags() & MMAP_REGION_FLAG_SHARED) != 0
                        });
                        if is_shared_ro {
                            return Err(SyscallError::EIO);
                        }
                    }

                    let phys = target_frame.start_address() + page_off as u64;
                    let direct =
                        mm::try_phys_to_virt(phys, chunk as u64).ok_or(SyscallError::EIO)?;
                    // lint-repr-c-copy: allow (raw byte slice over direct-mapped user page)
                    let dst = core::slice::from_raw_parts_mut(direct.as_mut_ptr::<u8>(), chunk);
                    dst.copy_from_slice(&bytes[written..written + chunk]);
                    written += chunk;
                }
                Ok(flushed)
            })
        };
        write_res.ok_or(SyscallError::EIO)??
    };
    if need_tlb_flush {
        mm::flush_all_address_spaces();
    }
    // Deallocate any unreferenced old CoW frames strictly AFTER TLB shootdown.
    if deferred_free_len > 0 {
        let mut frame_alloc = FrameAllocator::new();
        for frame in deferred_free.into_iter().flatten() {
            frame_alloc.deallocate_frame(frame);
        }
    }
    Ok(())
}

/// Snapshot of target authentication state for Phase-1 / Phase-2 TOCTOU re-verification.
struct PtraceTargetAuth {
    uid: u32,
    euid: u32,
    suid: u32,
    gid: u32,
    egid: u32,
    sgid: u32,
    user_ns: Arc<crate::user_namespace::UserNamespace>,
    mm_ptr: usize,
    mm_dumpable: bool,
    mm_user_ns: Arc<crate::user_namespace::UserNamespace>,
}

/// Linux `ptrace(2)` (syscall 101): process tracing and debugging.
pub(super) fn sys_ptrace(request: i64, pid: i32, addr: u64, data: u64) -> SyscallResult {
    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let caller_arc = get_process(caller_pid).ok_or(SyscallError::ESRCH)?;

    // ------------------------------------------------------------------------
    // 1. PTRACE_TRACEME: mark caller as traced by its natural parent.
    // ------------------------------------------------------------------------
    if request == PTRACE_TRACEME {
        let (ppid, self_ctx) = {
            let p = caller_arc.lock();
            if p.tracer_pid.is_some() {
                return Err(SyscallError::EPERM);
            }
            if p.ppid == 0 || p.ppid == caller_pid {
                return Err(SyscallError::EPERM);
            }
            (p.ppid, lsm_process_ctx_from(&p)?)
        };
        let parent_arc = get_process(ppid).ok_or(SyscallError::EPERM)?;
        let (parent_gen, parent_ctx) = {
            let parent = parent_arc.lock();
            if matches!(
                parent.state,
                ProcessState::Zombie | ProcessState::Terminated
            ) {
                return Err(SyscallError::EPERM);
            }
            (parent.generation, lsm_process_ctx_from(&parent)?)
        };

        // Mandatory LSM ptrace attach mediation outside all PCB locks.
        lsm::hook_ptrace(&parent_ctx, &self_ctx, lsm::ptrace_op::ATTACH)
            .map_err(lsm_error_to_syscall)?;

        {
            let mut p = caller_arc.lock();
            if p.tracer_pid.is_some() || p.ppid != ppid {
                return Err(SyscallError::EPERM);
            }
            p.tracer_pid = Some(ppid);
            p.tracer_generation = parent_gen;
            p.ptrace_seized = false;
            p.ptrace_options = 0;
            p.ptrace_syscall_stop = false;
            p.ptrace_stop_pending = false;
            p.ptrace_stop_sig = 0;
            inc_active_ptrace_count();
        }
        bump_syscall_slow_event_seq();
        return Ok(0);
    }

    // Snapshot caller identity + credentials for all other requests.
    let (
        caller_gen,
        caller_tgid,
        caller_pid_ns,
        caller_user_ns,
        caller_ruid,
        caller_rgid,
        caller_euid_raw,
        caller_cap_effective,
    ) = {
        let p = caller_arc.lock();
        let creds_arc = p.shared_credentials();
        let creds = creds_arc.try_read().ok_or(SyscallError::EAGAIN)?;
        let pid_ns = crate::pid_namespace::owning_namespace(&p.pid_ns_chain)
            .unwrap_or_else(|| Arc::clone(&crate::pid_namespace::ROOT_PID_NAMESPACE));
        let user_ns = Arc::clone(&p.user_ns);
        let ruid = user_ns.map_uid_from_ns(creds.uid);
        let rgid = user_ns.map_gid_from_ns(creds.gid);
        let euid_raw = creds.euid;
        let cap_eff = creds.cap_effective;
        drop(creds);
        (
            p.generation,
            p.tgid,
            pid_ns,
            user_ns,
            ruid,
            rgid,
            euid_raw,
            cap_eff,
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
            |t: &Process| -> Result<(lsm::ProcessCtx, PtraceTargetAuth, bool), SyscallError> {
                if matches!(t.state, ProcessState::Zombie | ProcessState::Terminated) {
                    return Err(SyscallError::ESRCH);
                }
                if t.tgid == caller_tgid || t.memory_space == 0 || t.tracer_pid.is_some() {
                    return Err(SyscallError::EPERM);
                }
                let (uid, euid, suid, gid, egid, sgid) = {
                    let tc_arc = t.shared_credentials();
                    let c = tc_arc.try_read().ok_or(SyscallError::EAGAIN)?;
                    (c.uid, c.euid, c.suid, c.gid, c.egid, c.sgid)
                };
                let target_ctx = lsm_process_ctx_from(t)?;
                let mm_ptr = Arc::as_ptr(&t.mm) as usize;
                let (mm_dumpable, mm_user_ns) = {
                    let mm = t.mm.lock();
                    (mm.dumpable, Arc::clone(&mm.user_ns))
                };
                let ns_ok = (Arc::ptr_eq(&caller_user_ns, &t.user_ns)
                    || crate::signal::user_namespace_is_strict_ancestor(
                        &caller_user_ns,
                        &t.user_ns,
                    ))
                    && (Arc::ptr_eq(&caller_user_ns, &mm_user_ns)
                        || crate::signal::user_namespace_is_strict_ancestor(
                            &caller_user_ns,
                            &mm_user_ns,
                        ));
                let dac_ok = if has_cap_sys_ptrace && ns_ok {
                    true
                } else if caller_user_ns.is_root() && caller_ruid == Some(0) && ns_ok {
                    true
                } else if !mm_dumpable || !ns_ok {
                    false
                } else {
                    let tu = t.user_ns.map_uid_from_ns(uid);
                    let teu = t.user_ns.map_uid_from_ns(euid);
                    let tsu = t.user_ns.map_uid_from_ns(suid);
                    let tg = t.user_ns.map_gid_from_ns(gid);
                    let teg = t.user_ns.map_gid_from_ns(egid);
                    let tsg = t.user_ns.map_gid_from_ns(sgid);
                    caller_ruid.is_some()
                        && caller_rgid.is_some()
                        && caller_ruid == tu
                        && caller_ruid == teu
                        && caller_ruid == tsu
                        && caller_rgid == tg
                        && caller_rgid == teg
                        && caller_rgid == tsg
                };
                Ok((
                    target_ctx,
                    PtraceTargetAuth {
                        uid,
                        euid,
                        suid,
                        gid,
                        egid,
                        sgid,
                        user_ns: Arc::clone(&t.user_ns),
                        mm_ptr,
                        mm_dumpable,
                        mm_user_ns,
                    },
                    dac_ok,
                ))
            };

        // Phase 1: DAC & subject snapshot.
        let (target_ctx1, snap1, dac1) = {
            let t = target_arc.lock();
            capture_auth(&t)?
        };
        if !dac1 {
            return Err(SyscallError::EPERM);
        }

        // Mandatory LSM ptrace attach mediation outside all PCB locks.
        let tracer_ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
        lsm::hook_ptrace(&tracer_ctx, &target_ctx1, lsm::ptrace_op::ATTACH)
            .map_err(lsm_error_to_syscall)?;

        // Phase 2: TOCTOU re-verification & atomic attach commit.
        let notify_stop = {
            let mut t = target_arc.lock();
            let (target_ctx2, snap2, dac2) = capture_auth(&t)?;
            if !dac2
                || snap2.uid != snap1.uid
                || snap2.euid != snap1.euid
                || snap2.suid != snap1.suid
                || snap2.gid != snap1.gid
                || snap2.egid != snap1.egid
                || snap2.sgid != snap1.sgid
                || snap2.mm_ptr != snap1.mm_ptr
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
            t.ptrace_seized = is_seize;
            t.ptrace_options = if is_seize { data as u32 } else { 0 };
            t.ptrace_syscall_stop = false;
            inc_active_ptrace_count();
            if !is_seize {
                let stopped = try_mark_job_control_stopped_locked(&mut t);
                if stopped {
                    if t.state == ProcessState::Ready {
                        t.state = ProcessState::Stopped;
                    }
                    t.ptrace_stop_sig = Signal::SIGSTOP.as_u8();
                    t.ptrace_stop_pending = true;
                    t.ptrace_siginfo =
                        make_ptrace_siginfo(Signal::SIGSTOP.as_u8(), caller_pid, caller_euid_raw);
                }
                stopped
            } else {
                false
            }
        };
        bump_syscall_slow_event_seq();
        if notify_stop {
            notify_tracer_of_ptrace_event(caller_pid, target_global_pid);
        }
        return Ok(0);
    }

    // ------------------------------------------------------------------------
    // 3. Post-attach operations on an owned tracee.
    // ------------------------------------------------------------------------
    match request {
        PTRACE_INTERRUPT => {
            let stopped = {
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
                let ok = try_mark_job_control_stopped_locked(&mut t);
                if ok {
                    if t.state == ProcessState::Ready {
                        t.state = ProcessState::Stopped;
                    }
                    t.ptrace_stop_sig = Signal::SIGTRAP.as_u8();
                    t.ptrace_stop_pending = true;
                    t.ptrace_siginfo =
                        make_ptrace_siginfo(Signal::SIGTRAP.as_u8(), caller_pid, caller_euid_raw);
                }
                ok
            };
            if stopped {
                notify_tracer_of_ptrace_event(caller_pid, target_global_pid);
            }
            Ok(0)
        }

        PTRACE_LISTEN => {
            let t = target_arc.lock();
            if t.tracer_pid != Some(caller_pid)
                || t.tracer_generation != caller_gen
                || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                || (!t.stopped && t.state != ProcessState::Stopped)
            {
                return Err(SyscallError::ESRCH);
            }
            if !t.ptrace_seized {
                return Err(SyscallError::EIO);
            }
            Ok(0)
        }

        PTRACE_SETOPTIONS => {
            if (data & !PTRACE_O_MASK) != 0 {
                return Err(SyscallError::EINVAL);
            }
            let mut t = target_arc.lock();
            if t.tracer_pid != Some(caller_pid)
                || t.tracer_generation != caller_gen
                || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                || (!t.stopped && t.state != ProcessState::Stopped)
            {
                return Err(SyscallError::ESRCH);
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
                    || (!t.stopped && t.state != ProcessState::Stopped)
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
                    || (!t.stopped && t.state != ProcessState::Stopped)
                {
                    return Err(SyscallError::ESRCH);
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
                || (!t.stopped && t.state != ProcessState::Stopped)
            {
                return Err(SyscallError::ESRCH);
            }
            t.ptrace_siginfo = siginfo;
            Ok(0)
        }

        PTRACE_GETREGS => {
            validate_user_ptr(data as *const u8, USER_REGS_BYTES)?;
            let regs = {
                let t = target_arc.lock();
                if t.tracer_pid != Some(caller_pid)
                    || t.tracer_generation != caller_gen
                    || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                    || (!t.stopped && t.state != ProcessState::Stopped)
                {
                    return Err(SyscallError::ESRCH);
                }
                read_tracee_regs(&t)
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
                || (!t.stopped && t.state != ProcessState::Stopped)
            {
                return Err(SyscallError::ESRCH);
            }
            write_tracee_regs(&mut t, &regs)?;
            Ok(0)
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
                    || (!t.stopped && t.state != ProcessState::Stopped)
                {
                    return Err(SyscallError::ESRCH);
                }
                let idx = (addr / 8) as usize;
                if idx < USER_REGS_COUNT {
                    read_tracee_regs(&t).words[idx]
                } else {
                    0
                }
            };
            copy_to_user(data as *mut u8, &word.to_le_bytes())?;
            Ok(0)
        }

        PTRACE_POKEUSER => {
            if (addr & 0x7) != 0 || addr >= USER_REGS_BYTES as u64 {
                return Err(SyscallError::EIO);
            }
            let idx = (addr / 8) as usize;
            let mut t = target_arc.lock();
            if t.tracer_pid != Some(caller_pid)
                || t.tracer_generation != caller_gen
                || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                || (!t.stopped && t.state != ProcessState::Stopped)
            {
                return Err(SyscallError::ESRCH);
            }
            let mut regs = read_tracee_regs(&t);
            regs.words[idx] = data;
            write_tracee_regs(&mut t, &regs)?;
            Ok(0)
        }

        PTRACE_PEEKTEXT | PTRACE_PEEKDATA => {
            validate_user_ptr(data as *const u8, 8)?;
            let word = peek_tracee_word(&target_arc, caller_pid, caller_gen, addr)?;
            copy_to_user(data as *mut u8, &word.to_le_bytes())?;
            Ok(0)
        }

        PTRACE_POKETEXT | PTRACE_POKEDATA => {
            poke_tracee_word(&target_arc, caller_pid, caller_gen, addr, data)?;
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

            let needs_kick = {
                let mut t = target_arc.lock();
                if t.tracer_pid != Some(caller_pid)
                    || t.tracer_generation != caller_gen
                    || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                    || (!t.stopped && t.state != ProcessState::Stopped)
                {
                    return Err(SyscallError::ESRCH);
                }
                let t_pid = t.pid;
                let t_gen = t.generation;
                set_tracee_single_step(&mut t, is_singlestep);
                t.ptrace_stop_pending = false;
                t.ptrace_stop_sig = 0;
                if is_detach {
                    t.tracer_pid = None;
                    t.tracer_generation = 0;
                    t.ptrace_options = 0;
                    t.ptrace_seized = false;
                    t.ptrace_syscall_stop = false;
                    dec_active_ptrace_count();
                } else {
                    t.ptrace_syscall_stop = is_syscall;
                }
                resume_job_control_locked(&mut t, t_pid, t_gen)
            };
            if is_detach {
                bump_syscall_slow_event_seq();
            }
            if needs_kick {
                let _ = crate::signal::kernel_kick_published();
            }
            if let Some(sig) = deliver_sig {
                let _ = crate::signal::send_signal_kernel(target_global_pid, sig);
            }
            Ok(0)
        }

        PTRACE_KILL => {
            {
                let t = target_arc.lock();
                if t.tracer_pid != Some(caller_pid)
                    || t.tracer_generation != caller_gen
                    || matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
                {
                    return Err(SyscallError::ESRCH);
                }
            }
            let _ = crate::signal::send_signal_kernel(target_global_pid, Signal::SIGKILL);
            Ok(0)
        }

        _ => Err(SyscallError::EIO),
    }
}

#[cfg(test)]
mod wave4_ptrace_tests {
    use super::*;
    use alloc::string::String;

    #[test]
    fn user_regs_wire_roundtrip_is_216_bytes_and_sanitizes_privileged_fields() {
        assert_eq!(USER_REGS_BYTES, 216);
        let mut proc = Process::new(0x4001, 1, String::from("ptrace-regs"), 120);
        proc.context.cs = USER_CS;
        proc.context.ss = USER_SS;
        proc.context.rflags = RFLAGS_BASE;

        let mut regs = UserRegs::default();
        regs.words[0] = 0x1111_2222_3333_4444; // r15
        regs.words[10] = 0xaaaa_bbbb_cccc_dddd; // rax
        regs.words[16] = 0x0000_0000_0040_1234; // rip
        regs.words[17] = 0x08; // attempted kernel CS (must be ignored)
        regs.words[18] = 0x3000 | RFLAGS_TF | 0x0041; // attempted IOPL=3 + TF + ZF + CF
        regs.words[19] = 0x0000_7fff_ffff_e000; // rsp
        regs.words[20] = 0x10; // attempted kernel SS (must be ignored)
        regs.words[21] = 0x0000_7f00_0000_1000; // fs_base
        regs.words[22] = 0x0000_0000_0000_0000; // gs_base

        let wire = regs.to_le_bytes();
        let decoded = UserRegs::from_le_bytes(&wire);
        assert_eq!(decoded.words, regs.words);

        write_tracee_regs(&mut proc, &decoded).expect("valid user regs accepted");
        assert_eq!(proc.context.r15, 0x1111_2222_3333_4444);
        assert_eq!(proc.context.rax, 0xaaaa_bbbb_cccc_dddd);
        assert_eq!(proc.context.rip, 0x0000_0000_0040_1234);
        assert_eq!(proc.context.rsp, 0x0000_7fff_ffff_e000);
        assert_eq!(proc.context.cs, USER_CS, "CS must stay Ring 3");
        assert_eq!(proc.context.ss, USER_SS, "SS must stay Ring 3");
        assert_eq!(
            proc.context.rflags & 0x3000,
            0,
            "IOPL must not be writable by ptrace"
        );
        assert_eq!(
            proc.context.rflags & RFLAGS_BASE,
            RFLAGS_BASE,
            "IF must stay set"
        );
        assert_ne!(proc.context.rflags & RFLAGS_TF, 0, "TF must be settable");
        assert_eq!(proc.fs_base, 0x0000_7f00_0000_1000);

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
    fn ptrace_single_step_and_siginfo_encoding() {
        let mut proc = Process::new(0x4002, 1, String::from("ptrace-step"), 120);
        assert!(proc.tracer_pid.is_none());
        assert!(!proc.ptrace_stop_pending);
        assert_eq!(proc.ptrace_options, 0);

        set_tracee_single_step(&mut proc, true);
        assert_ne!(proc.context.rflags & RFLAGS_TF, 0);
        set_tracee_single_step(&mut proc, false);
        assert_eq!(proc.context.rflags & RFLAGS_TF, 0);

        let si = make_ptrace_siginfo(Signal::SIGSTOP.as_u8(), 42, 1000);
        assert_eq!(
            i32::from_le_bytes([si[0], si[1], si[2], si[3]]),
            Signal::SIGSTOP.as_u8() as i32
        );
        assert_eq!(i32::from_le_bytes([si[16], si[17], si[18], si[19]]), 42);
        assert_eq!(u32::from_le_bytes([si[20], si[21], si[22], si[23]]), 1000);
    }
}
