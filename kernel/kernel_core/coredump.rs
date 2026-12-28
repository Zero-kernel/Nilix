//! Linux x86_64 ELF64 core dump generator (`ET_CORE`) and `/proc/sys/kernel/core_pattern`.
//!
//! Invoked on fatal core-dumping signals (`SIGQUIT`, `SIGILL`, `SIGTRAP`, `SIGABRT`,
//! `SIGBUS`, `SIGFPE`, `SIGSEGV`, `SIGXCPU`, `SIGXFSZ`, `SIGSYS`) before address-space
//! teardown when `RLIMIT_CORE > 0` and the process is dumpable (`PR_SET_DUMPABLE`).
//!
//! # Lock & Stack Safety
//! - Snapshots process metadata and VMA ranges under `Process -> MmState`, then releases
//!   all Level-5 locks before opening/writing the core file via VFS (Level-6).
//! - Stages metadata, notes, segment descriptors, expanded path, and the 4 KiB page-copy
//!   buffer in fallible heap-admitted `mm::AdmittedVec` / `Box::try_new` allocations so
//!   kernel stack usage stays minimal on 16 KiB guarded stacks.

use alloc::boxed::Box;
use alloc::sync::Arc;
use core::fmt::Write as _;
use mm::{AdmittedVec, HeapClass};
use spin::RwLock;

use crate::process::{get_process, ProcessId, SavedAuxv, RLIMIT_CORE};
use crate::syscall::{get_vfs_coredump_callbacks, SyscallError};

/// Maximum core dump size written by the kernel regardless of `RLIMIT_CORE` (16 MiB).
pub const MAX_CORE_DUMP_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum number of `PT_LOAD` segments emitted in a single core file.
pub const MAX_CORE_SEGMENTS: usize = 128;
/// Maximum byte length of `/proc/sys/kernel/core_pattern` (including trailing NUL).
pub const CORE_PATTERN_MAX_LEN: usize = 128;
/// Maximum saved auxiliary vector pairs carried for `NT_AUXV`.
pub const MAX_SAVED_AUXV: usize = 24;

const PAGE_SIZE: u64 = 4096;
const USER_SPACE_TOP: u64 = 0x0000_8000_0000_0000;

const ET_CORE: u16 = 4;
const EM_X86_64: u16 = 62;
const EV_CURRENT: u32 = 1;
const PT_LOAD: u32 = 1;
const PT_NOTE: u32 = 4;
const PF_X: u32 = 1;
const PF_W: u32 = 2;
const PF_R: u32 = 4;

const NT_PRSTATUS: u32 = 1;
const NT_PRPSINFO: u32 = 3;
const NT_AUXV: u32 = 6;

const ELF64_EHDR_SIZE: usize = 64;
const ELF64_PHDR_SIZE: usize = 56;
const ELF_PRSTATUS_SIZE: usize = 336;
const ELF_PRPSINFO_SIZE: usize = 136;

#[derive(Clone, Copy)]
struct CorePatternState {
    buf: [u8; CORE_PATTERN_MAX_LEN],
    len: usize,
}

impl CorePatternState {
    const fn default_pattern() -> Self {
        let mut buf = [0u8; CORE_PATTERN_MAX_LEN];
        buf[0] = b'c';
        buf[1] = b'o';
        buf[2] = b'r';
        buf[3] = b'e';
        Self { buf, len: 4 }
    }
}

static CORE_PATTERN: RwLock<CorePatternState> = RwLock::new(CorePatternState::default_pattern());

/// Read `/proc/sys/kernel/core_pattern` into `out`, appending a trailing newline.
/// Returns the number of bytes written.
pub fn read_core_pattern_line(out: &mut [u8]) -> usize {
    let guard = CORE_PATTERN.read();
    let copy_len = guard.len.min(out.len().saturating_sub(1));
    out[..copy_len].copy_from_slice(&guard.buf[..copy_len]);
    if copy_len < out.len() {
        out[copy_len] = b'\n';
        copy_len + 1
    } else {
        copy_len
    }
}

/// Update `/proc/sys/kernel/core_pattern`. Strips at most one trailing `\n` or `\r\n`
/// and requires valid UTF-8 with no embedded NUL bytes.
pub fn write_core_pattern(input: &[u8]) -> Result<(), SyscallError> {
    let mut trimmed = input;
    if trimmed.last() == Some(&b'\n') {
        trimmed = &trimmed[..trimmed.len() - 1];
    }
    if trimmed.last() == Some(&b'\r') {
        trimmed = &trimmed[..trimmed.len() - 1];
    }
    if trimmed.len() >= CORE_PATTERN_MAX_LEN || trimmed.contains(&0) {
        return Err(SyscallError::EINVAL);
    }
    if core::str::from_utf8(trimmed).is_err() {
        return Err(SyscallError::EINVAL);
    }
    let mut guard = CORE_PATTERN.write();
    guard.buf.fill(0);
    guard.buf[..trimmed.len()].copy_from_slice(trimmed);
    guard.len = trimmed.len();
    Ok(())
}

/// Returns `true` if `sig` is a POSIX/Linux signal whose default disposition produces a core dump.
#[inline]
pub const fn is_core_dumping_signal(sig: u8) -> bool {
    matches!(sig, 3 | 4 | 5 | 6 | 7 | 8 | 11 | 24 | 25 | 31)
}

/// Linux x86_64 `struct user_regs_struct` (27 × `u64` = 216 bytes) for `NT_PRSTATUS`.
#[derive(Debug, Clone, Copy, Default)]
pub struct CoreRegs {
    pub r15: u64,
    pub r14: u64,
    pub r13: u64,
    pub r12: u64,
    pub rbp: u64,
    pub rbx: u64,
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rax: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub orig_rax: u64,
    pub rip: u64,
    pub cs: u64,
    pub eflags: u64,
    pub rsp: u64,
    pub ss: u64,
    pub fs_base: u64,
    pub gs_base: u64,
    pub ds: u64,
    pub es: u64,
    pub fs: u64,
    pub gs: u64,
}

impl CoreRegs {
    /// Capture verified Ring-3 registers from the dying task's pinned `SyscallFrame`.
    ///
    /// Security: NEVER reads `proc.context` (which stores Ring-0 kernel continuations
    /// and would leak KASLR kernel `.text` / kernel stack pointers). If no verified
    /// Ring-3 user frame is available, returns zeroed registers.
    fn capture_verified_user_regs(proc: &crate::process::Process) -> Self {
        let Ok(ur) = crate::syscall::read_tracee_regs(proc) else {
            return Self::default();
        };
        let rip = ur.words[16];
        let cs = ur.words[17];
        let rsp = ur.words[19];
        let ss = ur.words[20];
        if (cs & 3) != 3 || (ss & 3) != 3 || rip >= USER_SPACE_TOP || rsp >= USER_SPACE_TOP {
            return Self::default();
        }
        Self {
            r15: ur.words[0],
            r14: ur.words[1],
            r13: ur.words[2],
            r12: ur.words[3],
            rbp: ur.words[4],
            rbx: ur.words[5],
            r11: ur.words[6],
            r10: ur.words[7],
            r9: ur.words[8],
            r8: ur.words[9],
            rax: ur.words[10],
            rcx: ur.words[11],
            rdx: ur.words[12],
            rsi: ur.words[13],
            rdi: ur.words[14],
            orig_rax: ur.words[15],
            rip,
            cs,
            eflags: ur.words[18],
            rsp,
            ss,
            fs_base: if ur.words[21] < USER_SPACE_TOP {
                ur.words[21]
            } else {
                0
            },
            gs_base: if ur.words[22] < USER_SPACE_TOP {
                ur.words[22]
            } else {
                0
            },
            ds: ur.words[23],
            es: ur.words[24],
            fs: ur.words[25],
            gs: ur.words[26],
        }
    }

    fn write_le_into(&self, dst: &mut [u8]) {
        let words = [
            self.r15,
            self.r14,
            self.r13,
            self.r12,
            self.rbp,
            self.rbx,
            self.r11,
            self.r10,
            self.r9,
            self.r8,
            self.rax,
            self.rcx,
            self.rdx,
            self.rsi,
            self.rdi,
            self.orig_rax,
            self.rip,
            self.cs,
            self.eflags,
            self.rsp,
            self.ss,
            self.fs_base,
            self.gs_base,
            self.ds,
            self.es,
            self.fs,
            self.gs,
        ];
        for (i, w) in words.iter().enumerate() {
            dst[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct CoreSegment {
    start: u64,
    end: u64,
    flags: u32,
    is_unfaulted: bool,
    file_offset: u64,
    filesz: u64,
}

struct CoreMeta {
    global_pid: u32,
    ns_pid: u32,
    ppid: u32,
    pgid: u32,
    sid: u32,
    uid: u32,
    gid: u32,
    nice: i8,
    sig: u32,
    timestamp_sec: u64,
    comm: [u8; 16],
    comm_len: usize,
    rlimit_core: u64,
    regs: CoreRegs,
    auxv: Option<Arc<SavedAuxv>>,
}

struct SliceWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
    overflow: bool,
}

impl<'a> SliceWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            overflow: false,
        }
    }

    fn push_bytes(&mut self, data: &[u8]) {
        if self.overflow || self.pos + data.len() > self.buf.len() {
            self.overflow = true;
            return;
        }
        self.buf[self.pos..self.pos + data.len()].copy_from_slice(data);
        self.pos += data.len();
    }
}

impl core::fmt::Write for SliceWriter<'_> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        self.push_bytes(s.as_bytes());
        if self.overflow {
            Err(core::fmt::Error)
        } else {
            Ok(())
        }
    }
}

/// Expand Linux `core_pattern` format specifiers (`%p`, `%P`, `%u`, `%g`, `%s`, `%t`, `%e`, `%%`).
///
/// Returns `None` if pattern is empty, starts with `|` (pipe helper not supported),
/// or expanded path exceeds `out.len()`. Sanitizes `%e` against `/` and `.`/`..` path traversal.
fn expand_core_pattern(pattern: &[u8], meta: &CoreMeta, out: &mut [u8]) -> Option<usize> {
    if pattern.is_empty() || pattern[0] == b'|' {
        return None;
    }
    let mut w = SliceWriter::new(out);
    let mut i = 0;
    while i < pattern.len() {
        if pattern[i] == b'%' && i + 1 < pattern.len() {
            i += 1;
            match pattern[i] {
                b'%' => w.push_bytes(b"%"),
                b'p' => {
                    let _ = write!(w, "{}", meta.ns_pid);
                }
                b'P' => {
                    let _ = write!(w, "{}", meta.global_pid);
                }
                b'u' => {
                    let _ = write!(w, "{}", meta.uid);
                }
                b'g' => {
                    let _ = write!(w, "{}", meta.gid);
                }
                b's' => {
                    let _ = write!(w, "{}", meta.sig);
                }
                b't' => {
                    let _ = write!(w, "{}", meta.timestamp_sec);
                }
                b'e' => {
                    let mut clean = [0u8; 16];
                    let mut n = 0usize;
                    for &b in &meta.comm[..meta.comm_len.min(15)] {
                        if b == b'/' {
                            clean[n] = b'!';
                            n += 1;
                        } else if b.is_ascii_graphic() || b == b' ' {
                            clean[n] = b;
                            n += 1;
                        }
                    }
                    let comp = &clean[..n];
                    if comp.is_empty() || comp == b"." || comp == b".." {
                        w.push_bytes(b"_");
                    } else {
                        w.push_bytes(comp);
                    }
                }
                other => {
                    w.push_bytes(&[b'%', other]);
                }
            }
        } else {
            w.push_bytes(&[pattern[i]]);
        }
        i += 1;
        if w.overflow {
            return None;
        }
    }
    if w.pos == 0 {
        return None;
    }
    Some(w.pos)
}

#[inline]
const fn align_up(v: u64, align: u64) -> u64 {
    (v.saturating_add(align - 1)) & !(align - 1)
}

#[inline]
const fn align_down(v: u64, align: u64) -> u64 {
    v & !(align - 1)
}

fn push_zeros(out: &mut AdmittedVec<u8>, count: usize) -> Result<(), ()> {
    out.try_reserve(count).map_err(|_| ())?;
    for _ in 0..count {
        out.try_push(0).map_err(|_| ())?;
    }
    Ok(())
}

fn push_bytes_admitted(out: &mut AdmittedVec<u8>, data: &[u8]) -> Result<(), ()> {
    out.try_reserve(data.len()).map_err(|_| ())?;
    for &b in data {
        out.try_push(b).map_err(|_| ())?;
    }
    Ok(())
}

/// Append a 4-byte aligned ELF64 note header + `"CORE\0"` name and reserve `descsz`
/// zero-initialized descriptor bytes directly inside `out` (returning the start offset
/// of the descriptor slice for in-place encoding with zero large stack buffers).
fn begin_core_note(out: &mut AdmittedVec<u8>, n_type: u32, descsz: usize) -> Result<usize, ()> {
    const NAME: &[u8] = b"CORE\0";
    let name_padded = (NAME.len() + 3) & !3; // 8 bytes
    let desc_padded = (descsz + 3) & !3;
    out.try_reserve(12 + name_padded + desc_padded)
        .map_err(|_| ())?;
    push_bytes_admitted(out, &(NAME.len() as u32).to_le_bytes())?;
    push_bytes_admitted(out, &(descsz as u32).to_le_bytes())?;
    push_bytes_admitted(out, &n_type.to_le_bytes())?;
    push_bytes_admitted(out, NAME)?;
    push_zeros(out, name_padded - NAME.len())?;
    let desc_start = out.len();
    push_zeros(out, desc_padded)?;
    Ok(desc_start)
}

/// Build the `PT_NOTE` payload containing `NT_PRSTATUS`, `NT_PRPSINFO`, and `NT_AUXV`
/// directly in heap-admitted memory (zero large stack staging buffers).
fn build_core_notes(meta: &CoreMeta) -> Result<AdmittedVec<u8>, ()> {
    let mut notes = AdmittedVec::new(HeapClass::CoreProcess);
    notes.try_reserve(1024).map_err(|_| ())?;

    // 1. NT_PRSTATUS (struct elf_prstatus on x86_64 = 336 bytes)
    let pr_off = begin_core_note(&mut notes, NT_PRSTATUS, ELF_PRSTATUS_SIZE)?;
    {
        let prstatus = &mut notes.as_mut_slice()[pr_off..pr_off + ELF_PRSTATUS_SIZE];
        prstatus[0..4].copy_from_slice(&(meta.sig as i32).to_le_bytes()); // si_signo
        prstatus[12..14].copy_from_slice(&(meta.sig as i16).to_le_bytes()); // pr_cursig
        prstatus[32..36].copy_from_slice(&(meta.ns_pid as i32).to_le_bytes()); // pr_pid
        prstatus[36..40].copy_from_slice(&(meta.ppid as i32).to_le_bytes()); // pr_ppid
        prstatus[40..44].copy_from_slice(&(meta.pgid as i32).to_le_bytes()); // pr_pgrp
        prstatus[44..48].copy_from_slice(&(meta.sid as i32).to_le_bytes()); // pr_sid
        meta.regs.write_le_into(&mut prstatus[112..112 + 216]);
    }

    // 2. NT_PRPSINFO (struct elf_prpsinfo on x86_64 = 136 bytes)
    let ps_off = begin_core_note(&mut notes, NT_PRPSINFO, ELF_PRPSINFO_SIZE)?;
    {
        let prpsinfo = &mut notes.as_mut_slice()[ps_off..ps_off + ELF_PRPSINFO_SIZE];
        prpsinfo[0] = 0; // pr_state = running
        prpsinfo[1] = b'R'; // pr_sname
        prpsinfo[3] = meta.nice as u8; // pr_nice
        prpsinfo[16..20].copy_from_slice(&meta.uid.to_le_bytes());
        prpsinfo[20..24].copy_from_slice(&meta.gid.to_le_bytes());
        prpsinfo[24..28].copy_from_slice(&(meta.ns_pid as i32).to_le_bytes());
        prpsinfo[28..32].copy_from_slice(&(meta.ppid as i32).to_le_bytes());
        prpsinfo[32..36].copy_from_slice(&(meta.pgid as i32).to_le_bytes());
        prpsinfo[36..40].copy_from_slice(&(meta.sid as i32).to_le_bytes());
        let fname_len = meta.comm_len.min(15);
        prpsinfo[40..40 + fname_len].copy_from_slice(&meta.comm[..fname_len]);
        prpsinfo[56..56 + fname_len].copy_from_slice(&meta.comm[..fname_len]);
    }

    // 3. NT_AUXV (sequence of Elf64_auxv_t { a_type: u64, a_val: u64 })
    let auxv_pairs: &[(u64, u64)] = meta.auxv.as_deref().map_or(&[], SavedAuxv::as_slice);
    if !auxv_pairs.is_empty() {
        let aux_off = begin_core_note(&mut notes, NT_AUXV, auxv_pairs.len() * 16)?;
        let dst = &mut notes.as_mut_slice()[aux_off..aux_off + auxv_pairs.len() * 16];
        for (i, &(tag, val)) in auxv_pairs.iter().enumerate() {
            dst[i * 16..i * 16 + 8].copy_from_slice(&tag.to_le_bytes());
            dst[i * 16 + 8..i * 16 + 16].copy_from_slice(&val.to_le_bytes());
        }
    }

    Ok(notes)
}

fn encode_elf64_ehdr(phnum: u16) -> [u8; ELF64_EHDR_SIZE] {
    let mut h = [0u8; ELF64_EHDR_SIZE];
    h[0..4].copy_from_slice(b"\x7fELF");
    h[4] = 2; // ELFCLASS64
    h[5] = 1; // ELFDATA2LSB
    h[6] = 1; // EV_CURRENT
    h[7] = 0; // ELFOSABI_NONE
    h[16..18].copy_from_slice(&ET_CORE.to_le_bytes());
    h[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
    h[20..24].copy_from_slice(&EV_CURRENT.to_le_bytes());
    h[32..40].copy_from_slice(&(ELF64_EHDR_SIZE as u64).to_le_bytes()); // e_phoff
    h[52..54].copy_from_slice(&(ELF64_EHDR_SIZE as u16).to_le_bytes()); // e_ehsize
    h[54..56].copy_from_slice(&(ELF64_PHDR_SIZE as u16).to_le_bytes()); // e_phentsize
    h[56..58].copy_from_slice(&phnum.to_le_bytes()); // e_phnum
    h
}

fn encode_elf64_phdr(
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
) -> [u8; ELF64_PHDR_SIZE] {
    let mut p = [0u8; ELF64_PHDR_SIZE];
    p[0..4].copy_from_slice(&p_type.to_le_bytes());
    p[4..8].copy_from_slice(&p_flags.to_le_bytes());
    p[8..16].copy_from_slice(&p_offset.to_le_bytes());
    p[16..24].copy_from_slice(&p_vaddr.to_le_bytes());
    p[24..32].copy_from_slice(&0u64.to_le_bytes()); // p_paddr
    p[32..40].copy_from_slice(&p_filesz.to_le_bytes());
    p[40..48].copy_from_slice(&p_memsz.to_le_bytes());
    p[48..56].copy_from_slice(&p_align.to_le_bytes());
    p
}

/// Sort segments by start VA and coalesce overlapping or same-flag adjacent spans
/// without losing permission distinctions.
fn merge_segments(segments: &mut AdmittedVec<CoreSegment>) {
    if segments.is_empty() {
        return;
    }
    let slice = segments.as_mut_slice();
    slice.sort_unstable_by_key(|s| (s.start, s.end));
    let len = slice.len();
    let mut write_idx = 0usize;
    for read_idx in 1..len {
        let cur = slice[read_idx];
        let prev = &mut slice[write_idx];
        if cur.start < prev.end {
            // Truly overlapping: merge and keep readable content if either was faulted.
            if cur.end > prev.end {
                prev.end = cur.end;
            }
            prev.flags |= cur.flags;
            prev.is_unfaulted &= cur.is_unfaulted;
        } else if cur.start == prev.end
            && cur.flags == prev.flags
            && cur.is_unfaulted == prev.is_unfaulted
        {
            // Adjacent with identical permissions and fault state: coalesce cleanly.
            prev.end = cur.end;
        } else {
            write_idx += 1;
            slice[write_idx] = cur;
        }
    }
    let keep = (write_idx + 1).min(MAX_CORE_SEGMENTS);
    while segments.len() > keep {
        let _ = segments.pop();
    }
}

fn write_all_fd(
    write_fn: fn(&crate::process::FileDescriptor, &[u8]) -> Result<usize, SyscallError>,
    fd: &crate::process::FileDescriptor,
    mut data: &[u8],
) -> Result<(), SyscallError> {
    while !data.is_empty() {
        let n = write_fn(fd, data)?;
        if n == 0 {
            return Err(SyscallError::EIO);
        }
        data = &data[n..];
    }
    Ok(())
}

/// Attempt to write an ELF64 core dump for the dying process `pid` if `exit_code`
/// corresponds to a core-dumping signal (`128 + sig`), `RLIMIT_CORE > 0`, and
/// the address space is dumpable.
///
/// Returns `true` if a valid ELF core file was successfully created and written.
pub fn maybe_write_coredump(pid: ProcessId, exit_code: i32) -> bool {
    if exit_code <= 128 || exit_code > 128 + 64 {
        return false;
    }
    let sig = (exit_code - 128) as u8;
    if !is_core_dumping_signal(sig) {
        return false;
    }

    let Some(proc_arc) = get_process(pid) else {
        return false;
    };

    // Snapshot metadata, credentials handle, PID namespace, thread group, and VMA ranges
    // under Process -> MmState, then drop all Level-5 locks before blocking/VFS I/O.
    let (
        mut meta,
        mut segments,
        creds_arc,
        active_pid_ns,
        thread_group,
        tgid,
        raw_ppid,
        raw_pgid,
        raw_sid,
        is_group_fatal,
    ) = {
        let proc = proc_arc.lock();
        // Require established signal death matching `sig` before writing a core
        // dump so an ordinary numeric `exit_group(129..=192)` arriving through
        // ptrace or pending-exit paths can never trigger a false signal dump.
        if proc.term_sig == 0 || proc.term_sig != sig {
            return false;
        }
        // A thread-only fatal signal (`SECCOMP_RET_KILL_THREAD` where
        // `!group_fatal`) MUST NOT claim or write a core dump once another
        // member has already established a group-fatal outcome (e.g. SIGTERM /
        // SIGKILL), preserving the established group outcome.
        if !proc.group_fatal && proc.thread_group.coredump_outcome().0 != 0 {
            return false;
        }
        if proc.memory_space == 0 {
            return false;
        }
        let is_group_fatal = proc.group_fatal;
        let rlimit_core = proc.rlimits[RLIMIT_CORE].rlim_cur;
        if rlimit_core == 0 {
            return false;
        }
        // Single-winner claim across the thread group so concurrent SMP thread crashes
        // never race to write overlapping core files.
        if !proc.thread_group.try_claim_coredump() {
            return false;
        }
        let mm = proc.mm.lock();
        if !mm.dumpable {
            return false;
        }

        let mut segments = AdmittedVec::new(HeapClass::CoreProcess);

        // Prioritize Stack, ELF, and Brk before mmap_regions so high-VA stack memory is
        // never dropped when a process has > MAX_CORE_SEGMENTS VMAs.
        let stk_s = align_down(mm.stack_floor_committed as u64, PAGE_SIZE);
        let stk_e = align_up(mm.stack_top as u64, PAGE_SIZE);
        if stk_s > 0
            && stk_s < stk_e
            && stk_e <= USER_SPACE_TOP
            && segments.len() < MAX_CORE_SEGMENTS
        {
            let _ = segments.try_push(CoreSegment {
                start: stk_s,
                end: stk_e,
                flags: PF_R | PF_W,
                is_unfaulted: false,
                file_offset: 0,
                filesz: 0,
            });
        }

        if let Some(ref elf_segs) = mm.elf_segments {
            for (idx, &(seg_start, seg_end)) in elf_segs.iter().enumerate() {
                if segments.len() >= MAX_CORE_SEGMENTS {
                    break;
                }
                let s = align_down(seg_start as u64, PAGE_SIZE);
                let e = align_up(seg_end as u64, PAGE_SIZE);
                if s >= e || e > USER_SPACE_TOP {
                    continue;
                }
                // Text segment (index 0) is R+X; subsequent data/BSS segments are R+W (never RWX).
                let flags = if idx == 0 { PF_R | PF_X } else { PF_R | PF_W };
                let _ = segments.try_push(CoreSegment {
                    start: s,
                    end: e,
                    flags,
                    is_unfaulted: false,
                    file_offset: 0,
                    filesz: 0,
                });
            }
        }

        let brk_s = align_down(mm.brk_start as u64, PAGE_SIZE);
        let brk_e = align_up(mm.brk as u64, PAGE_SIZE);
        if brk_s > 0
            && brk_s < brk_e
            && brk_e <= USER_SPACE_TOP
            && segments.len() < MAX_CORE_SEGMENTS
        {
            let _ = segments.try_push(CoreSegment {
                start: brk_s,
                end: brk_e,
                flags: PF_R | PF_W,
                is_unfaulted: false,
                file_offset: 0,
                filesz: 0,
            });
        }

        for (&base, &entry) in mm.mmap_regions.iter() {
            if segments.len() >= MAX_CORE_SEGMENTS {
                break;
            }
            if entry.has_transient() || entry.is_prot_none() {
                continue;
            }
            // Exclude `memfd_secret(447)` mappings (`VM_DONTDUMP`); their frames
            // are unmapped from the kernel direct map.
            if mm.shared_regions.get(&base).is_some_and(|r| r.is_secret()) {
                continue;
            }
            let len = entry.len();
            if len == 0 {
                continue;
            }
            let start = align_down(base as u64, PAGE_SIZE);
            let end = align_up((base as u64).saturating_add(len as u64), PAGE_SIZE);
            if start >= end || end > USER_SPACE_TOP {
                continue;
            }
            let mut flags = 0u32;
            if entry.prot_read() {
                flags |= PF_R;
            }
            if entry.prot_write() {
                flags |= PF_W;
            }
            if entry.prot_exec() {
                flags |= PF_X;
            }
            if flags == 0 {
                continue;
            }
            // Exclude any sub-ranges marked `MADV_DONTDUMP` (`VMA_MADV_DONTDUMP`).
            let vma_start = start as usize;
            let vma_end = end as usize;
            if !mm.range_has_madv_flags(vma_start, vma_end, crate::process::VMA_MADV_DONTDUMP) {
                if segments
                    .try_push(CoreSegment {
                        start,
                        end,
                        flags,
                        is_unfaulted: entry.is_unfaulted(),
                        file_offset: 0,
                        filesz: 0,
                    })
                    .is_err()
                {
                    break;
                }
            } else {
                let mut cur = vma_start;
                if let Some((&_ps, &(pe, pm))) = mm.madv_flags.range(..vma_start).next_back() {
                    if pe > vma_start && (pm & crate::process::VMA_MADV_DONTDUMP) != 0 {
                        cur = pe.min(vma_end);
                    }
                }
                for (&ms, &(me, mmask)) in mm.madv_flags.range(vma_start..vma_end) {
                    if (mmask & crate::process::VMA_MADV_DONTDUMP) == 0 {
                        continue;
                    }
                    if ms > cur {
                        if segments.len() >= MAX_CORE_SEGMENTS
                            || segments
                                .try_push(CoreSegment {
                                    start: cur as u64,
                                    end: ms.min(vma_end) as u64,
                                    flags,
                                    is_unfaulted: entry.is_unfaulted(),
                                    file_offset: 0,
                                    filesz: 0,
                                })
                                .is_err()
                        {
                            cur = vma_end;
                            break;
                        }
                    }
                    cur = cur.max(me.min(vma_end));
                    if cur >= vma_end {
                        break;
                    }
                }
                if cur < vma_end && segments.len() < MAX_CORE_SEGMENTS {
                    if segments
                        .try_push(CoreSegment {
                            start: cur as u64,
                            end: vma_end as u64,
                            flags,
                            is_unfaulted: entry.is_unfaulted(),
                            file_offset: 0,
                            filesz: 0,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            }
        }

        let mut comm = [0u8; 16];
        let name_bytes = proc.name.as_bytes();
        let comm_len = name_bytes.len().min(15);
        comm[..comm_len].copy_from_slice(&name_bytes[..comm_len]);

        let active_pid_ns = proc.pid_ns_chain.last().map(|e| Arc::clone(&e.ns));
        let ns_pid = proc.pid_ns_chain.last().map(|e| e.pid).unwrap_or(proc.pid) as u32;
        let regs = CoreRegs::capture_verified_user_regs(&proc);

        let Ok(meta) = Box::try_new(CoreMeta {
            global_pid: proc.pid as u32,
            ns_pid,
            ppid: 0,
            pgid: 0,
            sid: 0,
            uid: 65534,
            gid: 65534,
            nice: proc.nice as i8,
            sig: sig as u32,
            timestamp_sec: crate::time::realtime_ns() / 1_000_000_000,
            comm,
            comm_len,
            rlimit_core,
            regs,
            auxv: mm.saved_auxv.clone(),
        }) else {
            return false;
        };

        (
            meta,
            segments,
            proc.shared_credentials(),
            active_pid_ns,
            Arc::clone(&proc.thread_group),
            proc.tgid,
            proc.ppid,
            proc.thread_group.pgid(),
            proc.thread_group.sid(),
            is_group_fatal,
        )
    };

    // Read real credentials outside the PCB lock (bounded spin on try_read, failing
    // closed instead of ever falling back to root UID/GID 0).
    let mut got_creds = false;
    for _ in 0..1024 {
        if let Some(creds) = creds_arc.try_read() {
            meta.uid = creds.uid;
            meta.gid = creds.gid;
            got_creds = true;
            break;
        }
        core::hint::spin_loop();
    }
    drop(creds_arc);
    if !got_creds {
        return false;
    }

    // Translate ppid/pgid/sid into the crashing task's owning PID namespace (never leak host PIDs).
    if let Some(ref ns) = active_pid_ns {
        meta.ppid = ns.lookup_ns_pid(raw_ppid).unwrap_or(0) as u32;
        meta.pgid = ns.lookup_ns_pid(raw_pgid).unwrap_or(0) as u32;
        meta.sid = ns.lookup_ns_pid(raw_sid).unwrap_or(0) as u32;
    } else {
        meta.ppid = raw_ppid as u32;
        meta.pgid = raw_pgid as u32;
        meta.sid = raw_sid as u32;
    }
    drop(active_pid_ns);

    let Some(vfs_cb) = get_vfs_coredump_callbacks() else {
        return false;
    };

    // Expand core_pattern into heap-admitted buffer (keeps VFS call stack tiny).
    let mut path_vec = AdmittedVec::new(HeapClass::CoreProcess);
    if path_vec.try_reserve_exact(256).is_err() {
        return false;
    }
    for _ in 0..256 {
        if path_vec.try_push(0).is_err() {
            return false;
        }
    }
    let path_len = {
        let g = CORE_PATTERN.read();
        let Some(n) = expand_core_pattern(&g.buf[..g.len], &meta, path_vec.as_mut_slice()) else {
            return false;
        };
        n
    };
    while path_vec.len() > path_len {
        let _ = path_vec.pop();
    }
    let Ok(path_str) = core::str::from_utf8(path_vec.as_slice()) else {
        return false;
    };

    merge_segments(&mut segments);

    let Ok(notes) = build_core_notes(&meta) else {
        return false;
    };

    let byte_limit = meta.rlimit_core.min(MAX_CORE_DUMP_BYTES);
    let sig_u32 = meta.sig;
    // Drop CoreMeta before opening/writing via VFS to minimize live state.
    drop(meta);

    let phnum = (1 + segments.len()) as u16;
    let note_offset = (ELF64_EHDR_SIZE + (phnum as usize) * ELF64_PHDR_SIZE) as u64;
    let notes_end = note_offset.saturating_add(notes.len() as u64);
    if notes_end > byte_limit {
        return false;
    }

    // Assign page-aligned file offsets and bounded filesz to each PT_LOAD segment.
    let mut cur_off = align_up(notes_end, PAGE_SIZE);
    let mut any_load_bytes = false;
    for seg in segments.as_mut_slice().iter_mut() {
        let memsz = seg.end.saturating_sub(seg.start);
        seg.file_offset = cur_off;
        if cur_off >= byte_limit {
            seg.filesz = 0;
        } else {
            let avail = align_down(byte_limit - cur_off, PAGE_SIZE);
            seg.filesz = memsz.min(avail);
            if seg.filesz > 0 {
                any_load_bytes = true;
            }
            cur_off = cur_off.saturating_add(seg.filesz);
        }
    }

    // Open newly-created core file strictly outside Process/MmState locks.
    let Ok(fd) = (vfs_cb.open)(path_str) else {
        return false;
    };

    let write_ok = (|| -> Result<(), SyscallError> {
        let ehdr = encode_elf64_ehdr(phnum);
        write_all_fd(vfs_cb.write, &fd, &ehdr)?;

        let note_phdr = encode_elf64_phdr(PT_NOTE, 0, note_offset, 0, notes.len() as u64, 0, 4);
        write_all_fd(vfs_cb.write, &fd, &note_phdr)?;

        for seg in segments.as_slice() {
            let memsz = seg.end.saturating_sub(seg.start);
            let phdr = encode_elf64_phdr(
                PT_LOAD,
                seg.flags,
                seg.file_offset,
                seg.start,
                seg.filesz,
                memsz,
                PAGE_SIZE,
            );
            write_all_fd(vfs_cb.write, &fd, &phdr)?;
        }

        write_all_fd(vfs_cb.write, &fd, notes.as_slice())?;

        if any_load_bytes {
            // Allocate a single heap-admitted 4 KiB buffer for padding and page-by-page usercopy.
            let mut page_buf = AdmittedVec::new(HeapClass::CoreProcess);
            page_buf
                .try_reserve_exact(PAGE_SIZE as usize)
                .map_err(|_| SyscallError::ENOMEM)?;
            for _ in 0..PAGE_SIZE {
                page_buf.try_push(0).map_err(|_| SyscallError::ENOMEM)?;
            }

            // Zero-pad between end of PT_NOTE and the first page-aligned PT_LOAD offset
            // ONLY when at least one PT_LOAD segment has filesz > 0 (respects RLIMIT_CORE).
            let first_load_off = align_up(notes_end, PAGE_SIZE);
            let pad_bytes = (first_load_off - notes_end) as usize;
            if pad_bytes > 0 {
                write_all_fd(vfs_cb.write, &fd, &page_buf.as_slice()[..pad_bytes])?;
            }

            // Copy each readable page from the dying process's address space.
            for seg in segments.as_slice() {
                let mut va = seg.start;
                let dump_end = seg.start.saturating_add(seg.filesz);
                while va < dump_end {
                    let chunk = (dump_end - va).min(PAGE_SIZE) as usize;
                    let buf_slice = &mut page_buf.as_mut_slice()[..chunk];
                    if seg.is_unfaulted {
                        // Never fault in physical frames for untouched lazy-anonymous VMAs.
                        buf_slice.fill(0);
                    } else if crate::usercopy::copy_from_user_safe(buf_slice, va as *const u8)
                        .is_err()
                    {
                        buf_slice.fill(0);
                    }
                    write_all_fd(vfs_cb.write, &fd, &page_buf.as_slice()[..chunk])?;
                    va = va.saturating_add(chunk as u64);
                }
            }
        }
        Ok(())
    })();

    drop(fd);
    if write_ok.is_err() {
        // Remove truncated/corrupt core file created by this dump on write error.
        let _ = (vfs_cb.unlink)(path_str);
        return false;
    }

    // Record core dump outcome on the thread group AND crashing/leader PCBs so
    // `wait4(WCOREDUMP)` and `waitid(CLD_DUMPED)` observe it even if a non-leader crashed.
    // Never allow a non-group-fatal thread-only dump to overwrite an already
    // established group-fatal signal.
    if !is_group_fatal && thread_group.coredump_outcome().0 != 0 {
        let _ = (vfs_cb.unlink)(path_str);
        return false;
    }
    thread_group.record_coredump_outcome(sig_u32, true);
    {
        let mut proc = proc_arc.lock();
        proc.term_sig = sig_u32 as u8;
        proc.core_dumped = true;
    }
    if tgid != pid {
        if let Some(leader_arc) = get_process(tgid) {
            let mut leader = leader_arc.lock();
            if leader.term_sig == 0 || !leader.group_fatal {
                leader.term_sig = sig_u32 as u8;
                leader.core_dumped = true;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_meta() -> CoreMeta {
        mm::publish_heap_budgets();
        let mut comm = [0u8; 16];
        comm[..7].copy_from_slice(b"crash/1");
        let auxv = SavedAuxv::try_new_arc(&[(6, 4096), (9, 0x401000), (0, 0)]).ok();
        CoreMeta {
            global_pid: 42,
            ns_pid: 7,
            ppid: 1,
            pgid: 7,
            sid: 1,
            uid: 1000,
            gid: 1000,
            nice: 0,
            sig: 11,
            timestamp_sec: 1_700_000_000,
            comm,
            comm_len: 7,
            rlimit_core: 1024 * 1024,
            regs: CoreRegs {
                rip: 0x401234,
                rsp: 0x7fff_ff00,
                rax: 0xdeadbeef,
                ..CoreRegs::default()
            },
            auxv,
        }
    }

    #[test]
    fn core_pattern_expansion_and_pipe_rejection() {
        let mut meta = sample_meta();
        let mut out = [0u8; 256];
        let n = expand_core_pattern(b"/tmp/core.%e.%p.%P.%s.%u.%g.%t.%%", &meta, &mut out)
            .expect("valid pattern");
        assert_eq!(
            &out[..n],
            b"/tmp/core.crash!1.7.42.11.1000.1000.1700000000.%"
        );
        assert!(expand_core_pattern(b"|/usr/bin/apport", &meta, &mut out).is_none());
        assert!(expand_core_pattern(b"", &meta, &mut out).is_none());

        // Path traversal via comm == ".." or "." must be neutralized.
        meta.comm = [0u8; 16];
        meta.comm[..2].copy_from_slice(b"..");
        meta.comm_len = 2;
        let n2 = expand_core_pattern(b"/var/cores/%e/core", &meta, &mut out).expect("sanitized");
        assert_eq!(&out[..n2], b"/var/cores/_/core");

        // Invalid UTF-8 in write_core_pattern must fail closed with EINVAL.
        assert_eq!(write_core_pattern(&[0xff, 0xfe]), Err(SyscallError::EINVAL));
    }

    #[test]
    fn core_notes_encode_valid_elf_notes() {
        let meta = sample_meta();
        let notes = build_core_notes(&meta).expect("notes");
        let n = notes.as_slice();
        // Verify first note is NT_PRSTATUS with name "CORE\0" and descsz 336.
        assert_eq!(u32::from_le_bytes(n[0..4].try_into().unwrap()), 5);
        assert_eq!(
            u32::from_le_bytes(n[4..8].try_into().unwrap()),
            ELF_PRSTATUS_SIZE as u32
        );
        assert_eq!(
            u32::from_le_bytes(n[8..12].try_into().unwrap()),
            NT_PRSTATUS
        );
        assert_eq!(&n[12..17], b"CORE\0");
        // Verify RIP inside user_regs_struct (offset 112 + 16*8 = 240 from desc start = 20 + 240 = 260).
        let rip_off = 20 + 112 + 16 * 8;
        assert_eq!(
            u64::from_le_bytes(n[rip_off..rip_off + 8].try_into().unwrap()),
            0x401234
        );
        // Second note starts at 20 + 336 = 356: NT_PRPSINFO (descsz 136).
        let ps_off = 20 + ELF_PRSTATUS_SIZE;
        assert_eq!(
            u32::from_le_bytes(n[ps_off + 4..ps_off + 8].try_into().unwrap()),
            ELF_PRPSINFO_SIZE as u32
        );
        assert_eq!(
            u32::from_le_bytes(n[ps_off + 8..ps_off + 12].try_into().unwrap()),
            NT_PRPSINFO
        );
        // Third note starts at ps_off + 20 + 136 = 512: NT_AUXV (3 pairs = 48 bytes).
        let aux_off = ps_off + 20 + ELF_PRPSINFO_SIZE;
        assert_eq!(
            u32::from_le_bytes(n[aux_off + 4..aux_off + 8].try_into().unwrap()),
            48
        );
        assert_eq!(
            u32::from_le_bytes(n[aux_off + 8..aux_off + 12].try_into().unwrap()),
            NT_AUXV
        );

        // Verify merge_segments preserves distinct adjacent flags.
        let mut segs = AdmittedVec::new(HeapClass::CoreProcess);
        segs.try_push(CoreSegment {
            start: 0x1000,
            end: 0x2000,
            flags: PF_R | PF_X,
            is_unfaulted: false,
            file_offset: 0,
            filesz: 0,
        })
        .unwrap();
        segs.try_push(CoreSegment {
            start: 0x2000,
            end: 0x3000,
            flags: PF_R | PF_W,
            is_unfaulted: false,
            file_offset: 0,
            filesz: 0,
        })
        .unwrap();
        merge_segments(&mut segs);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs.as_slice()[0].flags, PF_R | PF_X);
        assert_eq!(segs.as_slice()[1].flags, PF_R | PF_W);
    }
}
