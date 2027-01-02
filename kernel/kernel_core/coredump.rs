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
use mm::page_table::{decode_swap_pte, with_user_root_manager, UserLeafEntry, UserPtSpan};
use mm::{AdmittedVec, HeapClass};
use spin::RwLock;
use x86_64::structures::paging::PageTableFlags;
use x86_64::VirtAddr;

use crate::process::{
    get_process, MmState, Process, ProcessId, SavedAuxv, RLIMIT_CORE, VMA_MADV_DONTDUMP,
};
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
    /// A live exception frame takes priority over a possibly older syscall entry.
    /// Never read proc.context, which can contain Ring-0 continuations and stack
    /// pointers. Apply the same user-boundary checks to both sources.
    fn capture_verified_user_regs(
        proc: &crate::process::Process,
        exception: Option<&Self>,
    ) -> Self {
        let mut regs = if let Some(regs) = exception {
            *regs
        } else if let Ok(ur) = crate::syscall::read_tracee_regs(proc) {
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
                rip: ur.words[16],
                cs: ur.words[17],
                eflags: ur.words[18],
                rsp: ur.words[19],
                ss: ur.words[20],
                fs_base: ur.words[21],
                gs_base: ur.words[22],
                ds: ur.words[23],
                es: ur.words[24],
                fs: ur.words[25],
                gs: ur.words[26],
            }
        } else {
            return Self::default();
        };
        if (regs.cs & 3) != 3
            || (regs.ss & 3) != 3
            || regs.rip >= USER_SPACE_TOP
            || regs.rsp >= USER_SPACE_TOP
        {
            return Self::default();
        }
        if regs.fs_base >= USER_SPACE_TOP {
            regs.fs_base = 0;
        }
        if regs.gs_base >= USER_SPACE_TOP {
            regs.gs_base = 0;
        }
        regs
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CoreSource {
    User,
    Elf,
    Zero,
}

#[derive(Debug, Clone, Copy)]
struct CoreSegment {
    start: u64,
    end: u64,
    flags: u32,
    source: CoreSource,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ElfPage {
    Resident(u32),
    Swapped(u32),
    Missing,
}

fn resident_elf_page(flags: PageTableFlags) -> ElfPage {
    // x86 user mappings are readable. COW preserves write permission until
    // a real mprotect downgrade replaces it with read-only COW tracking.
    let mut prot = PF_R;
    if flags.intersects(PageTableFlags::WRITABLE | crate::fork::cow_flag()) {
        prot |= PF_W;
    }
    if !flags.contains(PageTableFlags::NO_EXECUTE) {
        prot |= PF_X;
    }
    ElfPage::Resident(prot)
}

fn elf_page_from_pte(raw: u64) -> ElfPage {
    let flags = PageTableFlags::from_bits_truncate(raw);
    if flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE) {
        resident_elf_page(flags)
    } else if let Some((_, _, r, w, x)) = decode_swap_pte(raw) {
        ElfPage::Swapped((u32::from(r) << 2) | (u32::from(w) << 1) | u32::from(x))
    } else {
        ElfPage::Missing
    }
}

/// Inspect at most one PT (512 pages) per lock acquisition. Skip absent
/// subtrees in one step even for very large demand-zero ELF segments.
fn probe_elf_run(proc: &Process, start: u64, end: u64) -> (ElfPage, u64) {
    // SAFETY: the caller holds the PCB lock, pinning this task's root. No
    // mapping is modified and no PT reference escapes the read-only walk.
    unsafe {
        with_user_root_manager(proc.memory_space as u64, |mgr| {
            let (span, limit) = mgr.user_pt_span(start as usize, end as usize);
            let limit = limit as u64;
            match span {
                UserPtSpan::Skip => (ElfPage::Missing, limit),
                UserPtSpan::Huge2M => {
                    let page = match mgr.inspect_user_leaf(VirtAddr::new(start)) {
                        Some(UserLeafEntry::Huge2M { flags, .. }) => resident_elf_page(flags),
                        _ => ElfPage::Missing,
                    };
                    (page, limit)
                }
                UserPtSpan::Table => {
                    let page = |va| {
                        elf_page_from_pte(mgr.read_raw_user_pte(VirtAddr::new(va)).unwrap_or(0))
                    };
                    let first = page(start);
                    let mut next = start + PAGE_SIZE;
                    while next < limit && page(next) == first {
                        next += PAGE_SIZE;
                    }
                    (first, next)
                }
            }
        })
    }
    .unwrap_or((ElfPage::Missing, end))
}

/// Subtract every DONTDUMP interval, including a range beginning before
/// this load. Merge adjacent permission runs before charging a segment slot.
fn push_excluding_dontdump(
    mm: &MmState,
    segments: &mut AdmittedVec<CoreSegment>,
    start: u64,
    end: u64,
    flags: u32,
    source: CoreSource,
) -> bool {
    let mut push = |start: u64, end: u64| {
        if start >= end {
            return true;
        }
        if let Some(last) = segments.as_mut_slice().last_mut() {
            if last.end == start && last.flags == flags && last.source == source {
                last.end = end;
                return true;
            }
        }
        segments.len() < MAX_CORE_SEGMENTS
            && segments
                .try_push(CoreSegment {
                    start,
                    end,
                    flags,
                    source,
                    file_offset: 0,
                    filesz: 0,
                })
                .is_ok()
    };

    let mut cur = start;
    if let Some((_, &(until, mask))) = mm.madv_flags.range(..start as usize).next_back() {
        if mask & VMA_MADV_DONTDUMP != 0 {
            cur = cur.max(until as u64);
        }
    }
    for (&base, &(until, mask)) in mm.madv_flags.range(start as usize..end as usize) {
        if mask & VMA_MADV_DONTDUMP != 0 {
            if !push(cur, base as u64) {
                return false;
            }
            cur = cur.max(until as u64);
        }
    }
    push(cur, end)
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
            if prev.source == CoreSource::Zero || cur.source == CoreSource::Elf {
                prev.source = cur.source;
            }
        } else if cur.start == prev.end && cur.flags == prev.flags && cur.source == prev.source {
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

/// Populate `buf_slice` for one unfaulted file-backed `DemandElfSegment` page
/// directly from its backing file (strictly outside all PCB/MM locks), leaving
/// any leading pre-`seg_vaddr` or trailing BSS bytes zero-filled.
fn read_demand_elf_page(
    backing: &dyn crate::process::MmapFileBacking,
    dst_off: usize,
    file_off: u64,
    copy_len: usize,
    buf_slice: &mut [u8],
) -> Result<(), ()> {
    buf_slice.fill(0);
    let end_off = dst_off.saturating_add(copy_len).min(buf_slice.len());
    if dst_off >= end_off {
        return Ok(());
    }
    let total = end_off - dst_off;
    let mut done = 0usize;
    while done < total {
        let read_off = file_off.checked_add(done as u64).ok_or(())?;
        match backing.read_at(read_off, &mut buf_slice[dst_off + done..end_off]) {
            Ok(0) => break,
            Ok(n) if n <= total - done => {
                done += n;
            }
            Ok(_) | Err(_) => return Err(()),
        }
    }
    Ok(())
}

/// Attempt to write an ELF64 core dump for the dying process `pid` if `exit_code`
/// corresponds to a core-dumping signal (`128 + sig`), `RLIMIT_CORE > 0`, and
/// the address space is dumpable.
///
/// Returns `true` if a valid ELF core file was successfully created and written.
pub fn maybe_write_coredump(pid: ProcessId, exit_code: i32) -> bool {
    maybe_write_coredump_with_regs(pid, exit_code, None)
}

pub(crate) fn maybe_write_coredump_with_regs(
    pid: ProcessId,
    exit_code: i32,
    exception: Option<&CoreRegs>,
) -> bool {
    write_coredump(
        pid,
        exit_code,
        exception,
        get_vfs_coredump_callbacks(),
        probe_elf_run,
    )
}

fn write_coredump(
    pid: ProcessId,
    exit_code: i32,
    exception: Option<&CoreRegs>,
    vfs: Option<crate::syscall::VfsCoredumpCallbacks>,
    probe_elf: impl Fn(&Process, u64, u64) -> (ElfPage, u64),
) -> bool {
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
    ) = {
        let proc = proc_arc.lock();
        // Require established signal death matching `sig` before writing a core
        // dump so an ordinary numeric `exit_group(129..=192)` arriving through
        // ptrace or pending-exit paths can never trigger a false signal dump.
        if proc.term_sig == 0 || proc.term_sig != sig {
            return false;
        }
        // Reject BEFORE claiming `core_dump_claimed` whenever another member or
        // concurrent kernel kill (e.g. SIGKILL / SIGTERM) has already
        // established a distinct group-fatal signal, regardless of whether
        // `proc.group_fatal` was subsequently flipped.
        let existing_grp_sig = proc.thread_group.coredump_outcome().0;
        if existing_grp_sig != 0 && existing_grp_sig != sig as u32 {
            return false;
        }
        if proc.memory_space == 0 {
            return false;
        }
        let rlimit_core = proc.effective_rlimit(RLIMIT_CORE).rlim_cur;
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
        // never dropped when a process has > MAX_CORE_SEGMENTS VMAs, while still
        // honoring per-range `MADV_DONTDUMP` exclusions on `[stack]` and `[heap]`.
        let stk_s = align_down(mm.stack_floor_committed as u64, PAGE_SIZE);
        let stk_e = align_up(mm.stack_top as u64, PAGE_SIZE);
        if stk_s > 0 && stk_s < stk_e && stk_e <= USER_SPACE_TOP {
            let _ = push_excluding_dontdump(
                &mm,
                &mut segments,
                stk_s,
                stk_e,
                PF_R | PF_W,
                CoreSource::User,
            );
        }

        if let Some(elf_segs) = mm.elf_segments.as_deref() {
            'loads: for &(start, end) in elf_segs {
                if start >= end || end as u64 > USER_SPACE_TOP {
                    continue;
                }
                let mut va = align_down(start as u64, PAGE_SIZE);
                let end = align_up(end as u64, PAGE_SIZE);
                while va < end {
                    let (page, mut next) = probe_elf(&proc, va, end);
                    // The loader records both the executable and PT_INTERP. A
                    // materialized page (notably GNU_RELRO) overrides its
                    // original permissions. A hole with no backing is omitted.
                    let flags = match page {
                        ElfPage::Resident(flags) | ElfPage::Swapped(flags) => flags,
                        ElfPage::Missing => {
                            let segs = mm
                                .elf_demand_segments
                                .as_deref()
                                .map_or(&[][..], alloc::vec::Vec::as_slice);
                            if let Some(seg) = segs
                                .iter()
                                .find(|seg| (seg.page_base..seg.page_end).contains(&(va as usize)))
                            {
                                next = next.min(seg.page_end as u64);
                                seg.load_flags()
                            } else {
                                // Clip missing-hole span before any later demand segment.
                                if let Some(later_start) = segs
                                    .iter()
                                    .filter(|seg| (seg.page_base as u64) > va)
                                    .map(|seg| seg.page_base as u64)
                                    .min()
                                {
                                    next = next.min(later_start);
                                }
                                0
                            }
                        }
                    };
                    if flags != 0
                        && !push_excluding_dontdump(
                            &mm,
                            &mut segments,
                            va,
                            next,
                            flags,
                            CoreSource::Elf,
                        )
                    {
                        break 'loads;
                    }
                    va = next;
                }
            }
        }

        let brk_s = align_down(mm.brk_start as u64, PAGE_SIZE);
        let brk_e = align_up(mm.brk as u64, PAGE_SIZE);
        if brk_s > 0 && brk_s < brk_e && brk_e <= USER_SPACE_TOP {
            let _ = push_excluding_dontdump(
                &mm,
                &mut segments,
                brk_s,
                brk_e,
                PF_R | PF_W,
                CoreSource::User,
            );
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
            let source = if entry.is_unfaulted() {
                CoreSource::Zero
            } else {
                CoreSource::User
            };
            if !push_excluding_dontdump(&mm, &mut segments, start, end, flags, source) {
                break;
            }
        }

        let mut comm = [0u8; 16];
        let name_bytes = proc.name.as_bytes();
        let comm_len = name_bytes.len().min(15);
        comm[..comm_len].copy_from_slice(&name_bytes[..comm_len]);

        let active_pid_ns = proc.pid_ns_chain.last().map(|e| Arc::clone(&e.ns));
        let ns_pid = proc.pid_ns_chain.last().map(|e| e.pid).unwrap_or(proc.pid) as u32;
        let regs = CoreRegs::capture_verified_user_regs(&proc, exception);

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

    let Some(vfs_cb) = vfs else {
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
                    let src = va as *const u8;
                    let copied = match seg.source {
                        CoreSource::Zero => Err(()),
                        CoreSource::User => crate::usercopy::copy_from_user_safe(buf_slice, src),
                        CoreSource::Elf => {
                            // Page tables may change during VFS I/O. Recheck
                            // residency under the PCB lock, then drop *all*
                            // locks before usercopy or backing reads.
                            let (page, demand_slice) = {
                                let proc = proc_arc.lock();
                                let page = probe_elf(&proc, va, va + PAGE_SIZE).0;
                                let demand_slice = if matches!(page, ElfPage::Missing) {
                                    let mm = proc.mm.lock();
                                    mm.elf_demand_segments.as_deref().and_then(|segs| {
                                        segs.iter()
                                            .find(|seg| {
                                                (seg.page_base..seg.page_end)
                                                    .contains(&(va as usize))
                                            })
                                            .and_then(|seg| {
                                                crate::elf_loader::compute_elf_page_slice(
                                                    seg.seg_vaddr,
                                                    seg.file_offset,
                                                    seg.filesz,
                                                    va as usize,
                                                )
                                                .map(|slice| (Arc::clone(&seg.backing), slice))
                                            })
                                    })
                                } else {
                                    None
                                };
                                (page, demand_slice)
                            };
                            match page {
                                ElfPage::Missing => match demand_slice {
                                    Some((backing, (dst_off, file_off, copy_len))) => {
                                        read_demand_elf_page(
                                            &*backing, dst_off, file_off, copy_len, buf_slice,
                                        )
                                    }
                                    None => Err(()),
                                },
                                ElfPage::Resident(_) => {
                                    crate::usercopy::copy_from_user_no_fault(buf_slice, src)
                                }
                                ElfPage::Swapped(_) => {
                                    crate::usercopy::copy_from_user_safe(buf_slice, src)
                                }
                            }
                        }
                    };
                    if copied.is_err() {
                        buf_slice.fill(0);
                    }
                    write_all_fd(vfs_cb.write, &fd, &page_buf.as_slice()[..chunk])?;
                    va = va.saturating_add(chunk as u64);
                }
            }
        }
        Ok(())
    })();

    if write_ok.is_err() {
        // Remove truncated/corrupt core file ONLY if `path_str` still refers to
        // our open descriptor's `(fs_id, ino)` (never unlinking a replacement).
        let _ = (vfs_cb.unlink)(path_str, &fd);
        drop(fd);
        return false;
    }

    // Atomically commit `(sig_u32, dumped = true)` on the thread group ONLY if
    // no distinct group-fatal signal (e.g. concurrent SIGKILL / SIGTERM) has
    // already won, eliminating any check-to-store overwrite race.
    if !thread_group.try_record_coredump_outcome(sig_u32) {
        let _ = (vfs_cb.unlink)(path_str, &fd);
        drop(fd);
        return false;
    }
    drop(fd);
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

    #[cfg(feature = "host_harness")]
    mod hosted {
        use super::*;
        use crate::process::{ConsoleFile, FileDescriptor, HostedTasks};

        // Inject a private sink so hosted dumps exercise the ELF writer without
        // installing the process-wide VFS callbacks or affecting other tests.
        static IMAGE: spin::Mutex<alloc::vec::Vec<u8>> = spin::Mutex::new(alloc::vec::Vec::new());

        fn dump(
            tasks: &HostedTasks<1>,
            regs: Option<&CoreRegs>,
            probe_elf: impl Fn(&Process, u64, u64) -> (ElfPage, u64),
        ) -> alloc::vec::Vec<u8> {
            let vfs = crate::syscall::VfsCoredumpCallbacks {
                open: |_| {
                    IMAGE.lock().clear();
                    FileDescriptor::try_new(ConsoleFile { readable: false }, HeapClass::CoreProcess)
                        .map_err(|_| SyscallError::ENOMEM)
                },
                write: |_, bytes| {
                    IMAGE.lock().extend_from_slice(bytes);
                    Ok(bytes.len())
                },
                unlink: |_, _| panic!("unexpected partial core dump"),
            };
            {
                let mut p = tasks.tasks[0].lock();
                p.memory_space = 0x2000_0000;
                p.term_sig = 11;
                let mut limit = p.effective_rlimit(RLIMIT_CORE);
                limit.rlim_cur = MAX_CORE_DUMP_BYTES;
                p.set_rlimit(RLIMIT_CORE, limit);
                p.mm.lock().dumpable = true;
            }
            assert!(write_coredump(
                tasks.pids[0],
                139,
                regs,
                Some(vfs),
                probe_elf
            ));
            core::mem::take(&mut *IMAGE.lock())
        }

        fn word(bytes: &[u8], pos: usize) -> u64 {
            u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap())
        }

        #[test]
        fn elf_loads_follow_live_relro_and_interp_permissions_exclude_dontdump_and_skip_bss() {
            struct Untouched;
            impl crate::process::MmapFileBacking for Untouched {
                fn read_at(&self, _: u64, _: &mut [u8]) -> Result<usize, SyscallError> {
                    panic!("core writer faulted in an untouched ELF page")
                }
                fn file_size(&self) -> Result<u64, SyscallError> {
                    Ok(0)
                }
                fn dev_ino(&self) -> (u64, u64) {
                    (0, 0)
                }
            }
            let mut tasks = HostedTasks::new();
            tasks.enable_usercopy();
            crate::process::set_current_pid(Some(tasks.pids[0]));
            // Real usercopy addresses, filled even for synthetic absent pages:
            // a stray access to BSS or excluded bytes is visible in the image.
            let mut memory = alloc::vec![0x5au8; 14 * PAGE_SIZE as usize];
            let base = align_up(memory.as_mut_ptr() as u64, PAGE_SIZE);
            let addr = |page: u64| (base + page * PAGE_SIZE) as usize;
            let private = addr(5) - memory.as_ptr() as usize;
            memory[private..private + 2 * PAGE_SIZE as usize].fill(0xa7);
            {
                let p = tasks.tasks[0].lock();
                let mut mm = p.mm.lock();
                // Four lld loads followed by the interpreter. RELRO changes
                // only the first page of the third load to read-only.
                mm.elf_segments = Some(Arc::new(alloc::vec![
                    (addr(0), addr(1)),
                    (addr(1), addr(2)),
                    (addr(2), addr(4)),
                    (addr(4), addr(9)),
                    (addr(10), addr(11)),
                    (addr(11), addr(12)),
                    (addr(12), addr(13)),
                ]));
                mm.elf_demand_segments = Some(Arc::new(alloc::vec![
                    crate::elf_loader::DemandElfSegment::new(
                        addr(6),
                        addr(9),
                        addr(6),
                        0,
                        0,
                        true,
                        true,
                        false,
                        Arc::new(Untouched),
                    )
                ]));
                mm.update_madv_flags(addr(5), addr(7), VMA_MADV_DONTDUMP, 0)
                    .unwrap();
            }
            let present = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
            let ro = present | PageTableFlags::NO_EXECUTE;
            let core = dump(&tasks, None, |_, va, end| {
                let pte = match (va - base) / PAGE_SIZE {
                    0 | 10 => ro,
                    1 | 11 => present,
                    2 => ro | crate::fork::cow_readonly_flag(),
                    4 => ro | crate::fork::cow_flag(),
                    6..=8 => PageTableFlags::empty(),
                    _ => ro | PageTableFlags::WRITABLE,
                };
                (elf_page_from_pte(pte.bits()), (va + PAGE_SIZE).min(end))
            });
            let loads = [
                (0, 1, PF_R),
                (1, 2, PF_R | PF_X),
                (2, 3, PF_R),
                (3, 5, PF_R | PF_W),
                (7, 9, PF_R | PF_W),
                (10, 11, PF_R),
                (11, 12, PF_R | PF_X),
                (12, 13, PF_R | PF_W),
            ];
            let phnum = u16::from_le_bytes(core[56..58].try_into().unwrap());
            assert_eq!(phnum as usize, 1 + loads.len());
            for (i, (first, end, flags)) in loads.into_iter().enumerate() {
                let h = ELF64_EHDR_SIZE + (i + 1) * ELF64_PHDR_SIZE;
                assert_eq!(word(&core, h) as u32, PT_LOAD);
                assert_eq!((word(&core, h) >> 32) as u32, flags);
                assert_eq!(word(&core, h + 16), addr(first) as u64);
                let size = (end - first) * PAGE_SIZE;
                assert_eq!(word(&core, h + 32), size);
                assert_eq!(word(&core, h + 40), size);
                let off = word(&core, h + 8) as usize;
                let expected = if first == 7 { 0 } else { 0x5a };
                assert!(
                    core[off..off + size as usize]
                        .iter()
                        .all(|b| *b == expected),
                    "load {i}"
                );
            }
            assert!(!core.windows(16).any(|window| window == [0xa7; 16]));
        }

        #[test]
        fn coredump_reads_unfaulted_file_backed_demand_elf_segments() {
            struct SliceBacking {
                bytes: alloc::vec::Vec<u8>,
                max_chunk: usize,
                reads: core::sync::atomic::AtomicUsize,
            }
            impl crate::process::MmapFileBacking for SliceBacking {
                fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, SyscallError> {
                    self.reads
                        // lint-fetch-add: allow
                        .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                    let off = usize::try_from(offset).unwrap_or(self.bytes.len());
                    if off >= self.bytes.len() {
                        return Ok(0);
                    }
                    let n = buf.len().min(self.bytes.len() - off).min(self.max_chunk);
                    buf[..n].copy_from_slice(&self.bytes[off..off + n]);
                    Ok(n)
                }
                fn file_size(&self) -> Result<u64, SyscallError> {
                    Ok(self.bytes.len() as u64)
                }
                fn dev_ino(&self) -> (u64, u64) {
                    (2, 7)
                }
            }
            struct PanicIfRead;
            impl crate::process::MmapFileBacking for PanicIfRead {
                fn read_at(&self, _: u64, _: &mut [u8]) -> Result<usize, SyscallError> {
                    panic!("pure BSS demand page must not touch backing")
                }
                fn file_size(&self) -> Result<u64, SyscallError> {
                    Ok(0)
                }
                fn dev_ino(&self) -> (u64, u64) {
                    (2, 8)
                }
            }

            let mut tasks = HostedTasks::new();
            tasks.enable_usercopy();
            crate::process::set_current_pid(Some(tasks.pids[0]));
            let mut memory = alloc::vec![0xeeu8; 6 * PAGE_SIZE as usize];
            let base = align_up(memory.as_mut_ptr() as u64, PAGE_SIZE);
            let addr = |page: u64| (base + page * PAGE_SIZE) as usize;

            // File backing holds distinct patterns for:
            // - Segment 0 (RX): page 0, full 4 KiB at file offset 0x100
            // - Segment 1 (RW): pages 2..5 (leaving page 1 as a missing hole),
            //   non-page-aligned start `addr(2) + 0x120`, `filesz = 0x1400`
            //   (so page 2 has 0x120 leading zeros + 0xee0 file bytes,
            //    page 3 has 0x520 file bytes + 0xae0 BSS zeros,
            //    page 4 is pure BSS and must be zeroed without reading).
            let mut file_bytes = alloc::vec![0u8; 0x3000];
            file_bytes[0x100..0x1100].fill(0x3c);
            file_bytes[0x1200..0x1200 + 0x1400].fill(0x6d);
            let backing = Arc::new(SliceBacking {
                bytes: file_bytes,
                max_chunk: 512, // exercise multi-chunk short reads
                reads: core::sync::atomic::AtomicUsize::new(0),
            });

            {
                let p = tasks.tasks[0].lock();
                let mut mm = p.mm.lock();
                // Single coalesced elf_segments span covering page 0 (RX),
                // page 1 (hole), pages 2..5 (file+BSS RW), proving Pass 1
                // clips coalesced missing spans to each DemandElfSegment.
                mm.elf_segments = Some(Arc::new(alloc::vec![(addr(0), addr(5))]));
                mm.elf_demand_segments = Some(Arc::new(alloc::vec![
                    crate::elf_loader::DemandElfSegment::new(
                        addr(0),
                        addr(1),
                        addr(0),
                        0x100,
                        PAGE_SIZE as usize,
                        true,
                        false,
                        true,
                        Arc::clone(&backing) as Arc<dyn crate::process::MmapFileBacking>,
                    ),
                    crate::elf_loader::DemandElfSegment::new(
                        addr(2),
                        addr(4),
                        addr(2) + 0x120,
                        0x1200,
                        0x1400,
                        true,
                        true,
                        false,
                        Arc::clone(&backing) as Arc<dyn crate::process::MmapFileBacking>,
                    ),
                    crate::elf_loader::DemandElfSegment::new(
                        addr(4),
                        addr(5),
                        addr(4),
                        0,
                        0,
                        true,
                        true,
                        false,
                        Arc::new(PanicIfRead),
                    ),
                ]));
            }

            // Probe coalesces the entire 5-page range as `ElfPage::Missing`.
            let core = dump(&tasks, None, |_, _, end| (ElfPage::Missing, end));
            let phnum = u16::from_le_bytes(core[56..58].try_into().unwrap());
            // PT_NOTE + 2 PT_LOADs (page 0 RX, pages 2..5 RW; hole at page 1 omitted).
            assert_eq!(phnum, 3);

            // PT_LOAD #0: page 0 (RX), all 0x3c from file backing.
            let h0 = ELF64_EHDR_SIZE + ELF64_PHDR_SIZE;
            assert_eq!(word(&core, h0) as u32, PT_LOAD);
            assert_eq!((word(&core, h0) >> 32) as u32, PF_R | PF_X);
            assert_eq!(word(&core, h0 + 16), addr(0) as u64);
            assert_eq!(word(&core, h0 + 32), PAGE_SIZE);
            let off0 = word(&core, h0 + 8) as usize;
            assert!(core[off0..off0 + PAGE_SIZE as usize]
                .iter()
                .all(|&b| b == 0x3c));

            // PT_LOAD #1: pages 2..5 (RW, 3 pages).
            let h1 = ELF64_EHDR_SIZE + 2 * ELF64_PHDR_SIZE;
            assert_eq!(word(&core, h1) as u32, PT_LOAD);
            assert_eq!((word(&core, h1) >> 32) as u32, PF_R | PF_W);
            assert_eq!(word(&core, h1 + 16), addr(2) as u64);
            assert_eq!(word(&core, h1 + 32), 3 * PAGE_SIZE);
            let off1 = word(&core, h1 + 8) as usize;
            let p2 = &core[off1..off1 + PAGE_SIZE as usize];
            let p3 = &core[off1 + PAGE_SIZE as usize..off1 + 2 * PAGE_SIZE as usize];
            let p4 = &core[off1 + 2 * PAGE_SIZE as usize..off1 + 3 * PAGE_SIZE as usize];
            assert!(p2[..0x120].iter().all(|&b| b == 0));
            assert!(p2[0x120..].iter().all(|&b| b == 0x6d));
            assert!(p3[..0x520].iter().all(|&b| b == 0x6d));
            assert!(p3[0x520..].iter().all(|&b| b == 0));
            assert!(p4.iter().all(|&b| b == 0));
            assert!(backing.reads.load(core::sync::atomic::Ordering::Relaxed) > 0);
        }

        #[test]
        fn exception_without_syscall_frame_populates_et_core_prstatus() {
            let tasks = HostedTasks::new();
            let regs = CoreRegs {
                cs: 0x33,
                ss: 0x2b,
                rip: 0x401280,
                rsp: 0x7fff_fff0,
                eflags: 0x246,
                rax: 0xdead_beef,
                rcx: 0xcafe,
                r11: 0x11,
                r15: 0x15,
                fs_base: 0x71234000,
                gs_base: 0x75678000,
                orig_rax: u64::MAX,
                ..CoreRegs::default()
            };
            {
                let p = tasks.tasks[0].lock();
                assert!(crate::syscall::read_tracee_regs(&p).is_err());
                assert_eq!(CoreRegs::capture_verified_user_regs(&p, None).rip, 0);
                for bad in [
                    CoreRegs { cs: 8, ..regs },
                    CoreRegs { ss: 16, ..regs },
                    CoreRegs {
                        rip: USER_SPACE_TOP,
                        ..regs
                    },
                    CoreRegs {
                        rsp: u64::MAX,
                        ..regs
                    },
                ] {
                    let rejected = CoreRegs::capture_verified_user_regs(&p, Some(&bad));
                    assert_eq!((rejected.rip, rejected.rax), (0, 0));
                }
                let bad_tls = CoreRegs {
                    fs_base: USER_SPACE_TOP,
                    gs_base: u64::MAX,
                    ..regs
                };
                let sanitized = CoreRegs::capture_verified_user_regs(&p, Some(&bad_tls));
                assert_eq!((sanitized.fs_base, sanitized.gs_base), (0, 0));
            }
            let core = dump(&tasks, Some(&regs), |_, _, _| unreachable!());
            assert_eq!(&core[..4], b"\x7fELF");
            assert_eq!(
                u16::from_le_bytes(core[16..18].try_into().unwrap()),
                ET_CORE
            );
            let phdr = word(&core, 32) as usize;
            assert_eq!(word(&core, phdr) as u32, PT_NOTE);
            let note = word(&core, phdr + 8) as usize;
            assert_eq!(word(&core, note + 8) as u32, NT_PRSTATUS);
            for (idx, expected) in [
                (0, regs.r15),
                (6, regs.r11),
                (10, regs.rax),
                (11, regs.rcx),
                (15, regs.orig_rax),
                (16, regs.rip),
                (17, regs.cs),
                (18, regs.eflags),
                (19, regs.rsp),
                (20, regs.ss),
                (21, regs.fs_base),
                (22, regs.gs_base),
            ] {
                assert_eq!(word(&core, note + 20 + 112 + idx * 8), expected);
            }
            let p = tasks.tasks[0].lock();
            assert_eq!(CoreRegs::capture_verified_user_regs(&p, None).rip, 0);
        }
    }

    #[test]
    fn elf_swap_entries_keep_saved_permissions_and_are_distinct_from_holes() {
        let swap = mm::page_table::encode_swap_pte(0, 12, true, false, true);
        assert_eq!(elf_page_from_pte(swap), ElfPage::Swapped(PF_R | PF_X));
        assert_eq!(elf_page_from_pte(0), ElfPage::Missing);
        assert_eq!(
            elf_page_from_pte(PageTableFlags::PRESENT.bits()),
            ElfPage::Missing
        );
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
            source: CoreSource::User,
            file_offset: 0,
            filesz: 0,
        })
        .unwrap();
        segs.try_push(CoreSegment {
            start: 0x2000,
            end: 0x3000,
            flags: PF_R | PF_W,
            source: CoreSource::User,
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
