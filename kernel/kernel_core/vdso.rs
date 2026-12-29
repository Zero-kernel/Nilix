//! Userspace vDSO (`linux-vdso.so.1`) and read-only `vvar` timekeeping page.
//!
//! Provides a self-contained 4 KiB ELF64 `ET_DYN` shared object mapped read-only +
//! executable into every user address space (advertised via `AT_SYSINFO_EHDR`) paired
//! with a read-only, non-executable 4 KiB `vvar` page immediately preceding it
//! (`vvar_va = vdso_va - 0x1000`).
//!
//! Exported versioned symbols (`LINUX_2.6`, compatible with both musl and glibc):
//! - `__vdso_clock_gettime` / `clock_gettime`
//! - `__vdso_gettimeofday` / `gettimeofday`
//! - `__vdso_time` / `time`
//! - `__vdso_getcpu` / `getcpu`

use alloc::vec::Vec;
use core::mem::offset_of;
use core::sync::atomic::{fence, AtomicBool, AtomicU64, Ordering};
use mm::memory::FrameAllocator;
use mm::page_table::with_current_manager;
use mm::phys_to_virt;
use spin::Once;
use x86_64::{
    structures::paging::{Page, PageTableFlags, PhysFrame, Size4KiB},
    VirtAddr,
};

use crate::fork::PAGE_REF_COUNT;
use crate::syscall::SyscallError;

/// `VvarData::flags` bit 0: RDTSC sub-tick interpolation is calibrated and active.
pub const VVAR_FLAG_TSC_INTERP: u64 = 1 << 0;

/// `VvarData::flags` bit 1: `RDTSCP` (`IA32_TSC_AUX` = `cpu_id + 1`) fast path is active.
pub const VVAR_FLAG_RDTSCP_CPU: u64 = 1 << 1;

/// Shared read-only timekeeping state mapped at `vvar_va = vdso_va - 0x1000`.
///
/// Field offsets are ABI-pinned to the RIP-relative machine code in [`VDSO_TEXT_CODE`].
#[repr(C, align(64))]
pub struct VvarData {
    /// Seqlock counter: even = consistent snapshot, odd = kernel update in progress.
    pub seq: AtomicU64,
    /// Monotonic nanoseconds snapshot at the last kernel tick/update.
    pub monotonic_ns: AtomicU64,
    /// Wall-clock offset (`realtime_ns - monotonic_ns`) in nanoseconds.
    pub wall_offset_ns: AtomicU64,
    /// TSC reading captured simultaneously with `monotonic_ns`.
    pub tsc_base: AtomicU64,
    /// Conservative Q32.32 fixed-point multiplier (`delta_ns = (delta_tsc * tsc_mult) >> 32`).
    pub tsc_mult: AtomicU64,
    /// Upper clamp on `delta_tsc` (caps sub-tick interpolation to <= 2 ms).
    pub tsc_max_delta: AtomicU64,
    /// Feature bits (`VVAR_FLAG_TSC_INTERP`, `VVAR_FLAG_RDTSCP_CPU`).
    pub flags: AtomicU64,
    /// Reserved (zero).
    pub reserved: AtomicU64,
}

const _: () = {
    assert!(offset_of!(VvarData, seq) == 0x00);
    assert!(offset_of!(VvarData, monotonic_ns) == 0x08);
    assert!(offset_of!(VvarData, wall_offset_ns) == 0x10);
    assert!(offset_of!(VvarData, tsc_base) == 0x18);
    assert!(offset_of!(VvarData, tsc_mult) == 0x20);
    assert!(offset_of!(VvarData, tsc_max_delta) == 0x28);
    assert!(offset_of!(VvarData, flags) == 0x30);
    assert!(offset_of!(VvarData, reserved) == 0x38);
};

/// Offset of `.text` within the 4 KiB vDSO ELF image.
const VDSO_TEXT_OFF: usize = 0x400;

/// Entry point offsets (relative to `vdso_va`, matching `as --64` assembly below).
pub const OFF_CLOCK_GETTIME: usize = 0x480;
pub const OFF_GETTIMEOFDAY: usize = 0x4E0;
pub const OFF_TIME: usize = 0x520;
pub const OFF_GETCPU: usize = 0x540;

const SIZE_CLOCK_GETTIME: usize = 0x54;
const SIZE_GETTIMEOFDAY: usize = 0x34;
const SIZE_TIME: usize = 0x14;
const SIZE_GETCPU: usize = 0x34;

/// Position-independent x86-64 machine code placed at offset `0x400` of the vDSO ELF page.
///
/// Reads `vvar` at `vdso_va - 0x1000` via RIP-relative `lea`, implements seqlock-guarded
/// conservative RDTSC interpolation for `CLOCK_MONOTONIC` / `CLOCK_REALTIME` /
/// `CLOCK_MONOTONIC_RAW` / `CLOCK_BOOTTIME` / `*_COARSE`, `RDTSCP` `IA32_TSC_AUX` fast path
/// for `getcpu`, and transparent `syscall` fallbacks for all other clocks / edge cases.
///
/// Assembled verbatim with GNU `as --64` (see PR N3.4).
#[rustfmt::skip]
const VDSO_TEXT_CODE: [u8; 372] = [
    // 0x400: _vdso_read_time (in: %r9d flags; out: %rax sec, %rdx nsec)
    0x4c, 0x8d, 0x05, 0xf9, 0xeb, 0xff, 0xff, 0x4d, 0x8b, 0x10, 0x41, 0xf6, 0xc2, 0x01, 0x75, 0x6b,
    0x0f, 0xae, 0xe8, 0x4d, 0x8b, 0x58, 0x08, 0x49, 0x8b, 0x48, 0x30, 0x41, 0xf7, 0xc1, 0x02, 0x00,
    0x00, 0x00, 0x74, 0x31, 0xf6, 0xc1, 0x01, 0x74, 0x2c, 0x0f, 0xae, 0xe8, 0x0f, 0x31, 0x48, 0xc1,
    0xe2, 0x20, 0x48, 0x09, 0xd0, 0x49, 0x2b, 0x40, 0x18, 0x78, 0x1a, 0x49, 0x8b, 0x48, 0x28, 0x48,
    0x39, 0xc8, 0x48, 0x0f, 0x47, 0xc1, 0x49, 0x8b, 0x48, 0x20, 0x48, 0xf7, 0xe1, 0x48, 0x0f, 0xac,
    0xd0, 0x20, 0x49, 0x01, 0xc3, 0x49, 0x8b, 0x48, 0x10, 0x0f, 0xae, 0xe8, 0x4d, 0x3b, 0x10, 0x75,
    0x1a, 0x41, 0xf7, 0xc1, 0x01, 0x00, 0x00, 0x00, 0x74, 0x03, 0x49, 0x01, 0xcb, 0x4c, 0x89, 0xd8,
    0x31, 0xd2, 0xb9, 0x00, 0xca, 0x9a, 0x3b, 0x48, 0xf7, 0xf1, 0xc3, 0xf3, 0x90, 0xeb, 0x88, 0x90,
    // 0x480: __vdso_clock_gettime(clk_id, tp)
    0x48, 0x85, 0xf6, 0x74, 0x1d, 0x83, 0xff, 0x01, 0x74, 0x20, 0x85, 0xff, 0x74, 0x24, 0x83, 0xff,
    0x06, 0x74, 0x27, 0x83, 0xff, 0x05, 0x74, 0x27, 0x83, 0xff, 0x04, 0x74, 0x0d, 0x83, 0xff, 0x07,
    0x74, 0x08, 0xb8, 0xe4, 0x00, 0x00, 0x00, 0x0f, 0x05, 0xc3, 0x41, 0xb9, 0x02, 0x00, 0x00, 0x00,
    0xeb, 0x13, 0x41, 0xb9, 0x03, 0x00, 0x00, 0x00, 0xeb, 0x0b, 0x45, 0x31, 0xc9, 0xeb, 0x06, 0x41,
    0xb9, 0x01, 0x00, 0x00, 0x00, 0xe8, 0x36, 0xff, 0xff, 0xff, 0x48, 0x89, 0x06, 0x48, 0x89, 0x56,
    0x08, 0x31, 0xc0, 0xc3, 0x90, 0x66, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00,
    // 0x4e0: __vdso_gettimeofday(tv, tz)
    0x48, 0x85, 0xff, 0x74, 0x27, 0x48, 0x85, 0xf6, 0x75, 0x22, 0x41, 0xb9, 0x03, 0x00, 0x00, 0x00,
    0xe8, 0x0b, 0xff, 0xff, 0xff, 0x48, 0x89, 0x07, 0x48, 0x89, 0xd0, 0x31, 0xd2, 0xb9, 0xe8, 0x03,
    0x00, 0x00, 0x48, 0xf7, 0xf1, 0x48, 0x89, 0x47, 0x08, 0x31, 0xc0, 0xc3, 0xb8, 0x60, 0x00, 0x00,
    0x00, 0x0f, 0x05, 0xc3, 0x90, 0x66, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00,
    // 0x520: __vdso_time(tloc)
    0x41, 0xb9, 0x03, 0x00, 0x00, 0x00, 0xe8, 0xd5, 0xfe, 0xff, 0xff, 0x48, 0x85, 0xff, 0x74, 0x03,
    0x48, 0x89, 0x07, 0xc3, 0x90, 0x66, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00,
    // 0x540: __vdso_getcpu(cpu, node, unused)
    0x4c, 0x8d, 0x05, 0xb9, 0xea, 0xff, 0xff, 0x41, 0xf6, 0x40, 0x30, 0x02, 0x74, 0x1e, 0x0f, 0x01,
    0xf9, 0x85, 0xc9, 0x74, 0x17, 0xff, 0xc9, 0x48, 0x85, 0xff, 0x74, 0x02, 0x89, 0x0f, 0x48, 0x85,
    0xf6, 0x74, 0x06, 0xc7, 0x06, 0x00, 0x00, 0x00, 0x00, 0x31, 0xc0, 0xc3, 0xb8, 0x35, 0x01, 0x00,
    0x00, 0x0f, 0x05, 0xc3,
];

/// Standard ELF SysV hash function (used in `DT_HASH` and `Elf64_Verdef::vd_hash`).
pub const fn elf_sysv_hash(name: &[u8]) -> u32 {
    let mut h: u32 = 0;
    let mut i = 0;
    while i < name.len() {
        h = (h << 4).wrapping_add(name[i] as u32);
        let g = h & 0xf000_0000;
        if g != 0 {
            h ^= g >> 24;
        }
        h &= !g;
        i += 1;
    }
    h
}

/// Populate a 4096-byte page with a complete, glibc/musl-compatible ELF64 `ET_DYN`
/// `linux-vdso.so.1` image.
pub fn build_vdso_elf_page(out: &mut [u8; 4096]) {
    out.fill(0);

    // Fixed non-overlapping section offsets inside [0x000, 0x400):
    const PHDR_OFF: usize = 0x040; // 2 * 56 = 0x70 -> ends at 0x0B0
    const DYN_OFF: usize = 0x0C0; // 11 * 16 = 0xB0 -> ends at 0x170
    const HASH_OFF: usize = 0x170; // (2 + 4 + 10) * 4 = 0x40 -> ends at 0x1B0
    const SYM_OFF: usize = 0x1B0; // 10 * 24 = 0xF0 -> ends at 0x2A0
    const VERSYM_OFF: usize = 0x2A0; // 10 * 2 = 0x14 -> ends at 0x2B4
    const VERDEF_OFF: usize = 0x2B8; // 2 * 28 = 0x38 -> ends at 0x2F0
    const STRTAB_OFF: usize = 0x2F0; // ~146 bytes -> ends well before 0x400

    const NUM_SYMS: usize = 10;
    const NUM_BUCKETS: usize = 4;

    let write_u16 = |buf: &mut [u8], off: usize, v: u16| {
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    };
    let write_u32 = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let write_u64 = |buf: &mut [u8], off: usize, v: u64| {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };

    // --- 1. Build .dynstr and record string offsets ---
    let mut str_cursor = STRTAB_OFF + 1; // offset 0 is the empty NUL string
    let mut add_str = |buf: &mut [u8], s: &[u8]| -> u32 {
        let rel = (str_cursor - STRTAB_OFF) as u32;
        buf[str_cursor..str_cursor + s.len()].copy_from_slice(s);
        buf[str_cursor + s.len()] = 0;
        str_cursor += s.len() + 1;
        rel
    };

    let s_soname = add_str(out, b"linux-vdso.so.1");
    let s_ver = add_str(out, b"LINUX_2.6");
    let s_vdso_cg = add_str(out, b"__vdso_clock_gettime");
    let s_cg = add_str(out, b"clock_gettime");
    let s_vdso_gtod = add_str(out, b"__vdso_gettimeofday");
    let s_gtod = add_str(out, b"gettimeofday");
    let s_vdso_time = add_str(out, b"__vdso_time");
    let s_time = add_str(out, b"time");
    let s_vdso_getcpu = add_str(out, b"__vdso_getcpu");
    let s_getcpu = add_str(out, b"getcpu");
    let strsz = str_cursor - STRTAB_OFF;
    debug_assert!(str_cursor <= VDSO_TEXT_OFF);

    // --- 2. ELF64 Header (64 bytes) ---
    out[0..4].copy_from_slice(b"\x7FELF");
    out[4] = 2; // ELFCLASS64
    out[5] = 1; // ELFDATA2LSB
    out[6] = 1; // EV_CURRENT
    write_u16(out, 16, 3); // e_type = ET_DYN
    write_u16(out, 18, 62); // e_machine = EM_X86_64
    write_u32(out, 20, 1); // e_version = EV_CURRENT
    write_u64(out, 24, 0); // e_entry = 0
    write_u64(out, 32, PHDR_OFF as u64); // e_phoff
    write_u64(out, 40, 0); // e_shoff = 0 (no section headers required by ld.so)
    write_u32(out, 48, 0); // e_flags
    write_u16(out, 52, 64); // e_ehsize
    write_u16(out, 54, 56); // e_phentsize
    write_u16(out, 56, 2); // e_phnum (PT_LOAD + PT_DYNAMIC)
    write_u16(out, 58, 64); // e_shentsize
    write_u16(out, 60, 0); // e_shnum
    write_u16(out, 62, 0); // e_shstrndx

    // --- 3. Program Headers ---
    // PHDR 0: PT_LOAD (PF_R | PF_X, 0x000..0x1000)
    write_u32(out, PHDR_OFF, 1); // PT_LOAD
    write_u32(out, PHDR_OFF + 4, 5); // PF_R | PF_X
    write_u64(out, PHDR_OFF + 8, 0); // p_offset
    write_u64(out, PHDR_OFF + 16, 0); // p_vaddr
    write_u64(out, PHDR_OFF + 24, 0); // p_paddr
    write_u64(out, PHDR_OFF + 32, 4096); // p_filesz
    write_u64(out, PHDR_OFF + 40, 4096); // p_memsz
    write_u64(out, PHDR_OFF + 48, 4096); // p_align

    // PHDR 1: PT_DYNAMIC (PF_R)
    const DYN_ENTRIES: usize = 11;
    let dyn_size = (DYN_ENTRIES * 16) as u64;
    let ph1 = PHDR_OFF + 56;
    write_u32(out, ph1, 2); // PT_DYNAMIC
    write_u32(out, ph1 + 4, 4); // PF_R
    write_u64(out, ph1 + 8, DYN_OFF as u64);
    write_u64(out, ph1 + 16, DYN_OFF as u64);
    write_u64(out, ph1 + 24, DYN_OFF as u64);
    write_u64(out, ph1 + 32, dyn_size);
    write_u64(out, ph1 + 40, dyn_size);
    write_u64(out, ph1 + 48, 8);

    // --- 4. Dynamic Table (.dynamic) ---
    let dyn_tags: [(u64, u64); DYN_ENTRIES] = [
        (14, s_soname as u64),            // DT_SONAME
        (4, HASH_OFF as u64),             // DT_HASH
        (5, STRTAB_OFF as u64),           // DT_STRTAB
        (6, SYM_OFF as u64),              // DT_SYMTAB
        (10, strsz as u64),               // DT_STRSZ
        (11, 24),                         // DT_SYMENT
        (0x6fff_fff0, VERSYM_OFF as u64), // DT_VERSYM
        (0x6fff_fffc, VERDEF_OFF as u64), // DT_VERDEF
        (0x6fff_fffd, 2),                 // DT_VERDEFNUM
        (30, 0x02),                       // DT_FLAGS = DF_SYMBOLIC
        (0, 0),                           // DT_NULL
    ];
    for (idx, &(tag, val)) in dyn_tags.iter().enumerate() {
        let off = DYN_OFF + idx * 16;
        write_u64(out, off, tag);
        write_u64(out, off + 8, val);
    }

    // --- 5. Symbol Table (.dynsym) + SysV Hash (.hash) + .gnu.version ---
    // (name_bytes, name_str_off, st_info, st_shndx, st_value, st_size)
    const STB_GLOBAL_FUNC: u8 = (1 << 4) | 2;
    const STB_WEAK_FUNC: u8 = (2 << 4) | 2;
    const STB_GLOBAL_OBJ: u8 = (1 << 4) | 1;
    const SHN_ABS: u16 = 0xfff1;

    let syms: [(&[u8], u32, u8, u16, u64, u64); NUM_SYMS] = [
        (b"", 0, 0, 0, 0, 0),
        (
            b"__vdso_clock_gettime",
            s_vdso_cg,
            STB_GLOBAL_FUNC,
            1,
            OFF_CLOCK_GETTIME as u64,
            SIZE_CLOCK_GETTIME as u64,
        ),
        (
            b"clock_gettime",
            s_cg,
            STB_WEAK_FUNC,
            1,
            OFF_CLOCK_GETTIME as u64,
            SIZE_CLOCK_GETTIME as u64,
        ),
        (
            b"__vdso_gettimeofday",
            s_vdso_gtod,
            STB_GLOBAL_FUNC,
            1,
            OFF_GETTIMEOFDAY as u64,
            SIZE_GETTIMEOFDAY as u64,
        ),
        (
            b"gettimeofday",
            s_gtod,
            STB_WEAK_FUNC,
            1,
            OFF_GETTIMEOFDAY as u64,
            SIZE_GETTIMEOFDAY as u64,
        ),
        (
            b"__vdso_time",
            s_vdso_time,
            STB_GLOBAL_FUNC,
            1,
            OFF_TIME as u64,
            SIZE_TIME as u64,
        ),
        (
            b"time",
            s_time,
            STB_WEAK_FUNC,
            1,
            OFF_TIME as u64,
            SIZE_TIME as u64,
        ),
        (
            b"__vdso_getcpu",
            s_vdso_getcpu,
            STB_GLOBAL_FUNC,
            1,
            OFF_GETCPU as u64,
            SIZE_GETCPU as u64,
        ),
        (
            b"getcpu",
            s_getcpu,
            STB_WEAK_FUNC,
            1,
            OFF_GETCPU as u64,
            SIZE_GETCPU as u64,
        ),
        (b"LINUX_2.6", s_ver, STB_GLOBAL_OBJ, SHN_ABS, 0, 0),
    ];

    let mut buckets = [0u32; NUM_BUCKETS];
    let mut chains = [0u32; NUM_SYMS];

    for (idx, &(name, str_off, info, shndx, val, size)) in syms.iter().enumerate() {
        let off = SYM_OFF + idx * 24;
        write_u32(out, off, str_off);
        out[off + 4] = info;
        out[off + 5] = 0; // STV_DEFAULT
        write_u16(out, off + 6, shndx);
        write_u64(out, off + 8, val);
        write_u64(out, off + 16, size);

        // .gnu.version: 0 for STN_UNDEF, 2 (LINUX_2.6) for every exported symbol.
        write_u16(out, VERSYM_OFF + idx * 2, if idx == 0 { 0 } else { 2 });

        if idx != 0 {
            let b = (elf_sysv_hash(name) as usize) % NUM_BUCKETS;
            chains[idx] = buckets[b];
            buckets[b] = idx as u32;
        }
    }

    write_u32(out, HASH_OFF, NUM_BUCKETS as u32);
    write_u32(out, HASH_OFF + 4, NUM_SYMS as u32);
    for (i, &b) in buckets.iter().enumerate() {
        write_u32(out, HASH_OFF + 8 + i * 4, b);
    }
    for (i, &c) in chains.iter().enumerate() {
        write_u32(out, HASH_OFF + 8 + NUM_BUCKETS * 4 + i * 4, c);
    }

    // --- 6. Version Definitions (.gnu.version_d) ---
    // Verdef #1: BASE "linux-vdso.so.1" (index 1)
    let vd1 = VERDEF_OFF;
    write_u16(out, vd1, 1); // vd_version = VER_DEF_CURRENT
    write_u16(out, vd1 + 2, 1); // vd_flags = VER_FLG_BASE
    write_u16(out, vd1 + 4, 1); // vd_ndx = 1
    write_u16(out, vd1 + 6, 1); // vd_cnt = 1
    write_u32(out, vd1 + 8, elf_sysv_hash(b"linux-vdso.so.1"));
    write_u32(out, vd1 + 12, 20); // vd_aux
    write_u32(out, vd1 + 16, 28); // vd_next
    write_u32(out, vd1 + 20, s_soname); // vda_name
    write_u32(out, vd1 + 24, 0); // vda_next

    // Verdef #2: "LINUX_2.6" (index 2)
    let vd2 = VERDEF_OFF + 28;
    write_u16(out, vd2, 1); // vd_version = VER_DEF_CURRENT
    write_u16(out, vd2 + 2, 0); // vd_flags = 0
    write_u16(out, vd2 + 4, 2); // vd_ndx = 2
    write_u16(out, vd2 + 6, 1); // vd_cnt = 1
    write_u32(out, vd2 + 8, elf_sysv_hash(b"LINUX_2.6"));
    write_u32(out, vd2 + 12, 20); // vd_aux
    write_u32(out, vd2 + 16, 0); // vd_next = 0 (end)
    write_u32(out, vd2 + 20, s_ver); // vda_name
    write_u32(out, vd2 + 24, 0); // vda_next

    // --- 7. Machine Code (.text at 0x400) ---
    out[VDSO_TEXT_OFF..VDSO_TEXT_OFF + VDSO_TEXT_CODE.len()].copy_from_slice(&VDSO_TEXT_CODE);
}

/// Global immortal `(vvar_frame, vdso_frame)` physical frames.
static VDSO_FRAMES: Once<(PhysFrame<Size4KiB>, PhysFrame<Size4KiB>)> = Once::new();

/// Calibration state for conservative TSC->ns multiplier in `update_vvar_time`.
static CAL_START_MONO_NS: AtomicU64 = AtomicU64::new(0);
static CAL_START_TSC: AtomicU64 = AtomicU64::new(0);
static CAL_DONE: AtomicBool = AtomicBool::new(false);
static VVAR_UPDATE_LOCK: AtomicBool = AtomicBool::new(false);

// TSC_AUX carries only the CPU number. The vDSO's fast path supplies a
// constant node of zero, so other topologies must use its syscall fallback.
fn getcpu_fast_flag() -> u64 {
    if mm::numa::online_nodes_mask() == 1 && cpu_local::identity_published_mask() != 0 {
        VVAR_FLAG_RDTSCP_CPU
    } else {
        0
    }
}

/// Ensure the global immortal `vvar` and `vdso` physical frames are allocated,
/// populated, and permanently pinned in `PAGE_REF_COUNT`.
pub fn ensure_vdso_frames() -> Result<(PhysFrame<Size4KiB>, PhysFrame<Size4KiB>), SyscallError> {
    if let Some(&pair) = VDSO_FRAMES.get() {
        return Ok(pair);
    }

    let mut alloc = FrameAllocator::new();
    let vvar_frame = alloc.allocate_frame().ok_or(SyscallError::ENOMEM)?;
    let vdso_frame = match alloc.allocate_frame() {
        Some(f) => f,
        None => {
            alloc.deallocate_frame(vvar_frame);
            return Err(SyscallError::ENOMEM);
        }
    };

    let vvar_phys = vvar_frame.start_address().as_u64() as usize;
    let vdso_phys = vdso_frame.start_address().as_u64() as usize;

    // SAFETY: Freshly allocated, unshared 4 KiB frames accessed via direct map.
    unsafe {
        let vvar_ptr = phys_to_virt(vvar_frame.start_address()).as_mut_ptr::<u8>();
        core::ptr::write_bytes(vvar_ptr, 0, 4096);
        let vdso_ptr = phys_to_virt(vdso_frame.start_address()).as_mut_ptr::<[u8; 4096]>();
        build_vdso_elf_page(&mut *vdso_ptr);

        // Seed initial time snapshot and activate kernel TSC timekeeper before publishing.
        let vvar = &*(vvar_ptr as *const VvarData);
        let (mono, tsc) = crate::time::resync_tsc_from_hpet_and_read();
        let wall = crate::time::wall_clock_offset_ns();
        let flags = getcpu_fast_flag();
        vvar.monotonic_ns.store(mono, Ordering::Relaxed);
        vvar.wall_offset_ns.store(wall, Ordering::Relaxed);
        vvar.tsc_base.store(tsc, Ordering::Relaxed);
        vvar.tsc_mult.store(0, Ordering::Relaxed);
        vvar.tsc_max_delta.store(0, Ordering::Relaxed);
        vvar.flags.store(flags, Ordering::Relaxed);
        vvar.seq.store(2, Ordering::Release);
    }

    // Pin both frames permanently in PAGE_REF_COUNT so process teardown/execve
    // releases their mapping refs without ever freeing the global vDSO/vvar frames.
    if PAGE_REF_COUNT.track_shared_frame(vvar_phys).is_err() {
        alloc.deallocate_frame(vvar_frame);
        alloc.deallocate_frame(vdso_frame);
        return Err(SyscallError::ENOMEM);
    }
    if PAGE_REF_COUNT.track_shared_frame(vdso_phys).is_err() {
        let _ = PAGE_REF_COUNT.release(vvar_phys);
        alloc.deallocate_frame(vvar_frame);
        alloc.deallocate_frame(vdso_frame);
        return Err(SyscallError::ENOMEM);
    }

    let mut winner = false;
    let installed = *VDSO_FRAMES.call_once(|| {
        winner = true;
        (vvar_frame, vdso_frame)
    });
    if !winner {
        // Another CPU initialized concurrently; release our losing pair.
        let _ = PAGE_REF_COUNT.release(vvar_phys);
        let _ = PAGE_REF_COUNT.release(vdso_phys);
        alloc.deallocate_frame(vvar_frame);
        alloc.deallocate_frame(vdso_frame);
    }
    Ok(installed)
}

/// Fast lock-free check whether global vDSO/vvar frames are initialized.
#[inline]
pub fn is_initialized() -> bool {
    VDSO_FRAMES.is_completed()
}

/// Returns `true` if `frame` is any globally shared read-only vDSO/vvar frame
/// (`vvar`, default `vdso`, or `timens`-fallback `vdso`).
#[inline]
pub fn is_shared_frame(frame: PhysFrame<Size4KiB>) -> bool {
    VDSO_FRAMES
        .get()
        .is_some_and(|&(vvar, vdso)| frame == vvar || frame == vdso)
        || VDSO_TIMENS_FRAME
            .get()
            .is_some_and(|&timens| frame == timens)
}

/// Compute a strictly monotonic `(monotonic_ns, tsc_base)` pair to publish into
/// `VvarData`, preventing any vDSO `CLOCK_MONOTONIC` reader from observing time
/// step backwards across periodic HPET/TSC resyncs (e.g. under cloud KVM host
/// preemption or HPET MMIO jitter).
#[inline]
fn monotonic_vvar_publish_anchor(
    prev_mono: u64,
    prev_tsc: u64,
    prev_mult: u64,
    prev_max_delta: u64,
    prev_flags: u64,
    candidate_mono: u64,
    candidate_tsc: u64,
) -> Option<(u64, u64)> {
    // Reject stale updates whose sampled TSC precedes the currently published anchor.
    if prev_tsc != 0 && (candidate_tsc.wrapping_sub(prev_tsc) as i64) < 0 {
        return None;
    }

    let mut floor_mono = prev_mono;
    if (prev_flags & VVAR_FLAG_TSC_INTERP) != 0 && prev_mult != 0 {
        let dt = candidate_tsc.wrapping_sub(prev_tsc);
        if (dt as i64) > 0 {
            let clamped = dt.min(prev_max_delta);
            // Add +1 ns to cover fixed-point Q32.32 truncation carry so that
            // `floor + ((T - new_tsc) * mult >> 32) >= prev_mono + ((T - prev_tsc) * mult >> 32)`
            // holds strictly for all `T >= new_tsc`.
            let interp_ns = (((clamped as u128) * (prev_mult as u128)) >> 32) as u64;
            floor_mono = prev_mono.saturating_add(interp_ns).saturating_add(1);
        }
    }

    Some((candidate_mono.max(floor_mono), candidate_tsc))
}

/// IRQ-safe, lock-free (`try_lock`) update of the shared `vvar` timekeeping page.
///
/// Called from `time::on_timer_tick()` and `time::set_wall_clock_epoch_secs()`.
/// Calibrates a conservative Q32.32 TSC multiplier (~99.6% of HPET rate) once >= 10 ms
/// of monotonic time has elapsed so sub-tick interpolation is strictly monotonic and
/// never outruns HPET across ticks or `syscall(SYS_clock_gettime)`.
pub fn update_vvar_time(monotonic_ns: u64, wall_offset_ns: u64, tsc_now: u64) {
    let Some(&(vvar_frame, _vdso_frame)) = VDSO_FRAMES.get() else {
        return;
    };

    // Never spin in IRQ context: skip if another CPU is mid-publish.
    if VVAR_UPDATE_LOCK
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        return;
    }

    // SAFETY: `vvar_frame` is globally immortal and mapped in the direct map.
    let vvar = unsafe { &*(phys_to_virt(vvar_frame.start_address()).as_ptr::<VvarData>()) };

    let prev_mono = vvar.monotonic_ns.load(Ordering::Relaxed);
    let prev_tsc = vvar.tsc_base.load(Ordering::Relaxed);
    let prev_mult = vvar.tsc_mult.load(Ordering::Relaxed);
    let prev_max_delta = vvar.tsc_max_delta.load(Ordering::Relaxed);
    let prev_flags = vvar.flags.load(Ordering::Relaxed);

    let Some((publish_mono, publish_tsc)) = monotonic_vvar_publish_anchor(
        prev_mono,
        prev_tsc,
        prev_mult,
        prev_max_delta,
        prev_flags,
        monotonic_ns,
        tsc_now,
    ) else {
        VVAR_UPDATE_LOCK.store(false, Ordering::Release);
        return;
    };

    let mut mult = prev_mult;
    let mut max_delta = prev_max_delta;
    let mut flags = (prev_flags & !VVAR_FLAG_RDTSCP_CPU) | getcpu_fast_flag();

    if !CAL_DONE.load(Ordering::Relaxed) {
        if !crate::time::invariant_tsc_available() {
            CAL_DONE.store(true, Ordering::Relaxed);
        } else {
            let start_mono = CAL_START_MONO_NS.load(Ordering::Relaxed);
            if start_mono == 0 {
                if publish_mono > 0 && publish_tsc > 0 {
                    CAL_START_MONO_NS.store(publish_mono, Ordering::Relaxed);
                    CAL_START_TSC.store(publish_tsc, Ordering::Relaxed);
                }
            } else {
                let dt_ns = publish_mono.saturating_sub(start_mono);
                let dt_tsc = publish_tsc.wrapping_sub(CAL_START_TSC.load(Ordering::Relaxed));
                // Wait for >= 10 ms and a sane non-zero TSC delta before enabling interpolation.
                if dt_ns >= 10_000_000 && dt_tsc >= 100_000 {
                    // Q32.32 multiplier: raw = (dt_ns << 32) / dt_tsc, scaled by 255/256 (~99.6%)
                    // so sub-tick interpolation never gets ahead of exact HPET ticks.
                    let raw_mult = ((dt_ns as u128) << 32) / (dt_tsc as u128);
                    let conservative = (raw_mult * 255) / 256;
                    if conservative > 0 && conservative < (u32::MAX as u128) {
                        mult = conservative as u64;
                        // Clamp interpolation window to <= 32 ms of TSC cycles so delta_ns < 2^32
                        // and covers the periodic vvar resync cadence cleanly.
                        let clamp_tsc = ((32_000_000u128) << 32) / (mult as u128);
                        max_delta = clamp_tsc.min(u64::MAX as u128) as u64;
                        flags |= VVAR_FLAG_TSC_INTERP;
                        CAL_DONE.store(true, Ordering::Relaxed);
                    }
                }
            }
        }
    }

    let cur_seq = vvar.seq.load(Ordering::Relaxed);
    vvar.seq.store(cur_seq.wrapping_add(1), Ordering::Release);
    fence(Ordering::Release);

    vvar.monotonic_ns.store(publish_mono, Ordering::Relaxed);
    vvar.wall_offset_ns.store(wall_offset_ns, Ordering::Relaxed);
    vvar.tsc_base.store(publish_tsc, Ordering::Relaxed);
    vvar.tsc_mult.store(mult, Ordering::Relaxed);
    vvar.tsc_max_delta.store(max_delta, Ordering::Relaxed);
    vvar.flags.store(flags, Ordering::Relaxed);

    fence(Ordering::Release);
    vvar.seq.store(cur_seq.wrapping_add(2), Ordering::Release);

    VVAR_UPDATE_LOCK.store(false, Ordering::Release);
}

/// Global read-only `vvar`, default `vdso`, and `timens`-fallback `vdso` frames.
static VDSO_TIMENS_FRAME: Once<PhysFrame<Size4KiB>> = Once::new();

/// Build the `timens`-safe vDSO ELF page: identical ELF headers/symbols to the
/// default vDSO, except `__vdso_clock_gettime` directly issues
/// `mov eax, 228; syscall; ret` so per-namespace `CLONE_NEWTIME` monotonic and
/// boottime offsets are always applied accurately.
fn build_timens_vdso_elf_page(page: &mut [u8; 4096]) {
    build_vdso_elf_page(page);
    // Patch entry of `__vdso_clock_gettime` (offset 0x480):
    //   b8 e4 00 00 00  -> mov eax, 228 (SYS_clock_gettime)
    //   0f 05           -> syscall
    //   c3              -> ret
    const SYSCALL_STUB: [u8; 8] = [0xb8, 0xe4, 0x00, 0x00, 0x00, 0x0f, 0x05, 0xc3];
    page[OFF_CLOCK_GETTIME..OFF_CLOCK_GETTIME + SYSCALL_STUB.len()].copy_from_slice(&SYSCALL_STUB);
}

/// Lazily allocate and pin the immortal `timens`-fallback vDSO page.
pub fn ensure_timens_vdso_frame() -> Result<PhysFrame<Size4KiB>, SyscallError> {
    if let Some(&frame) = VDSO_TIMENS_FRAME.get() {
        return Ok(frame);
    }
    let mut alloc = FrameAllocator::new();
    let frame = alloc.allocate_frame().ok_or(SyscallError::ENOMEM)?;
    let phys = frame.start_address().as_u64() as usize;
    unsafe {
        let ptr = phys_to_virt(frame.start_address()).as_mut_ptr::<[u8; 4096]>();
        build_timens_vdso_elf_page(&mut *ptr);
    }
    if PAGE_REF_COUNT.track_shared_frame(phys).is_err() {
        alloc.deallocate_frame(frame);
        return Err(SyscallError::ENOMEM);
    }
    let mut winner = false;
    let installed = *VDSO_TIMENS_FRAME.call_once(|| {
        winner = true;
        frame
    });
    if !winner {
        let _ = PAGE_REF_COUNT.release(phys);
        alloc.deallocate_frame(frame);
    }
    Ok(installed)
}

/// Replace the read-only `vdso_va` leaf PTE in an unpublished forked child
/// address space (`child_pml4_phys`) with the `timens`-fallback vDSO page.
///
/// Caller must pre-ensure `ensure_timens_vdso_frame()` and pre-acquire one
/// shared refcount on `timens_frame` before the fork commit point so this
/// swap is 100% infallible.
///
/// # Safety
/// `child_pml4_phys` must be a valid, unpublished PML4 root owned exclusively
/// by the caller.
pub unsafe fn switch_vdso_to_timens_in_as(
    child_pml4_phys: usize,
    vdso_va: usize,
    timens_frame: PhysFrame<Size4KiB>,
) -> bool {
    use x86_64::structures::paging::PageTable;
    use x86_64::PhysAddr;

    if child_pml4_phys == 0 || (vdso_va & 0xfff) != 0 {
        return false;
    }
    let va = VirtAddr::new(vdso_va as u64);
    let p4 = &*(phys_to_virt(PhysAddr::new(child_pml4_phys as u64)).as_ptr::<PageTable>());
    let p4e = &p4[va.p4_index()];
    if !p4e.flags().contains(PageTableFlags::PRESENT) {
        return false;
    }
    let p3 = &*(phys_to_virt(p4e.addr()).as_ptr::<PageTable>());
    let p3e = &p3[va.p3_index()];
    if !p3e.flags().contains(PageTableFlags::PRESENT)
        || p3e.flags().contains(PageTableFlags::HUGE_PAGE)
    {
        return false;
    }
    let p2 = &*(phys_to_virt(p3e.addr()).as_ptr::<PageTable>());
    let p2e = &p2[va.p2_index()];
    if !p2e.flags().contains(PageTableFlags::PRESENT)
        || p2e.flags().contains(PageTableFlags::HUGE_PAGE)
    {
        return false;
    }
    let p1 = &mut *(phys_to_virt(p2e.addr()).as_mut_ptr::<PageTable>());
    let p1e = &mut p1[va.p1_index()];
    if !p1e.flags().contains(PageTableFlags::PRESENT) {
        return false;
    }
    let old_frame = match p1e.frame() {
        Ok(f) => f,
        Err(_) => return false,
    };
    if !is_shared_frame(old_frame) {
        return false;
    }
    let old_phys = old_frame.start_address().as_u64() as usize;
    let new_phys = timens_frame.start_address().as_u64() as usize;
    if old_phys == new_phys {
        return false;
    }
    let inherited_flags = mm::rmap_lookup_flags(old_phys as u64, child_pml4_phys as u64, vdso_va)
        .unwrap_or(mm::RMAP_FLAG_ANON | mm::RMAP_FLAG_SHARED);
    p1e.set_frame(
        timens_frame,
        PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE,
    );
    let _ = mm::rmap_remove_pte(old_phys as u64, child_pml4_phys as u64, vdso_va);
    let _ = mm::rmap_add(
        new_phys as u64,
        child_pml4_phys as u64,
        vdso_va,
        inherited_flags,
    );
    let _ = PAGE_REF_COUNT.release(old_phys);
    true
}

/// Map the global read-only `vvar` (`vvar_va`, RO+NX) and `vdso` (`vdso_va`, RO+X)
/// pages into the currently active user address space.
///
/// When `use_timens_vdso` is `true` (process is in a `CLONE_NEWTIME` namespace
/// with non-zero clock offsets), maps the `timens`-fallback vDSO page so
/// `__vdso_clock_gettime` routes through `SYS_clock_gettime`.
pub fn map_vdso_into_current_as(
    vvar_va: usize,
    vdso_va: usize,
) -> Result<Vec<PhysFrame<Size4KiB>>, SyscallError> {
    map_vdso_into_current_as_ex(
        vvar_va,
        vdso_va,
        crate::process::current_process_has_timens_offsets(),
    )
}

pub fn map_vdso_into_current_as_ex(
    vvar_va: usize,
    vdso_va: usize,
    use_timens_vdso: bool,
) -> Result<Vec<PhysFrame<Size4KiB>>, SyscallError> {
    if (vvar_va & 0xfff) != 0 || (vdso_va & 0xfff) != 0 || vdso_va != vvar_va.wrapping_add(0x1000) {
        return Err(SyscallError::EINVAL);
    }

    let (vvar_frame, default_vdso_frame) = ensure_vdso_frames()?;
    let vdso_frame = if use_timens_vdso {
        ensure_timens_vdso_frame()?
    } else {
        default_vdso_frame
    };
    let vvar_phys = vvar_frame.start_address().as_u64() as usize;
    let vdso_phys = vdso_frame.start_address().as_u64() as usize;

    PAGE_REF_COUNT
        .acquire_shared_mapping(vvar_phys)
        .map_err(|_| SyscallError::ENOMEM)?;
    if PAGE_REF_COUNT.acquire_shared_mapping(vdso_phys).is_err() {
        let _ = PAGE_REF_COUNT.release(vvar_phys);
        return Err(SyscallError::ENOMEM);
    }

    let vvar_page: Page<Size4KiB> = Page::containing_address(VirtAddr::new(vvar_va as u64));
    let vdso_page: Page<Size4KiB> = Page::containing_address(VirtAddr::new(vdso_va as u64));
    let vvar_flags =
        PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | PageTableFlags::NO_EXECUTE;
    let vdso_flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;

    let mut frame_alloc = crate::syscall::RecordingFrameAllocator::new();
    // SAFETY: Caller holds an unpublished/newly-allocated user address space active on
    // this CPU; both VA slots lie inside `vdso_reserved_window()` and are unmapped.
    let shared_rflags = mm::RMAP_FLAG_ANON | mm::RMAP_FLAG_SHARED;
    let res = unsafe {
        with_current_manager(VirtAddr::new(0), |mgr| {
            mgr.map_page_with_rmap_flags(
                vvar_page,
                vvar_frame,
                vvar_flags,
                shared_rflags,
                &mut frame_alloc,
            )
            .map_err(|_| SyscallError::ENOMEM)?;
            if mgr
                .map_page_with_rmap_flags(
                    vdso_page,
                    vdso_frame,
                    vdso_flags,
                    shared_rflags,
                    &mut frame_alloc,
                )
                .is_err()
            {
                let _ = mgr.unmap_page(vvar_page);
                return Err(SyscallError::ENOMEM);
            }
            Ok(())
        })
    };

    if let Err(err) = res {
        let _ = PAGE_REF_COUNT.release(vvar_phys);
        let _ = PAGE_REF_COUNT.release(vdso_phys);
        return Err(err);
    }

    Ok(frame_alloc.take_pt_frames())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_u16(buf: &[u8], off: usize) -> u16 {
        u16::from_le_bytes(buf[off..off + 2].try_into().unwrap())
    }
    fn read_u32(buf: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
    }
    fn read_u64(buf: &[u8], off: usize) -> u64 {
        u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
    }

    fn lookup_vdso_symbol(img: &[u8; 4096], target: &[u8]) -> Option<(u64, u16)> {
        let phoff = read_u64(img, 32) as usize;
        let phnum = read_u16(img, 56) as usize;
        let mut dyn_off = 0usize;
        for i in 0..phnum {
            let p = phoff + i * 56;
            if read_u32(img, p) == 2 {
                dyn_off = read_u64(img, p + 8) as usize;
            }
        }
        assert!(dyn_off > 0, "PT_DYNAMIC must be present");

        let (mut hash_off, mut str_off, mut sym_off, mut versym_off) = (0, 0, 0, 0);
        let mut cur = dyn_off;
        loop {
            let tag = read_u64(img, cur);
            let val = read_u64(img, cur + 8) as usize;
            match tag {
                0 => break,
                4 => hash_off = val,
                5 => str_off = val,
                6 => sym_off = val,
                0x6fff_fff0 => versym_off = val,
                _ => {}
            }
            cur += 16;
        }
        let nbucket = read_u32(img, hash_off) as usize;
        let h = elf_sysv_hash(target) as usize % nbucket;
        let mut sym_idx = read_u32(img, hash_off + 8 + h * 4) as usize;
        let chains_off = hash_off + 8 + nbucket * 4;
        while sym_idx != 0 {
            let sym = sym_off + sym_idx * 24;
            let name_off = str_off + read_u32(img, sym) as usize;
            let end = img[name_off..].iter().position(|&b| b == 0).unwrap();
            if &img[name_off..name_off + end] == target {
                let st_value = read_u64(img, sym + 8);
                let ver = read_u16(img, versym_off + sym_idx * 2);
                return Some((st_value, ver));
            }
            sym_idx = read_u32(img, chains_off + sym_idx * 4) as usize;
        }
        None
    }

    #[test]
    fn vdso_elf_and_vvar_contract() {
        let mut page = [0u8; 4096];
        build_vdso_elf_page(&mut page);

        assert_eq!(&page[0..4], b"\x7FELF");
        assert_eq!(read_u16(&page, 16), 3, "vDSO must be ET_DYN");
        assert_eq!(read_u16(&page, 18), 62, "vDSO must be EM_X86_64");

        // All 4 vDSO entry points and weak aliases resolve via DT_HASH under version 2 (LINUX_2.6).
        for &(name, expected_off) in &[
            (b"__vdso_clock_gettime".as_slice(), OFF_CLOCK_GETTIME as u64),
            (b"clock_gettime".as_slice(), OFF_CLOCK_GETTIME as u64),
            (b"__vdso_gettimeofday".as_slice(), OFF_GETTIMEOFDAY as u64),
            (b"gettimeofday".as_slice(), OFF_GETTIMEOFDAY as u64),
            (b"__vdso_time".as_slice(), OFF_TIME as u64),
            (b"time".as_slice(), OFF_TIME as u64),
            (b"__vdso_getcpu".as_slice(), OFF_GETCPU as u64),
            (b"getcpu".as_slice(), OFF_GETCPU as u64),
        ] {
            let (val, ver) = lookup_vdso_symbol(&page, name)
                .unwrap_or_else(|| panic!("missing vDSO symbol {:?}", core::str::from_utf8(name)));
            assert_eq!(val, expected_off, "unexpected symbol offset");
            assert_eq!(ver, 2, "symbol must be tagged with LINUX_2.6 (index 2)");
        }
        assert!(lookup_vdso_symbol(&page, b"nonexistent_sym").is_none());
    }

    #[test]
    fn vvar_publish_anchor_never_regresses_interpolated_monotonic_time() {
        let prev_mono = 1_000_000_000u64;
        let prev_tsc = 2_000_000_000u64;
        // ~0.5 ns/tick in Q32.32
        let mult = 1u64 << 31;
        let max_delta = 100_000_000u64;

        // Stale candidate with earlier TSC must be rejected.
        assert!(monotonic_vvar_publish_anchor(
            prev_mono,
            prev_tsc,
            mult,
            max_delta,
            VVAR_FLAG_TSC_INTERP,
            prev_mono + 50_000_000,
            prev_tsc - 10,
        )
        .is_none());

        // Candidate with jittered HPET timestamp behind the interpolated curve
        // must be clamped up to preserve strict monotonicity across resyncs.
        let new_tsc = prev_tsc + 20_000_000; // +10 ms interpolated
        let (pub_mono, pub_tsc) = monotonic_vvar_publish_anchor(
            prev_mono,
            prev_tsc,
            mult,
            max_delta,
            VVAR_FLAG_TSC_INTERP,
            prev_mono + 9_990_000, // 10 us behind interpolation due to HPET jitter
            new_tsc,
        )
        .expect("forward TSC update accepted");
        assert_eq!(pub_tsc, new_tsc);
        assert!(pub_mono >= prev_mono + 10_000_001);
    }
}
