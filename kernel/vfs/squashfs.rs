//! SquashFS v4.0 Read-Only Compressed Filesystem over [`block::BlockDevice`].
//!
//! Implements the standard Linux SquashFS v4.0 on-disk format (`SQUASHFS_MAGIC = 0x73717368`):
//! - 96-byte little-endian superblock validation with exclusive [`BlockMountLease`] protection.
//! - Pure-Rust `no_std` RFC 1950 (ZLIB) + RFC 1951 (DEFLATE) decompressor supporting
//!   stored, fixed-Huffman, and dynamic-Huffman streams with Adler-32 integrity checks
//!   and strict output-size bounds (zero `unsafe`, zero recursion).
//! - Uncompressed and ZLIB-compressed 8 KiB metadata blocks with a bounded 8-slot LRU cache
//!   under `HeapClass::Vfs`.
//! - All 14 SquashFS v4.0 inode types (basic & extended directories, regular files, symlinks,
//!   block/char devices, FIFOs, and sockets).
//! - Regular file I/O spanning multi-block extents, sparse zero blocks (`size == 0`), and
//!   tail fragments via the on-disk fragment table.
//! - On-demand ID table resolution (`uid`/`gid`), directory traversal (`lookup`, `readdir`,
//!   `directory_parent`), symlink resolution (`read_at`), and strict `FsError::ReadOnly`
//!   enforcement on every mutation.

use alloc::string::String;
use alloc::sync::{Arc, Weak};
use core::any::Any;
use core::sync::atomic::{AtomicU64, Ordering};

use block::{BlockDevice, BlockError};
use kernel_core::process::FileDescriptor;
use mm::{arc_charge_bytes, try_reserve_heap, AdmittedMap, AdmittedVec, HeapCharge, HeapClass};
use spin::Mutex;

use crate::ext2::BlockMountLease;
use crate::topology::MutationContext;
use crate::traits::{DirectoryParent, FileSystem, Inode, PreparedFileHandle};
use crate::types::{
    try_dirent_name, DirEntry, FileMode, FileType, FsError, FsStat, OpenFlags, SetAttr, Stat,
    TimeSpec,
};

/// Linux `SQUASHFS_MAGIC` (`"hsqs"` little-endian).
pub const SQUASHFS_MAGIC: u32 = 0x7371_7368;

const SQUASHFS_MAJOR: u16 = 4;
const SQUASHFS_MINOR: u16 = 0;
const SQUASHFS_SUPER_LEN: usize = 96;
const SQUASHFS_METADATA_SIZE: usize = 8192;
const SQUASHFS_METADATA_UNCOMPRESSED_BIT: u16 = 0x8000;
const SQUASHFS_METADATA_SIZE_MASK: u16 = 0x7fff;
const SQUASHFS_DATA_UNCOMPRESSED_BIT: u32 = 0x0100_0000;
const SQUASHFS_DATA_SIZE_MASK: u32 = 0x00ff_ffff;
const SQUASHFS_INVALID_BLK: u64 = u64::MAX;
const SQUASHFS_INVALID_FRAG: u32 = u32::MAX;
const SQUASHFS_COMP_GZIP: u16 = 1;
const SQUASHFS_MIN_BLOCK_SIZE: u32 = 4096;
const SQUASHFS_MAX_BLOCK_SIZE: u32 = 1024 * 1024;
const SQUASHFS_META_CACHE_SLOTS: usize = 8;
const SQUASHFS_MAX_DIR_PARENTS: usize = 4096;
const SQUASHFS_MAX_SYMLINK_LEN: usize = 4096;
const SQUASHFS_MAX_DIR_ENTRIES: usize = 65536;
const SQUASHFS_MAX_DIR_HDR_COUNT: u32 = 256;
const SQUASHFS_MAX_NAME_LEN: usize = 255;
const SQUASHFS_MAX_META_SPAN_BYTES: usize = 256 * 1024;
const SQUASHFS_MAX_FILE_BLOCKS: usize = 1_048_576;

// SquashFS v4.0 inode type numbers (`<linux/squashfs_fs.h>`).
const SQUASHFS_DIR_TYPE: u16 = 1;
const SQUASHFS_REG_TYPE: u16 = 2;
const SQUASHFS_SYMLINK_TYPE: u16 = 3;
const SQUASHFS_BLKDEV_TYPE: u16 = 4;
const SQUASHFS_CHRDEV_TYPE: u16 = 5;
const SQUASHFS_FIFO_TYPE: u16 = 6;
const SQUASHFS_SOCKET_TYPE: u16 = 7;
const SQUASHFS_LDIR_TYPE: u16 = 8;
const SQUASHFS_LREG_TYPE: u16 = 9;
const SQUASHFS_LSYMLINK_TYPE: u16 = 10;
const SQUASHFS_LBLKDEV_TYPE: u16 = 11;
const SQUASHFS_LCHRDEV_TYPE: u16 = 12;
const SQUASHFS_LFIFO_TYPE: u16 = 13;
const SQUASHFS_LSOCKET_TYPE: u16 = 14;

#[inline]
fn map_block_error(err: BlockError) -> FsError {
    match err {
        BlockError::ReadOnly => FsError::ReadOnly,
        BlockError::NoMem => FsError::NoMem,
        BlockError::Invalid | BlockError::TooLarge => FsError::Invalid,
        BlockError::NotSupported => FsError::NotSupported,
        BlockError::PermissionDenied => FsError::PermDenied,
        BlockError::Busy | BlockError::Suspended => FsError::Busy,
        BlockError::NotFound => FsError::NotFound,
        BlockError::Io | BlockError::Offline | BlockError::MediaError => FsError::Io,
    }
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, FsError> {
    let end = off.checked_add(2).ok_or(FsError::Invalid)?;
    if end > buf.len() {
        return Err(FsError::Invalid);
    }
    Ok(u16::from_le_bytes([buf[off], buf[off + 1]]))
}

#[inline]
fn read_i16_le(buf: &[u8], off: usize) -> Result<i16, FsError> {
    let end = off.checked_add(2).ok_or(FsError::Invalid)?;
    if end > buf.len() {
        return Err(FsError::Invalid);
    }
    Ok(i16::from_le_bytes([buf[off], buf[off + 1]]))
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, FsError> {
    let end = off.checked_add(4).ok_or(FsError::Invalid)?;
    if end > buf.len() {
        return Err(FsError::Invalid);
    }
    Ok(u32::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
    ]))
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, FsError> {
    let end = off.checked_add(8).ok_or(FsError::Invalid)?;
    if end > buf.len() {
        return Err(FsError::Invalid);
    }
    Ok(u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ]))
}

// ============================================================================
// Pure-Rust RFC 1950 (ZLIB) + RFC 1951 (DEFLATE) Decompressor
// ============================================================================

const DEFLATE_MAX_BITS: usize = 15;
const DEFLATE_MAX_LITLEN: usize = 288;
const DEFLATE_MAX_DIST: usize = 32;

const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_cnt: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn ensure_bits(&mut self, n: u8) -> Result<(), FsError> {
        while self.bit_cnt < n {
            if self.pos >= self.data.len() {
                return Err(FsError::Invalid);
            }
            self.bit_buf |= u32::from(self.data[self.pos]) << self.bit_cnt;
            self.pos += 1;
            self.bit_cnt += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> Result<u32, FsError> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure_bits(n)?;
        let mask = (1u32 << n) - 1;
        let val = self.bit_buf & mask;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    #[inline]
    fn align_byte(&mut self) {
        let rem = self.bit_cnt & 7;
        if rem != 0 {
            self.bit_buf >>= rem;
            self.bit_cnt -= rem;
        }
    }

    fn read_aligned_u8(&mut self) -> Result<u8, FsError> {
        if self.bit_cnt >= 8 {
            let b = (self.bit_buf & 0xff) as u8;
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            return Ok(b);
        }
        if self.pos >= self.data.len() {
            return Err(FsError::Invalid);
        }
        let b = self.data[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_aligned_u16_le(&mut self) -> Result<u16, FsError> {
        let lo = self.read_aligned_u8()?;
        let hi = self.read_aligned_u8()?;
        Ok(u16::from_le_bytes([lo, hi]))
    }

    fn read_aligned_u32_be(&mut self) -> Result<u32, FsError> {
        let b0 = self.read_aligned_u8()?;
        let b1 = self.read_aligned_u8()?;
        let b2 = self.read_aligned_u8()?;
        let b3 = self.read_aligned_u8()?;
        Ok(u32::from_be_bytes([b0, b1, b2, b3]))
    }
}

struct HuffmanTable<const N: usize> {
    counts: [u16; DEFLATE_MAX_BITS + 1],
    symbols: [u16; N],
}

impl<const N: usize> HuffmanTable<N> {
    fn build(lengths: &[u8]) -> Result<Self, FsError> {
        if lengths.len() > N {
            return Err(FsError::Invalid);
        }
        let mut counts = [0u16; DEFLATE_MAX_BITS + 1];
        for &len in lengths {
            let l = len as usize;
            if l > DEFLATE_MAX_BITS {
                return Err(FsError::Invalid);
            }
            if l > 0 {
                counts[l] = counts[l].checked_add(1).ok_or(FsError::Invalid)?;
            }
        }
        // Check against oversubscribed Huffman tree.
        let mut left: i32 = 1;
        for &c in &counts[1..=DEFLATE_MAX_BITS] {
            left = left
                .checked_shl(1)
                .and_then(|v| v.checked_sub(i32::from(c)))
                .ok_or(FsError::Invalid)?;
            if left < 0 {
                return Err(FsError::Invalid);
            }
        }
        let mut offsets = [0u16; DEFLATE_MAX_BITS + 1];
        let mut sum = 0u16;
        for bits in 1..=DEFLATE_MAX_BITS {
            offsets[bits] = sum;
            sum = sum.checked_add(counts[bits]).ok_or(FsError::Invalid)?;
        }
        if (sum as usize) > N {
            return Err(FsError::Invalid);
        }
        let mut symbols = [0u16; N];
        for (sym, &len) in lengths.iter().enumerate() {
            let l = len as usize;
            if l > 0 {
                let idx = offsets[l] as usize;
                symbols[idx] = sym as u16;
                offsets[l] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, FsError> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for bits in 1..=DEFLATE_MAX_BITS {
            code |= br.read_bits(1)? as i32;
            let count = i32::from(self.counts[bits]);
            if code - count < first {
                let pos = (index + (code - first)) as usize;
                return self.symbols.get(pos).copied().ok_or(FsError::Invalid);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(FsError::Invalid)
    }
}

fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for &b in data {
        s1 = (s1 + u32::from(b)) % MOD_ADLER;
        s2 = (s2 + s1) % MOD_ADLER;
    }
    (s2 << 16) | s1
}

fn build_fixed_tables() -> Result<
    (
        HuffmanTable<DEFLATE_MAX_LITLEN>,
        HuffmanTable<DEFLATE_MAX_DIST>,
    ),
    FsError,
> {
    let mut lit_lens = [0u8; DEFLATE_MAX_LITLEN];
    for len in &mut lit_lens[0..144] {
        *len = 8;
    }
    for len in &mut lit_lens[144..256] {
        *len = 9;
    }
    for len in &mut lit_lens[256..280] {
        *len = 7;
    }
    for len in &mut lit_lens[280..288] {
        *len = 8;
    }
    let dist_lens = [5u8; DEFLATE_MAX_DIST];
    Ok((
        HuffmanTable::build(&lit_lens)?,
        HuffmanTable::build(&dist_lens)?,
    ))
}

fn build_dynamic_tables(
    br: &mut BitReader<'_>,
) -> Result<
    (
        HuffmanTable<DEFLATE_MAX_LITLEN>,
        HuffmanTable<DEFLATE_MAX_DIST>,
    ),
    FsError,
> {
    let hlit = (br.read_bits(5)? as usize) + 257;
    let hdist = (br.read_bits(5)? as usize) + 1;
    let hclen = (br.read_bits(4)? as usize) + 4;
    if hlit > 286 || hdist > 30 || hclen > 19 {
        return Err(FsError::Invalid);
    }

    let mut cl_lens = [0u8; 19];
    for &idx in &CL_ORDER[..hclen] {
        cl_lens[idx] = br.read_bits(3)? as u8;
    }
    let cl_table: HuffmanTable<19> = HuffmanTable::build(&cl_lens)?;

    let total = hlit + hdist;
    let mut all_lens = [0u8; 286 + 30];
    let mut i = 0usize;
    while i < total {
        let sym = cl_table.decode(br)?;
        match sym {
            0..=15 => {
                all_lens[i] = sym as u8;
                i += 1;
            }
            16 => {
                if i == 0 {
                    return Err(FsError::Invalid);
                }
                let prev = all_lens[i - 1];
                let rep = (br.read_bits(2)? as usize) + 3;
                if i + rep > total {
                    return Err(FsError::Invalid);
                }
                for slot in &mut all_lens[i..i + rep] {
                    *slot = prev;
                }
                i += rep;
            }
            17 => {
                let rep = (br.read_bits(3)? as usize) + 3;
                if i + rep > total {
                    return Err(FsError::Invalid);
                }
                for slot in &mut all_lens[i..i + rep] {
                    *slot = 0;
                }
                i += rep;
            }
            18 => {
                let rep = (br.read_bits(7)? as usize) + 11;
                if i + rep > total {
                    return Err(FsError::Invalid);
                }
                for slot in &mut all_lens[i..i + rep] {
                    *slot = 0;
                }
                i += rep;
            }
            _ => return Err(FsError::Invalid),
        }
    }

    let lit_table = HuffmanTable::build(&all_lens[..hlit])?;
    let dist_table = HuffmanTable::build(&all_lens[hlit..total])?;
    Ok((lit_table, dist_table))
}

fn inflate_huffman_block(
    br: &mut BitReader<'_>,
    lit_table: &HuffmanTable<DEFLATE_MAX_LITLEN>,
    dist_table: &HuffmanTable<DEFLATE_MAX_DIST>,
    out: &mut AdmittedVec<u8>,
    max_out: usize,
) -> Result<(), FsError> {
    loop {
        let sym = lit_table.decode(br)?;
        if sym < 256 {
            if out.len() >= max_out {
                return Err(FsError::Invalid);
            }
            out.try_push(sym as u8).map_err(|_| FsError::NoMem)?;
        } else if sym == 256 {
            return Ok(());
        } else {
            let len_idx = (sym as usize).checked_sub(257).ok_or(FsError::Invalid)?;
            if len_idx >= LEN_BASE.len() {
                return Err(FsError::Invalid);
            }
            let match_len =
                usize::from(LEN_BASE[len_idx]) + (br.read_bits(LEN_EXTRA[len_idx])? as usize);
            let dist_sym = dist_table.decode(br)? as usize;
            if dist_sym >= DIST_BASE.len() {
                return Err(FsError::Invalid);
            }
            let dist =
                usize::from(DIST_BASE[dist_sym]) + (br.read_bits(DIST_EXTRA[dist_sym])? as usize);
            if dist == 0 || dist > out.len() {
                return Err(FsError::Invalid);
            }
            let new_len = out.len().checked_add(match_len).ok_or(FsError::Invalid)?;
            if new_len > max_out {
                return Err(FsError::Invalid);
            }
            out.try_reserve(match_len).map_err(|_| FsError::NoMem)?;
            for _ in 0..match_len {
                let src_idx = out.len() - dist;
                let byte = out.as_slice()[src_idx];
                out.push_reserved(byte).map_err(|_| FsError::NoMem)?;
            }
        }
    }
}

fn measure_huffman_block_len(
    br: &mut BitReader<'_>,
    lit_table: &HuffmanTable<DEFLATE_MAX_LITLEN>,
    dist_table: &HuffmanTable<DEFLATE_MAX_DIST>,
    out_len: &mut usize,
    max_out: usize,
) -> Result<(), FsError> {
    loop {
        let sym = lit_table.decode(br)?;
        if sym < 256 {
            if *out_len >= max_out {
                return Err(FsError::Invalid);
            }
            *out_len += 1;
        } else if sym == 256 {
            return Ok(());
        } else {
            let len_idx = (sym as usize).checked_sub(257).ok_or(FsError::Invalid)?;
            if len_idx >= LEN_BASE.len() {
                return Err(FsError::Invalid);
            }
            let match_len =
                usize::from(LEN_BASE[len_idx]) + (br.read_bits(LEN_EXTRA[len_idx])? as usize);
            let dist_sym = dist_table.decode(br)? as usize;
            if dist_sym >= DIST_BASE.len() {
                return Err(FsError::Invalid);
            }
            let dist =
                usize::from(DIST_BASE[dist_sym]) + (br.read_bits(DIST_EXTRA[dist_sym])? as usize);
            if dist == 0 || dist > *out_len {
                return Err(FsError::Invalid);
            }
            let new_len = out_len.checked_add(match_len).ok_or(FsError::Invalid)?;
            if new_len > max_out {
                return Err(FsError::Invalid);
            }
            *out_len = new_len;
        }
    }
}

/// Zero-allocation pass over an RFC 1950 ZLIB stream that determines its exact
/// decompressed length (bounded by `max_out`) so callers under tight `HeapClass::Vfs`
/// ceilings can reserve the exact output size once without `AdmittedVec` growth
/// double-charging.
fn zlib_measure_decompressed_len(src: &[u8], max_out: usize) -> Result<usize, FsError> {
    if src.len() < 6 {
        return Err(FsError::Invalid);
    }
    let cmf = src[0];
    let flg = src[1];
    if (cmf & 0x0f) != 8
        || (cmf >> 4) > 7
        || ((u16::from(cmf) * 256 + u16::from(flg)) % 31) != 0
        || (flg & 0x20) != 0
    {
        return Err(FsError::Invalid);
    }

    let mut br = BitReader::new(&src[2..]);
    let mut out_len = 0usize;
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let len = br.read_aligned_u16_le()? as usize;
                let nlen = br.read_aligned_u16_le()?;
                if (len as u16) != !nlen {
                    return Err(FsError::Invalid);
                }
                let new_len = out_len.checked_add(len).ok_or(FsError::Invalid)?;
                if new_len > max_out {
                    return Err(FsError::Invalid);
                }
                for _ in 0..len {
                    let _ = br.read_aligned_u8()?;
                }
                out_len = new_len;
            }
            1 => {
                let (lit_tbl, dist_tbl) = build_fixed_tables()?;
                measure_huffman_block_len(&mut br, &lit_tbl, &dist_tbl, &mut out_len, max_out)?;
            }
            2 => {
                let (lit_tbl, dist_tbl) = build_dynamic_tables(&mut br)?;
                measure_huffman_block_len(&mut br, &lit_tbl, &dist_tbl, &mut out_len, max_out)?;
            }
            _ => return Err(FsError::Invalid),
        }
        if bfinal != 0 {
            break;
        }
    }
    br.align_byte();
    let _ = br.read_aligned_u32_be()?;
    Ok(out_len)
}

/// Decompress an RFC 1950 ZLIB stream into a heap-admitted buffer bounded by `max_out`.
///
/// Always measures the exact decoded length in zero allocations before reserving
/// so a small valid stream with a large `max_out` upper bound neither over-pins
/// the VFS heap budget nor triggers unnecessary cache eviction.
pub(crate) fn zlib_decompress(src: &[u8], max_out: usize) -> Result<AdmittedVec<u8>, FsError> {
    let exact_len = zlib_measure_decompressed_len(src, max_out)?;
    zlib_decompress_exact(src, max_out, exact_len)
}

fn zlib_decompress_exact(
    src: &[u8],
    max_out: usize,
    reserve_len: usize,
) -> Result<AdmittedVec<u8>, FsError> {
    let mut out: AdmittedVec<u8> = AdmittedVec::new(HeapClass::Vfs);
    out.try_reserve_exact(reserve_len.min(max_out))
        .map_err(|_| FsError::NoMem)?;
    zlib_decompress_into(src, max_out, &mut out)?;
    Ok(out)
}

fn zlib_decompress_into(
    src: &[u8],
    max_out: usize,
    out: &mut AdmittedVec<u8>,
) -> Result<(), FsError> {
    if src.len() < 6 {
        return Err(FsError::Invalid);
    }
    let cmf = src[0];
    let flg = src[1];
    // CM = 8 (DEFLATE), CINFO <= 7 (<= 32 KiB window), FCHECK divisible by 31, FDICT == 0.
    if (cmf & 0x0f) != 8
        || (cmf >> 4) > 7
        || ((u16::from(cmf) * 256 + u16::from(flg)) % 31) != 0
        || (flg & 0x20) != 0
    {
        return Err(FsError::Invalid);
    }

    let mut br = BitReader::new(&src[2..]);

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let len = br.read_aligned_u16_le()? as usize;
                let nlen = br.read_aligned_u16_le()?;
                if (len as u16) != !nlen {
                    return Err(FsError::Invalid);
                }
                let new_len = out.len().checked_add(len).ok_or(FsError::Invalid)?;
                if new_len > max_out {
                    return Err(FsError::Invalid);
                }
                out.try_reserve(len).map_err(|_| FsError::NoMem)?;
                for _ in 0..len {
                    let b = br.read_aligned_u8()?;
                    out.push_reserved(b).map_err(|_| FsError::NoMem)?;
                }
            }
            1 => {
                let (lit_tbl, dist_tbl) = build_fixed_tables()?;
                inflate_huffman_block(&mut br, &lit_tbl, &dist_tbl, out, max_out)?;
            }
            2 => {
                let (lit_tbl, dist_tbl) = build_dynamic_tables(&mut br)?;
                inflate_huffman_block(&mut br, &lit_tbl, &dist_tbl, out, max_out)?;
            }
            _ => return Err(FsError::Invalid),
        }
        if bfinal != 0 {
            break;
        }
    }

    br.align_byte();
    let expected_adler = br.read_aligned_u32_be()?;
    if adler32(out.as_slice()) != expected_adler {
        return Err(FsError::Invalid);
    }
    Ok(())
}

// ============================================================================
// SquashFS v4.0 On-Disk Structures & Block Reader
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct SquashFsSuper {
    inodes: u32,
    mkfs_time: u32,
    block_size: u32,
    fragments: u32,
    compression: u16,
    block_log: u16,
    no_ids: u16,
    root_inode_ref: u64,
    bytes_used: u64,
    id_table_start: u64,
    inode_table_start: u64,
    directory_table_start: u64,
    fragment_table_start: u64,
}

impl SquashFsSuper {
    fn parse(raw: &[u8; SQUASHFS_SUPER_LEN], dev_capacity: u64) -> Result<Self, FsError> {
        let magic = read_u32_le(raw, 0)?;
        if magic != SQUASHFS_MAGIC {
            return Err(FsError::Invalid);
        }
        let inodes = read_u32_le(raw, 4)?;
        let mkfs_time = read_u32_le(raw, 8)?;
        let block_size = read_u32_le(raw, 12)?;
        let fragments = read_u32_le(raw, 16)?;
        let compression = read_u16_le(raw, 20)?;
        let block_log = read_u16_le(raw, 22)?;
        let no_ids = read_u16_le(raw, 26)?;
        let s_major = read_u16_le(raw, 28)?;
        let s_minor = read_u16_le(raw, 30)?;
        let root_inode_ref = read_u64_le(raw, 32)?;
        let bytes_used = read_u64_le(raw, 40)?;
        let id_table_start = read_u64_le(raw, 48)?;
        let inode_table_start = read_u64_le(raw, 64)?;
        let directory_table_start = read_u64_le(raw, 72)?;
        let fragment_table_start = read_u64_le(raw, 80)?;

        if s_major != SQUASHFS_MAJOR || s_minor != SQUASHFS_MINOR {
            return Err(FsError::Invalid);
        }
        if inodes == 0 || no_ids == 0 {
            return Err(FsError::Invalid);
        }
        if !(SQUASHFS_MIN_BLOCK_SIZE..=SQUASHFS_MAX_BLOCK_SIZE).contains(&block_size)
            || !block_size.is_power_of_two()
            || u32::from(block_log) != block_size.trailing_zeros()
        {
            return Err(FsError::Invalid);
        }
        if !matches!(compression, 1..=6) {
            return Err(FsError::Invalid);
        }
        if compression != SQUASHFS_COMP_GZIP {
            return Err(FsError::NotSupported);
        }
        if bytes_used < SQUASHFS_SUPER_LEN as u64 || bytes_used > dev_capacity {
            return Err(FsError::Invalid);
        }
        if inode_table_start < SQUASHFS_SUPER_LEN as u64
            || directory_table_start <= inode_table_start
            || directory_table_start > bytes_used
        {
            return Err(FsError::Invalid);
        }
        if id_table_start < SQUASHFS_SUPER_LEN as u64 || id_table_start >= bytes_used {
            return Err(FsError::Invalid);
        }
        if fragments > 0
            && (fragment_table_start == SQUASHFS_INVALID_BLK
                || fragment_table_start < SQUASHFS_SUPER_LEN as u64
                || fragment_table_start >= bytes_used)
        {
            return Err(FsError::Invalid);
        }

        Ok(Self {
            inodes,
            mkfs_time,
            block_size,
            fragments,
            compression,
            block_log,
            no_ids,
            root_inode_ref,
            bytes_used,
            id_table_start,
            inode_table_start,
            directory_table_start,
            fragment_table_start,
        })
    }
}

/// Read an arbitrary byte range `[offset..offset + dst.len()]` from `dev`.
fn read_raw_bytes(
    dev: &dyn BlockDevice,
    sector_size: u64,
    dev_capacity: u64,
    offset: u64,
    dst: &mut [u8],
) -> Result<(), FsError> {
    if dst.is_empty() {
        return Ok(());
    }
    let end = offset
        .checked_add(dst.len() as u64)
        .ok_or(FsError::Invalid)?;
    if end > dev_capacity {
        return Err(FsError::Invalid);
    }
    let sec_sz = sector_size as usize;
    if sec_sz < 512 || sec_sz > 4096 || !sec_sz.is_power_of_two() {
        return Err(FsError::Invalid);
    }
    // Full sectors go straight into the caller's buffer. Only the two
    // possible partial sectors need scratch space.
    let max_sectors =
        (dev.max_sectors_per_bio().max(1) as usize).min(block::MAX_BIO_BYTES / sec_sz);
    let mut sector_buf = [0u8; 4096];
    let mut cur_off = offset;
    let mut written = 0usize;
    while written < dst.len() {
        let lba = cur_off / sector_size;
        let in_sec = (cur_off % sector_size) as usize;
        let remaining = dst.len() - written;
        if in_sec == 0 && remaining >= sec_sz {
            let chunk = (remaining / sec_sz).min(max_sectors) * sec_sz;
            let n = dev
                .read_sync(lba, &mut dst[written..written + chunk])
                .map_err(map_block_error)?;
            if n != chunk {
                return Err(FsError::Io);
            }
            cur_off += chunk as u64;
            written += chunk;
            continue;
        }
        let to_copy = (sec_sz - in_sec).min(remaining);
        let n = dev
            .read_sync(lba, &mut sector_buf[..sec_sz])
            .map_err(map_block_error)?;
        if n != sec_sz {
            return Err(FsError::Io);
        }
        dst[written..written + to_copy].copy_from_slice(&sector_buf[in_sec..in_sec + to_copy]);
        cur_off += to_copy as u64;
        written += to_copy;
    }
    Ok(())
}

/// Heap-admitted decoded SquashFS block whose `Arc` wrapper allocation carries
/// its own `HeapClass::Vfs` charge alongside the `AdmittedVec<u8>` payload.
struct CachedSquashBlock {
    data: AdmittedVec<u8>,
    _arc_charge: HeapCharge,
}

impl CachedSquashBlock {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        self.data.as_slice()
    }

    #[inline]
    fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    fn admitted_bytes(&self) -> usize {
        let vec_bytes = mm::vec_charge_bytes::<u8>(self.data.capacity()).unwrap_or(usize::MAX);
        let arc_bytes = arc_charge_bytes::<Self>().unwrap_or(usize::MAX);
        vec_bytes.saturating_add(arc_bytes)
    }

    #[inline]
    fn charge_owner_key(&self) -> usize {
        let key = self.data.charge_owner_key();
        if key != 0 {
            key
        } else {
            self._arc_charge.owner_key()
        }
    }

    #[inline]
    fn charge_host_uid(&self) -> Option<u32> {
        self.data
            .charge_host_uid()
            .or_else(|| self._arc_charge.try_host_uid())
    }
}

struct MetaCacheSlot {
    disk_off: u64,
    next_disk_off: u64,
    data: Arc<CachedSquashBlock>,
    stamp: u64,
}

struct MetaCache {
    slots: [Option<MetaCacheSlot>; SQUASHFS_META_CACHE_SLOTS],
    clock: u64,
}

impl MetaCache {
    const fn new() -> Self {
        Self {
            slots: [None, None, None, None, None, None, None, None],
            clock: 0,
        }
    }

    fn pop_lru(&mut self) -> Option<Arc<CachedSquashBlock>> {
        let mut victim: Option<(usize, u64)> = None;
        for (idx, slot) in self.slots.iter().enumerate() {
            if let Some(entry) = slot {
                if victim.is_none_or(|(_, stamp)| entry.stamp < stamp) {
                    victim = Some((idx, entry.stamp));
                }
            }
        }
        victim.and_then(|(idx, _)| self.slots[idx].take().map(|s| s.data))
    }

    fn pop_matching<F>(&mut self, mut predicate: F) -> Option<Arc<CachedSquashBlock>>
    where
        F: FnMut(&CachedSquashBlock) -> bool,
    {
        for slot in self.slots.iter_mut() {
            if slot.as_ref().is_some_and(|s| predicate(&s.data)) {
                return slot.take().map(|s| s.data);
            }
        }
        None
    }

    fn pop_matching_owner(&mut self, owner_key: usize) -> Option<Arc<CachedSquashBlock>> {
        self.pop_matching(|blk| blk.charge_owner_key() == owner_key)
    }
}

/// Detached per-mount block caches registered in [`SQUASHFS_MOUNT_REGISTRY`].
///
/// Storing `Weak<SquashFsCaches>` instead of `Weak<SquashFs>` ensures heap
/// admission reclaim callbacks never become the final owner of a `SquashFs`
/// mount (whose `Drop` acquires registry/page-cache locks).
struct SquashFsCaches {
    meta_cache: Mutex<MetaCache>,
    data_cache: Mutex<DataBlockCache>,
    _heap_charge: HeapCharge,
}

const SQUASHFS_DATA_CACHE_SLOTS: usize = 8;
/// Cap a single SquashFS mount's decompressed data-block cache at 1/8 of the
/// shared `HeapClass::Vfs` runtime budget (`#466 vfs-otherfs-15`).
const SQUASHFS_DATA_CACHE_BUDGET_DIVISOR: usize = 8;
/// Maximum live SquashFS mounts tracked by the global shrinker registry
/// (matches `ext2.rs`'s 64 block-mount ceiling).
const SQUASHFS_MAX_REGISTERED_MOUNTS: usize = 64;

static SQUASHFS_MOUNT_REGISTRY: Mutex<
    [Option<Weak<SquashFsCaches>>; SQUASHFS_MAX_REGISTERED_MOUNTS],
> = Mutex::new([const { None }; SQUASHFS_MAX_REGISTERED_MOUNTS]);
static SQUASHFS_RECLAIM_REG: spin::Once<()> = spin::Once::new();

fn register_squashfs_mount(caches: &Arc<SquashFsCaches>) {
    SQUASHFS_RECLAIM_REG.call_once(|| {
        mm::heap_admission::register_scoped_cache_reclaim_callback(reclaim_squashfs_caches_scoped);
        mm::heap_admission::register_owner_cache_drain_callback(drain_squashfs_caches_for_owner);
    });
    let mut reg = SQUASHFS_MOUNT_REGISTRY.lock();
    let mut free_idx: Option<usize> = None;
    for (idx, slot) in reg.iter_mut().enumerate() {
        let dead = slot.as_ref().is_none_or(|w| w.strong_count() == 0);
        if dead {
            *slot = None;
            if free_idx.is_none() {
                free_idx = Some(idx);
            }
        }
    }
    if let Some(idx) = free_idx {
        reg[idx] = Some(Arc::downgrade(caches));
    }
}

fn unregister_squashfs_mount(caches_ptr: *const SquashFsCaches) {
    let mut reg = SQUASHFS_MOUNT_REGISTRY.lock();
    for slot in reg.iter_mut() {
        let remove = slot
            .as_ref()
            .is_some_and(|w| w.strong_count() == 0 || core::ptr::eq(w.as_ptr(), caches_ptr));
        if remove {
            *slot = None;
        }
    }
}

/// Non-blocking scoped heap-admission reclaim callback (`try_lock()` only):
/// - Global or `HeapClass::Vfs` class pressure reclaims all uncontended
///   SquashFS data and metadata buffers across live mounts;
/// - Owner-local (`OwnerLimit` / `OwnerClassLimit(Vfs)`) pressure reclaims
///   ONLY buffers charged to `owner_key`;
/// - UID-local (`UidLimit` / `UidClassLimit(Vfs)`) pressure reclaims ONLY
///   buffers charged to `host_uid`;
/// - Non-VFS class pressure (e.g. `Pipe`) leaves SquashFS caches untouched.
fn reclaim_squashfs_caches_scoped(
    err: mm::HeapAdmissionError,
    class: HeapClass,
    owner_key: usize,
    host_uid: Option<u32>,
) -> usize {
    match err {
        mm::HeapAdmissionError::GlobalLimit => reclaim_squashfs_caches_nonblocking(|_| true),
        mm::HeapAdmissionError::ClassLimit if class == HeapClass::Vfs => {
            reclaim_squashfs_caches_nonblocking(|_| true)
        }
        mm::HeapAdmissionError::OwnerLimit => {
            if owner_key == 0 {
                0
            } else {
                reclaim_squashfs_caches_nonblocking(|buf| buf.charge_owner_key() == owner_key)
            }
        }
        mm::HeapAdmissionError::OwnerClassLimit if class == HeapClass::Vfs => {
            if owner_key == 0 {
                0
            } else {
                reclaim_squashfs_caches_nonblocking(|buf| buf.charge_owner_key() == owner_key)
            }
        }
        mm::HeapAdmissionError::UidLimit => match host_uid {
            Some(uid) => {
                reclaim_squashfs_caches_nonblocking(|buf| buf.charge_host_uid() == Some(uid))
            }
            None => 0,
        },
        mm::HeapAdmissionError::UidClassLimit if class == HeapClass::Vfs => match host_uid {
            Some(uid) => {
                reclaim_squashfs_caches_nonblocking(|buf| buf.charge_host_uid() == Some(uid))
            }
            None => 0,
        },
        _ => 0,
    }
}

fn reclaim_squashfs_caches_nonblocking<F>(mut predicate: F) -> usize
where
    F: FnMut(&CachedSquashBlock) -> bool,
{
    let mut mounts: [Option<Arc<SquashFsCaches>>; SQUASHFS_MAX_REGISTERED_MOUNTS] =
        [const { None }; SQUASHFS_MAX_REGISTERED_MOUNTS];
    let mut mount_cnt = 0usize;
    {
        let Some(mut reg) = SQUASHFS_MOUNT_REGISTRY.try_lock() else {
            return 0;
        };
        for slot in reg.iter_mut() {
            if let Some(weak) = slot.as_ref() {
                if let Some(caches) = weak.upgrade() {
                    mounts[mount_cnt] = Some(caches);
                    mount_cnt += 1;
                } else {
                    *slot = None;
                }
            }
        }
    }

    let mut evicted = 0usize;
    for caches in mounts[..mount_cnt].iter().flatten() {
        for _ in 0..SQUASHFS_DATA_CACHE_SLOTS {
            let popped = match caches.data_cache.try_lock() {
                Some(mut cache) => cache.pop_matching(&mut predicate),
                None => break,
            };
            if let Some(buf) = popped {
                drop(buf);
                evicted += 1;
            } else {
                break;
            }
        }
        for _ in 0..SQUASHFS_META_CACHE_SLOTS {
            let popped = match caches.meta_cache.try_lock() {
                Some(mut cache) => cache.pop_matching(&mut predicate),
                None => break,
            };
            if let Some(buf) = popped {
                drop(buf);
                evicted += 1;
            } else {
                break;
            }
        }
    }
    evicted
}

/// Per-owner heap-admission cache drain callback invoked on process reap so
/// cached SquashFS blocks charged to an exiting `HeapOwner` release their
/// retained charges and owner references immediately.
fn drain_squashfs_caches_for_owner(owner_key: usize) -> usize {
    if owner_key == 0 {
        return 0;
    }
    let mut mounts: [Option<Arc<SquashFsCaches>>; SQUASHFS_MAX_REGISTERED_MOUNTS] =
        [const { None }; SQUASHFS_MAX_REGISTERED_MOUNTS];
    let mut mount_cnt = 0usize;
    {
        let mut reg = SQUASHFS_MOUNT_REGISTRY.lock();
        for slot in reg.iter_mut() {
            if let Some(weak) = slot.as_ref() {
                if let Some(caches) = weak.upgrade() {
                    mounts[mount_cnt] = Some(caches);
                    mount_cnt += 1;
                } else {
                    *slot = None;
                }
            }
        }
    }

    let mut evicted = 0usize;
    for caches in mounts[..mount_cnt].iter().flatten() {
        for _ in 0..SQUASHFS_DATA_CACHE_SLOTS {
            let popped = caches.data_cache.lock().pop_matching_owner(owner_key);
            if let Some(buf) = popped {
                drop(buf);
                evicted += 1;
            } else {
                break;
            }
        }
        for _ in 0..SQUASHFS_META_CACHE_SLOTS {
            let popped = caches.meta_cache.lock().pop_matching_owner(owner_key);
            if let Some(buf) = popped {
                drop(buf);
                evicted += 1;
            } else {
                break;
            }
        }
    }
    evicted
}

/// Evict up to `max_slots` LRU decompressed data-cache blocks across all live
/// SquashFS mounts, dropping freed `AdmittedVec` buffers strictly outside
/// registry and cache locks (`#466 vfs-otherfs-15`).
pub fn shrink_squashfs_caches(max_slots: usize) -> usize {
    if max_slots == 0 {
        return 0;
    }
    let mut mounts: [Option<Arc<SquashFsCaches>>; SQUASHFS_MAX_REGISTERED_MOUNTS] =
        [const { None }; SQUASHFS_MAX_REGISTERED_MOUNTS];
    let mut mount_cnt = 0usize;
    {
        let mut reg = SQUASHFS_MOUNT_REGISTRY.lock();
        for slot in reg.iter_mut() {
            if let Some(weak) = slot.as_ref() {
                if let Some(caches) = weak.upgrade() {
                    mounts[mount_cnt] = Some(caches);
                    mount_cnt += 1;
                } else {
                    *slot = None;
                }
            }
        }
    }

    // Cap total evictions to the snapshot slot capacity across live mounts so
    // `shrink_squashfs_caches(usize::MAX)` (e.g. `drop_caches`) always
    // terminates even if concurrent readers continuously refill evicted slots.
    // Reclaim data caches first, then metadata caches when data caches are empty.
    let target = max_slots
        .min(mount_cnt.saturating_mul(SQUASHFS_DATA_CACHE_SLOTS + SQUASHFS_META_CACHE_SLOTS));
    let mut evicted = 0usize;
    while evicted < target {
        let mut made_progress = false;
        for mount in mounts[..mount_cnt].iter().flatten() {
            if evicted >= target {
                break;
            }
            let popped = mount.data_cache.lock().pop_lru();
            if let Some(buf) = popped {
                drop(buf);
                evicted += 1;
                made_progress = true;
            }
        }
        if !made_progress {
            for mount in mounts[..mount_cnt].iter().flatten() {
                if evicted >= target {
                    break;
                }
                let popped = mount.meta_cache.lock().pop_lru();
                if let Some(buf) = popped {
                    drop(buf);
                    evicted += 1;
                    made_progress = true;
                }
            }
        }
        if !made_progress {
            break;
        }
    }
    evicted
}

struct DataCacheSlot {
    phys_off: u64,
    size_word: u32,
    data: Arc<CachedSquashBlock>,
    stamp: u64,
}

struct DataBlockCache {
    slots: [Option<DataCacheSlot>; SQUASHFS_DATA_CACHE_SLOTS],
    clock: u64,
}

impl DataBlockCache {
    const fn new() -> Self {
        Self {
            slots: [None, None, None, None, None, None, None, None],
            clock: 0,
        }
    }

    #[inline]
    fn max_cached_bytes() -> usize {
        mm::heap_class_snapshot(HeapClass::Vfs).capacity_bytes / SQUASHFS_DATA_CACHE_BUDGET_DIVISOR
    }

    #[inline]
    fn slot_admitted_bytes(data: &AdmittedVec<u8>) -> usize {
        mm::vec_charge_bytes::<u8>(data.capacity()).unwrap_or(usize::MAX)
    }

    fn cached_bytes(&self) -> usize {
        self.slots
            .iter()
            .flatten()
            .fold(0usize, |acc, s| acc.saturating_add(s.data.admitted_bytes()))
    }

    fn pop_lru(&mut self) -> Option<Arc<CachedSquashBlock>> {
        let mut victim: Option<(usize, u64)> = None;
        for (idx, slot) in self.slots.iter().enumerate() {
            if let Some(entry) = slot {
                if victim.is_none_or(|(_, stamp)| entry.stamp < stamp) {
                    victim = Some((idx, entry.stamp));
                }
            }
        }
        victim.and_then(|(idx, _)| self.slots[idx].take().map(|s| s.data))
    }

    fn pop_matching<F>(&mut self, mut predicate: F) -> Option<Arc<CachedSquashBlock>>
    where
        F: FnMut(&CachedSquashBlock) -> bool,
    {
        for slot in self.slots.iter_mut() {
            if slot.as_ref().is_some_and(|s| predicate(&s.data)) {
                return slot.take().map(|s| s.data);
            }
        }
        None
    }

    fn pop_matching_owner(&mut self, owner_key: usize) -> Option<Arc<CachedSquashBlock>> {
        self.pop_matching(|blk| blk.charge_owner_key() == owner_key)
    }
}

#[derive(Debug, Clone, Copy)]
struct MetaCursor {
    block_disk_off: u64,
    byte_off: usize,
}

/// Position before the next real entry, including a partially read header group.
#[derive(Clone, Copy)]
struct DirCursor {
    meta: MetaCursor,
    bytes_left: u32,
    index: usize,
    group_left: u32,
    inode_block: u32,
    ino_base: u32,
}

struct DirRecord<'a> {
    name: &'a str,
    ino: u64,
    inode_ref: u64,
    file_type: FileType,
}

#[derive(Debug, Clone, Copy)]
enum SquashFsInodeKind {
    Dir {
        start_block: u32,
        offset: u16,
        dir_size: u32,
        parent_inode: u32,
    },
    File {
        blocks_start: u64,
        file_size: u64,
        fragment_idx: u32,
        fragment_off: u32,
        /// Metadata cursor right after the fixed file inode header (start of `u32` block sizes).
        block_sizes_cursor: MetaCursor,
    },
    Symlink {
        target_cursor: MetaCursor,
        target_len: u32,
    },
    Special,
}

/// Maximum number of directory edges from root, independent of tree width.
const SQUASHFS_MAX_DIR_DEPTH: usize = 4096;

/// A live directory pins only its own immutable ancestry. No mount-wide
/// history, references back to children, or on-disk export table required.
struct DirParent {
    inode_ref: u64,
    meta: ParsedInode,
    parent: Option<Arc<DirParent>>,
    _charge: HeapCharge,
}

impl Drop for DirParent {
    fn drop(&mut self) {
        // Releasing a deep, unshared path must not recurse on the kernel stack.
        let mut link = self.parent.take();
        while let Some(mut node) = link.and_then(Arc::into_inner) {
            link = node.parent.take();
        }
    }
}

struct SquashFsExportHandle {
    fs_id: u64,
    inode_ref: u64,
    parent: Option<Arc<DirParent>>,
    meta: ParsedInode,
    _charge: HeapCharge,
}

#[derive(Debug, Clone, Copy)]
struct ParsedInode {
    ino: u64,
    mode: FileMode,
    nlink: u32,
    uid: u32,
    gid: u32,
    rdev: u64,
    mtime: u64,
    kind: SquashFsInodeKind,
}

/// Globally unique Page Cache inode-ID counter for SquashFS regular files.
/// Top two bits are `11` (`3 << 62`), strictly disjoint from Ext2 (`00`),
/// DRM (`01`), and RamFS (`10`).
const SQUASHFS_CACHE_ID_TAG: u64 = 3u64 << 62;
const SQUASHFS_CACHE_ID_MASK: u64 = (1u64 << 62) - 1;
static NEXT_SQUASHFS_CACHE_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn alloc_squashfs_cache_id() -> Result<u64, FsError> {
    let raw = NEXT_SQUASHFS_CACHE_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| {
            if id <= SQUASHFS_CACHE_ID_MASK {
                id.checked_add(1)
            } else {
                None
            }
        })
        .map_err(|_| FsError::NoSpace)?;
    Ok(SQUASHFS_CACHE_ID_TAG | raw)
}

#[cfg(not(any(test, feature = "host_harness")))]
#[inline]
fn alloc_squashfs_page_cache_pfn() -> Option<u64> {
    mm::page_cache::alloc_page_cache_pfn()
}

#[cfg(any(test, feature = "host_harness"))]
static NEXT_HOSTED_SQUASHFS_PFN: AtomicU64 = AtomicU64::new(0x51F5_0000);

#[cfg(any(test, feature = "host_harness"))]
static HOSTED_SQUASHFS_FRAMES: Mutex<
    alloc::vec::Vec<(u64, u64, alloc::boxed::Box<[u8; mm::PAGE_SIZE]>)>,
> = Mutex::new(alloc::vec::Vec::new());

#[cfg(any(test, feature = "host_harness"))]
#[inline]
fn alloc_squashfs_page_cache_pfn() -> Option<u64> {
    mm::page_cache::alloc_page_cache_pfn().or_else(|| {
        NEXT_HOSTED_SQUASHFS_PFN
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                cur.checked_add(1)
            })
            .ok()
    })
}

#[cfg(any(test, feature = "host_harness"))]
fn write_hosted_squashfs_frame(
    cache_id: u64,
    pfn: u64,
    frame: alloc::boxed::Box<[u8; mm::PAGE_SIZE]>,
) -> Result<(), ()> {
    let mut frames = HOSTED_SQUASHFS_FRAMES.lock();
    match frames.binary_search_by_key(&pfn, |&(_, k, _)| k) {
        Ok(idx) => {
            frames[idx].0 = cache_id;
            frames[idx].2 = frame;
            Ok(())
        }
        Err(pos) => {
            frames.try_reserve(1).map_err(|_| ())?;
            frames.insert(pos, (cache_id, pfn, frame));
            Ok(())
        }
    }
}

#[cfg(any(test, feature = "host_harness"))]
fn clear_hosted_squashfs_frames_for_inode(cache_id: u64) {
    HOSTED_SQUASHFS_FRAMES
        .lock()
        .retain(|&(cid, _, _)| cid != cache_id);
}

#[cfg(test)]
fn read_hosted_squashfs_frame(pfn: u64, dst: &mut [u8; mm::PAGE_SIZE]) -> bool {
    let frames = HOSTED_SQUASHFS_FRAMES.lock();
    if let Ok(idx) = frames.binary_search_by_key(&pfn, |&(_, k, _)| k) {
        dst.copy_from_slice(&*frames[idx].2);
        true
    } else {
        false
    }
}

/// Mounted SquashFS v4.0 read-only filesystem instance.
pub struct SquashFs {
    fs_id: u64,
    dev: Arc<dyn BlockDevice>,
    sector_size: u64,
    dev_capacity: u64,
    sb: SquashFsSuper,
    caches: Arc<SquashFsCaches>,
    #[cfg(test)]
    parsed_records: AtomicU64,
    /// Maps mount-unique 48-bit `inode_ref` to its disjoint `(3 << 62)` `PAGE_CACHE` ID.
    cached_inodes: Mutex<AdmittedMap<u64, u64>>,
    self_ref: Mutex<Option<Weak<SquashFs>>>,
    root_inode: Mutex<Option<Arc<SquashFsInode>>>,
    _mount_lease: BlockMountLease,
}

impl Drop for SquashFs {
    fn drop(&mut self) {
        unregister_squashfs_mount(Arc::as_ptr(&self.caches));
        let guard = self.cached_inodes.get_mut();
        for (_, &cache_id) in guard.iter() {
            mm::PAGE_CACHE.retire_inode(cache_id);
            #[cfg(any(test, feature = "host_harness"))]
            clear_hosted_squashfs_frames_for_inode(cache_id);
        }
        guard.clear();
    }
}

/// An immutable SquashFS v4.0 file, directory, symlink, or special inode.
pub struct SquashFsInode {
    fs: Weak<SquashFs>,
    fs_id: u64,
    inode_ref: u64,
    parent: Option<Arc<DirParent>>,
    last_dir_pos: Mutex<Option<DirCursor>>,
    meta: ParsedInode,
    /// Cached `(blk_idx, phys_off, block_sizes_cursor)` avoiding O(N^2)
    /// block-list re-walks across sequential reads on large files.
    last_blk_pos: Mutex<Option<(usize, u64, MetaCursor)>>,
    _charge: HeapCharge,
}

impl SquashFs {
    /// Mount a SquashFS v4.0 filesystem using the block device pointer as the lease key.
    pub fn mount(dev: Arc<dyn BlockDevice>) -> Result<Arc<Self>, FsError> {
        let lease_key = Arc::as_ptr(&dev) as *const () as usize;
        Self::mount_with_lease_keys(dev, lease_key, 0)
    }

    /// Mount a SquashFS v4.0 filesystem with explicit device and parent lease keys.
    pub fn mount_with_lease_keys(
        dev: Arc<dyn BlockDevice>,
        lease_key: usize,
        parent_lease_key: usize,
    ) -> Result<Arc<Self>, FsError> {
        let mount_lease = BlockMountLease::acquire_for_device(&dev, lease_key, parent_lease_key)?;
        let geom = dev.geometry().map_err(map_block_error)?;
        let sector_size = u64::from(geom.sector_size());
        let dev_capacity = geom.capacity_bytes();
        if dev_capacity < SQUASHFS_SUPER_LEN as u64 {
            return Err(FsError::Invalid);
        }

        let mut sb_raw = [0u8; SQUASHFS_SUPER_LEN];
        read_raw_bytes(dev.as_ref(), sector_size, dev_capacity, 0, &mut sb_raw)?;
        let sb = SquashFsSuper::parse(&sb_raw, dev_capacity)?;

        let fs_id = crate::identity::allocate_fs_id()?;
        let caches_bytes = arc_charge_bytes::<SquashFsCaches>().map_err(|_| FsError::NoMem)?;
        let caches_res =
            try_reserve_heap(HeapClass::Vfs, caches_bytes).map_err(|_| FsError::NoMem)?;
        let caches_charge = caches_res.commit().map_err(|_| FsError::NoMem)?;
        let caches = Arc::try_new(SquashFsCaches {
            meta_cache: Mutex::new(MetaCache::new()),
            data_cache: Mutex::new(DataBlockCache::new()),
            _heap_charge: caches_charge,
        })
        .map_err(|_| FsError::NoMem)?;
        let fs = Arc::try_new(Self {
            fs_id,
            dev,
            sector_size,
            dev_capacity,
            sb,
            caches,
            #[cfg(test)]
            parsed_records: AtomicU64::new(0),
            cached_inodes: Mutex::new(AdmittedMap::new(HeapClass::Vfs)),
            self_ref: Mutex::new(None),
            root_inode: Mutex::new(None),
            _mount_lease: mount_lease,
        })
        .map_err(|_| FsError::NoMem)?;

        *fs.self_ref.lock() = Some(Arc::downgrade(&fs));
        register_squashfs_mount(&fs.caches);

        // Parse and verify root inode (must be a directory).
        let root_meta = fs.parse_inode_ref(sb.root_inode_ref)?;
        if !matches!(root_meta.kind, SquashFsInodeKind::Dir { .. }) {
            return Err(FsError::Invalid);
        }
        let root_arc = SquashFsInode::try_new_admitted(
            Arc::downgrade(&fs),
            fs_id,
            sb.root_inode_ref,
            root_meta,
            None,
        )?;
        *fs.root_inode.lock() = Some(root_arc);

        Ok(fs)
    }

    /// Maximum evictions permitted per `NoMem` recovery pass: bounded by the
    /// full global registry capacity so every live mount's data + metadata
    /// slots can be reclaimed without stopping prematurely.
    const MAX_NOMEM_EVICTIONS: usize =
        SQUASHFS_MAX_REGISTERED_MOUNTS * (SQUASHFS_DATA_CACHE_SLOTS + SQUASHFS_META_CACHE_SLOTS);

    /// Release one LRU cached block (local data -> local metadata -> cross-mount
    /// SquashFS data/metadata cache) strictly outside cache locks to recover
    /// `HeapClass::Vfs` headroom after a `NoMem` refusal.
    fn evict_one_for_nomem(&self) -> bool {
        let evicted = self.caches.data_cache.lock().pop_lru();
        if let Some(buf) = evicted {
            drop(buf);
            return true;
        }
        let evicted = self.caches.meta_cache.lock().pop_lru();
        if let Some(buf) = evicted {
            drop(buf);
            return true;
        }
        shrink_squashfs_caches(1) > 0
    }

    /// Effective `HeapClass::Vfs` allocation ceiling for the current caller:
    /// respects the per-owner 3/4 class limit when an owner is active so
    /// impossible allocations fail immediately without evicting unrelated caches.
    #[inline]
    fn effective_vfs_ceiling() -> usize {
        let vfs_cap = mm::heap_class_snapshot(HeapClass::Vfs).capacity_bytes;
        if mm::heap_admission::current_owner_key() != 0 {
            vfs_cap / 4 * 3
        } else {
            vfs_cap
        }
    }

    /// Evict one cached block matching `predicate` (local data -> local meta ->
    /// cross-mount SquashFS caches) strictly outside cache locks.
    fn evict_one_matching<F>(&self, mut predicate: F) -> bool
    where
        F: FnMut(&CachedSquashBlock) -> bool,
    {
        let evicted = self.caches.data_cache.lock().pop_matching(&mut predicate);
        if let Some(buf) = evicted {
            drop(buf);
            return true;
        }
        let evicted = self.caches.meta_cache.lock().pop_matching(&mut predicate);
        if let Some(buf) = evicted {
            drop(buf);
            return true;
        }
        let mut mounts: [Option<Arc<SquashFsCaches>>; SQUASHFS_MAX_REGISTERED_MOUNTS] =
            [const { None }; SQUASHFS_MAX_REGISTERED_MOUNTS];
        let mut mount_cnt = 0usize;
        {
            let mut reg = SQUASHFS_MOUNT_REGISTRY.lock();
            for slot in reg.iter_mut() {
                if let Some(weak) = slot.as_ref() {
                    if let Some(caches) = weak.upgrade() {
                        mounts[mount_cnt] = Some(caches);
                        mount_cnt += 1;
                    } else {
                        *slot = None;
                    }
                }
            }
        }
        for caches in mounts[..mount_cnt].iter().flatten() {
            let popped = caches.data_cache.lock().pop_matching(&mut predicate);
            if let Some(buf) = popped {
                drop(buf);
                return true;
            }
        }
        for caches in mounts[..mount_cnt].iter().flatten() {
            let popped = caches.meta_cache.lock().pop_matching(&mut predicate);
            if let Some(buf) = popped {
                drop(buf);
                return true;
            }
        }
        false
    }

    /// Evict strictly according to the admission refusal scope so an owner or
    /// UID at its own quota never flushes unrelated tenants' cached blocks.
    fn evict_one_for_alloc_error(
        &self,
        err: mm::AdmittedAllocError,
        scope: mm::heap_admission::HeapRefusalScope,
    ) -> bool {
        match err {
            mm::AdmittedAllocError::AllocationFailed
            | mm::AdmittedAllocError::Admission(
                mm::HeapAdmissionError::GlobalLimit | mm::HeapAdmissionError::ClassLimit,
            ) => self.evict_one_for_nomem(),
            mm::AdmittedAllocError::Admission(
                mm::HeapAdmissionError::OwnerLimit | mm::HeapAdmissionError::OwnerClassLimit,
            ) => {
                scope.owner_key != 0
                    && self.evict_one_matching(|buf| buf.charge_owner_key() == scope.owner_key)
            }
            mm::AdmittedAllocError::Admission(
                mm::HeapAdmissionError::UidLimit | mm::HeapAdmissionError::UidClassLimit,
            ) => match scope.host_uid {
                Some(uid) => self.evict_one_matching(|buf| buf.charge_host_uid() == Some(uid)),
                None => false,
            },
            _ => false,
        }
    }

    fn alloc_cached_block_with_reclaim(
        &self,
        data: AdmittedVec<u8>,
    ) -> Result<Arc<CachedSquashBlock>, FsError> {
        let arc_bytes = arc_charge_bytes::<CachedSquashBlock>().map_err(|_| FsError::NoMem)?;
        let mut charge: Option<HeapCharge> = None;
        for attempt in 0..=Self::MAX_NOMEM_EVICTIONS {
            match mm::heap_admission::try_reserve_with_scope(HeapClass::Vfs, arc_bytes) {
                Ok(res) => {
                    charge = Some(res.commit().map_err(|_| FsError::NoMem)?);
                    break;
                }
                Err((err, scope)) => {
                    if attempt < Self::MAX_NOMEM_EVICTIONS
                        && self.evict_one_for_alloc_error(mm::AdmittedAllocError::from(err), scope)
                    {
                        continue;
                    }
                    return Err(FsError::NoMem);
                }
            }
        }
        let arc_charge = charge.ok_or(FsError::NoMem)?;
        Arc::try_new(CachedSquashBlock {
            data,
            _arc_charge: arc_charge,
        })
        .map_err(|_| FsError::NoMem)
    }

    fn alloc_vfs_zeroed_with_reclaim(&self, len: usize) -> Result<AdmittedVec<u8>, FsError> {
        let needed = mm::vec_charge_bytes::<u8>(len).map_err(|_| FsError::NoMem)?;
        if needed > Self::effective_vfs_ceiling() {
            return Err(FsError::NoMem);
        }
        for attempt in 0..=Self::MAX_NOMEM_EVICTIONS {
            match AdmittedVec::try_zeroed_with_scope(HeapClass::Vfs, len) {
                Ok(v) => return Ok(v),
                Err((err, scope)) => {
                    if attempt < Self::MAX_NOMEM_EVICTIONS
                        && self.evict_one_for_alloc_error(err, scope)
                    {
                        continue;
                    }
                    return Err(FsError::NoMem);
                }
            }
        }
        Err(FsError::NoMem)
    }

    fn alloc_vfs_capacity_with_reclaim(&self, cap: usize) -> Result<AdmittedVec<u8>, FsError> {
        let needed = mm::vec_charge_bytes::<u8>(cap).map_err(|_| FsError::NoMem)?;
        if needed > Self::effective_vfs_ceiling() {
            return Err(FsError::NoMem);
        }
        for attempt in 0..=Self::MAX_NOMEM_EVICTIONS {
            let mut v = AdmittedVec::new(HeapClass::Vfs);
            match v.try_reserve_exact_with_scope(cap) {
                Ok(()) => return Ok(v),
                Err((err, scope)) => {
                    drop(v);
                    if attempt < Self::MAX_NOMEM_EVICTIONS
                        && self.evict_one_for_alloc_error(err, scope)
                    {
                        continue;
                    }
                    return Err(FsError::NoMem);
                }
            }
        }
        Err(FsError::NoMem)
    }

    fn decompress_with_reclaim(
        &self,
        raw: &AdmittedVec<u8>,
        max_out: usize,
        min_out_len: Option<usize>,
        exact_out: bool,
    ) -> Result<AdmittedVec<u8>, FsError> {
        let raw_bytes = DataBlockCache::slot_admitted_bytes(raw);
        let ceiling = Self::effective_vfs_ceiling();
        if let Some(min_out) = min_out_len {
            let min_bytes = mm::vec_charge_bytes::<u8>(min_out).map_err(|_| FsError::NoMem)?;
            if raw_bytes.saturating_add(min_bytes) > ceiling {
                return Err(FsError::NoMem);
            }
        }
        // For variable-length streams (fragments, metadata) or whenever `max_out`
        // exceeds the effective ceiling, measure the exact decoded length in zero
        // allocations before reserving so small fragments never temporarily pin a
        // full `sb.block_size` Vfs budget against concurrent readers.
        let reserve_len = if !exact_out
            || !mm::vec_charge_bytes::<u8>(max_out)
                .is_ok_and(|full_bytes| raw_bytes.saturating_add(full_bytes) <= ceiling)
        {
            let exact_len = zlib_measure_decompressed_len(raw.as_slice(), max_out)?;
            if exact_out && exact_len != max_out {
                return Err(FsError::Invalid);
            }
            if let Some(min_out) = min_out_len {
                if exact_len < min_out {
                    return Err(FsError::Invalid);
                }
            }
            let exact_bytes = mm::vec_charge_bytes::<u8>(exact_len).map_err(|_| FsError::NoMem)?;
            if raw_bytes.saturating_add(exact_bytes) > ceiling {
                return Err(FsError::NoMem);
            }
            exact_len
        } else {
            max_out
        };
        let mut out = self.alloc_vfs_capacity_with_reclaim(reserve_len.min(max_out))?;
        zlib_decompress_into(raw.as_slice(), max_out, &mut out)?;
        Ok(out)
    }

    fn read_disk(&self, offset: u64, dst: &mut [u8]) -> Result<(), FsError> {
        let end = offset
            .checked_add(dst.len() as u64)
            .ok_or(FsError::Invalid)?;
        if end > self.sb.bytes_used {
            return Err(FsError::Invalid);
        }
        read_raw_bytes(
            self.dev.as_ref(),
            self.sector_size,
            self.dev_capacity,
            offset,
            dst,
        )
    }

    /// Read (and cache) one SquashFS metadata block starting at absolute disk offset `disk_off`.
    /// Returns `(next_disk_off, Arc<decompressed_bytes>)` so cache hits are O(1) without copying.
    fn load_meta_block(&self, disk_off: u64) -> Result<(u64, Arc<CachedSquashBlock>), FsError> {
        {
            let mut cache = self.caches.meta_cache.lock();
            cache.clock = cache.clock.wrapping_add(1);
            let now = cache.clock;
            for slot in cache.slots.iter_mut().flatten() {
                if slot.disk_off == disk_off {
                    slot.stamp = now;
                    return Ok((slot.next_disk_off, Arc::clone(&slot.data)));
                }
            }
        }

        let mut hdr_raw = [0u8; 2];
        self.read_disk(disk_off, &mut hdr_raw)?;
        let hdr = u16::from_le_bytes(hdr_raw);
        let uncompressed = (hdr & SQUASHFS_METADATA_UNCOMPRESSED_BIT) != 0;
        let disk_len = (hdr & SQUASHFS_METADATA_SIZE_MASK) as usize;
        if disk_len == 0 || disk_len > SQUASHFS_METADATA_SIZE {
            return Err(FsError::Invalid);
        }
        let payload_off = disk_off.checked_add(2).ok_or(FsError::Invalid)?;
        let next_disk_off = payload_off
            .checked_add(disk_len as u64)
            .ok_or(FsError::Invalid)?;
        if next_disk_off > self.sb.bytes_used {
            return Err(FsError::Invalid);
        }

        if !uncompressed && self.sb.compression != SQUASHFS_COMP_GZIP {
            return Err(FsError::NotSupported);
        }
        let mut raw = self.alloc_vfs_zeroed_with_reclaim(disk_len)?;
        self.read_disk(payload_off, raw.as_mut_slice())?;
        let decoded = if uncompressed {
            raw
        } else {
            let out = self.decompress_with_reclaim(&raw, SQUASHFS_METADATA_SIZE, None, false)?;
            drop(raw);
            out
        };
        let shared = self.alloc_cached_block_with_reclaim(decoded)?;

        // Insert shared reference into the bounded LRU cache, dropping any
        // replaced slot strictly outside `self.meta_cache`. Deduplicate by
        // `disk_off` across all slots BEFORE picking an empty slot so holes
        // created by `pop_lru()` cannot retain duplicate decoded blocks.
        let replaced = {
            let mut cache = self.caches.meta_cache.lock();
            cache.clock = cache.clock.wrapping_add(1);
            let now = cache.clock;
            if let Some(existing) = cache
                .slots
                .iter_mut()
                .flatten()
                .find(|s| s.disk_off == disk_off)
            {
                existing.stamp = now;
                None
            } else {
                let mut victim = 0usize;
                let mut oldest = u64::MAX;
                for (i, slot) in cache.slots.iter().enumerate() {
                    match slot {
                        None => {
                            victim = i;
                            break;
                        }
                        Some(s) if s.stamp < oldest => {
                            oldest = s.stamp;
                            victim = i;
                        }
                        _ => {}
                    }
                }
                cache.slots[victim].replace(MetaCacheSlot {
                    disk_off,
                    next_disk_off,
                    data: Arc::clone(&shared),
                    stamp: now,
                })
            }
        };
        drop(replaced);

        Ok((next_disk_off, shared))
    }

    /// Read `dst.len()` bytes starting at `cursor` across one or more consecutive metadata blocks,
    /// advancing `cursor` in place.
    fn read_meta_bytes(&self, cursor: &mut MetaCursor, dst: &mut [u8]) -> Result<(), FsError> {
        if dst.len() > SQUASHFS_MAX_META_SPAN_BYTES {
            return Err(FsError::Invalid);
        }
        let mut written = 0usize;
        let mut hops = 0usize;
        while written < dst.len() {
            hops += 1;
            if hops > (SQUASHFS_MAX_META_SPAN_BYTES / SQUASHFS_METADATA_SIZE) + 4 {
                return Err(FsError::Invalid);
            }
            let (next_off, blk) = self.load_meta_block(cursor.block_disk_off)?;
            if cursor.byte_off > blk.len() {
                return Err(FsError::Invalid);
            }
            if cursor.byte_off == blk.len() {
                cursor.block_disk_off = next_off;
                cursor.byte_off = 0;
                continue;
            }
            let avail = blk.len() - cursor.byte_off;
            let take = avail.min(dst.len() - written);
            dst[written..written + take]
                .copy_from_slice(&blk.as_slice()[cursor.byte_off..cursor.byte_off + take]);
            written += take;
            cursor.byte_off += take;
            if cursor.byte_off == blk.len() {
                cursor.block_disk_off = next_off;
                cursor.byte_off = 0;
            }
        }
        Ok(())
    }

    /// Resolve a SquashFS 16-bit ID table index to a 32-bit Unix UID or GID.
    fn lookup_id(&self, id_idx: u16) -> Result<u32, FsError> {
        if id_idx >= self.sb.no_ids {
            return Err(FsError::Invalid);
        }
        // Each 8 KiB metadata block holds 2048 32-bit IDs.
        let meta_idx = u64::from(id_idx / 2048);
        let in_blk_off = usize::from(id_idx % 2048) * 4;
        let ptr_off = self
            .sb
            .id_table_start
            .checked_add(meta_idx * 8)
            .ok_or(FsError::Invalid)?;
        let mut ptr_raw = [0u8; 8];
        self.read_disk(ptr_off, &mut ptr_raw)?;
        let blk_disk_off = u64::from_le_bytes(ptr_raw);
        let (_, blk) = self.load_meta_block(blk_disk_off)?;
        read_u32_le(blk.as_slice(), in_blk_off)
    }

    /// Resolve (or allocate) the unique `PAGE_CACHE` inode ID for `inode_ref`.
    ///
    /// SquashFS v4.0 on-disk `hdr.inode_number` (`meta.ino`) is untrusted and
    /// not guaranteed unique across distinct records in a crafted image, whereas
    /// `inode_ref` (`(block_rel << 16) | byte_off`) uniquely addresses the
    /// exact inode metadata record within this mount (and is shared by true
    /// SquashFS hard links).
    fn page_cache_id_for_inode_ref(&self, inode_ref: u64) -> Result<u64, FsError> {
        let mut cached = self.cached_inodes.lock();
        if let Some(&cache_id) = cached.get(&inode_ref) {
            return Ok(cache_id);
        }
        let cache_id = alloc_squashfs_cache_id()?;
        cached
            .try_insert(inode_ref, cache_id)
            .map_err(|_| FsError::NoMem)?;
        Ok(cache_id)
    }

    /// Parse an inode from its 48-bit SquashFS inode reference `(block_off << 16 | byte_off)`.
    fn parse_inode_ref(&self, inode_ref: u64) -> Result<ParsedInode, FsError> {
        if (inode_ref >> 48) != 0 {
            return Err(FsError::Invalid);
        }
        let blk_rel = (inode_ref >> 16) & 0xffff_ffff;
        let byte_off = (inode_ref & 0xffff) as usize;
        if byte_off >= SQUASHFS_METADATA_SIZE {
            return Err(FsError::Invalid);
        }
        let blk_disk_off = self
            .sb
            .inode_table_start
            .checked_add(blk_rel)
            .ok_or(FsError::Invalid)?;
        if blk_disk_off >= self.sb.directory_table_start {
            return Err(FsError::Invalid);
        }

        let mut cursor = MetaCursor {
            block_disk_off: blk_disk_off,
            byte_off,
        };
        let mut hdr = [0u8; 16];
        self.read_meta_bytes(&mut cursor, &mut hdr)?;
        let inode_type = read_u16_le(&hdr, 0)?;
        let perm = read_u16_le(&hdr, 2)? & 0o7777;
        let uid_idx = read_u16_le(&hdr, 4)?;
        let gid_idx = read_u16_le(&hdr, 6)?;
        let mtime = u64::from(read_u32_le(&hdr, 8)?);
        let ino = u64::from(read_u32_le(&hdr, 12)?);
        if ino == 0 || ino > u64::from(self.sb.inodes) {
            return Err(FsError::Invalid);
        }

        let uid = self.lookup_id(uid_idx)?;
        let gid = self.lookup_id(gid_idx)?;

        match inode_type {
            SQUASHFS_DIR_TYPE => {
                let mut body = [0u8; 16];
                self.read_meta_bytes(&mut cursor, &mut body)?;
                let start_block = read_u32_le(&body, 0)?;
                let nlink = read_u32_le(&body, 4)?;
                let raw_size = u32::from(read_u16_le(&body, 8)?);
                let offset = read_u16_le(&body, 10)?;
                let dir_size = raw_size.checked_sub(3).ok_or(FsError::Invalid)?;
                Ok(ParsedInode {
                    ino,
                    mode: FileMode::directory(perm),
                    nlink,
                    uid,
                    gid,
                    rdev: 0,
                    mtime,
                    kind: SquashFsInodeKind::Dir {
                        start_block,
                        offset,
                        dir_size,
                        parent_inode: read_u32_le(&body, 12)?,
                    },
                })
            }
            SQUASHFS_LDIR_TYPE => {
                let mut body = [0u8; 24];
                self.read_meta_bytes(&mut cursor, &mut body)?;
                let nlink = read_u32_le(&body, 0)?;
                let raw_size = read_u32_le(&body, 4)?;
                let start_block = read_u32_le(&body, 8)?;
                let offset = read_u16_le(&body, 18)?;
                let dir_size = raw_size.checked_sub(3).ok_or(FsError::Invalid)?;
                Ok(ParsedInode {
                    ino,
                    mode: FileMode::directory(perm),
                    nlink,
                    uid,
                    gid,
                    rdev: 0,
                    mtime,
                    kind: SquashFsInodeKind::Dir {
                        start_block,
                        offset,
                        dir_size,
                        parent_inode: read_u32_le(&body, 12)?,
                    },
                })
            }
            SQUASHFS_REG_TYPE => {
                let mut body = [0u8; 16];
                self.read_meta_bytes(&mut cursor, &mut body)?;
                let blocks_start = u64::from(read_u32_le(&body, 0)?);
                let fragment_idx = read_u32_le(&body, 4)?;
                let fragment_off = read_u32_le(&body, 8)?;
                let file_size = u64::from(read_u32_le(&body, 12)?);
                Ok(ParsedInode {
                    ino,
                    mode: FileMode::regular(perm),
                    nlink: 1,
                    uid,
                    gid,
                    rdev: 0,
                    mtime,
                    kind: SquashFsInodeKind::File {
                        blocks_start,
                        file_size,
                        fragment_idx,
                        fragment_off,
                        block_sizes_cursor: cursor,
                    },
                })
            }
            SQUASHFS_LREG_TYPE => {
                let mut body = [0u8; 40];
                self.read_meta_bytes(&mut cursor, &mut body)?;
                let blocks_start = read_u64_le(&body, 0)?;
                let file_size = read_u64_le(&body, 8)?;
                let nlink = read_u32_le(&body, 24)?;
                let fragment_idx = read_u32_le(&body, 28)?;
                let fragment_off = read_u32_le(&body, 32)?;
                Ok(ParsedInode {
                    ino,
                    mode: FileMode::regular(perm),
                    nlink,
                    uid,
                    gid,
                    rdev: 0,
                    mtime,
                    kind: SquashFsInodeKind::File {
                        blocks_start,
                        file_size,
                        fragment_idx,
                        fragment_off,
                        block_sizes_cursor: cursor,
                    },
                })
            }
            SQUASHFS_SYMLINK_TYPE | SQUASHFS_LSYMLINK_TYPE => {
                let mut body = [0u8; 8];
                self.read_meta_bytes(&mut cursor, &mut body)?;
                let nlink = read_u32_le(&body, 0)?;
                let target_len = read_u32_le(&body, 4)?;
                if (target_len as usize) > SQUASHFS_MAX_SYMLINK_LEN {
                    return Err(FsError::Invalid);
                }
                Ok(ParsedInode {
                    ino,
                    mode: FileMode::symlink(perm),
                    nlink,
                    uid,
                    gid,
                    rdev: 0,
                    mtime,
                    kind: SquashFsInodeKind::Symlink {
                        target_cursor: cursor,
                        target_len,
                    },
                })
            }
            SQUASHFS_BLKDEV_TYPE
            | SQUASHFS_CHRDEV_TYPE
            | SQUASHFS_LBLKDEV_TYPE
            | SQUASHFS_LCHRDEV_TYPE => {
                let mut body = [0u8; 8];
                self.read_meta_bytes(&mut cursor, &mut body)?;
                let nlink = read_u32_le(&body, 0)?;
                let rdev = u64::from(read_u32_le(&body, 4)?);
                let mode = if matches!(inode_type, SQUASHFS_BLKDEV_TYPE | SQUASHFS_LBLKDEV_TYPE) {
                    FileMode::block_device(perm)
                } else {
                    FileMode::char_device(perm)
                };
                Ok(ParsedInode {
                    ino,
                    mode,
                    nlink,
                    uid,
                    gid,
                    rdev,
                    mtime,
                    kind: SquashFsInodeKind::Special,
                })
            }
            SQUASHFS_FIFO_TYPE
            | SQUASHFS_SOCKET_TYPE
            | SQUASHFS_LFIFO_TYPE
            | SQUASHFS_LSOCKET_TYPE => {
                let mut body = [0u8; 4];
                self.read_meta_bytes(&mut cursor, &mut body)?;
                let nlink = read_u32_le(&body, 0)?;
                let mode = if matches!(inode_type, SQUASHFS_FIFO_TYPE | SQUASHFS_LFIFO_TYPE) {
                    FileMode::fifo(perm)
                } else {
                    FileMode::new(FileType::Socket, perm)
                };
                Ok(ParsedInode {
                    ino,
                    mode,
                    nlink,
                    uid,
                    gid,
                    rdev: 0,
                    mtime,
                    kind: SquashFsInodeKind::Special,
                })
            }
            _ => Err(FsError::Invalid),
        }
    }

    fn dir_start(&self, kind: SquashFsInodeKind) -> Result<DirCursor, FsError> {
        let SquashFsInodeKind::Dir {
            start_block,
            offset,
            dir_size,
            ..
        } = kind
        else {
            return Err(FsError::NotDir);
        };
        // Empty directories need no valid directory-table address.
        let disk_off = if dir_size == 0 {
            0
        } else {
            let off = self
                .sb
                .directory_table_start
                .checked_add(u64::from(start_block))
                .ok_or(FsError::Invalid)?;
            if off >= self.sb.bytes_used || usize::from(offset) >= SQUASHFS_METADATA_SIZE {
                return Err(FsError::Invalid);
            }
            off
        };
        Ok(DirCursor {
            meta: MetaCursor {
                block_disk_off: disk_off,
                byte_off: usize::from(offset),
            },
            bytes_left: dir_size,
            index: 0,
            group_left: 0,
            inode_block: 0,
            ino_base: 0,
        })
    }

    /// Decode one record without allocating a name. Callers discard the
    /// local cursor on errors, including a truncated final header group.
    fn next_dir_entry<'a>(
        &self,
        pos: &mut DirCursor,
        name_raw: &'a mut [u8; SQUASHFS_MAX_NAME_LEN],
    ) -> Result<Option<DirRecord<'a>>, FsError> {
        if pos.group_left == 0 {
            if pos.bytes_left == 0 {
                return Ok(None);
            }
            pos.bytes_left = pos.bytes_left.checked_sub(12).ok_or(FsError::Invalid)?;
            let mut hdr = [0u8; 12];
            self.read_meta_bytes(&mut pos.meta, &mut hdr)?;
            let count_raw = read_u32_le(&hdr, 0)?;
            if count_raw >= SQUASHFS_MAX_DIR_HDR_COUNT {
                return Err(FsError::Invalid);
            }
            pos.group_left = count_raw + 1;
            pos.inode_block = read_u32_le(&hdr, 4)?;
            pos.ino_base = read_u32_le(&hdr, 8)?;
        }
        if pos.index >= SQUASHFS_MAX_DIR_ENTRIES {
            return Err(FsError::Invalid);
        }
        pos.bytes_left = pos.bytes_left.checked_sub(8).ok_or(FsError::Invalid)?;
        let mut ent = [0u8; 8];
        self.read_meta_bytes(&mut pos.meta, &mut ent)?;
        let ent_offset = read_u16_le(&ent, 0)?;
        let ino_delta = read_i16_le(&ent, 2)?;
        let ent_type = read_u16_le(&ent, 4)?;
        let name_len = usize::from(read_u16_le(&ent, 6)?) + 1;
        if name_len > SQUASHFS_MAX_NAME_LEN || pos.bytes_left < name_len as u32 {
            return Err(FsError::Invalid);
        }

        self.read_meta_bytes(&mut pos.meta, &mut name_raw[..name_len])?;
        pos.bytes_left -= name_len as u32;

        let name_str = core::str::from_utf8(&name_raw[..name_len]).map_err(|_| FsError::Invalid)?;
        if name_str.is_empty()
            || name_str == "."
            || name_str == ".."
            || name_str.bytes().any(|b| b == b'/' || b == 0)
        {
            return Err(FsError::Invalid);
        }

        let target_ino = i64::from(pos.ino_base)
            .checked_add(i64::from(ino_delta))
            .ok_or(FsError::Invalid)?;
        if target_ino <= 0 || target_ino > i64::from(self.sb.inodes) {
            return Err(FsError::Invalid);
        }

        let file_type = match ent_type {
            SQUASHFS_DIR_TYPE | SQUASHFS_LDIR_TYPE => FileType::Directory,
            SQUASHFS_REG_TYPE | SQUASHFS_LREG_TYPE => FileType::Regular,
            SQUASHFS_SYMLINK_TYPE | SQUASHFS_LSYMLINK_TYPE => FileType::Symlink,
            SQUASHFS_BLKDEV_TYPE | SQUASHFS_LBLKDEV_TYPE => FileType::BlockDevice,
            SQUASHFS_CHRDEV_TYPE | SQUASHFS_LCHRDEV_TYPE => FileType::CharDevice,
            SQUASHFS_FIFO_TYPE | SQUASHFS_LFIFO_TYPE => FileType::Fifo,
            SQUASHFS_SOCKET_TYPE | SQUASHFS_LSOCKET_TYPE => FileType::Socket,
            _ => return Err(FsError::Invalid),
        };

        let inode_ref = (u64::from(pos.inode_block) << 16) | u64::from(ent_offset);
        pos.index += 1;
        pos.group_left -= 1;
        #[cfg(test)]
        // lint-fetch-add: allow (test-only parser work counter)
        self.parsed_records.fetch_add(1, Ordering::Relaxed);
        Ok(Some(DirRecord {
            name: name_str,
            ino: target_ino as u64,
            inode_ref,
            file_type,
        }))
    }

    /// Read (and LRU-cache) one decompressed data or fragment block from disk.
    fn read_data_block(
        &self,
        phys_off: u64,
        size_word: u32,
        min_out_len: usize,
        max_out_len: usize,
        exact_out: bool,
    ) -> Result<Arc<CachedSquashBlock>, FsError> {
        if min_out_len > max_out_len {
            return Err(FsError::Invalid);
        }
        let validate_decoded_len = |len: usize| -> Result<(), FsError> {
            if exact_out {
                if len != max_out_len {
                    return Err(FsError::Invalid);
                }
            } else if len < min_out_len || len > max_out_len {
                return Err(FsError::Invalid);
            }
            Ok(())
        };

        {
            let mut cache = self.caches.data_cache.lock();
            cache.clock = cache.clock.wrapping_add(1);
            let now = cache.clock;
            for slot in cache.slots.iter_mut().flatten() {
                if slot.phys_off == phys_off && slot.size_word == size_word {
                    validate_decoded_len(slot.data.len())?;
                    slot.stamp = now;
                    return Ok(Arc::clone(&slot.data));
                }
            }
        }

        let uncompressed = (size_word & SQUASHFS_DATA_UNCOMPRESSED_BIT) != 0;
        let disk_len = (size_word & SQUASHFS_DATA_SIZE_MASK) as usize;
        // Separate the on-disk compressed input bound (based on `sb.block_size`
        // plus worst-case RFC 1950 stored-DEFLATE header/block framing overhead
        // for up to 1 MiB blocks) from the logical decoded output bound.
        let max_disk = if uncompressed {
            max_out_len
        } else {
            (self.sb.block_size as usize).saturating_add(128)
        };
        if disk_len == 0 || disk_len > max_disk {
            return Err(FsError::Invalid);
        }
        if uncompressed {
            validate_decoded_len(disk_len)?;
        }
        if !uncompressed && self.sb.compression != SQUASHFS_COMP_GZIP {
            return Err(FsError::NotSupported);
        }
        if !uncompressed {
            let raw_est = mm::vec_charge_bytes::<u8>(disk_len).map_err(|_| FsError::NoMem)?;
            let out_est = mm::vec_charge_bytes::<u8>(min_out_len).map_err(|_| FsError::NoMem)?;
            if raw_est.saturating_add(out_est) > Self::effective_vfs_ceiling() {
                return Err(FsError::NoMem);
            }
        }
        let mut raw = self.alloc_vfs_zeroed_with_reclaim(disk_len)?;
        self.read_disk(phys_off, raw.as_mut_slice())?;
        let decoded = if uncompressed {
            raw
        } else {
            let out =
                self.decompress_with_reclaim(&raw, max_out_len, Some(min_out_len), exact_out)?;
            // Release compressed input before retaining/caching output.
            drop(raw);
            validate_decoded_len(out.len())?;
            out
        };
        let shared = self.alloc_cached_block_with_reclaim(decoded)?;

        // Only cache decompressed blocks whose exact admitted charge fits within
        // 1/8 of the shared `HeapClass::Vfs` budget, evicting LRU slots first so
        // cached data never starves subsequent reads or unrelated VFS allocations.
        let entry_bytes = shared.admitted_bytes();
        let cache_budget = DataBlockCache::max_cached_bytes();
        if entry_bytes <= cache_budget {
            let mut evicted: [Option<Arc<CachedSquashBlock>>; SQUASHFS_DATA_CACHE_SLOTS] =
                [None, None, None, None, None, None, None, None];
            let mut evicted_len = 0usize;
            {
                let mut cache = self.caches.data_cache.lock();
                cache.clock = cache.clock.wrapping_add(1);
                let now = cache.clock;
                // Deduplicate if another reader inserted the same block concurrently.
                if let Some(existing) = cache
                    .slots
                    .iter_mut()
                    .flatten()
                    .find(|s| s.phys_off == phys_off && s.size_word == size_word)
                {
                    existing.stamp = now;
                } else {
                    while cache.cached_bytes().saturating_add(entry_bytes) > cache_budget {
                        let Some(old) = cache.pop_lru() else {
                            break;
                        };
                        if evicted_len < evicted.len() {
                            evicted[evicted_len] = Some(old);
                            evicted_len += 1;
                        }
                    }
                    let mut victim_idx = 0usize;
                    let mut oldest_stamp = u64::MAX;
                    for (idx, slot) in cache.slots.iter().enumerate() {
                        match slot {
                            None => {
                                victim_idx = idx;
                                break;
                            }
                            Some(existing) if existing.stamp < oldest_stamp => {
                                oldest_stamp = existing.stamp;
                                victim_idx = idx;
                            }
                            Some(_) => {}
                        }
                    }
                    if let Some(prev) = cache.slots[victim_idx].replace(DataCacheSlot {
                        phys_off,
                        size_word,
                        data: Arc::clone(&shared),
                        stamp: now,
                    }) {
                        if evicted_len < evicted.len() {
                            evicted[evicted_len] = Some(prev.data);
                            evicted_len += 1;
                        }
                    }
                }
            }
            // Drop evicted buffers strictly outside `self.data_cache`.
            for slot in &mut evicted[..evicted_len] {
                drop(slot.take());
            }
        }
        Ok(shared)
    }

    fn read_fragment_block(
        &self,
        fragment_idx: u32,
        min_out_len: usize,
    ) -> Result<Arc<CachedSquashBlock>, FsError> {
        if fragment_idx >= self.sb.fragments || self.sb.fragment_table_start == SQUASHFS_INVALID_BLK
        {
            return Err(FsError::Invalid);
        }
        // Each 8 KiB metadata block holds 512 16-byte fragment descriptors.
        let meta_idx = u64::from(fragment_idx / 512);
        let in_blk_off = usize::from((fragment_idx % 512) as u16) * 16;
        let ptr_off = self
            .sb
            .fragment_table_start
            .checked_add(meta_idx * 8)
            .ok_or(FsError::Invalid)?;
        let mut ptr_raw = [0u8; 8];
        self.read_disk(ptr_off, &mut ptr_raw)?;
        let meta_disk_off = u64::from_le_bytes(ptr_raw);
        let (_, blk) = self.load_meta_block(meta_disk_off)?;
        let start = read_u64_le(blk.as_slice(), in_blk_off)?;
        let size_word = read_u32_le(blk.as_slice(), in_blk_off + 8)?;
        // Drop the metadata Arc before allocating/decompressing the fragment so
        // its Vfs reservation cannot pin headroom during tight-budget reads.
        drop(blk);
        self.read_data_block(
            start,
            size_word,
            min_out_len,
            self.sb.block_size as usize,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn read_regular_file(
        &self,
        blocks_start: u64,
        file_size: u64,
        fragment_idx: u32,
        fragment_off: u32,
        block_sizes_cursor: MetaCursor,
        blk_pos_hint: &Mutex<Option<(usize, u64, MetaCursor)>>,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<usize, FsError> {
        if dst.is_empty() || offset >= file_size {
            return Ok(0);
        }
        let max_read = ((file_size - offset).min(dst.len() as u64)) as usize;
        let blk_sz = u64::from(self.sb.block_size);
        let has_fragment = fragment_idx != SQUASHFS_INVALID_FRAG;
        let full_blocks_u64 = if has_fragment {
            file_size / blk_sz
        } else {
            file_size.div_ceil(blk_sz)
        };
        if full_blocks_u64 > SQUASHFS_MAX_FILE_BLOCKS as u64 {
            return Err(FsError::Invalid);
        }
        let full_bytes_end = full_blocks_u64.saturating_mul(blk_sz);

        let mut total_copied = 0usize;

        // 1. Read any portion residing in full data blocks, resuming from the
        // per-inode cached block-list cursor when `cached_blk <= start_blk` to
        // keep sequential reads O(1) instead of O(N^2).
        if offset < full_bytes_end {
            const BLOCK_LIST_BATCH: usize = 128;
            let start_blk = (offset / blk_sz) as usize;
            let end_in_full = offset.saturating_add(max_read as u64).min(full_bytes_end);
            let end_blk = end_in_full.div_ceil(blk_sz) as usize;

            let (mut blk_idx, mut cur_phys, mut cur_cursor) = match *blk_pos_hint.lock() {
                Some((cached_blk, cached_phys, cached_cursor)) if cached_blk <= start_blk => {
                    (cached_blk, cached_phys, cached_cursor)
                }
                _ => (0usize, blocks_start, block_sizes_cursor),
            };
            let mut saved_hint: Option<(usize, u64, MetaCursor)> = None;
            let mut batch_buf = [0u8; BLOCK_LIST_BATCH * 4];

            while blk_idx < end_blk {
                let batch_n = if blk_idx < start_blk {
                    (start_blk - blk_idx).min(BLOCK_LIST_BATCH)
                } else {
                    (end_blk - blk_idx).min(BLOCK_LIST_BATCH)
                };
                if blk_idx == start_blk {
                    saved_hint = Some((blk_idx, cur_phys, cur_cursor));
                }
                self.read_meta_bytes(&mut cur_cursor, &mut batch_buf[..batch_n * 4])?;
                for j in 0..batch_n {
                    let cur_blk = blk_idx + j;
                    let size_word = u32::from_le_bytes([
                        batch_buf[j * 4],
                        batch_buf[j * 4 + 1],
                        batch_buf[j * 4 + 2],
                        batch_buf[j * 4 + 3],
                    ]);
                    let disk_len = u64::from(size_word & SQUASHFS_DATA_SIZE_MASK);
                    if cur_blk >= start_blk {
                        let blk_file_off = (cur_blk as u64) * blk_sz;
                        let cur_file_off = offset + (total_copied as u64);
                        let in_blk = (cur_file_off - blk_file_off) as usize;
                        let blk_valid = (file_size - blk_file_off).min(blk_sz) as usize;
                        let want = (max_read - total_copied).min(blk_valid.saturating_sub(in_blk));
                        if want > 0 {
                            if disk_len == 0 {
                                // Sparse zero block.
                                dst[total_copied..total_copied + want].fill(0);
                            } else {
                                let blk_data = self.read_data_block(
                                    cur_phys, size_word, blk_valid, blk_valid, true,
                                )?;
                                if in_blk.checked_add(want).is_none_or(|e| e > blk_data.len()) {
                                    return Err(FsError::Invalid);
                                }
                                dst[total_copied..total_copied + want]
                                    .copy_from_slice(&blk_data.as_slice()[in_blk..in_blk + want]);
                            }
                            total_copied += want;
                        }
                    }
                    cur_phys = cur_phys.checked_add(disk_len).ok_or(FsError::Invalid)?;
                }
                blk_idx += batch_n;
            }
            if end_in_full.is_multiple_of(blk_sz) && end_blk < full_blocks_u64 as usize {
                *blk_pos_hint.lock() = Some((end_blk, cur_phys, cur_cursor));
            } else if let Some(hint) = saved_hint {
                *blk_pos_hint.lock() = Some(hint);
            }
        }

        // 2. Read any remaining tail bytes from the fragment table.
        if total_copied < max_read {
            if !has_fragment {
                return Err(FsError::Invalid);
            }
            let tail_len =
                usize::try_from(file_size - full_bytes_end).map_err(|_| FsError::Invalid)?;
            let tail_start = (offset + (total_copied as u64))
                .checked_sub(full_bytes_end)
                .ok_or(FsError::Invalid)? as usize;
            let want = max_read - total_copied;
            let frag_min_len = (fragment_off as usize)
                .checked_add(tail_len)
                .ok_or(FsError::Invalid)?;
            let src_start = (fragment_off as usize)
                .checked_add(tail_start)
                .ok_or(FsError::Invalid)?;
            let src_end = src_start.checked_add(want).ok_or(FsError::Invalid)?;
            let frag_data = self.read_fragment_block(fragment_idx, frag_min_len)?;
            if src_end > frag_data.len() {
                return Err(FsError::Invalid);
            }
            dst[total_copied..total_copied + want]
                .copy_from_slice(&frag_data.as_slice()[src_start..src_end]);
            total_copied += want;
        }

        Ok(total_copied)
    }
}

impl FileSystem for SquashFs {
    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        "squashfs"
    }

    fn supports_idmap(&self) -> bool {
        true
    }

    fn is_inherently_readonly(&self) -> bool {
        true
    }

    fn is_loop_backed(&self) -> bool {
        self.dev.dev_major() == block::LOOP_DEV_MAJOR
            || (self.dev.dev_major() == block::BLOCK_EXT_MAJOR
                && self
                    .dev
                    .parent_name()
                    .is_some_and(|p| p.starts_with("loop")))
    }

    fn visit_backing_block_devices(&self, visit: &mut dyn FnMut(&Arc<dyn block::BlockDevice>)) {
        visit(&self.dev);
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        self.root_inode
            .lock()
            .as_ref()
            .expect("squashfs: root inode missing")
            .clone()
    }

    fn supports_file_handle_export(&self, _inode: &Arc<dyn Inode>) -> bool {
        true
    }

    fn encode_file_handle(
        &self,
        inode: &Arc<dyn Inode>,
    ) -> Result<Option<crate::traits::ExportHandleToken>, FsError> {
        if inode.fs_id() != self.fs_id {
            return Ok(None);
        }
        let Some(sq) = inode.as_any().downcast_ref::<SquashFsInode>() else {
            return Ok(None);
        };
        let bytes = arc_charge_bytes::<SquashFsExportHandle>().map_err(|_| FsError::NoMem)?;
        let charge = try_reserve_heap(HeapClass::Vfs, bytes)
            .and_then(|r| r.commit())
            .map_err(|_| FsError::NoMem)?;
        let payload: Arc<dyn Any + Send + Sync> = Arc::try_new(SquashFsExportHandle {
            fs_id: self.fs_id,
            inode_ref: sq.inode_ref,
            parent: sq.parent.clone(),
            meta: sq.meta,
            _charge: charge,
        })
        .map_err(|_| FsError::NoMem)?;
        Ok(Some(crate::traits::ExportHandleToken {
            inode_gen: sq.inode_ref,
            payload,
        }))
    }

    fn decode_file_handle(
        &self,
        ino: u64,
        token: &(dyn Any + Send + Sync),
    ) -> Result<Option<Arc<dyn Inode>>, FsError> {
        let Some(tok) = token.downcast_ref::<SquashFsExportHandle>() else {
            return Ok(None);
        };
        if tok.fs_id != self.fs_id || tok.meta.ino != ino {
            return Ok(None);
        }
        if tok.inode_ref == self.sb.root_inode_ref {
            return Ok(Some(self.root_inode()));
        }
        if matches!(tok.meta.kind, SquashFsInodeKind::Dir { .. }) && tok.parent.is_none() {
            return Err(FsError::Invalid);
        }
        let weak_self = self.self_ref.lock().clone().ok_or(FsError::Io)?;
        let node = SquashFsInode::try_new_admitted(
            weak_self,
            self.fs_id,
            tok.inode_ref,
            tok.meta,
            tok.parent.clone(),
        )?;
        Ok(Some(node as Arc<dyn Inode>))
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        if parent.fs_id() != self.fs_id {
            return Err(FsError::CrossDev);
        }
        let parent_sq = parent
            .as_any()
            .downcast_ref::<SquashFsInode>()
            .ok_or(FsError::Invalid)?;
        if !parent_sq.is_dir() {
            return Err(FsError::NotDir);
        }
        if name.is_empty() {
            return Err(FsError::NotFound);
        }
        if name == "." {
            return Ok(parent.clone());
        }
        if name == ".." {
            if parent_sq.inode_ref == self.sb.root_inode_ref {
                return Ok(self.root_inode());
            }
            let link = parent_sq.parent.as_ref().ok_or(FsError::Invalid)?;
            if link.inode_ref == self.sb.root_inode_ref {
                return Ok(self.root_inode());
            }
            return parent_sq.new_inode(link.inode_ref, link.meta, link.parent.clone());
        }

        let mut pos = self.dir_start(parent_sq.meta.kind)?;
        let mut name_buf = [0; SQUASHFS_MAX_NAME_LEN];
        while let Some(entry) = self.next_dir_entry(&mut pos, &mut name_buf)? {
            if entry.name != name {
                continue;
            }
            let meta = self.parse_inode_ref(entry.inode_ref)?;
            if meta.ino != entry.ino || meta.mode.file_type != entry.file_type {
                return Err(FsError::Invalid);
            }
            let parent_link = if let SquashFsInodeKind::Dir { parent_inode, .. } = meta.kind {
                if u64::from(parent_inode) != parent_sq.meta.ino {
                    return Err(FsError::Invalid);
                }
                parent_sq.validate_dir_child(meta.ino, entry.inode_ref, self.sb.root_inode_ref)?;
                let bytes = arc_charge_bytes::<DirParent>().map_err(|_| FsError::NoMem)?;
                let charge = try_reserve_heap(HeapClass::Vfs, bytes)
                    .and_then(|r| r.commit())
                    .map_err(|_| FsError::NoMem)?;
                Some(
                    Arc::try_new(DirParent {
                        inode_ref: parent_sq.inode_ref,
                        meta: parent_sq.meta,
                        parent: parent_sq.parent.clone(),
                        _charge: charge,
                    })
                    .map_err(|_| FsError::NoMem)?,
                )
            } else {
                None
            };
            return parent_sq.new_inode(entry.inode_ref, meta, parent_link);
        }
        Err(FsError::NotFound)
    }

    fn directory_parent(&self, inode: &Arc<dyn Inode>) -> Result<Option<DirectoryParent>, FsError> {
        if inode.fs_id() != self.fs_id {
            return Err(FsError::CrossDev);
        }
        let sq = inode
            .as_any()
            .downcast_ref::<SquashFsInode>()
            .ok_or(FsError::Invalid)?;
        if !matches!(sq.meta.kind, SquashFsInodeKind::Dir { .. }) {
            return Err(FsError::NotDir);
        }
        if sq.inode_ref == self.sb.root_inode_ref {
            return Ok(None);
        }
        let parent_arc = self.lookup(inode, "..")?;
        let parent_sq = parent_arc
            .as_any()
            .downcast_ref::<SquashFsInode>()
            .ok_or(FsError::Invalid)?;
        let mut pos = self.dir_start(parent_sq.meta.kind)?;
        let mut name_buf = [0; SQUASHFS_MAX_NAME_LEN];
        while let Some(entry) = self.next_dir_entry(&mut pos, &mut name_buf)? {
            if entry.inode_ref == sq.inode_ref
                && entry.ino == sq.meta.ino
                && entry.file_type == FileType::Directory
            {
                return Ok(Some(DirectoryParent {
                    inode: parent_arc,
                    name: try_dirent_name(entry.name)?,
                    attached: true,
                }));
            }
        }
        Err(FsError::NotFound)
    }

    fn create(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _mode: FileMode,
        _context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        Err(FsError::ReadOnly)
    }

    fn unlink(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _expected_ino: u64,
        _must_be_dir: Option<bool>,
        _context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    #[allow(clippy::too_many_arguments)]
    fn rename(
        &self,
        _old_parent: &Arc<dyn Inode>,
        _old_name: &str,
        _new_parent: &Arc<dyn Inode>,
        _new_name: &str,
        _noreplace: bool,
        _expected_src_ino: u64,
        _expected_dest_ino: Option<u64>,
        _context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    fn symlink(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _target: &str,
        _context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        Err(FsError::ReadOnly)
    }

    fn link(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _target: &Arc<dyn Inode>,
        _context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    fn statfs(&self) -> Result<FsStat, FsError> {
        let bsize = u64::from(self.sb.block_size);
        let blocks = self.sb.bytes_used.div_ceil(bsize);
        let id = self.fs_id;
        Ok(FsStat {
            f_type: i64::from(SQUASHFS_MAGIC),
            f_bsize: bsize as i64,
            f_blocks: blocks,
            f_bfree: 0,
            f_bavail: 0,
            f_files: u64::from(self.sb.inodes),
            f_ffree: 0,
            f_fsid: [id as i32, (id >> 32) as i32],
            f_namelen: SQUASHFS_MAX_NAME_LEN as i64,
            f_frsize: bsize as i64,
            f_flags: 1, // ST_RDONLY
        })
    }

    fn sync(&self) -> Result<(), FsError> {
        Ok(())
    }
}

impl SquashFsInode {
    /// VFS path equality uses ino, while SquashFS locates records by inode_ref.
    /// Require both identities to be new on this path, including at the root.
    fn validate_dir_child(
        &self,
        child_ino: u64,
        child_ref: u64,
        root_ref: u64,
    ) -> Result<(), FsError> {
        let mut ancestor = (self.meta.ino, self.inode_ref, self.parent.as_deref());
        // The child's depth equals its number of ancestors. The real root
        // must terminate the chain within that budget, before we allocate.
        for _ in 0..SQUASHFS_MAX_DIR_DEPTH {
            let (ino, inode_ref, parent) = ancestor;
            if child_ino == ino || child_ref == inode_ref {
                return Err(FsError::Invalid);
            }
            if inode_ref == root_ref && parent.is_none() {
                return Ok(());
            }
            let link = parent.ok_or(FsError::Invalid)?;
            ancestor = (link.meta.ino, link.inode_ref, link.parent.as_deref());
        }
        Err(FsError::Invalid)
    }

    fn try_new_admitted(
        fs: Weak<SquashFs>,
        fs_id: u64,
        inode_ref: u64,
        meta: ParsedInode,
        parent: Option<Arc<DirParent>>,
    ) -> Result<Arc<Self>, FsError> {
        let bytes = arc_charge_bytes::<Self>().map_err(|_| FsError::NoMem)?;
        let charge = try_reserve_heap(HeapClass::Vfs, bytes)
            .and_then(|r| r.commit())
            .map_err(|_| FsError::NoMem)?;
        Arc::try_new(Self {
            fs,
            fs_id,
            inode_ref,
            parent,
            meta,
            last_dir_pos: Mutex::new(None),
            last_blk_pos: Mutex::new(None),
            _charge: charge,
        })
        .map_err(|_| FsError::NoMem)
    }

    fn new_inode(
        &self,
        inode_ref: u64,
        meta: ParsedInode,
        parent: Option<Arc<DirParent>>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        Self::try_new_admitted(self.fs.clone(), self.fs_id, inode_ref, meta, parent)
            .map(|node| node as Arc<dyn Inode>)
    }

    /// Cookies remain entry indices (including the two synthetic entries).
    /// Take a copy of the hint so no spinlock spans I/O or the caller's emit.
    /// A rewind or retry at an earlier cookie simply restarts the parser.
    fn with_dir_entry<T>(
        &self,
        fs: &SquashFs,
        offset: usize,
        emit: impl FnOnce(&str, u64, FileType) -> Result<T, FsError>,
    ) -> Result<Option<T>, FsError> {
        if !self.is_dir() {
            return Err(FsError::NotDir);
        }
        if offset == 0 {
            return emit(".", self.meta.ino, FileType::Directory).map(Some);
        }
        if offset == 1 {
            let ino = if self.inode_ref == fs.sb.root_inode_ref {
                self.meta.ino
            } else {
                self.parent.as_ref().ok_or(FsError::Invalid)?.meta.ino
            };
            return emit("..", ino, FileType::Directory).map(Some);
        }
        let index = offset - 2;
        let hint = *self.last_dir_pos.lock();
        let mut pos = match hint {
            Some(pos) if pos.index <= index => pos,
            _ => fs.dir_start(self.meta.kind)?,
        };
        let mut name_buf = [0; SQUASHFS_MAX_NAME_LEN];
        while let Some(entry) = fs.next_dir_entry(&mut pos, &mut name_buf)? {
            if pos.index - 1 == index {
                let result = emit(entry.name, entry.ino, entry.file_type)?;
                *self.last_dir_pos.lock() = Some(pos);
                return Ok(Some(result));
            }
        }
        Ok(None)
    }

    fn readdir_wire_batch(
        &self,
        mut offset: usize,
        dst: &mut [core::mem::MaybeUninit<u8>],
        legacy: bool,
    ) -> Result<(usize, usize), FsError> {
        const HEADER: usize = kernel_core::syscall::LINUX_DIRENT64_NAME_OFFSET;
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        let mut written = 0;
        loop {
            let result = self.with_dir_entry(&fs, offset, |name, ino, ty| {
                // Both ABIs have the same size. Legacy puts d_type at the end.
                let len = (HEADER + name.len() + 1).next_multiple_of(8);
                let rec = dst[written..].get_mut(..len).ok_or(FsError::Invalid)?;
                rec[..8].write_copy_of_slice(&ino.to_le_bytes());
                // Only real entries reach here, so the directory entry limit
                // bounds the next cookie, even after a seek to usize::MAX.
                rec[8..16].write_copy_of_slice(&((offset + 1) as u64).to_le_bytes());
                rec[16..18].write_copy_of_slice(&(len as u16).to_le_bytes());
                let start = if legacy { 18 } else { HEADER };
                let end = start + name.len();
                rec[start..end].write_copy_of_slice(name.as_bytes());
                rec[end..].fill(core::mem::MaybeUninit::new(0));
                rec[if legacy { len - 1 } else { 18 }].write((ty.to_mode_bits() >> 12) as u8);
                Ok(len)
            });
            match result {
                Ok(Some(len)) => {
                    written += len;
                    offset += 1;
                    if dst.len() - written < 24 {
                        break;
                    }
                }
                Ok(None) => break,
                // Publish only complete records. Retry the failing entry on
                // the next call, including when it did not fit this buffer.
                Err(_) if written > 0 => break,
                Err(err) => return Err(err),
            }
        }
        Ok((written, offset))
    }
}

impl Inode for SquashFsInode {
    fn ino(&self) -> u64 {
        self.meta.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn is_io_throttled(&self, _op: kernel_core::cgroup::IoDirection) -> bool {
        true
    }

    fn io_device_key(
        &self,
        _op: kernel_core::cgroup::IoDirection,
    ) -> kernel_core::cgroup::IoDeviceKey {
        self.fs
            .upgrade()
            .map(|fs| crate::traits::block_device_io_key(fs.dev.as_ref()))
            .unwrap_or(kernel_core::cgroup::IoDeviceKey::WILDCARD)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        let size = match self.meta.kind {
            SquashFsInodeKind::Dir { dir_size, .. } => u64::from(dir_size),
            SquashFsInodeKind::File { file_size, .. } => file_size,
            SquashFsInodeKind::Symlink { target_len, .. } => u64::from(target_len),
            SquashFsInodeKind::Special => 0,
        };
        let ts = TimeSpec::new(self.meta.mtime as i64, 0);
        Ok(Stat {
            dev: self.fs_id,
            ino: self.meta.ino,
            mode: self.meta.mode,
            nlink: self.meta.nlink,
            uid: self.meta.uid,
            gid: self.meta.gid,
            rdev: self.meta.rdev as u32,
            size,
            blksize: fs.sb.block_size,
            blocks: size.div_ceil(512),
            atime: ts,
            mtime: ts,
            ctime: TimeSpec::new(i64::from(fs.sb.mkfs_time), 0),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() || flags.is_truncate() {
            return Err(FsError::ReadOnly);
        }
        let seekable = matches!(self.meta.kind, SquashFsInodeKind::File { .. });
        // Independent opens (especially of the shared root) must not evict
        // each other's sequential readdir hints.
        let inode: Arc<dyn Inode> = if self.is_dir() {
            self.new_inode(self.inode_ref, self.meta, self.parent.clone())?
        } else {
            self
        };
        Ok(prepared.finalize(inode, flags, seekable))
    }

    fn is_dir(&self) -> bool {
        matches!(self.meta.kind, SquashFsInodeKind::Dir { .. })
    }

    fn is_file(&self) -> bool {
        matches!(self.meta.kind, SquashFsInodeKind::File { .. })
    }

    fn is_symlink(&self) -> bool {
        matches!(self.meta.kind, SquashFsInodeKind::Symlink { .. })
    }

    fn size_and_is_file_fast(&self) -> Option<(u64, bool)> {
        match self.meta.kind {
            SquashFsInodeKind::File { file_size, .. } => Some((file_size, true)),
            _ => Some((0, false)),
        }
    }

    fn open_dir_scan(&self, _pin: &Arc<dyn Inode>) -> Result<Arc<dyn Inode>, FsError> {
        self.new_inode(self.inode_ref, self.meta, self.parent.clone())
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        self.with_dir_entry(&fs, offset, |name, ino, file_type| {
            Ok((
                offset + 1,
                DirEntry {
                    name: try_dirent_name(name)?,
                    ino,
                    file_type,
                },
            ))
        })
    }

    fn supports_dirent64_batch(&self) -> bool {
        self.is_dir()
    }

    fn supports_dirent64_leaf_fast(&self) -> bool {
        // Metadata misses can block on device I/O.
        false
    }

    fn readdir_dirent64_batch(
        &self,
        start_offset: usize,
        dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<Result<(usize, usize), FsError>> {
        Some(self.readdir_wire_batch(start_offset, dst, false))
    }

    fn readdir_dirent_legacy_batch(
        &self,
        start_offset: usize,
        dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<Result<(usize, usize), FsError>> {
        Some(self.readdir_wire_batch(start_offset, dst, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        match self.meta.kind {
            SquashFsInodeKind::File {
                blocks_start,
                file_size,
                fragment_idx,
                fragment_off,
                block_sizes_cursor,
            } => fs.read_regular_file(
                blocks_start,
                file_size,
                fragment_idx,
                fragment_off,
                block_sizes_cursor,
                &self.last_blk_pos,
                offset,
                buf,
            ),
            SquashFsInodeKind::Symlink {
                target_cursor,
                target_len,
            } => {
                if offset >= u64::from(target_len) || buf.is_empty() {
                    return Ok(0);
                }
                let full_len = target_len as usize;
                let mut raw = AdmittedVec::try_zeroed(HeapClass::Vfs, full_len)
                    .map_err(|_| FsError::NoMem)?;
                let mut cursor = target_cursor;
                fs.read_meta_bytes(&mut cursor, raw.as_mut_slice())?;
                let start = offset as usize;
                let n = (full_len - start).min(buf.len());
                buf[..n].copy_from_slice(&raw.as_slice()[start..start + n]);
                Ok(n)
            }
            SquashFsInodeKind::Dir { .. } => Err(FsError::IsDir),
            SquashFsInodeKind::Special => Err(FsError::NotSupported),
        }
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::ReadOnly)
    }

    fn truncate(&self, _len: u64) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    fn setattr(&self, _attr: &SetAttr, _context: &MutationContext<'_>) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    fn mmap_get_page(&self, page_index: u64) -> Result<Arc<mm::PageCacheEntry>, FsError> {
        match self.meta.kind {
            SquashFsInodeKind::File { .. } => {}
            SquashFsInodeKind::Dir { .. } => return Err(FsError::IsDir),
            SquashFsInodeKind::Symlink { .. } | SquashFsInodeKind::Special => {
                return Err(FsError::NotSupported);
            }
        }
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        let cache_id = fs.page_cache_id_for_inode_ref(self.inode_ref)?;
        let page_cache_owner = kernel_core::process::current_authoritative_io_cgroup_id();
        let alloc_pfn = alloc_squashfs_page_cache_pfn;
        let fill = |page_entry: &mm::PageCacheEntry| -> Result<(), ()> {
            #[cfg(not(any(test, feature = "host_harness")))]
            {
                let virt = (page_entry.physical_address() + mm::page_table::PHYSICAL_MEMORY_OFFSET)
                    as *mut u8;
                // SAFETY: `page_entry` owns a 4 KiB direct-mapped frame under its `io_lock`.
                let dst = unsafe { core::slice::from_raw_parts_mut(virt, mm::PAGE_SIZE) };
                dst.fill(0);
                let offset = page_index.checked_mul(mm::PAGE_SIZE as u64).ok_or(())?;
                let mut done = 0usize;
                while done < mm::PAGE_SIZE {
                    match self.read_at(offset + done as u64, &mut dst[done..]) {
                        Ok(0) => break,
                        Ok(n) => done += n,
                        Err(_) => return Err(()),
                    }
                }
            }
            #[cfg(any(test, feature = "host_harness"))]
            {
                let mut dst = alloc::boxed::Box::try_new([0u8; mm::PAGE_SIZE]).map_err(|_| ())?;
                let offset = page_index.checked_mul(mm::PAGE_SIZE as u64).ok_or(())?;
                let mut done = 0usize;
                while done < mm::PAGE_SIZE {
                    match self.read_at(offset + done as u64, &mut dst[done..]) {
                        Ok(0) => break,
                        Ok(n) => done += n,
                        Err(_) => return Err(()),
                    }
                }
                write_hosted_squashfs_frame(cache_id, page_entry.pfn(), dst)?;
            }
            Ok(())
        };

        let mut page = mm::page_cache::read_page(
            cache_id,
            page_index,
            page_cache_owner,
            |cgroup_id, bytes| kernel_core::cgroup::try_charge_memory(cgroup_id, bytes).is_ok(),
            kernel_core::cgroup::uncharge_memory,
            alloc_pfn,
            fill,
        );
        if page.is_none() {
            for _ in 0..4 {
                if mm::PAGE_CACHE.stats().nr_dirty == 0 {
                    break;
                }
                if kernel_core::bdi_flush::flush_dirty_for_reclaim() == 0 {
                    break;
                }
                page = mm::page_cache::read_page(
                    cache_id,
                    page_index,
                    page_cache_owner,
                    |cgroup_id, bytes| {
                        kernel_core::cgroup::try_charge_memory(cgroup_id, bytes).is_ok()
                    },
                    kernel_core::cgroup::uncharge_memory,
                    alloc_pfn,
                    fill,
                );
                if page.is_some() {
                    break;
                }
            }
        }
        if page.is_none() {
            page = mm::page_cache::read_detached_page(
                cache_id,
                page_index,
                page_cache_owner,
                |cgroup_id, bytes| kernel_core::cgroup::try_charge_memory(cgroup_id, bytes).is_ok(),
                kernel_core::cgroup::uncharge_memory,
                alloc_pfn,
                fill,
            );
        }
        let page = page.ok_or(FsError::NoMem)?;
        page.put();
        Ok(page)
    }

    fn try_mmap_shared_attach(&self, writable: bool) -> Result<(), FsError> {
        if writable {
            return Err(FsError::ReadOnly);
        }
        match self.meta.kind {
            SquashFsInodeKind::File { .. } => Ok(()),
            SquashFsInodeKind::Dir { .. } => Err(FsError::IsDir),
            SquashFsInodeKind::Symlink { .. } | SquashFsInodeKind::Special => {
                Err(FsError::NotSupported)
            }
        }
    }

    fn try_mmap_shared_upgrade_writable(&self) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;
    use block::Bio;

    struct MemBlockDev {
        name: String,
        data: Mutex<Vec<u8>>,
        sector_size: u32,
        short_read: bool,
        // (single-sector requests, multi-sector requests)
        reads: Mutex<(usize, usize)>,
    }

    impl MemBlockDev {
        #[cfg(test)]
        fn new(name: &str, mut data: Vec<u8>) -> Arc<Self> {
            let aligned = data.len().div_ceil(512) * 512;
            data.resize(aligned.max(4096), 0);
            Arc::new(Self {
                name: String::from(name),
                data: Mutex::new(data),
                sector_size: 512,
                short_read: false,
                reads: Mutex::new((0, 0)),
            })
        }
    }

    impl BlockDevice for MemBlockDev {
        fn name(&self) -> &str {
            &self.name
        }

        fn sector_size(&self) -> u32 {
            self.sector_size
        }

        fn capacity_sectors(&self) -> u64 {
            (self.data.lock().len() / self.sector_size as usize) as u64
        }

        fn is_read_only(&self) -> bool {
            true
        }

        fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
            bio.complete(Err(BlockError::NotSupported));
            Err(BlockError::NotSupported)
        }

        fn max_sectors_per_bio(&self) -> u32 {
            256
        }

        fn read_sync(&self, lba: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
            let sector = self.sector_size as usize;
            assert_eq!(buf.len() % sector, 0);
            assert!(buf.len() / sector <= self.max_sectors_per_bio() as usize);
            if buf.len() == sector {
                self.reads.lock().0 += 1;
            } else {
                self.reads.lock().1 += 1;
            }
            let off = (lba as usize)
                .checked_mul(sector)
                .ok_or(BlockError::Invalid)?;
            let data = self.data.lock();
            let len = buf.len() - usize::from(self.short_read);
            let buf = &mut buf[..len];
            let end = off.checked_add(buf.len()).ok_or(BlockError::Invalid)?;
            if end > data.len() {
                return Err(BlockError::Invalid);
            }
            buf.copy_from_slice(&data[off..end]);
            Ok(buf.len())
        }

        fn write_sync(&self, _lba: u64, _buf: &[u8]) -> Result<usize, BlockError> {
            Err(BlockError::ReadOnly)
        }

        fn flush(&self) -> Result<(), BlockError> {
            Ok(())
        }
    }

    /// Encode a valid RFC 1950 ZLIB stream with a stored DEFLATE block (BTYPE=00).
    #[cfg(test)]
    fn zlib_compress_stored(input: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(0x78); // CM=8, CINFO=7
        out.push(0x01); // FCHECK makes (0x7801 % 31 == 0), FDICT=0
        let mut pos = 0usize;
        loop {
            let chunk_len = (input.len() - pos).min(65535);
            let is_final = pos + chunk_len == input.len();
            out.push(if is_final { 0x01 } else { 0x00 }); // BFINAL | BTYPE=00
            let len16 = chunk_len as u16;
            out.extend_from_slice(&len16.to_le_bytes());
            out.extend_from_slice(&(!len16).to_le_bytes());
            out.extend_from_slice(&input[pos..pos + chunk_len]);
            pos += chunk_len;
            if is_final {
                break;
            }
        }
        out.extend_from_slice(&adler32(input).to_be_bytes());
        out
    }

    /// Encode a valid RFC 1950 ZLIB stream using a Fixed Huffman DEFLATE block (BTYPE=01)
    /// containing literal bytes and an overlapping LZ77 back-reference (`dist = 1` RLE).
    #[cfg(test)]
    fn zlib_compress_fixed_rle_demo() -> (Vec<u8>, Vec<u8>) {
        struct BitWriter {
            buf: Vec<u8>,
            acc: u32,
            cnt: u8,
        }
        impl BitWriter {
            #[cfg(test)]
            fn write_lsb(&mut self, val: u32, n: u8) {
                self.acc |= val << self.cnt;
                self.cnt += n;
                while self.cnt >= 8 {
                    self.buf.push((self.acc & 0xff) as u8);
                    self.acc >>= 8;
                    self.cnt -= 8;
                }
            }
            fn write_msb(&mut self, val: u32, n: u8) {
                for i in (0..n).rev() {
                    self.write_lsb((val >> i) & 1, 1);
                }
            }
            #[cfg(test)]
            fn flush(&mut self) {
                if self.cnt > 0 {
                    self.buf.push((self.acc & 0xff) as u8);
                    self.acc = 0;
                    self.cnt = 0;
                }
            }
        }
        let mut expected = Vec::new();
        expected.extend_from_slice(b"AB");
        for _ in 0..10 {
            expected.push(b'B');
        }
        let mut bw = BitWriter {
            buf: vec![0x78, 0x9c],
            acc: 0,
            cnt: 0,
        };
        bw.write_lsb(1, 1); // BFINAL = 1
        bw.write_lsb(1, 2); // BTYPE = 01 (fixed Huffman)
                            // Literal 'A' (65): fixed 8-bit code = 0x30 + 65
        bw.write_msb(0x30 + u32::from(b'A'), 8);
        // Literal 'B' (66): fixed 8-bit code = 0x30 + 66
        bw.write_msb(0x30 + u32::from(b'B'), 8);
        // Length 10 -> sym 264 -> fixed 7-bit code = 264 - 256 = 8
        bw.write_msb(8, 7);
        // Distance 1 -> sym 0 -> fixed 5-bit code = 0
        bw.write_msb(0, 5);
        // End-of-block sym 256 -> fixed 7-bit code = 0
        bw.write_msb(0, 7);
        bw.flush();
        bw.buf.extend_from_slice(&adler32(&expected).to_be_bytes());
        (bw.buf, expected)
    }

    /// Encode a valid RFC 1950 ZLIB stream using a Dynamic Huffman DEFLATE block (`BTYPE=10`)
    /// exercising RLE code-length symbols 16, 17, 18 AND an all-zero (empty) distance tree.
    #[cfg(test)]
    fn zlib_compress_dynamic_rle_demo() -> (Vec<u8>, Vec<u8>) {
        struct DynBits {
            buf: Vec<u8>,
            acc: u32,
            cnt: u8,
        }
        impl DynBits {
            #[cfg(test)]
            fn write_lsb(&mut self, val: u32, n: u8) {
                self.acc |= val << self.cnt;
                self.cnt += n;
                while self.cnt >= 8 {
                    self.buf.push((self.acc & 0xff) as u8);
                    self.acc >>= 8;
                    self.cnt -= 8;
                }
            }
            #[cfg(test)]
            fn write_msb(&mut self, val: u32, n: u8) {
                for i in (0..n).rev() {
                    self.write_lsb((val >> i) & 1, 1);
                }
            }
            #[cfg(test)]
            fn flush(&mut self) {
                if self.cnt > 0 {
                    self.buf.push((self.acc & 0xff) as u8);
                    self.acc = 0;
                    self.cnt = 0;
                }
            }
        }
        let expected = b"DCBA".to_vec();
        let mut bw = DynBits {
            buf: vec![0x78, 0x9c],
            acc: 0,
            cnt: 0,
        };
        bw.write_lsb(1, 1); // BFINAL = 1
        bw.write_lsb(2, 2); // BTYPE = 10 (dynamic Huffman)
        bw.write_lsb(0, 5); // HLIT = 0 -> 257 lit/len symbols (0..=256)
        bw.write_lsb(2, 5); // HDIST = 2 -> 3 distance symbols (all length 0)
        bw.write_lsb(14, 4); // HCLEN = 14 -> 18 code-length entries (covers sym 1 at idx 17)

        // Code-length alphabet lengths in CL_ORDER:
        // [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1]
        // Assign: sym 16 -> 2, sym 17 -> 2, sym 18 -> 2, sym 1 -> 3, sym 3 -> 3 (complete tree).
        let cl_order_lens: [u32; 18] = [2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 3];
        for &l in &cl_order_lens {
            bw.write_lsb(l, 3);
        }
        // Canonical codes for code-length tree:
        // 16 -> 0b00 (2b), 17 -> 0b01 (2b), 18 -> 0b10 (2b), 1 -> 0b110 (3b), 3 -> 0b111 (3b).
        // Emit 257 lit/len + 3 dist = 260 lengths:
        // 0..65: 65 zeros via sym 18 (extra 7b = 65 - 11 = 54)
        bw.write_msb(0b10, 2);
        bw.write_lsb(54, 7);
        // 65 ('A'): len 3 via sym 3
        bw.write_msb(0b111, 3);
        // 66..=68 ('B','C','D'): repeat len 3 three times via sym 16 (extra 2b = 0)
        bw.write_msb(0b00, 2);
        bw.write_lsb(0, 2);
        // 69..=255 (187 zeros): 138 via sym 18, 40 via sym 18, 9 via sym 17
        bw.write_msb(0b10, 2);
        bw.write_lsb(138 - 11, 7);
        bw.write_msb(0b10, 2);
        bw.write_lsb(40 - 11, 7);
        bw.write_msb(0b01, 2);
        bw.write_lsb(9 - 3, 3);
        // 256 (EOB): len 1 via sym 1
        bw.write_msb(0b110, 3);
        // dist 0..3: 3 zeros via sym 17 (all-zero empty distance tree!)
        bw.write_msb(0b01, 2);
        bw.write_lsb(0, 3);

        // Canonical lit/len codes: EOB(256)=0b0 (1b), 'A'=0b100, 'B'=0b101, 'C'=0b110, 'D'=0b111.
        bw.write_msb(0b111, 3); // 'D'
        bw.write_msb(0b110, 3); // 'C'
        bw.write_msb(0b101, 3); // 'B'
        bw.write_msb(0b100, 3); // 'A'
        bw.write_msb(0b0, 1); // EOB
        bw.flush();
        bw.buf.extend_from_slice(&adler32(&expected).to_be_bytes());
        (bw.buf, expected)
    }

    #[cfg(test)]
    fn emit_meta_block(img: &mut Vec<u8>, payload: &[u8], compress: bool) -> u64 {
        let start = img.len() as u64;
        if compress {
            let z = zlib_compress_stored(payload);
            let hdr = (z.len() as u16) & SQUASHFS_METADATA_SIZE_MASK;
            img.extend_from_slice(&hdr.to_le_bytes());
            img.extend_from_slice(&z);
        } else {
            let hdr = (payload.len() as u16) | SQUASHFS_METADATA_UNCOMPRESSED_BIT;
            img.extend_from_slice(&hdr.to_le_bytes());
            img.extend_from_slice(payload);
        }
        start
    }

    /// Build a complete, valid SquashFS v4.0 image containing:
    /// - `/` (root dir, ino 1)
    /// - `/hello.txt` (ino 2): 9000 bytes = 4096B ZLIB-compressed block + 4096B sparse zero block + 808B fragment tail!
    /// - `/link` (ino 3): symlink -> `"hello.txt"`
    /// - `/sub` (ino 4): subdirectory containing `/sub/raw.bin` (ino 5, 16B uncompressed fragment)
    fn build_test_squashfs_image() -> Vec<u8> {
        let block_size: u32 = 4096;
        let mut img = vec![0u8; SQUASHFS_SUPER_LEN];

        // 1. Data blocks for `/hello.txt`: block 0 = 4096B compressed, block 1 = sparse (0).
        let mut blk0_plain = vec![0u8; 4096];
        for (i, b) in blk0_plain.iter_mut().enumerate() {
            *b = ((i * 7 + 13) & 0xff) as u8;
        }
        let blk0_zlib = zlib_compress_stored(&blk0_plain);
        let hello_blocks_start = img.len() as u32;
        img.extend_from_slice(&blk0_zlib);
        let blk0_size_word = blk0_zlib.len() as u32; // compressed bit = 0

        // 2. Fragment block 0 containing tail of `/hello.txt` (808B) + `/sub/raw.bin` (16B).
        let mut frag0_plain = Vec::new();
        for i in 0..808usize {
            frag0_plain.push((0xA0u8).wrapping_add((i & 0x3f) as u8));
        }
        let raw_bin_frag_off = frag0_plain.len() as u32;
        frag0_plain.extend_from_slice(b"SQUASHFS-V4-OK!!\n"[..16].as_ref());
        let frag0_zlib = zlib_compress_stored(&frag0_plain);
        let frag0_disk_start = img.len() as u64;
        img.extend_from_slice(&frag0_zlib);
        let frag0_size_word = frag0_zlib.len() as u32;

        // 3. Inode table (1 compressed metadata block containing inodes 1..5).
        let mut inode_stream = Vec::new();

        // Helper to push 16B common inode header.
        let push_hdr = |v: &mut Vec<u8>, ty: u16, perm: u16, uid_i: u16, gid_i: u16, ino: u32| {
            v.extend_from_slice(&ty.to_le_bytes());
            v.extend_from_slice(&perm.to_le_bytes());
            v.extend_from_slice(&uid_i.to_le_bytes());
            v.extend_from_slice(&gid_i.to_le_bytes());
            v.extend_from_slice(&1_700_000_000u32.to_le_bytes()); // mtime
            v.extend_from_slice(&ino.to_le_bytes());
        };

        // Inode 2: `/hello.txt` (BasicFile, size 4096+4096+808 = 9000, frag 0 off 0)
        let ino2_off = inode_stream.len() as u16;
        push_hdr(&mut inode_stream, SQUASHFS_REG_TYPE, 0o644, 0, 1, 2);
        inode_stream.extend_from_slice(&hello_blocks_start.to_le_bytes());
        inode_stream.extend_from_slice(&0u32.to_le_bytes()); // fragment_idx = 0
        inode_stream.extend_from_slice(&0u32.to_le_bytes()); // fragment_off = 0
        inode_stream.extend_from_slice(&9000u32.to_le_bytes()); // file_size
        inode_stream.extend_from_slice(&blk0_size_word.to_le_bytes()); // block 0 (compressed)
        inode_stream.extend_from_slice(&0u32.to_le_bytes()); // block 1 (sparse zero)

        // Inode 3: `/link` -> "hello.txt"
        let ino3_off = inode_stream.len() as u16;
        push_hdr(&mut inode_stream, SQUASHFS_SYMLINK_TYPE, 0o777, 0, 0, 3);
        inode_stream.extend_from_slice(&1u32.to_le_bytes()); // nlink
        inode_stream.extend_from_slice(&9u32.to_le_bytes()); // target_size
        inode_stream.extend_from_slice(b"hello.txt");

        // Inode 5: `/sub/raw.bin` (BasicFile, 16B purely in fragment 0)
        let ino5_off = inode_stream.len() as u16;
        push_hdr(&mut inode_stream, SQUASHFS_REG_TYPE, 0o444, 1, 1, 5);
        inode_stream.extend_from_slice(&0u32.to_le_bytes()); // blocks_start
        inode_stream.extend_from_slice(&0u32.to_le_bytes()); // fragment_idx = 0
        inode_stream.extend_from_slice(&raw_bin_frag_off.to_le_bytes());
        inode_stream.extend_from_slice(&16u32.to_le_bytes()); // file_size

        // Directory table stream: first `/sub` entries, then `/` root entries.
        let mut dir_stream = Vec::new();
        let sub_dir_off = dir_stream.len() as u16;
        // `/sub` header: 1 entry (count=0), start_block=0, ino_base=5
        dir_stream.extend_from_slice(&0u32.to_le_bytes());
        dir_stream.extend_from_slice(&0u32.to_le_bytes());
        dir_stream.extend_from_slice(&5u32.to_le_bytes());
        // entry "raw.bin" (len 7 -> size=6)
        dir_stream.extend_from_slice(&ino5_off.to_le_bytes());
        dir_stream.extend_from_slice(&0i16.to_le_bytes());
        dir_stream.extend_from_slice(&SQUASHFS_REG_TYPE.to_le_bytes());
        dir_stream.extend_from_slice(&6u16.to_le_bytes());
        dir_stream.extend_from_slice(b"raw.bin");
        let sub_dir_bytes = (dir_stream.len() - usize::from(sub_dir_off)) as u16;

        // Inode 4: `/sub` (BasicDir)
        let ino4_off = inode_stream.len() as u16;
        push_hdr(&mut inode_stream, SQUASHFS_DIR_TYPE, 0o755, 0, 0, 4);
        inode_stream.extend_from_slice(&0u32.to_le_bytes()); // start_block = 0
        inode_stream.extend_from_slice(&2u32.to_le_bytes()); // nlink
        inode_stream.extend_from_slice(&(sub_dir_bytes + 3).to_le_bytes());
        inode_stream.extend_from_slice(&sub_dir_off.to_le_bytes());
        inode_stream.extend_from_slice(&1u32.to_le_bytes()); // parent_inode = 1

        // `/` root entries: "hello.txt" (ino 2), "link" (ino 3), "sub" (ino 4)
        let root_dir_off = dir_stream.len() as u16;
        dir_stream.extend_from_slice(&2u32.to_le_bytes()); // count=2 -> 3 entries
        dir_stream.extend_from_slice(&0u32.to_le_bytes()); // start_block=0
        dir_stream.extend_from_slice(&2u32.to_le_bytes()); // ino_base=2
                                                           // "hello.txt"
        dir_stream.extend_from_slice(&ino2_off.to_le_bytes());
        dir_stream.extend_from_slice(&0i16.to_le_bytes());
        dir_stream.extend_from_slice(&SQUASHFS_REG_TYPE.to_le_bytes());
        dir_stream.extend_from_slice(&8u16.to_le_bytes());
        dir_stream.extend_from_slice(b"hello.txt");
        // "link"
        dir_stream.extend_from_slice(&ino3_off.to_le_bytes());
        dir_stream.extend_from_slice(&1i16.to_le_bytes());
        dir_stream.extend_from_slice(&SQUASHFS_SYMLINK_TYPE.to_le_bytes());
        dir_stream.extend_from_slice(&3u16.to_le_bytes());
        dir_stream.extend_from_slice(b"link");
        // "sub"
        dir_stream.extend_from_slice(&ino4_off.to_le_bytes());
        dir_stream.extend_from_slice(&2i16.to_le_bytes());
        dir_stream.extend_from_slice(&SQUASHFS_DIR_TYPE.to_le_bytes());
        dir_stream.extend_from_slice(&2u16.to_le_bytes());
        dir_stream.extend_from_slice(b"sub");
        let root_dir_bytes = (dir_stream.len() - usize::from(root_dir_off)) as u16;

        // Inode 1: `/` (BasicDir)
        let ino1_off = inode_stream.len() as u16;
        push_hdr(&mut inode_stream, SQUASHFS_DIR_TYPE, 0o755, 0, 0, 1);
        inode_stream.extend_from_slice(&0u32.to_le_bytes()); // start_block = 0
        inode_stream.extend_from_slice(&3u32.to_le_bytes()); // nlink
        inode_stream.extend_from_slice(&(root_dir_bytes + 3).to_le_bytes());
        inode_stream.extend_from_slice(&root_dir_off.to_le_bytes());
        inode_stream.extend_from_slice(&1u32.to_le_bytes()); // parent_inode = 1

        // Emit compressed inode table & uncompressed directory table.
        let inode_table_start = emit_meta_block(&mut img, &inode_stream, true);
        let directory_table_start = emit_meta_block(&mut img, &dir_stream, false);

        // Emit fragment metadata block + pointer table.
        let mut frag_meta = Vec::new();
        frag_meta.extend_from_slice(&frag0_disk_start.to_le_bytes());
        frag_meta.extend_from_slice(&frag0_size_word.to_le_bytes());
        frag_meta.extend_from_slice(&0u32.to_le_bytes());
        let frag_meta_off = emit_meta_block(&mut img, &frag_meta, true);
        let fragment_table_start = img.len() as u64;
        img.extend_from_slice(&frag_meta_off.to_le_bytes());

        // Emit ID metadata block ([0, 1000]) + pointer table.
        let mut id_meta = Vec::new();
        id_meta.extend_from_slice(&0u32.to_le_bytes());
        id_meta.extend_from_slice(&1000u32.to_le_bytes());
        let id_meta_off = emit_meta_block(&mut img, &id_meta, false);
        let id_table_start = img.len() as u64;
        img.extend_from_slice(&id_meta_off.to_le_bytes());

        let bytes_used = img.len() as u64;

        // Write 96-byte superblock at offset 0.
        let sb = &mut img[..SQUASHFS_SUPER_LEN];
        sb[0..4].copy_from_slice(&SQUASHFS_MAGIC.to_le_bytes());
        sb[4..8].copy_from_slice(&5u32.to_le_bytes()); // inodes
        sb[8..12].copy_from_slice(&1_700_000_000u32.to_le_bytes());
        sb[12..16].copy_from_slice(&block_size.to_le_bytes());
        sb[16..20].copy_from_slice(&1u32.to_le_bytes()); // fragments
        sb[20..22].copy_from_slice(&SQUASHFS_COMP_GZIP.to_le_bytes());
        sb[22..24].copy_from_slice(&(block_size.trailing_zeros() as u16).to_le_bytes());
        sb[24..26].copy_from_slice(&0u16.to_le_bytes()); // flags
        sb[26..28].copy_from_slice(&2u16.to_le_bytes()); // no_ids
        sb[28..30].copy_from_slice(&SQUASHFS_MAJOR.to_le_bytes());
        sb[30..32].copy_from_slice(&SQUASHFS_MINOR.to_le_bytes());
        sb[32..40].copy_from_slice(&u64::from(ino1_off).to_le_bytes()); // root_inode_ref (blk 0)
        sb[40..48].copy_from_slice(&bytes_used.to_le_bytes());
        sb[48..56].copy_from_slice(&id_table_start.to_le_bytes());
        sb[56..64].copy_from_slice(&SQUASHFS_INVALID_BLK.to_le_bytes());
        sb[64..72].copy_from_slice(&inode_table_start.to_le_bytes());
        sb[72..80].copy_from_slice(&directory_table_start.to_le_bytes());
        sb[80..88].copy_from_slice(&fragment_table_start.to_le_bytes());
        sb[88..96].copy_from_slice(&SQUASHFS_INVALID_BLK.to_le_bytes());

        img
    }

    fn dir_name(ino: usize) -> String {
        crate::types::try_dirent_name_from_u64(10_000 + ino as u64).unwrap()
    }

    /// Breadth-first numbering with 32-byte basic directories. A nonzero
    /// fanout adds a second level and one final child at depth three.
    fn directory_image(width: usize, fanout: usize) -> Vec<u8> {
        let last = 1 + width + width * fanout;
        let count = last + usize::from(fanout != 0);
        directory_tree(count, |ino| {
            if ino == 1 {
                (1, 2, width)
            } else if ino <= width + 1 {
                (1, width + 2 + (ino - 2) * fanout, fanout)
            } else if ino <= last {
                (
                    2 + (ino - width - 2) / fanout,
                    last + 1,
                    usize::from(ino == last),
                )
            } else {
                (last, 0, 0)
            }
        })
    }

    /// Layout gives each inode's parent, first child and child count.
    fn directory_tree(count: usize, layout: impl Fn(usize) -> (usize, usize, usize)) -> Vec<u8> {
        const BLOCK: usize = SQUASHFS_METADATA_SIZE;
        let block_off = |pos: usize| ((pos / BLOCK) * (BLOCK + 2)) as u32;
        let mut inodes = Vec::new();
        let mut dirs = Vec::new();
        inodes.try_reserve_exact(32 * count).unwrap();
        dirs.try_reserve_exact(25 * count).unwrap();
        for ino in 1..=count {
            let (parent, mut child, children) = layout(ino);
            let start = dirs.len();
            let end = child + children;
            while child < end {
                // A header covers at most one inode metadata block.
                let base = child;
                let group = (end - child).min(256 - (child - 1) % 256);
                dirs.extend_from_slice(&((group - 1) as u32).to_le_bytes());
                dirs.extend_from_slice(&block_off((child - 1) * 32).to_le_bytes());
                dirs.extend_from_slice(&(base as u32).to_le_bytes());
                for _ in 0..group {
                    let name = dir_name(child);
                    let off = ((child - 1) * 32 % BLOCK) as u16;
                    dirs.extend_from_slice(&off.to_le_bytes());
                    dirs.extend_from_slice(&((child - base) as i16).to_le_bytes());
                    dirs.extend_from_slice(&SQUASHFS_DIR_TYPE.to_le_bytes());
                    dirs.extend_from_slice(&((name.len() - 1) as u16).to_le_bytes());
                    dirs.extend_from_slice(name.as_bytes());
                    child += 1;
                }
            }
            let mut raw = [0u8; 32];
            raw[0..2].copy_from_slice(&SQUASHFS_DIR_TYPE.to_le_bytes());
            raw[2..4].copy_from_slice(&0o755u16.to_le_bytes());
            raw[12..16].copy_from_slice(&(ino as u32).to_le_bytes());
            raw[16..20].copy_from_slice(&block_off(start).to_le_bytes());
            raw[20..24].copy_from_slice(&((children + 2) as u32).to_le_bytes());
            raw[24..26].copy_from_slice(&((dirs.len() - start + 3) as u16).to_le_bytes());
            raw[26..28].copy_from_slice(&((start % BLOCK) as u16).to_le_bytes());
            raw[28..32].copy_from_slice(&(parent as u32).to_le_bytes());
            inodes.extend_from_slice(&raw);
        }

        let mut img = Vec::new();
        img.try_reserve_exact(4096 + count * 60).unwrap();
        img.resize(SQUASHFS_SUPER_LEN, 0);
        for chunk in inodes.chunks(BLOCK) {
            emit_meta_block(&mut img, chunk, false);
        }
        let dir_table = img.len() as u64;
        for chunk in dirs.chunks(BLOCK) {
            emit_meta_block(&mut img, chunk, false);
        }
        let ids = emit_meta_block(&mut img, &[0; 4], false);
        let id_table = img.len() as u64;
        img.extend_from_slice(&ids.to_le_bytes());
        let used = img.len() as u64;
        img[0..4].copy_from_slice(&SQUASHFS_MAGIC.to_le_bytes());
        img[4..8].copy_from_slice(&(count as u32).to_le_bytes());
        img[12..16].copy_from_slice(&4096u32.to_le_bytes());
        img[20..22].copy_from_slice(&SQUASHFS_COMP_GZIP.to_le_bytes());
        img[22..24].copy_from_slice(&12u16.to_le_bytes());
        img[26..28].copy_from_slice(&1u16.to_le_bytes());
        img[28..30].copy_from_slice(&SQUASHFS_MAJOR.to_le_bytes());
        img[40..48].copy_from_slice(&used.to_le_bytes());
        img[48..56].copy_from_slice(&id_table.to_le_bytes());
        img[56..64].fill(0xff);
        img[64..72].copy_from_slice(&(SQUASHFS_SUPER_LEN as u64).to_le_bytes());
        img[72..80].copy_from_slice(&dir_table.to_le_bytes());
        img[80..96].fill(0xff);
        img
    }

    #[test]
    fn squashfs_sequential_readdir_and_both_batches_parse_linearly() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        const N: usize = 2500;
        let fs = SquashFs::mount(MemBlockDev::new("sqwide", directory_image(N, 0))).unwrap();
        let root = fs.root_inode();
        assert!(root.supports_dirent64_batch());
        assert!(!root.supports_dirent64_leaf_fast());
        let mut offset = 2;
        while let Some((next, entry)) = root.readdir(offset).unwrap() {
            assert_eq!(next, offset + 1);
            assert_eq!(entry.ino, offset as u64);
            assert_eq!(entry.name, dir_name(offset));
            offset = next;
        }
        assert_eq!(offset, N + 2);
        assert_eq!(fs.parsed_records.load(Ordering::Relaxed), N as u64);
        assert_eq!(root.readdir(258).unwrap().unwrap().1.name, dir_name(258));
        assert_eq!(root.readdir(2).unwrap().unwrap().1.name, dir_name(2));
        assert!(root.readdir(usize::MAX).unwrap().is_none());

        for legacy in [false, true] {
            let scan = root.open_dir_scan(&root).unwrap();
            let batch = |off, dst: &mut [core::mem::MaybeUninit<u8>]| {
                if legacy {
                    scan.readdir_dirent_legacy_batch(off, dst)
                } else {
                    scan.readdir_dirent64_batch(off, dst)
                }
                .unwrap()
            };
            let mut buf = [core::mem::MaybeUninit::new(0xa5); 120];
            assert_eq!(batch(2, &mut buf[..31]), Err(FsError::Invalid));
            fs.parsed_records.store(0, Ordering::Relaxed);
            let mut cookie = 0;
            loop {
                let (written, next) = batch(cookie, &mut buf).unwrap();
                if written == 0 {
                    assert_eq!(cookie, N + 2);
                    assert_eq!(next, cookie);
                    break;
                }
                // Every byte was initialized to a sentinel before serialization.
                let bytes = buf.map(|b| unsafe { b.assume_init() });
                let mut pos = 0;
                while pos < written {
                    let rec = &bytes[pos..written];
                    let len = read_u16_le(rec, 16).unwrap() as usize;
                    let name = match cookie {
                        0 => try_dirent_name(".").unwrap(),
                        1 => try_dirent_name("..").unwrap(),
                        _ => dir_name(cookie),
                    };
                    assert_eq!(len, if cookie < 2 { 24 } else { 32 });
                    assert_eq!(read_u64_le(rec, 0).unwrap(), cookie.max(1) as u64);
                    assert_eq!(read_u64_le(rec, 8).unwrap(), (cookie + 1) as u64);
                    assert_eq!(rec[if legacy { len - 1 } else { 18 }], 4);
                    let start = if legacy { 18 } else { 19 };
                    let end = start + name.len();
                    assert_eq!(&rec[start..end], name.as_bytes());
                    assert!(rec[end..len - usize::from(legacy)].iter().all(|&b| b == 0));
                    cookie += 1;
                    pos += len;
                }
                assert_eq!((pos, cookie), (written, next));
            }
            // At most one extra parse per short buffer, never a prefix rescan.
            assert!(fs.parsed_records.load(Ordering::Relaxed) <= 2 * N as u64);
        }
    }

    #[test]
    fn squashfs_late_directory_retains_ancestors_across_handle_export() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = SquashFs::mount(MemBlockDev::new("sqdeep", directory_image(50, 100))).unwrap();
        let root = fs.root_inode();
        let mut late = None;
        let mut ino = 52;
        for group in 2..=51 {
            let dir = fs.lookup(&root, &dir_name(group)).unwrap();
            for _ in 0..100 {
                late = Some(fs.lookup(&dir, &dir_name(ino)).unwrap());
                ino += 1;
            }
        }
        assert!(ino > SQUASHFS_MAX_DIR_PARENTS);
        let leaf = fs.lookup(&late.unwrap(), &dir_name(5052)).unwrap();
        assert_eq!(leaf.readdir(1).unwrap().unwrap().1.ino, 5051);
        let parent = fs.lookup(&leaf, "..").unwrap();
        assert_eq!(parent.ino(), 5051);
        assert_eq!(fs.lookup(&parent, "..").unwrap().ino(), 51);
        drop(parent);
        let token = fs.encode_file_handle(&leaf).unwrap().unwrap();
        drop(leaf);
        let leaf = fs
            .decode_file_handle(5052, token.payload.as_ref())
            .unwrap()
            .unwrap();
        let first = fs.directory_parent(&leaf).unwrap().unwrap();
        assert_eq!(first.name, dir_name(5052));
        assert_eq!(first.inode.ino(), 5051);
        let second = fs.directory_parent(&first.inode).unwrap().unwrap();
        assert_eq!(second.name, dir_name(5051));
        assert_eq!(second.inode.ino(), 51);
        assert_eq!(fs.lookup(&second.inode, "..").unwrap().ino(), 1);
        assert!(fs.directory_parent(&root).unwrap().is_none());

        // Simulate losing a link. Neither upward API may substitute the root.
        let sq = leaf.as_any().downcast_ref::<SquashFsInode>().unwrap();
        let orphan = sq.new_inode(sq.inode_ref, sq.meta, None).unwrap();
        assert!(matches!(fs.lookup(&orphan, ".."), Err(FsError::Invalid)));
        assert!(matches!(
            fs.directory_parent(&orphan),
            Err(FsError::Invalid)
        ));
        assert!(matches!(orphan.readdir(1), Err(FsError::Invalid)));
        let bad_token = fs.encode_file_handle(&orphan).unwrap().unwrap();
        assert!(matches!(
            fs.decode_file_handle(orphan.ino(), bad_token.payload.as_ref()),
            Err(FsError::Invalid)
        ));
    }

    #[test]
    fn squashfs_rejects_repeated_directory_identities() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        for reused in [1u32, 2] {
            // In 1/2/3/4, give the last record an ancestor's number in
            // both the inode and directory header. Its parent is still 3.
            let mut img = directory_image(1, 1);
            let inodes = SQUASHFS_SUPER_LEN + 2;
            let leaf_ino = inodes + 3 * 32 + 12;
            let dirs = read_u64_le(&img, 72).unwrap() as usize + 2;
            let offset = read_u16_le(&img, inodes + 2 * 32 + 26).unwrap() as usize;
            let base = dirs + offset + 8;
            img[leaf_ino..leaf_ino + 4].copy_from_slice(&reused.to_le_bytes());
            img[base..base + 4].copy_from_slice(&reused.to_le_bytes());
            let fs = SquashFs::mount(MemBlockDev::new("sqalias", img)).unwrap();
            let first = fs.lookup(&fs.root_inode(), &dir_name(2)).unwrap();
            let second = fs.lookup(&first, &dir_name(3)).unwrap();
            assert!(matches!(
                fs.lookup(&second, &dir_name(4)),
                Err(FsError::Invalid)
            ));

            // Also exercise the reference check independently of the number.
            let ancestor = first.as_any().downcast_ref::<SquashFsInode>().unwrap();
            let parent = second.as_any().downcast_ref::<SquashFsInode>().unwrap();
            assert_eq!(
                parent.validate_dir_child(4, ancestor.inode_ref, fs.sb.root_inode_ref),
                Err(FsError::Invalid)
            );
        }
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn squashfs_limits_depth_per_path_at_the_exact_boundary() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let _restore = ScaleRestore(mm::admission_scale());
        mm::heap_admission::set_scale_for_host_test(8);
        let count = SQUASHFS_MAX_DIR_DEPTH + 2;
        let img = directory_tree(count, |ino| {
            ((ino - 1).max(1), ino + 1, usize::from(ino < count))
        });
        let fs = SquashFs::mount(MemBlockDev::new("sqdepth", img)).unwrap();
        let mut dir = fs.root_inode();
        for ino in 2..count {
            dir = fs.lookup(&dir, &dir_name(ino)).unwrap();
        }
        assert_eq!(dir.ino(), (count - 1) as u64);
        assert!(matches!(
            fs.lookup(&dir, &dir_name(count)),
            Err(FsError::Invalid)
        ));
        assert_eq!(fs.lookup(&dir, "..").unwrap().ino(), (count - 2) as u64);
    }

    #[test]
    fn squashfs_shared_readdir_keeps_concurrent_offsets_independent() {
        extern crate std;
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = SquashFs::mount(MemBlockDev::new("sqshared", directory_image(700, 0))).unwrap();
        let root = fs.root_inode.lock().as_ref().unwrap().clone();
        let start = std::sync::Barrier::new(3);
        std::thread::scope(|scope| {
            // Overlap scans across header groups and an 8 KiB metadata boundary.
            for first in [2usize, 250, 616] {
                let dir = Arc::clone(&root);
                let start = &start;
                scope.spawn(move || {
                    start.wait();
                    for offset in first..first + 80 {
                        let (next, entry) = dir.readdir(offset).unwrap().unwrap();
                        assert_eq!((next, entry.ino), (offset + 1, offset as u64));
                        assert_eq!(entry.name, dir_name(offset));
                    }
                });
            }
        });
    }

    #[test]
    fn squashfs_raw_4k_sectors_overflow_and_short_reads() {
        const SECTOR: usize = 4096;
        let mut data = Vec::new();
        data.try_reserve_exact(5 * SECTOR).unwrap();
        data.extend((0..5 * SECTOR).map(|i| (i ^ (i >> 12)) as u8));
        let mut dev = MemBlockDev::new("sq4k", data);
        let dev = Arc::get_mut(&mut dev).unwrap();
        dev.sector_size = SECTOR as u32;
        let cap = dev.geometry().unwrap().capacity_bytes();
        let mut dst = [0u8; 3 * SECTOR];
        read_raw_bytes(dev, SECTOR as u64, cap, 73, &mut dst).unwrap();
        assert_eq!(dst, dev.data.lock()[73..73 + dst.len()]);
        assert_eq!(*dev.reads.lock(), (2, 1));
        assert_eq!(
            read_raw_bytes(dev, SECTOR as u64, u64::MAX, u64::MAX - 1, &mut dst),
            Err(FsError::Invalid)
        );
        assert_eq!(*dev.reads.lock(), (2, 1));
        dev.short_read = true;
        for offset in [0, 73] {
            assert_eq!(
                read_raw_bytes(dev, SECTOR as u64, cap, offset, &mut dst),
                Err(FsError::Io)
            );
        }
    }

    #[test]
    fn squashfs_rejects_inconsistent_disk_parent() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut img = directory_image(1, 1);
        // Inode 3 claims root instead of inode 2 as its parent.
        let off = SQUASHFS_SUPER_LEN + 2 + 2 * 32 + 28;
        img[off..off + 4].copy_from_slice(&1u32.to_le_bytes());
        let fs = SquashFs::mount(MemBlockDev::new("sqbadparent", img)).unwrap();
        let dir = fs.lookup(&fs.root_inode(), &dir_name(2)).unwrap();
        assert!(matches!(
            fs.lookup(&dir, &dir_name(3)),
            Err(FsError::Invalid)
        ));
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn squashfs_uncompressed_megabyte_uses_bounded_multi_sector_reads() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let _restore = ScaleRestore(mm::admission_scale());
        mm::heap_admission::set_scale_for_host_test(8);
        const SIZE: usize = 1024 * 1024;
        let mut img = directory_image(1, 0);
        let start = img.len().next_multiple_of(512);
        let end = start + SIZE;
        img.try_reserve_exact(end - img.len()).unwrap();
        img.resize(end, 0);
        for (i, b) in img[start..].iter_mut().enumerate() {
            *b = (i ^ (i >> 9) ^ (i >> 17)) as u8;
        }
        img[12..16].copy_from_slice(&(SIZE as u32).to_le_bytes());
        img[22..24].copy_from_slice(&20u16.to_le_bytes());
        img[40..48].copy_from_slice(&(end as u64).to_le_bytes());
        let dev = MemBlockDev::new("sqbulk", img);
        let fs = SquashFs::mount(dev.clone()).unwrap();
        *dev.reads.lock() = (0, 0);
        let block = fs
            .read_data_block(
                start as u64,
                SQUASHFS_DATA_UNCOMPRESSED_BIT | SIZE as u32,
                SIZE,
                SIZE,
                true,
            )
            .unwrap();
        assert_eq!(*dev.reads.lock(), (0, 8));
        assert_eq!(block.as_slice(), &dev.data.lock()[start..end]);

        *dev.reads.lock() = (0, 0);
        let mut partial = [0; 2048];
        fs.read_disk(start as u64 + 97, &mut partial).unwrap();
        assert_eq!(*dev.reads.lock(), (2, 1));
        assert_eq!(&partial, &block.as_slice()[97..97 + partial.len()]);
    }

    #[test]
    fn squashfs_zlib_inflate_stored_fixed_and_corruption_checks() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // 1. Stored block round-trip.
        let payload = b"Nilix SquashFS v4.0 ZLIB test payload!";
        let z_stored = zlib_compress_stored(payload);
        let out = zlib_decompress(&z_stored, 1024).expect("inflate stored");
        assert_eq!(out.as_slice(), payload);

        // 2. Fixed-Huffman with overlapping LZ77 back-reference (`dist = 1`).
        let (z_fixed, expected) = zlib_compress_fixed_rle_demo();
        let out2 = zlib_decompress(&z_fixed, 1024).expect("inflate fixed");
        assert_eq!(out2.as_slice(), expected.as_slice());

        // 2b. Dynamic-Huffman (`BTYPE=10`) with RLE 16/17/18 + empty distance tree.
        let (z_dyn, expected_dyn) = zlib_compress_dynamic_rle_demo();
        let out_dyn = zlib_decompress(&z_dyn, 1024).expect("inflate dynamic");
        assert_eq!(out_dyn.as_slice(), expected_dyn.as_slice());

        // 3. Zip-bomb max_out cap rejected cleanly.
        assert_eq!(zlib_decompress(&z_fixed, 4).err(), Some(FsError::Invalid));

        // 4. Corrupted Adler-32 trailer rejected.
        let mut tampered = z_stored;
        let last = tampered.len() - 1;
        tampered[last] ^= 0xff;
        assert_eq!(
            zlib_decompress(&tampered, 1024).err(),
            Some(FsError::Invalid)
        );
    }

    #[test]
    fn squashfs_mount_read_compressed_sparse_fragment_symlink_and_dirs() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = MemBlockDev::new("sqfs0", build_test_squashfs_image());
        let fs = SquashFs::mount(dev).expect("mount squashfs");
        assert_eq!(fs.fs_type(), "squashfs");
        assert!(fs.is_inherently_readonly());

        let stfs = fs.statfs().expect("statfs");
        assert_eq!(stfs.f_type, i64::from(SQUASHFS_MAGIC));
        assert_eq!(stfs.f_bsize, 4096);
        assert_eq!(stfs.f_files, 5);

        // Root directory entries.
        let root = fs.root_inode();
        let mut names = Vec::new();
        let mut off = 0;
        while let Some((next, ent)) = root.readdir(off).expect("readdir") {
            names.push(ent.name);
            off = next;
        }
        assert_eq!(names, vec![".", "..", "hello.txt", "link", "sub"]);

        // Multi-block file: 4096B compressed + 4096B sparse zero + 808B fragment.
        let hello = fs.lookup(&root, "hello.txt").expect("lookup hello.txt");
        let hstat = hello.stat().expect("stat hello");
        assert_eq!(hstat.size, 9000);
        assert_eq!(hstat.uid, 0);
        assert_eq!(hstat.gid, 1000);
        assert_eq!(hstat.mode.perm, 0o644);

        let mut buf = vec![0u8; 9000];
        let n = hello.read_at(0, &mut buf).expect("read hello");
        assert_eq!(n, 9000);
        for (i, &b) in buf[..4096].iter().enumerate() {
            assert_eq!(b, ((i * 7 + 13) & 0xff) as u8);
        }
        assert!(buf[4096..8192].iter().all(|&b| b == 0));
        for (i, &b) in buf[8192..9000].iter().enumerate() {
            assert_eq!(b, (0xA0u8).wrapping_add((i & 0x3f) as u8));
        }

        // Cross-boundary partial read spanning sparse hole into fragment.
        let mut slice = [0u8; 32];
        let n2 = hello
            .read_at(8180, &mut slice)
            .expect("cross-boundary read");
        assert_eq!(n2, 32);
        assert!(slice[..12].iter().all(|&b| b == 0));
        assert_eq!(slice[12], 0xA0);

        // Symlink read.
        let link = fs.lookup(&root, "link").expect("lookup link");
        assert!(link.is_symlink());
        let mut target = [0u8; 32];
        let tlen = link.read_at(0, &mut target).expect("readlink");
        assert_eq!(&target[..tlen], b"hello.txt");

        // Subdirectory + fragment-only file + `..` / `directory_parent`.
        let sub = fs.lookup(&root, "sub").expect("lookup sub");
        assert!(sub.is_dir());
        let parent_info = fs
            .directory_parent(&sub)
            .expect("dir parent")
            .expect("sub has parent");
        assert_eq!(parent_info.name, "sub");
        assert_eq!(parent_info.inode.ino(), root.ino());

        let raw = fs.lookup(&sub, "raw.bin").expect("lookup raw.bin");
        let rstat = raw.stat().expect("stat raw.bin");
        assert_eq!((rstat.uid, rstat.gid, rstat.size), (1000, 1000, 16));
        let mut rbuf = [0u8; 16];
        assert_eq!(raw.read_at(0, &mut rbuf).expect("read raw"), 16);
        assert_eq!(&rbuf, b"SQUASHFS-V4-OK!!");

        // Read-only enforcement.
        assert_eq!(hello.write_at(0, b"x"), Err(FsError::ReadOnly));
        assert_eq!(hello.truncate(0), Err(FsError::ReadOnly));
    }

    #[test]
    fn squashfs_rejects_corrupt_superblock_and_malformed_tables() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // Zeroed image -> bad magic.
        let bad_magic = MemBlockDev::new("sqbad0", vec![0u8; 4096]);
        assert_eq!(SquashFs::mount(bad_magic).err(), Some(FsError::Invalid));

        // Bad major version.
        let mut bad_ver = build_test_squashfs_image();
        bad_ver[28..30].copy_from_slice(&3u16.to_le_bytes());
        assert_eq!(
            SquashFs::mount(MemBlockDev::new("sqbad1", bad_ver)).err(),
            Some(FsError::Invalid)
        );

        // Oversized bytes_used exceeding device capacity.
        let mut bad_used = build_test_squashfs_image();
        bad_used[40..48].copy_from_slice(&(1_000_000_000u64).to_le_bytes());
        assert_eq!(
            SquashFs::mount(MemBlockDev::new("sqbad2", bad_used)).err(),
            Some(FsError::Invalid)
        );

        // Mismatched block_log.
        let mut bad_log = build_test_squashfs_image();
        bad_log[22..24].copy_from_slice(&13u16.to_le_bytes());
        assert_eq!(
            SquashFs::mount(MemBlockDev::new("sqbad3", bad_log)).err(),
            Some(FsError::Invalid)
        );

        // Invalid compression ID (0) -> Invalid; valid unsupported ID (4 = XZ) -> NotSupported.
        let mut bad_comp = build_test_squashfs_image();
        bad_comp[20..22].copy_from_slice(&0u16.to_le_bytes());
        assert_eq!(
            SquashFs::mount(MemBlockDev::new("sqbad4", bad_comp)).err(),
            Some(FsError::Invalid)
        );
        let mut unsup_comp = build_test_squashfs_image();
        unsup_comp[20..22].copy_from_slice(&4u16.to_le_bytes());
        assert_eq!(
            SquashFs::mount(MemBlockDev::new("sqbad5", unsup_comp)).err(),
            Some(FsError::NotSupported)
        );
    }

    #[test]
    fn squashfs_mmap_shared_read_only_and_drop_retires_cache() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let img = build_test_squashfs_image();
        let dev = MemBlockDev::new("sqmmap0", img);
        let fs = SquashFs::mount(dev).expect("mount squashfs");
        let root = fs.root_inode();
        let hello = fs.lookup(&root, "hello.txt").expect("lookup hello.txt");
        let sub = fs.lookup(&root, "sub").expect("lookup sub");

        // Regular files support read-only MAP_SHARED (required by libxkbcommon / GLib),
        // while writable MAP_SHARED and upgrades are rejected with ReadOnly.
        assert_eq!(hello.try_mmap_shared_attach(false), Ok(()));
        assert_eq!(hello.try_mmap_shared_attach(true), Err(FsError::ReadOnly));
        assert_eq!(
            hello.try_mmap_shared_upgrade_writable(),
            Err(FsError::ReadOnly)
        );
        // Directories cannot be shared-mapped.
        assert_eq!(sub.try_mmap_shared_attach(false), Err(FsError::IsDir));
        assert_eq!(sub.mmap_get_page(0).err(), Some(FsError::IsDir));

        // mmap_get_page enters the Page Cache path (never FsError::NotSupported),
        // keys the cache by mount-unique `inode_ref` under the disjoint `(3 << 62)`
        // SquashFS namespace, populates exact page contents, and retires on Drop.
        let page = hello.mmap_get_page(0).expect("mmap_get_page page 0");
        assert_eq!(page.inode_id >> 62, 3);
        assert_eq!(page.index, 0);
        let cid = {
            let cached = fs.cached_inodes.lock();
            assert_eq!(cached.len(), 1);
            let (&iref, &cid) = cached.iter().next().expect("recorded squashfs cache_id");
            let hello_sq = hello.as_any().downcast_ref::<SquashFsInode>().unwrap();
            assert_eq!(iref, hello_sq.inode_ref);
            assert_eq!(cid >> 62, 3);
            assert_eq!(page.inode_id, cid);
            cid
        };
        assert!(mm::PAGE_CACHE.contains_page(cid, 0));
        drop(page);
        drop(hello);
        drop(sub);
        drop(root);
        drop(fs);
        assert!(!mm::PAGE_CACHE.contains_page(cid, 0));
    }

    #[test]
    fn squashfs_mmap_get_page_isolates_colliding_inode_numbers_by_inode_ref() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        const BLOCK_SIZE: u32 = 4096;
        const COLLIDING_INO: u32 = 2;
        const FILE_LEN: usize = 5000;

        let mut img = vec![0u8; SQUASHFS_SUPER_LEN];

        // File A (`/secret.bin`): 5000 bytes (4096B compressed block 0 + 904B compressed block 1).
        let mut secret_bytes = vec![0u8; FILE_LEN];
        for (i, b) in secret_bytes.iter_mut().enumerate() {
            *b = ((i * 5 + 0xA5) & 0xff) as u8;
        }
        let secret_b0_z = zlib_compress_stored(&secret_bytes[..4096]);
        let secret_b1_z = zlib_compress_stored(&secret_bytes[4096..]);
        let secret_blocks_start = img.len() as u32;
        img.extend_from_slice(&secret_b0_z);
        img.extend_from_slice(&secret_b1_z);

        // File B (`/public.bin`): 5000 bytes with completely distinct contents.
        let mut public_bytes = vec![0u8; FILE_LEN];
        for (i, b) in public_bytes.iter_mut().enumerate() {
            *b = ((i * 11 + 0x3C) & 0xff) as u8;
        }
        let public_b0_z = zlib_compress_stored(&public_bytes[..4096]);
        let public_b1_z = zlib_compress_stored(&public_bytes[4096..]);
        let public_blocks_start = img.len() as u32;
        img.extend_from_slice(&public_b0_z);
        img.extend_from_slice(&public_b1_z);

        let push_hdr = |v: &mut Vec<u8>, ty: u16, perm: u16, uid_i: u16, gid_i: u16, ino: u32| {
            v.extend_from_slice(&ty.to_le_bytes());
            v.extend_from_slice(&perm.to_le_bytes());
            v.extend_from_slice(&uid_i.to_le_bytes());
            v.extend_from_slice(&gid_i.to_le_bytes());
            v.extend_from_slice(&1_700_000_000u32.to_le_bytes());
            v.extend_from_slice(&ino.to_le_bytes());
        };

        // Place `/secret.bin` in inode metadata block 0 and `/public.bin` + `/` in
        // inode metadata block 1 so their 48-bit `inode_ref`s differ in `(blk_rel << 16) | off`
        // while BOTH regular files carry the exact same on-disk `hdr.inode_number = 2`.
        let mut inode_blk0 = Vec::new();
        let secret_off = inode_blk0.len() as u16;
        push_hdr(
            &mut inode_blk0,
            SQUASHFS_REG_TYPE,
            0o400,
            0,
            0,
            COLLIDING_INO,
        );
        inode_blk0.extend_from_slice(&secret_blocks_start.to_le_bytes());
        inode_blk0.extend_from_slice(&SQUASHFS_INVALID_FRAG.to_le_bytes());
        inode_blk0.extend_from_slice(&0u32.to_le_bytes());
        inode_blk0.extend_from_slice(&(FILE_LEN as u32).to_le_bytes());
        inode_blk0.extend_from_slice(&(secret_b0_z.len() as u32).to_le_bytes());
        inode_blk0.extend_from_slice(&(secret_b1_z.len() as u32).to_le_bytes());

        let mut inode_blk1 = Vec::new();
        let public_off = inode_blk1.len() as u16;
        push_hdr(
            &mut inode_blk1,
            SQUASHFS_REG_TYPE,
            0o644,
            1,
            1,
            COLLIDING_INO,
        );
        inode_blk1.extend_from_slice(&public_blocks_start.to_le_bytes());
        inode_blk1.extend_from_slice(&SQUASHFS_INVALID_FRAG.to_le_bytes());
        inode_blk1.extend_from_slice(&0u32.to_le_bytes());
        inode_blk1.extend_from_slice(&(FILE_LEN as u32).to_le_bytes());
        inode_blk1.extend_from_slice(&(public_b0_z.len() as u32).to_le_bytes());
        inode_blk1.extend_from_slice(&(public_b1_z.len() as u32).to_le_bytes());

        let inode_table_start = emit_meta_block(&mut img, &inode_blk0, true);
        let inode_blk1_rel = (img.len() as u64 - inode_table_start) as u32;

        // Root directory contains:
        // - `secret.bin` -> `(blk 0, secret_off)`, ino = 2
        // - `public.bin` -> `(inode_blk1_rel, public_off)`, ino = 2
        // - `public_link.bin` -> `(inode_blk1_rel, public_off)`, ino = 2 (true hard link)
        let mut dir_stream = Vec::new();
        // Header group 0: `secret.bin` in metadata block 0
        dir_stream.extend_from_slice(&0u32.to_le_bytes()); // count - 1 = 0 (1 entry)
        dir_stream.extend_from_slice(&0u32.to_le_bytes()); // inode_block = 0
        dir_stream.extend_from_slice(&COLLIDING_INO.to_le_bytes());
        dir_stream.extend_from_slice(&secret_off.to_le_bytes());
        dir_stream.extend_from_slice(&0i16.to_le_bytes());
        dir_stream.extend_from_slice(&SQUASHFS_REG_TYPE.to_le_bytes());
        dir_stream.extend_from_slice(&((b"secret.bin".len() - 1) as u16).to_le_bytes());
        dir_stream.extend_from_slice(b"secret.bin");

        // Header group 1: `public.bin` and `public_link.bin` in metadata block 1
        dir_stream.extend_from_slice(&1u32.to_le_bytes()); // count - 1 = 1 (2 entries)
        dir_stream.extend_from_slice(&inode_blk1_rel.to_le_bytes());
        dir_stream.extend_from_slice(&COLLIDING_INO.to_le_bytes());
        dir_stream.extend_from_slice(&public_off.to_le_bytes());
        dir_stream.extend_from_slice(&0i16.to_le_bytes());
        dir_stream.extend_from_slice(&SQUASHFS_REG_TYPE.to_le_bytes());
        dir_stream.extend_from_slice(&((b"public.bin".len() - 1) as u16).to_le_bytes());
        dir_stream.extend_from_slice(b"public.bin");

        dir_stream.extend_from_slice(&public_off.to_le_bytes());
        dir_stream.extend_from_slice(&0i16.to_le_bytes());
        dir_stream.extend_from_slice(&SQUASHFS_REG_TYPE.to_le_bytes());
        dir_stream.extend_from_slice(&((b"public_link.bin".len() - 1) as u16).to_le_bytes());
        dir_stream.extend_from_slice(b"public_link.bin");

        let root_dir_bytes = dir_stream.len() as u16;
        let root_off = inode_blk1.len() as u16;
        push_hdr(&mut inode_blk1, SQUASHFS_DIR_TYPE, 0o755, 0, 0, 1);
        inode_blk1.extend_from_slice(&0u32.to_le_bytes()); // start_block = 0
        inode_blk1.extend_from_slice(&2u32.to_le_bytes()); // nlink
        inode_blk1.extend_from_slice(&(root_dir_bytes + 3).to_le_bytes());
        inode_blk1.extend_from_slice(&0u16.to_le_bytes()); // dir offset = 0
        inode_blk1.extend_from_slice(&1u32.to_le_bytes()); // parent_inode = 1

        let emitted_blk1_off = emit_meta_block(&mut img, &inode_blk1, false);
        assert_eq!(
            emitted_blk1_off - inode_table_start,
            u64::from(inode_blk1_rel)
        );
        let directory_table_start = emit_meta_block(&mut img, &dir_stream, false);

        let mut id_meta = Vec::new();
        id_meta.extend_from_slice(&0u32.to_le_bytes());
        id_meta.extend_from_slice(&1000u32.to_le_bytes());
        let id_meta_off = emit_meta_block(&mut img, &id_meta, false);
        let id_table_start = img.len() as u64;
        img.extend_from_slice(&id_meta_off.to_le_bytes());

        let bytes_used = img.len() as u64;
        let root_inode_ref = (u64::from(inode_blk1_rel) << 16) | u64::from(root_off);

        let sb = &mut img[..SQUASHFS_SUPER_LEN];
        sb[0..4].copy_from_slice(&SQUASHFS_MAGIC.to_le_bytes());
        sb[4..8].copy_from_slice(&3u32.to_le_bytes()); // inodes >= COLLIDING_INO
        sb[8..12].copy_from_slice(&1_700_000_000u32.to_le_bytes());
        sb[12..16].copy_from_slice(&BLOCK_SIZE.to_le_bytes());
        sb[16..20].copy_from_slice(&0u32.to_le_bytes()); // fragments
        sb[20..22].copy_from_slice(&SQUASHFS_COMP_GZIP.to_le_bytes());
        sb[22..24].copy_from_slice(&(BLOCK_SIZE.trailing_zeros() as u16).to_le_bytes());
        sb[24..26].copy_from_slice(&0u16.to_le_bytes());
        sb[26..28].copy_from_slice(&2u16.to_le_bytes()); // no_ids
        sb[28..30].copy_from_slice(&SQUASHFS_MAJOR.to_le_bytes());
        sb[30..32].copy_from_slice(&SQUASHFS_MINOR.to_le_bytes());
        sb[32..40].copy_from_slice(&root_inode_ref.to_le_bytes());
        sb[40..48].copy_from_slice(&bytes_used.to_le_bytes());
        sb[48..56].copy_from_slice(&id_table_start.to_le_bytes());
        sb[56..64].copy_from_slice(&SQUASHFS_INVALID_BLK.to_le_bytes());
        sb[64..72].copy_from_slice(&inode_table_start.to_le_bytes());
        sb[72..80].copy_from_slice(&directory_table_start.to_le_bytes());
        sb[80..88].copy_from_slice(&SQUASHFS_INVALID_BLK.to_le_bytes());
        sb[88..96].copy_from_slice(&SQUASHFS_INVALID_BLK.to_le_bytes());

        let fs = SquashFs::mount(MemBlockDev::new("sqcollide892", img))
            .expect("mount colliding-ino squashfs");
        let root = fs.root_inode();
        let secret = fs.lookup(&root, "secret.bin").expect("lookup secret.bin");
        let public = fs.lookup(&root, "public.bin").expect("lookup public.bin");
        let public_link = fs
            .lookup(&root, "public_link.bin")
            .expect("lookup public_link.bin");

        // Both distinct files carry the exact same on-disk inode number.
        assert_eq!(secret.ino(), u64::from(COLLIDING_INO));
        assert_eq!(public.ino(), u64::from(COLLIDING_INO));
        assert_eq!(secret.stat().unwrap().ino, public.stat().unwrap().ino);
        assert_eq!(secret.stat().unwrap().mode.perm, 0o400);
        assert_eq!(public.stat().unwrap().mode.perm, 0o644);

        // 1. Populate page 0 on `public` first (attacker-controlled cache-poison attempt),
        //    then fault page 0 on `secret`: `secret` MUST get its own distinct page & bytes.
        let pub_p0 = public.mmap_get_page(0).expect("public page 0");
        let sec_p0 = secret.mmap_get_page(0).expect("secret page 0");
        assert_eq!(pub_p0.inode_id >> 62, 3);
        assert_eq!(sec_p0.inode_id >> 62, 3);
        assert_ne!(pub_p0.inode_id, sec_p0.inode_id);
        assert_ne!(pub_p0.pfn(), sec_p0.pfn());
        assert!(!Arc::ptr_eq(&pub_p0, &sec_p0));

        let mut frame_buf = [0u8; mm::PAGE_SIZE];
        assert!(read_hosted_squashfs_frame(pub_p0.pfn(), &mut frame_buf));
        assert_eq!(&frame_buf[..], &public_bytes[..4096]);
        assert!(read_hosted_squashfs_frame(sec_p0.pfn(), &mut frame_buf));
        assert_eq!(&frame_buf[..], &secret_bytes[..4096]);

        // 2. Populate page 1 on `secret` first (privileged-read confidentiality test),
        //    then fault page 1 on `public`: `public` MUST NOT receive `secret`'s frame/bytes.
        let sec_p1 = secret.mmap_get_page(1).expect("secret page 1");
        let pub_p1 = public.mmap_get_page(1).expect("public page 1");
        assert_ne!(sec_p1.inode_id, pub_p1.inode_id);
        assert_ne!(sec_p1.pfn(), pub_p1.pfn());

        let tail_len = FILE_LEN - 4096;
        assert!(read_hosted_squashfs_frame(sec_p1.pfn(), &mut frame_buf));
        assert_eq!(&frame_buf[..tail_len], &secret_bytes[4096..]);
        assert!(frame_buf[tail_len..].iter().all(|&b| b == 0));

        assert!(read_hosted_squashfs_frame(pub_p1.pfn(), &mut frame_buf));
        assert_eq!(&frame_buf[..tail_len], &public_bytes[4096..]);
        assert!(frame_buf[tail_len..].iter().all(|&b| b == 0));

        // 3. True hard links / re-lookups sharing the exact `inode_ref` still hit the
        //    same `PAGE_CACHE` entry rather than duplicating frames.
        let link_p0 = public_link
            .mmap_get_page(0)
            .expect("hardlink page 0 cache hit");
        assert_eq!(link_p0.inode_id, pub_p0.inode_id);
        assert!(Arc::ptr_eq(&link_p0, &pub_p0));

        // 4. Exported file handles for colliding `ino` values mint distinct generations
        //    so `public`'s handle generation cannot reconstruct `secret`.
        let retirement = crate::topology::Retirement::<crate::path::Mount>::try_new(HeapClass::Vfs)
            .expect("retirement");
        let mount =
            crate::path::Mount::try_new(fs.clone() as Arc<dyn FileSystem>, None, &retirement)
                .expect("mount");
        let pub_tok = fs.encode_file_handle(&public).unwrap().unwrap();
        let sec_tok = fs.encode_file_handle(&secret).unwrap().unwrap();
        let root_tok = fs.encode_file_handle(&root).unwrap().unwrap();
        let gen_pub = crate::manager::register_exported_file_handle(
            fs.fs_id(),
            public.ino(),
            Arc::clone(&public),
            Some(pub_tok),
            Arc::clone(&mount),
            Some(Arc::clone(&root)),
            Some(root_tok.clone()),
        )
        .expect("register public handle");
        let gen_sec = crate::manager::register_exported_file_handle(
            fs.fs_id(),
            secret.ino(),
            Arc::clone(&secret),
            Some(sec_tok),
            Arc::clone(&mount),
            Some(Arc::clone(&root)),
            Some(root_tok),
        )
        .expect("register secret handle");
        assert_ne!(
            gen_pub, gen_sec,
            "colliding ino at different inode_ref must not reuse handle_gen"
        );
        assert!(
            crate::manager::lookup_exported_file_handle(fs.fs_id(), public.ino(), gen_pub)
                .is_none(),
            "stale public handle_gen must not resolve to secret"
        );
        crate::manager::evict_exported_file_handle_unlinked(fs.fs_id(), secret.ino());

        let pub_cid = pub_p0.inode_id;
        let sec_cid = sec_p0.inode_id;
        drop(link_p0);
        drop(pub_p1);
        drop(sec_p1);
        drop(sec_p0);
        drop(pub_p0);
        drop(public_link);
        drop(public);
        drop(secret);
        drop(root);
        drop(mount);
        drop(retirement);
        drop(fs);

        assert!(!mm::PAGE_CACHE.contains_page(pub_cid, 0));
        assert!(!mm::PAGE_CACHE.contains_page(pub_cid, 1));
        assert!(!mm::PAGE_CACHE.contains_page(sec_cid, 0));
        assert!(!mm::PAGE_CACHE.contains_page(sec_cid, 1));
    }

    #[cfg(feature = "host_harness")]
    struct ScaleRestore(usize);
    #[cfg(feature = "host_harness")]
    impl Drop for ScaleRestore {
        fn drop(&mut self) {
            mm::heap_admission::set_scale_for_host_test(self.0);
        }
    }

    #[cfg(feature = "host_harness")]
    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test for #466 vfs-otherfs-15)
    fn squashfs_large_block_reads_succeed_under_1mib_vfs_class_budget() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let prev_scale = mm::admission_scale();
        let _restore = ScaleRestore(prev_scale);
        // Scale 2 => HeapClass::Vfs capacity = 2 * 512 KiB = 1 MiB.
        mm::heap_admission::set_scale_for_host_test(2);
        assert_eq!(
            mm::heap_class_snapshot(HeapClass::Vfs).capacity_bytes,
            1024 * 1024
        );

        // Build a valid SquashFS v4.0 image with 256 KiB blocks and 20 distinct
        // ZLIB-compressed blocks (5 MiB total), plus a small 16 KiB-block image
        // to test cache budget cap and shrinker reclamation.
        const BLOCK_SIZE: usize = 256 * 1024;
        const BLOCK_LOG: u16 = 18;
        const NUM_BLOCKS: usize = 20;

        let mut img = vec![0u8; SQUASHFS_SUPER_LEN];
        let blocks_start = img.len() as u64;
        let mut block_sizes = Vec::with_capacity(NUM_BLOCKS);
        for blk_idx in 0..NUM_BLOCKS {
            let pat = (blk_idx as u8).wrapping_mul(11).wrapping_add(0x21);
            let mut plain = vec![pat; BLOCK_SIZE];
            plain[0] = blk_idx as u8;
            plain[BLOCK_SIZE - 1] = !(blk_idx as u8);
            let compressed = zlib_compress_stored(&plain);
            block_sizes.push(compressed.len() as u32);
            img.extend_from_slice(&compressed);
        }

        let mut inode_stream = Vec::new();
        let push_hdr = |v: &mut Vec<u8>, ty: u16, perm: u16, ino: u32| {
            v.extend_from_slice(&ty.to_le_bytes());
            v.extend_from_slice(&perm.to_le_bytes());
            v.extend_from_slice(&0u16.to_le_bytes());
            v.extend_from_slice(&0u16.to_le_bytes());
            v.extend_from_slice(&1_700_000_000u32.to_le_bytes());
            v.extend_from_slice(&ino.to_le_bytes());
        };

        // Inode 2: `/big.bin` (ExtendedFile, 20 * 256 KiB = 5 MiB, no fragment).
        let ino2_off = inode_stream.len() as u16;
        push_hdr(&mut inode_stream, SQUASHFS_LREG_TYPE, 0o444, 2);
        inode_stream.extend_from_slice(&blocks_start.to_le_bytes());
        inode_stream.extend_from_slice(&((NUM_BLOCKS * BLOCK_SIZE) as u64).to_le_bytes());
        inode_stream.extend_from_slice(&0u64.to_le_bytes()); // sparse
        inode_stream.extend_from_slice(&1u32.to_le_bytes()); // nlink
        inode_stream.extend_from_slice(&u32::MAX.to_le_bytes()); // fragment_idx (none)
        inode_stream.extend_from_slice(&0u32.to_le_bytes()); // fragment_off
        inode_stream.extend_from_slice(&u32::MAX.to_le_bytes()); // xattr_idx (none)
        for sz in &block_sizes {
            inode_stream.extend_from_slice(&sz.to_le_bytes());
        }

        // Root directory containing `/big.bin`.
        let mut dir_stream = Vec::new();
        let root_dir_off = dir_stream.len() as u16;
        dir_stream.extend_from_slice(&0u32.to_le_bytes()); // count - 1 = 0 (1 entry)
        dir_stream.extend_from_slice(&0u32.to_le_bytes()); // start_block = 0
        dir_stream.extend_from_slice(&2u32.to_le_bytes()); // ino_base = 2
        dir_stream.extend_from_slice(&ino2_off.to_le_bytes());
        dir_stream.extend_from_slice(&0i16.to_le_bytes());
        dir_stream.extend_from_slice(&SQUASHFS_LREG_TYPE.to_le_bytes());
        dir_stream.extend_from_slice(&6u16.to_le_bytes()); // "big.bin".len() - 1
        dir_stream.extend_from_slice(b"big.bin");
        let root_dir_bytes = (dir_stream.len() - usize::from(root_dir_off)) as u16;

        let root_ino_off = inode_stream.len() as u16;
        push_hdr(&mut inode_stream, SQUASHFS_DIR_TYPE, 0o755, 1);
        inode_stream.extend_from_slice(&0u32.to_le_bytes());
        inode_stream.extend_from_slice(&2u32.to_le_bytes());
        inode_stream.extend_from_slice(&(root_dir_bytes + 3).to_le_bytes());
        inode_stream.extend_from_slice(&root_dir_off.to_le_bytes());
        inode_stream.extend_from_slice(&1u32.to_le_bytes());

        let inode_table_start = emit_meta_block(&mut img, &inode_stream, false);
        let dir_table_start = emit_meta_block(&mut img, &dir_stream, false);
        let id_block_start = emit_meta_block(&mut img, &0u32.to_le_bytes(), false);
        let id_table_start = img.len() as u64;
        img.extend_from_slice(&id_block_start.to_le_bytes());
        let bytes_used = img.len() as u64;
        let padded_len = ((bytes_used as usize + 4095) / 4096) * 4096;
        img.resize(padded_len, 0);

        let sb = &mut img[..SQUASHFS_SUPER_LEN];
        sb[0..4].copy_from_slice(&SQUASHFS_MAGIC.to_le_bytes());
        sb[4..8].copy_from_slice(&2u32.to_le_bytes());
        sb[8..12].copy_from_slice(&1_700_000_000u32.to_le_bytes());
        sb[12..16].copy_from_slice(&(BLOCK_SIZE as u32).to_le_bytes());
        sb[16..20].copy_from_slice(&0u32.to_le_bytes());
        sb[20..22].copy_from_slice(&SQUASHFS_COMP_GZIP.to_le_bytes());
        sb[22..24].copy_from_slice(&BLOCK_LOG.to_le_bytes());
        sb[24..26].copy_from_slice(&0u16.to_le_bytes());
        sb[26..28].copy_from_slice(&1u16.to_le_bytes());
        sb[28..30].copy_from_slice(&SQUASHFS_MAJOR.to_le_bytes());
        sb[30..32].copy_from_slice(&SQUASHFS_MINOR.to_le_bytes());
        sb[32..40].copy_from_slice(&u64::from(root_ino_off).to_le_bytes());
        sb[40..48].copy_from_slice(&bytes_used.to_le_bytes());
        sb[48..56].copy_from_slice(&id_table_start.to_le_bytes());
        sb[56..64].copy_from_slice(&SQUASHFS_INVALID_BLK.to_le_bytes());
        sb[64..72].copy_from_slice(&inode_table_start.to_le_bytes());
        sb[72..80].copy_from_slice(&dir_table_start.to_le_bytes());
        sb[80..88].copy_from_slice(&SQUASHFS_INVALID_BLK.to_le_bytes());
        sb[88..96].copy_from_slice(&SQUASHFS_INVALID_BLK.to_le_bytes());

        let fs = SquashFs::mount(MemBlockDev::new("sqbig256k", img)).expect("mount 256K squashfs");
        let root = fs.root_inode();
        let big = fs.lookup(&root, "big.bin").expect("lookup big.bin");

        // Read all 20 distinct 256 KiB blocks under a 1 MiB HeapClass::Vfs budget:
        // every read must succeed and verify exact contents without exhausting Vfs!
        let mut buf = vec![0u8; 64];
        for blk_idx in 0..NUM_BLOCKS {
            let pat = (blk_idx as u8).wrapping_mul(11).wrapping_add(0x21);
            let base = (blk_idx * BLOCK_SIZE) as u64;
            let n1 = big
                .read_at(base, &mut buf)
                .expect("256 KiB block head read must succeed under 1 MiB Vfs budget");
            assert_eq!(n1, buf.len());
            assert_eq!(buf[0], blk_idx as u8);
            assert_eq!(buf[1], pat);
            let n2 = big
                .read_at(base + (BLOCK_SIZE as u64) - 1, &mut buf[..1])
                .expect("256 KiB block tail read must succeed");
            assert_eq!(n2, 1);
            assert_eq!(buf[0], !(blk_idx as u8));
        }

        // Blocks larger than 1/8 of Vfs (128 KiB) must not remain pinned in data_cache.
        assert_eq!(fs.caches.data_cache.lock().cached_bytes(), 0);
        drop(big);
        drop(root);
        drop(fs);

        // Also verify small-block caching respects the 1/8 budget AND global shrinker
        // reclaims cached blocks cleanly.
        let small_fs = SquashFs::mount(MemBlockDev::new(
            "sqsmall_shrink",
            build_test_squashfs_image(),
        ))
        .expect("mount small squashfs");
        let sroot = small_fs.root_inode();
        let hello = small_fs.lookup(&sroot, "hello.txt").expect("lookup hello");
        let mut tmp = [0u8; 16];
        assert_eq!(hello.read_at(0, &mut tmp).expect("read hello"), 16);
        assert!(
            small_fs.caches.data_cache.lock().cached_bytes() > 0,
            "4 KiB block fits inside 1/8 Vfs budget and should be cached"
        );
        assert!(
            small_fs.caches.data_cache.lock().cached_bytes() <= DataBlockCache::max_cached_bytes(),
            "cached bytes must never exceed 1/8 of HeapClass::Vfs"
        );
        assert!(shrink_squashfs_caches(usize::MAX) >= 1);
        assert_eq!(small_fs.caches.data_cache.lock().cached_bytes(), 0);
        drop(hello);
        drop(sroot);
        drop(small_fs);
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn squashfs_dir_view_and_handle_admission_and_independent_opens_linear() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let img = directory_image(128, 0);
        let fs = SquashFs::mount(MemBlockDev::new("sqadmit", img)).expect("mount squashfs");
        let root = fs.root_inode();
        let inode_bytes = arc_charge_bytes::<SquashFsInode>().expect("inode arc charge bytes");
        let handle_bytes =
            arc_charge_bytes::<SquashFsExportHandle>().expect("handle arc charge bytes");

        // 1. Directory `open()`, `open_dir_scan()`, and `encode_file_handle()` all
        //    charge `HeapClass::Vfs` and restore exact usage on drop.
        let before = mm::heap_admission::class_snapshot(HeapClass::Vfs).committed_bytes;
        let scan = root.open_dir_scan(&root).expect("open_dir_scan");
        assert_eq!(
            mm::heap_admission::class_snapshot(HeapClass::Vfs).committed_bytes,
            before + inode_bytes
        );
        let prepared = PreparedFileHandle::try_new()
            .expect("prepare open")
            .bind_filesystem(fs.clone());
        let after_prep = mm::heap_admission::class_snapshot(HeapClass::Vfs).committed_bytes;
        let fd = root
            .clone()
            .open(
                OpenFlags(OpenFlags::O_RDONLY | OpenFlags::O_DIRECTORY),
                prepared,
            )
            .expect("open directory");
        assert_eq!(
            mm::heap_admission::class_snapshot(HeapClass::Vfs).committed_bytes,
            after_prep + inode_bytes
        );
        let tok = fs
            .encode_file_handle(&root)
            .expect("encode")
            .expect("handle token");
        assert_eq!(
            mm::heap_admission::class_snapshot(HeapClass::Vfs).committed_bytes,
            after_prep + inode_bytes + handle_bytes
        );
        // Cross-mount token decode must cleanly reject with Ok(None).
        let other_fs = SquashFs::mount(MemBlockDev::new("sqother", directory_image(0, 0)))
            .expect("mount empty squashfs");
        assert!(other_fs
            .decode_file_handle(root.ino(), tok.payload.as_ref())
            .expect("cross-mount decode")
            .is_none());
        // Empty directory getdents64 yields `.` and `..` then EOF.
        let mut empty_buf = [core::mem::MaybeUninit::new(0u8); 128];
        let empty_root = other_fs.root_inode();
        let (ebytes, enext) = empty_root
            .readdir_dirent64_batch(0, &mut empty_buf)
            .expect("empty getdents64 supported")
            .expect("empty getdents64");
        assert!(ebytes > 0 && enext == 2);
        assert_eq!(
            empty_root
                .readdir_dirent64_batch(enext, &mut empty_buf)
                .expect("empty eof supported")
                .expect("empty eof"),
            (0, 2)
        );
        drop(empty_root);
        drop(other_fs);
        drop(tok);
        drop(fd);
        drop(scan);
        assert_eq!(
            mm::heap_admission::class_snapshot(HeapClass::Vfs).committed_bytes,
            before
        );

        // 2. Exhausting `HeapClass::Vfs` (after draining reclaimable caches) fails
        //    `open()` and `open_dir_scan()` cleanly with `FsError::NoMem` without
        //    leaking any accounting.
        let _ = shrink_squashfs_caches(usize::MAX);
        let mut pins: Vec<HeapCharge> = Vec::new();
        loop {
            let snap = mm::heap_admission::class_snapshot(HeapClass::Vfs);
            let rem = snap
                .capacity_bytes
                .saturating_sub(snap.committed_bytes + snap.reserved_bytes);
            if rem == 0 {
                // Trigger any remaining shrinker callbacks once more; if they
                // freed nothing we are truly at the hard class limit.
                match try_reserve_heap(HeapClass::Vfs, 1) {
                    Ok(r) => pins.push(r.commit().expect("commit 1b")),
                    Err(_) => break,
                }
            } else if let Ok(r) = try_reserve_heap(HeapClass::Vfs, rem) {
                pins.push(r.commit().expect("commit rem"));
            } else {
                break;
            }
        }
        assert!(matches!(root.open_dir_scan(&root), Err(FsError::NoMem)));
        pins.clear();
        let before_open_fail = mm::heap_admission::class_snapshot(HeapClass::Vfs).committed_bytes;

        let prep_before_pin = PreparedFileHandle::try_new()
            .expect("prep before pin")
            .bind_filesystem(fs.clone());
        loop {
            let snap = mm::heap_admission::class_snapshot(HeapClass::Vfs);
            let rem = snap
                .capacity_bytes
                .saturating_sub(snap.committed_bytes + snap.reserved_bytes);
            if rem == 0 {
                match try_reserve_heap(HeapClass::Vfs, 1) {
                    Ok(r) => pins.push(r.commit().expect("commit 1b 2")),
                    Err(_) => break,
                }
            } else if let Ok(r) = try_reserve_heap(HeapClass::Vfs, rem) {
                pins.push(r.commit().expect("commit rem 2"));
            } else {
                break;
            }
        }
        assert!(matches!(
            root.clone().open(
                OpenFlags(OpenFlags::O_RDONLY | OpenFlags::O_DIRECTORY),
                prep_before_pin,
            ),
            Err(FsError::NoMem)
        ));
        // Failed `open()` dropped `prep_before_pin` cleanly; releasing `pins`
        // restores exact pre-open usage.
        pins.clear();
        assert_eq!(
            mm::heap_admission::class_snapshot(HeapClass::Vfs).committed_bytes,
            before_open_fail,
            "failed open must restore exact pre-open VFS heap usage"
        );

        // 3. Two independent `open()` directory views interleaved across all 128
        //    entries each advance linearly without evicting each other's cursors.
        let fd_a = root
            .clone()
            .open(
                OpenFlags(OpenFlags::O_RDONLY | OpenFlags::O_DIRECTORY),
                PreparedFileHandle::try_new()
                    .expect("prep a")
                    .bind_filesystem(fs.clone()),
            )
            .expect("open a");
        let fd_b = root
            .clone()
            .open(
                OpenFlags(OpenFlags::O_RDONLY | OpenFlags::O_DIRECTORY),
                PreparedFileHandle::try_new()
                    .expect("prep b")
                    .bind_filesystem(fs.clone()),
            )
            .expect("open b");
        let dir_a = fd_a
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("fh a")
            .inode();
        let dir_b = fd_b
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("fh b")
            .inode();
        fs.parsed_records.store(0, Ordering::SeqCst);
        let mut off_a = 0usize;
        let mut off_b = 0usize;
        let mut count_a = 0usize;
        let mut count_b = 0usize;
        loop {
            let step_a = dir_a.readdir(off_a).expect("readdir a");
            let step_b = dir_b.readdir(off_b).expect("readdir b");
            if let Some((next, _)) = step_a {
                off_a = next;
                count_a += 1;
            }
            if let Some((next, _)) = step_b {
                off_b = next;
                count_b += 1;
            }
            if step_a.is_none() && step_b.is_none() {
                break;
            }
        }
        assert_eq!(count_a, 130);
        assert_eq!(count_b, 130);
        // Each open parses each of the 128 real entries exactly once (256 total),
        // rather than quadratic O(N^2) re-scans.
        assert_eq!(fs.parsed_records.load(Ordering::SeqCst), 256);
        drop(dir_a);
        drop(dir_b);
        drop(fd_a);
        drop(fd_b);

        // 4. Registering a reconstructible SquashFS export handle in the VFS
        //    handle registry must NOT retain a redundant `Weak<dyn Inode>` shell
        //    past strong-reference release, must still reconstruct on lookup,
        //    and must release its token charge cleanly on eviction.
        let child = fs.lookup(&root, &dir_name(2)).expect("lookup dir 2");
        let child_ino = child.ino();
        let child_tok = fs
            .encode_file_handle(&child)
            .expect("encode child")
            .expect("child token");
        let parent_tok = fs
            .encode_file_handle(&root)
            .expect("encode root")
            .expect("root token");
        let retirement = crate::topology::Retirement::<crate::path::Mount>::try_new(HeapClass::Vfs)
            .expect("retirement");
        let mount =
            crate::path::Mount::try_new(fs.clone() as Arc<dyn FileSystem>, None, &retirement)
                .expect("mount");
        let before_reg = mm::heap_admission::class_snapshot(HeapClass::Vfs).committed_bytes;
        let handle_gen = crate::manager::register_exported_file_handle(
            fs.fs_id(),
            child_ino,
            Arc::clone(&child),
            Some(child_tok),
            Arc::clone(&mount),
            Some(Arc::clone(&root)),
            Some(parent_tok),
        )
        .expect("register exported handle");
        // No Weak<dyn Inode> shell should have been retained for token-backed SquashFS!
        assert_eq!(
            Arc::weak_count(&child),
            0,
            "token-backed SquashFS export must not pin a Weak<dyn Inode> shell"
        );
        // Dropping the strong child immediately frees both its allocation and its
        // HeapClass::Vfs inode charge while leaving the registered token (and its
        // shared DirParent) reconstructible until eviction.
        let before_drop_child = mm::heap_admission::class_snapshot(HeapClass::Vfs).committed_bytes;
        drop(child);
        assert_eq!(
            mm::heap_admission::class_snapshot(HeapClass::Vfs).committed_bytes,
            before_drop_child - inode_bytes
        );
        let (reloaded, _, reloaded_parent) =
            crate::manager::lookup_exported_file_handle(fs.fs_id(), child_ino, handle_gen)
                .expect("reconstruct SquashFS handle after strong drop");
        assert_eq!(reloaded.ino(), child_ino);
        assert_eq!(reloaded_parent.expect("reloaded parent").ino(), root.ino());
        drop(reloaded);
        crate::manager::evict_exported_file_handle_unlinked(fs.fs_id(), child_ino);
        assert!(
            crate::manager::lookup_exported_file_handle(fs.fs_id(), child_ino, handle_gen)
                .is_none()
        );
        assert!(
            mm::heap_admission::class_snapshot(HeapClass::Vfs).committed_bytes <= before_reg,
            "evicting exported SquashFS handle must release token and registry charges"
        );
    }
}
