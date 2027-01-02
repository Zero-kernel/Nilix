//! Ext4 extent-tree support (`EXT4_FEATURE_INCOMPAT_EXTENTS` / `EXT4_EXTENTS_FL`).
//!
//! Implements spec-compliant on-disk extent tree decoding, validation, multi-level
//! lookup, mount-time ownership verification, ordered-data write allocation with
//! contiguous coalescing and tree grow/split (depths 0..=5), unwritten-extent
//! conversion, and full block + metadata reclamation on truncate and unlink.

use super::*;

pub(super) const EXT4_EXT_MAGIC: u16 = 0xF30A;
pub(super) const EXT4_EXT_MAX_DEPTH: u16 = 5;
pub(super) const EXT4_EXT_MAX_WRITTEN_LEN: u16 = 32_768;
pub(super) const EXT4_EXT_ROOT_MAX_ENTRIES: u16 = 4;
const EXT4_EXT_HEADER_SIZE: usize = 12;
const EXT4_EXT_ENTRY_SIZE: usize = 12;
/// Bound the data we might need to initialize in place if the leaf is full.
const PREALLOC_RUN_BLOCKS: u16 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Ext4ExtentHeader {
    pub magic: u16,
    pub entries: u16,
    pub max: u16,
    pub depth: u16,
    pub generation: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Ext4ExtentIdx {
    pub logical: u32,
    pub leaf_lo: u32,
    pub leaf_hi: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Ext4Extent {
    pub logical: u32,
    pub raw_len: u16,
    pub start_hi: u16,
    pub start_lo: u32,
}

impl Ext4Extent {
    #[inline]
    pub fn is_unwritten(self) -> bool {
        self.raw_len > EXT4_EXT_MAX_WRITTEN_LEN
    }

    #[inline]
    pub fn len(self) -> u16 {
        if self.is_unwritten() {
            self.raw_len - EXT4_EXT_MAX_WRITTEN_LEN
        } else {
            self.raw_len
        }
    }

    #[inline]
    pub fn physical(self) -> Result<u32, FsError> {
        if self.start_hi != 0 {
            return Err(FsError::NotSupported);
        }
        if self.start_lo == 0 {
            return Err(FsError::Invalid);
        }
        Ok(self.start_lo)
    }

    #[inline]
    pub fn logical_end(self) -> Result<u64, FsError> {
        u64::from(self.logical)
            .checked_add(u64::from(self.len()))
            .ok_or(FsError::Invalid)
    }

    #[inline]
    pub fn written(logical: u32, len: u16, physical: u32) -> Self {
        Self {
            logical,
            raw_len: len,
            start_hi: 0,
            start_lo: physical,
        }
    }

    #[inline]
    pub fn unwritten(logical: u32, len: u16, physical: u32) -> Result<Self, FsError> {
        if len == 0 || len > EXT4_EXT_MAX_WRITTEN_LEN - 1 {
            return Err(FsError::Invalid);
        }
        Ok(Self {
            logical,
            raw_len: len + EXT4_EXT_MAX_WRITTEN_LEN,
            start_hi: 0,
            start_lo: physical,
        })
    }
}

impl Ext4ExtentIdx {
    #[inline]
    pub fn leaf_block(self) -> Result<u32, FsError> {
        if self.leaf_hi != 0 {
            return Err(FsError::NotSupported);
        }
        if self.leaf_lo == 0 {
            return Err(FsError::Invalid);
        }
        Ok(self.leaf_lo)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ExtentLookup {
    Hole,
    Mapped { physical: u32, unwritten: bool },
}

#[inline]
pub(super) fn empty_root_block_words() -> [u32; 15] {
    let mut bytes = [0u8; 60];
    encode_header(
        &mut bytes,
        Ext4ExtentHeader {
            magic: EXT4_EXT_MAGIC,
            entries: 0,
            max: EXT4_EXT_ROOT_MAX_ENTRIES,
            depth: 0,
            generation: 0,
        },
    );
    bytes_to_block_words(&bytes)
}

#[inline]
pub(super) fn is_empty_extent_root(raw: &Ext2InodeRaw) -> bool {
    if raw.flags & EXT4_EXTENTS_FL == 0 {
        return raw.block.iter().all(|&b| b == 0);
    }
    let bytes = root_bytes(raw);
    match decode_header(&bytes) {
        Ok(hdr) => {
            hdr.magic == EXT4_EXT_MAGIC
                && hdr.entries == 0
                && hdr.depth == 0
                && (1..=EXT4_EXT_ROOT_MAX_ENTRIES).contains(&hdr.max)
        }
        Err(_) => false,
    }
}

/// Return the per-filesystem-block increment for `i_blocks` (`blocks_lo`):
/// `1` when `EXT4_HUGE_FILE_FL` is set on the inode, otherwise `block_size / 512`.
#[inline]
pub(super) fn inode_block_units(raw: &Ext2InodeRaw, block_size: u32) -> u32 {
    if (raw.flags & EXT4_HUGE_FILE_FL) != 0 {
        1
    } else {
        block_size / 512
    }
}

/// Validate the structural integrity of a 60-byte inline extent root header
/// during JBD2 intent validation (without physical block bounds).
pub(super) fn validate_extent_root_bytes(root_bytes: &[u8]) -> Result<(), FsError> {
    if root_bytes.len() != 60 {
        return Err(FsError::Invalid);
    }
    let hdr = decode_header(root_bytes)?;
    if hdr.magic != EXT4_EXT_MAGIC
        || hdr.depth > EXT4_EXT_MAX_DEPTH
        || hdr.max == 0
        || hdr.max > EXT4_EXT_ROOT_MAX_ENTRIES
        || hdr.entries > hdr.max
        || (hdr.depth > 0 && hdr.entries == 0)
    {
        return Err(FsError::Invalid);
    }
    Ok(())
}

/// Minimum journal metadata-home capacity required to guarantee full
/// reclamation of an extent-mapped inode down to zero blocks.
pub(super) fn extent_reclaim_min_homes(raw: &Ext2InodeRaw) -> Result<usize, FsError> {
    if (raw.flags & EXT4_EXTENTS_FL) == 0 || raw.blocks_lo == 0 {
        return Ok(0);
    }
    let root = root_bytes(raw);
    validate_extent_root_bytes(&root)?;
    let hdr = decode_header(&root)?;
    Ok(match hdr.depth {
        0 => 4,
        1 | 2 => 5,
        _ => JOURNAL_MAX_METADATA_BLOCKS,
    })
}

#[inline]
pub(super) fn root_bytes(raw: &Ext2InodeRaw) -> [u8; 60] {
    let mut out = [0u8; 60];
    for (i, &word) in raw.block.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

#[inline]
pub(super) fn bytes_to_block_words(bytes: &[u8; 60]) -> [u32; 15] {
    let mut words = [0u32; 15];
    for (i, slot) in words.iter_mut().enumerate() {
        *slot = u32::from_le_bytes([
            bytes[i * 4],
            bytes[i * 4 + 1],
            bytes[i * 4 + 2],
            bytes[i * 4 + 3],
        ]);
    }
    words
}

#[inline]
pub(super) fn write_root_bytes(raw: &mut Ext2InodeRaw, bytes: &[u8; 60]) {
    raw.block = bytes_to_block_words(bytes);
}

#[inline]
pub(super) fn max_entries_for_len(byte_len: usize) -> u16 {
    if byte_len < EXT4_EXT_HEADER_SIZE {
        return 0;
    }
    ((byte_len - EXT4_EXT_HEADER_SIZE) / EXT4_EXT_ENTRY_SIZE).min(u16::MAX as usize) as u16
}

pub(super) fn decode_header(buf: &[u8]) -> Result<Ext4ExtentHeader, FsError> {
    if buf.len() < EXT4_EXT_HEADER_SIZE {
        return Err(FsError::Invalid);
    }
    Ok(Ext4ExtentHeader {
        magic: u16::from_le_bytes([buf[0], buf[1]]),
        entries: u16::from_le_bytes([buf[2], buf[3]]),
        max: u16::from_le_bytes([buf[4], buf[5]]),
        depth: u16::from_le_bytes([buf[6], buf[7]]),
        generation: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
    })
}

pub(super) fn encode_header(buf: &mut [u8], hdr: Ext4ExtentHeader) {
    buf[0..2].copy_from_slice(&hdr.magic.to_le_bytes());
    buf[2..4].copy_from_slice(&hdr.entries.to_le_bytes());
    buf[4..6].copy_from_slice(&hdr.max.to_le_bytes());
    buf[6..8].copy_from_slice(&hdr.depth.to_le_bytes());
    buf[8..12].copy_from_slice(&hdr.generation.to_le_bytes());
}

pub(super) fn decode_idx(buf: &[u8], index: usize) -> Result<Ext4ExtentIdx, FsError> {
    let off = EXT4_EXT_HEADER_SIZE
        .checked_add(
            index
                .checked_mul(EXT4_EXT_ENTRY_SIZE)
                .ok_or(FsError::Invalid)?,
        )
        .ok_or(FsError::Invalid)?;
    let slice = buf
        .get(off..off + EXT4_EXT_ENTRY_SIZE)
        .ok_or(FsError::Invalid)?;
    Ok(Ext4ExtentIdx {
        logical: u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]),
        leaf_lo: u32::from_le_bytes([slice[4], slice[5], slice[6], slice[7]]),
        leaf_hi: u16::from_le_bytes([slice[8], slice[9]]),
    })
}

pub(super) fn encode_idx(buf: &mut [u8], index: usize, idx: Ext4ExtentIdx) {
    let off = EXT4_EXT_HEADER_SIZE + index * EXT4_EXT_ENTRY_SIZE;
    buf[off..off + 4].copy_from_slice(&idx.logical.to_le_bytes());
    buf[off + 4..off + 8].copy_from_slice(&idx.leaf_lo.to_le_bytes());
    buf[off + 8..off + 10].copy_from_slice(&idx.leaf_hi.to_le_bytes());
    buf[off + 10..off + 12].copy_from_slice(&0u16.to_le_bytes());
}

pub(super) fn decode_extent(buf: &[u8], index: usize) -> Result<Ext4Extent, FsError> {
    let off = EXT4_EXT_HEADER_SIZE
        .checked_add(
            index
                .checked_mul(EXT4_EXT_ENTRY_SIZE)
                .ok_or(FsError::Invalid)?,
        )
        .ok_or(FsError::Invalid)?;
    let slice = buf
        .get(off..off + EXT4_EXT_ENTRY_SIZE)
        .ok_or(FsError::Invalid)?;
    Ok(Ext4Extent {
        logical: u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]),
        raw_len: u16::from_le_bytes([slice[4], slice[5]]),
        start_hi: u16::from_le_bytes([slice[6], slice[7]]),
        start_lo: u32::from_le_bytes([slice[8], slice[9], slice[10], slice[11]]),
    })
}

pub(super) fn encode_extent(buf: &mut [u8], index: usize, ext: Ext4Extent) {
    let off = EXT4_EXT_HEADER_SIZE + index * EXT4_EXT_ENTRY_SIZE;
    buf[off..off + 4].copy_from_slice(&ext.logical.to_le_bytes());
    buf[off + 4..off + 6].copy_from_slice(&ext.raw_len.to_le_bytes());
    buf[off + 6..off + 8].copy_from_slice(&ext.start_hi.to_le_bytes());
    buf[off + 8..off + 12].copy_from_slice(&ext.start_lo.to_le_bytes());
}

/// Validate an extent node header and every entry's ordering/bounds.
pub(super) fn validate_node(
    buf: &[u8],
    expected_depth: Option<u16>,
    blocks_count: u32,
    first_data_block: u32,
) -> Result<Ext4ExtentHeader, FsError> {
    let hdr = decode_header(buf)?;
    let cap = max_entries_for_len(buf.len());
    if hdr.magic != EXT4_EXT_MAGIC
        || hdr.depth > EXT4_EXT_MAX_DEPTH
        || hdr.max == 0
        || hdr.max > cap
        || hdr.entries > hdr.max
        || (hdr.depth > 0 && hdr.entries == 0)
    {
        return Err(FsError::Invalid);
    }
    if let Some(exp) = expected_depth {
        if hdr.depth != exp {
            return Err(FsError::Invalid);
        }
    }
    if hdr.depth == 0 {
        let mut prev_end: u64 = 0;
        let max_logical_end: u64 = u64::from(u32::MAX) + 1;
        for i in 0..usize::from(hdr.entries) {
            let ext = decode_extent(buf, i)?;
            let len = ext.len();
            if len == 0 {
                return Err(FsError::Invalid);
            }
            let phys = ext.physical()?;
            let phys_end = u64::from(phys)
                .checked_add(u64::from(len))
                .ok_or(FsError::Invalid)?;
            if phys < first_data_block || phys_end > u64::from(blocks_count) {
                return Err(FsError::Invalid);
            }
            if i > 0 && u64::from(ext.logical) < prev_end {
                return Err(FsError::Invalid);
            }
            prev_end = ext.logical_end()?;
            if prev_end > max_logical_end {
                return Err(FsError::Invalid);
            }
        }
    } else {
        let mut prev_logical: u32 = 0;
        for i in 0..usize::from(hdr.entries) {
            let idx = decode_idx(buf, i)?;
            let leaf = idx.leaf_block()?;
            if leaf < first_data_block || leaf >= blocks_count {
                return Err(FsError::Invalid);
            }
            if i > 0 && idx.logical <= prev_logical {
                return Err(FsError::Invalid);
            }
            prev_logical = idx.logical;
        }
    }
    Ok(hdr)
}

/// Find the index of the last entry whose logical start <= `target`.
fn search_idx(buf: &[u8], entries: u16, target: u32) -> Result<Option<usize>, FsError> {
    let n = usize::from(entries);
    if n == 0 {
        return Ok(None);
    }
    let first = decode_idx(buf, 0)?;
    if target < first.logical {
        return Ok(None);
    }
    let mut lo = 0usize;
    let mut hi = n;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if decode_idx(buf, mid)?.logical <= target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(Some(lo))
}

/// Find the extent covering `target` (if any) in a validated leaf node.
fn search_leaf(
    buf: &[u8],
    entries: u16,
    target: u32,
) -> Result<Option<(usize, Ext4Extent)>, FsError> {
    let n = usize::from(entries);
    if n == 0 {
        return Ok(None);
    }
    let mut lo = 0usize;
    let mut hi = n;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let ext = decode_extent(buf, mid)?;
        if target < ext.logical {
            hi = mid;
        } else if u64::from(target) >= ext.logical_end()? {
            lo = mid + 1;
        } else {
            return Ok(Some((mid, ext)));
        }
    }
    Ok(None)
}

/// Return the insertion slot index (first entry with `logical >= target`) in a leaf.
fn leaf_insert_pos(buf: &[u8], entries: u16, target: u32) -> Result<usize, FsError> {
    let n = usize::from(entries);
    let mut lo = 0usize;
    let mut hi = n;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if decode_extent(buf, mid)?.logical < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Ok(lo)
}

/// Shift leaf/index entries right by `shift` starting at `pos`.
fn shift_entries_right(buf: &mut [u8], entries: usize, pos: usize, shift: usize) {
    for i in (pos..entries).rev() {
        let src = EXT4_EXT_HEADER_SIZE + i * EXT4_EXT_ENTRY_SIZE;
        let dst = EXT4_EXT_HEADER_SIZE + (i + shift) * EXT4_EXT_ENTRY_SIZE;
        buf.copy_within(src..src + EXT4_EXT_ENTRY_SIZE, dst);
    }
}

/// Shift leaf/index entries left by `shift` starting at `pos + shift`.
fn shift_entries_left(buf: &mut [u8], entries: usize, pos: usize, shift: usize) {
    for i in pos..entries.saturating_sub(shift) {
        let src = EXT4_EXT_HEADER_SIZE + (i + shift) * EXT4_EXT_ENTRY_SIZE;
        let dst = EXT4_EXT_HEADER_SIZE + i * EXT4_EXT_ENTRY_SIZE;
        buf.copy_within(src..src + EXT4_EXT_ENTRY_SIZE, dst);
    }
    let tail_start = EXT4_EXT_HEADER_SIZE + entries.saturating_sub(shift) * EXT4_EXT_ENTRY_SIZE;
    let tail_end = EXT4_EXT_HEADER_SIZE + entries * EXT4_EXT_ENTRY_SIZE;
    buf[tail_start..tail_end].fill(0);
}

/// Coalesce adjacent blocks with matching initialization state. Keep unwritten
/// runs small enough for bounded in-place conversion on a full filesystem.
/// Returns `Ok(true)` if inserted/coalesced, `Ok(false)` if the leaf is full
/// and needs a grow/split first.
fn try_insert_block_in_leaf(
    buf: &mut [u8],
    hdr: &mut Ext4ExtentHeader,
    logical: u32,
    phys: u32,
    unwritten: bool,
) -> Result<bool, FsError> {
    let n = usize::from(hdr.entries);
    let pos = leaf_insert_pos(buf, hdr.entries, logical)?;

    let max_len = if unwritten {
        PREALLOC_RUN_BLOCKS
    } else {
        EXT4_EXT_MAX_WRITTEN_LEN
    };

    // Check right-extension of predecessor (`pos - 1`).
    let can_merge_left = if pos > 0 {
        let left = decode_extent(buf, pos - 1)?;
        left.is_unwritten() == unwritten
            && left.len() < max_len
            && left.logical_end()? == u64::from(logical)
            && u64::from(left.physical()?) + u64::from(left.len()) == u64::from(phys)
    } else {
        false
    };

    // Check left-extension of successor (`pos`).
    let can_merge_right = if pos < n {
        let right = decode_extent(buf, pos)?;
        right.is_unwritten() == unwritten
            && right.len() < max_len
            && u64::from(logical) + 1 == u64::from(right.logical)
            && u64::from(phys) + 1 == u64::from(right.physical()?)
    } else {
        false
    };

    if can_merge_left {
        let mut left = decode_extent(buf, pos - 1)?;
        if can_merge_right {
            let right = decode_extent(buf, pos)?;
            let combined = u32::from(left.len()) + 1 + u32::from(right.len());
            if combined <= u32::from(max_len) {
                left.raw_len += 1 + right.len();
                encode_extent(buf, pos - 1, left);
                shift_entries_left(buf, n, pos, 1);
                hdr.entries -= 1;
                encode_header(buf, *hdr);
                return Ok(true);
            }
        }
        left.raw_len += 1;
        encode_extent(buf, pos - 1, left);
        return Ok(true);
    }

    if can_merge_right {
        let mut right = decode_extent(buf, pos)?;
        right.logical = logical;
        right.start_lo = phys;
        right.raw_len += 1;
        encode_extent(buf, pos, right);
        return Ok(true);
    }

    if hdr.entries >= hdr.max {
        return Ok(false);
    }
    shift_entries_right(buf, n, pos, 1);
    let entry = if unwritten {
        Ext4Extent::unwritten(logical, 1, phys)?
    } else {
        Ext4Extent::written(logical, 1, phys)
    };
    encode_extent(buf, pos, entry);
    hdr.entries += 1;
    encode_header(buf, *hdr);
    Ok(true)
}

/// Isolate one block inside an unwritten extent, splitting into up to
/// three extents. Only a data write converts the middle block to written.
/// Returns `Ok(true)` on success, `Ok(false)` if the leaf lacks spare slots.
fn try_isolate_unwritten_block(
    buf: &mut [u8],
    hdr: &mut Ext4ExtentHeader,
    slot: usize,
    logical: u32,
    keep_unwritten: bool,
) -> Result<bool, FsError> {
    let ext = decode_extent(buf, slot)?;
    if !ext.is_unwritten() {
        return Ok(true);
    }
    let ext_len = ext.len();
    let phys_base = ext.physical()?;
    let rel = logical.checked_sub(ext.logical).ok_or(FsError::Invalid)?;
    if u64::from(rel) >= u64::from(ext_len) {
        return Err(FsError::Invalid);
    }
    let prefix_len = rel as u16;
    let suffix_len = ext_len - prefix_len - 1;
    let pieces = usize::from(prefix_len > 0) + 1 + usize::from(suffix_len > 0);
    let extra = pieces - 1;
    let n = usize::from(hdr.entries);
    if n + extra > usize::from(hdr.max) {
        return Ok(false);
    }

    if extra > 0 {
        shift_entries_right(buf, n, slot + 1, extra);
    }
    let mut write_idx = slot;
    if prefix_len > 0 {
        encode_extent(
            buf,
            write_idx,
            Ext4Extent::unwritten(ext.logical, prefix_len, phys_base)?,
        );
        write_idx += 1;
    }
    let phys = phys_base.checked_add(rel).ok_or(FsError::Invalid)?;
    let middle = if keep_unwritten {
        Ext4Extent::unwritten(logical, 1, phys)?
    } else {
        Ext4Extent::written(logical, 1, phys)
    };
    encode_extent(buf, write_idx, middle);
    write_idx += 1;
    if suffix_len > 0 {
        let suffix_logical = logical.checked_add(1).ok_or(FsError::Invalid)?;
        let suffix_phys = phys.checked_add(1).ok_or(FsError::Invalid)?;
        encode_extent(
            buf,
            write_idx,
            Ext4Extent::unwritten(suffix_logical, suffix_len, suffix_phys)?,
        );
    }
    hdr.entries += extra as u16;
    encode_header(buf, *hdr);
    Ok(true)
}

/// Path entry recording the traversal from root down to leaf.
#[derive(Clone, Copy, Debug)]
struct ExtentPathLevel {
    /// `None` for the inline inode root, `Some(phys_block)` for external blocks.
    block: Option<u32>,
    /// Index chosen at this level (for internal nodes).
    idx_pos: usize,
}

#[derive(Clone, Copy)]
pub(super) struct ExtentWrite<'a> {
    pub(super) cursor: u64,
    pub(super) offset_in_block: usize,
    pub(super) chunk: &'a [u8],
    pub(super) published_size: u64,
    pub(super) preserve_mapped_cache: bool,
    pub(super) expected_dirty_gen: Option<u64>,
}

pub(super) struct ExtentMutateOutcome {
    pub(super) next_block: u64,
    pub(super) post_commit_err: Option<FsError>,
}

/// Lower bound for sequential allocation in an empty tree. A right-edge
/// split leaves half the full leaf behind. Fragmentation may need more.
fn preallocation_leaves(blocks: u64, block_size: usize) -> Result<usize, FsError> {
    let runs = blocks.div_ceil(u64::from(PREALLOC_RUN_BLOCKS));
    if runs <= u64::from(EXT4_EXT_ROOT_MAX_ENTRIES) {
        return Ok(0);
    }
    let slots = u64::from(max_entries_for_len(block_size));
    if slots < 2 {
        return Err(FsError::Invalid);
    }
    let leaves = 1 + runs.saturating_sub(slots).div_ceil(slots / 2);
    if leaves > u64::from(EXT4_EXT_ROOT_MAX_ENTRIES) {
        return Err(FsError::OpNotSupp);
    }
    Ok(leaves as usize)
}

impl Ext2Inode {
    pub(super) fn preallocate_extents(
        &self,
        fs: &Ext2Fs,
        offset: u64,
        end: u64,
        keep_size: bool,
    ) -> Result<(), FsError> {
        let quota = Ext2AllocationQuota::capture_for(fs);
        let mut scratch = Ext2MutationScratch::try_new(fs.block_size)?;
        let _writer = self.write_lock.lock();
        self.flush_dirty_holding_write_lock_with_scratch(fs, &mut scratch, None, None)?;
        let mut raw = self.raw.write();
        if raw.flags & (EXT2_IMMUTABLE_FL | EXT2_APPEND_FL) != 0 {
            return Err(FsError::PermDenied);
        }
        if raw.flags & EXT4_EXTENTS_FL == 0 || raw.flags & EXT2_UNSUPPORTED_WRITE_LAYOUT_FL != 0 {
            return Err(FsError::OpNotSupp);
        }
        let bs = u64::from(fs.block_size);
        let mut logical = offset / bs;
        let limit = end.div_ceil(bs);
        if limit > u64::from(u32::MAX) + 1 {
            return Err(FsError::OpNotSupp);
        }
        if raw.blocks_lo == 0 {
            let blocks = limit - logical;
            let leaves = preallocation_leaves(blocks, fs.block_size as usize)?;
            let _meta = fs.meta_lock.lock();
            let creator_os = fs.superblock.read().creator_os;
            let inode_uid = raw.owner_ids(creator_os).0;
            fs.check_mapping_budget_for(leaves, quota, inode_uid)?;
            fs.check_allocation_budget_with_reserve(
                u32::try_from(blocks + leaves as u64).map_err(|_| FsError::NoSpace)?,
                quota.may_use_reserve,
            )?;
        }
        let ts = ext2_now_timestamp();
        let old_size = self.size.load(Ordering::Acquire);
        // Each allocation is a complete journal transaction. Keep the inode
        // serialized but release the filesystem gate between transactions.
        // On error committed blocks remain valid, without extending EOF.
        while logical < limit {
            if let Some(pid) = kernel_core::current_pid() {
                if kernel_core::process::wait_should_abort(pid)
                    || kernel_core::signal::has_deliverable_signal(pid)
                {
                    return Err(FsError::Interrupted);
                }
            }
            let _meta = fs.meta_lock.lock();
            fs.ensure_io_healthy()?;
            let target = fs.inode_write_target(self.ino)?;
            let mut guard = fs.journal.lock();
            let journal = guard.as_mut().ok_or(FsError::ReadOnly)?;
            let outcome = fs.extent_mutate_block_locked(
                self,
                &mut raw,
                journal,
                target,
                &mut scratch,
                u32::try_from(logical).map_err(|_| FsError::Invalid)?,
                ts,
                None,
                quota,
            )?;
            if let Some(error) = outcome.post_commit_err {
                return Err(error);
            }
            logical = outcome.next_block;
        }
        if !keep_size && end > old_size {
            let _meta = fs.meta_lock.lock();
            fs.ensure_io_healthy()?;
            let target = fs.inode_write_target(self.ino)?;
            let mut guard = fs.journal.lock();
            let journal = guard.as_mut().ok_or(FsError::ReadOnly)?;
            let mut slice = ReclaimSlice::new();
            fs.extent_truncate_locked(
                self,
                &mut raw,
                journal,
                target,
                &mut scratch,
                old_size,
                old_size,
                end,
                ts,
                &mut slice,
            )?;
        }
        Ok(())
    }
}

impl Ext2Fs {
    /// Look up `file_block` in an `EXT4_EXTENTS_FL` inode using optional journal overlay.
    pub(super) fn lookup_extent_virtual(
        &self,
        raw: &Ext2InodeRaw,
        file_block: u32,
        overlay: &[JournalOverlayEntry],
        images: &[u8],
        scratch: &mut Ext2MutationScratch,
    ) -> Result<ExtentLookup, FsError> {
        let first_data = self.superblock.read().first_data_block;
        let root = root_bytes(raw);
        let mut hdr = validate_node(&root, None, self.blocks_count, first_data)?;
        if hdr.depth == 0 {
            return match search_leaf(&root, hdr.entries, file_block)? {
                Some((_, ext)) => {
                    let phys_base = ext.physical()?;
                    let offset = file_block
                        .checked_sub(ext.logical)
                        .ok_or(FsError::Invalid)?;
                    let physical = phys_base.checked_add(offset).ok_or(FsError::Invalid)?;
                    Ok(ExtentLookup::Mapped {
                        physical,
                        unwritten: ext.is_unwritten(),
                    })
                }
                None => Ok(ExtentLookup::Hole),
            };
        }

        let Some(pos) = search_idx(&root, hdr.entries, file_block)? else {
            return Ok(ExtentLookup::Hole);
        };
        let mut next_block = decode_idx(&root, pos)?.leaf_block()?;
        let mut expected_depth = hdr.depth - 1;

        loop {
            self.read_tree_block(overlay, images, next_block, scratch)?;
            hdr = validate_node(
                scratch.block(),
                Some(expected_depth),
                self.blocks_count,
                first_data,
            )?;
            if hdr.depth == 0 {
                return match search_leaf(scratch.block(), hdr.entries, file_block)? {
                    Some((_, ext)) => {
                        let phys_base = ext.physical()?;
                        let offset = file_block
                            .checked_sub(ext.logical)
                            .ok_or(FsError::Invalid)?;
                        let physical = phys_base.checked_add(offset).ok_or(FsError::Invalid)?;
                        Ok(ExtentLookup::Mapped {
                            physical,
                            unwritten: ext.is_unwritten(),
                        })
                    }
                    None => Ok(ExtentLookup::Hole),
                };
            }
            let Some(pos) = search_idx(scratch.block(), hdr.entries, file_block)? else {
                return Ok(ExtentLookup::Hole);
            };
            next_block = decode_idx(scratch.block(), pos)?.leaf_block()?;
            expected_depth -= 1;
        }
    }

    /// Map a logical block for read paths: unwritten extents and holes both return `Ok(None)`.
    pub(super) fn map_extent_block(
        &self,
        raw: &Ext2InodeRaw,
        file_block: u32,
        overlay: &[JournalOverlayEntry],
        images: &[u8],
        scratch: &mut Ext2MutationScratch,
    ) -> Result<Option<u32>, FsError> {
        match self.lookup_extent_virtual(raw, file_block, overlay, images, scratch)? {
            ExtentLookup::Mapped {
                physical,
                unwritten: false,
            } => self.validate_block(physical),
            ExtentLookup::Mapped {
                unwritten: true, ..
            }
            | ExtentLookup::Hole => Ok(None),
        }
    }

    /// Map a journal inode (inode 8) block when the journal uses `EXT4_EXTENTS_FL`,
    /// recording every external extent metadata block in `mapping_blocks`.
    pub(super) fn map_journal_extent_block(
        &self,
        raw: &Ext2InodeRaw,
        file_block: u32,
        scratch: &mut Ext2MutationScratch,
        mapping_blocks: &mut mm::AdmittedVec<u32>,
    ) -> Result<u32, FsError> {
        let first_data = self.superblock.read().first_data_block;
        let root = root_bytes(raw);
        let mut hdr = validate_node(&root, None, self.blocks_count, first_data)?;
        if hdr.depth == 0 {
            let Some((_, ext)) = search_leaf(&root, hdr.entries, file_block)? else {
                return Err(FsError::Invalid);
            };
            if ext.is_unwritten() {
                return Err(FsError::Invalid);
            }
            let phys = ext
                .physical()?
                .checked_add(file_block - ext.logical)
                .ok_or(FsError::Invalid)?;
            return self.validate_block(phys)?.ok_or(FsError::Invalid);
        }

        let Some(pos) = search_idx(&root, hdr.entries, file_block)? else {
            return Err(FsError::Invalid);
        };
        let mut next_block = decode_idx(&root, pos)?.leaf_block()?;
        let mut expected_depth = hdr.depth - 1;

        loop {
            let valid_meta = self.validate_block(next_block)?.ok_or(FsError::Invalid)?;
            self.record_journal_mapping_block(valid_meta, mapping_blocks)?;
            self.read_physical_block(valid_meta, scratch.block_mut())?;
            hdr = validate_node(
                scratch.block(),
                Some(expected_depth),
                self.blocks_count,
                first_data,
            )?;
            if hdr.depth == 0 {
                let Some((_, ext)) = search_leaf(scratch.block(), hdr.entries, file_block)? else {
                    return Err(FsError::Invalid);
                };
                if ext.is_unwritten() {
                    return Err(FsError::Invalid);
                }
                let phys = ext
                    .physical()?
                    .checked_add(file_block - ext.logical)
                    .ok_or(FsError::Invalid)?;
                return self.validate_block(phys)?.ok_or(FsError::Invalid);
            }
            let Some(pos) = search_idx(scratch.block(), hdr.entries, file_block)? else {
                return Err(FsError::Invalid);
            };
            next_block = decode_idx(scratch.block(), pos)?.leaf_block()?;
            expected_depth -= 1;
        }
    }

    /// Seek directly to the first **written** extent whose logical end exceeds
    /// `from_logical` (`logical + len > from_logical`), returning
    /// `Some((ext_logical, ext_phys, ext_len))` in O(depth + visited leaves) time
    /// without scanning holes block-by-block.
    pub(super) fn next_written_extent_from(
        &self,
        raw: &Ext2InodeRaw,
        from_logical: u32,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<Option<(u32, u32, u32)>, FsError> {
        self.next_extent_from_inner(raw, from_logical, false, scratch)
    }

    /// Seek directly to the first extent (written OR unwritten) whose logical
    /// end exceeds `from_logical` (`logical + len > from_logical`).
    pub(super) fn next_any_extent_from(
        &self,
        raw: &Ext2InodeRaw,
        from_logical: u32,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<Option<(u32, u32, u32)>, FsError> {
        self.next_extent_from_inner(raw, from_logical, true, scratch)
    }

    fn next_extent_from_inner(
        &self,
        raw: &Ext2InodeRaw,
        from_logical: u32,
        include_unwritten: bool,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<Option<(u32, u32, u32)>, FsError> {
        #[derive(Clone, Copy)]
        struct SeekFrame {
            block: Option<u32>,
            depth: u16,
            entries: u16,
            next_idx: u16,
        }

        let first_data = self.superblock.read().first_data_block;
        let root = root_bytes(raw);
        let root_hdr = validate_node(&root, None, self.blocks_count, first_data)?;
        let target_u64 = u64::from(from_logical);

        if root_hdr.depth == 0 {
            for i in 0..usize::from(root_hdr.entries) {
                let ext = decode_extent(&root, i)?;
                if ext.logical_end()? > target_u64 && (include_unwritten || !ext.is_unwritten()) {
                    return Ok(Some((ext.logical, ext.physical()?, u32::from(ext.len()))));
                }
            }
            return Ok(None);
        }

        let start_idx0 = search_idx(&root, root_hdr.entries, from_logical)?.unwrap_or(0) as u16;
        let mut stack = [SeekFrame {
            block: None,
            depth: 0,
            entries: 0,
            next_idx: 0,
        }; (EXT4_EXT_MAX_DEPTH as usize) + 1];
        stack[0] = SeekFrame {
            block: None,
            depth: root_hdr.depth,
            entries: root_hdr.entries,
            next_idx: start_idx0,
        };
        let mut sp = 1usize;

        while sp > 0 {
            let top = &mut stack[sp - 1];
            if top.next_idx >= top.entries {
                sp -= 1;
                continue;
            }
            let idx_pos = usize::from(top.next_idx);
            let parent_block = top.block;
            let parent_depth = top.depth;
            top.next_idx += 1;

            let child_block = if let Some(pb) = parent_block {
                self.read_physical_block(pb, scratch.block_mut())?;
                decode_idx(scratch.block(), idx_pos)?.leaf_block()?
            } else {
                decode_idx(&root, idx_pos)?.leaf_block()?
            };

            self.read_physical_block(child_block, scratch.block_mut())?;
            let child_hdr = validate_node(
                scratch.block(),
                Some(parent_depth - 1),
                self.blocks_count,
                first_data,
            )?;

            if child_hdr.depth == 0 {
                for i in 0..usize::from(child_hdr.entries) {
                    let ext = decode_extent(scratch.block(), i)?;
                    if ext.logical_end()? > target_u64 && (include_unwritten || !ext.is_unwritten())
                    {
                        return Ok(Some((ext.logical, ext.physical()?, u32::from(ext.len()))));
                    }
                }
            } else {
                let start_idx = search_idx(scratch.block(), child_hdr.entries, from_logical)?
                    .unwrap_or(0) as u16;
                if sp >= stack.len() {
                    return Err(FsError::Invalid);
                }
                stack[sp] = SeekFrame {
                    block: Some(child_block),
                    depth: child_hdr.depth,
                    entries: child_hdr.entries,
                    next_idx: start_idx,
                };
                sp += 1;
            }
        }
        Ok(None)
    }

    /// Walk an entire extent tree iteratively (bounded depth <= 5) for mount-time
    /// complete block-ownership verification, enforcing cross-node logical bounds,
    /// parent index key ranges, and mapping-block budget accounting.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn collect_extent_inode_owners(
        &self,
        journal: &Ext2Journal,
        overlay: &[JournalOverlayEntry],
        post_images: &[u8],
        raw: &Ext2InodeRaw,
        work: &mut OwnershipWork,
        inode_blocks: &mut u64,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        #[derive(Clone, Copy)]
        struct WalkFrame {
            block: Option<u32>,
            depth: u16,
            entries: u16,
            next_idx: u16,
            min_logical: u64,
            max_logical_excl: u64,
        }

        let first_data = self.superblock.read().first_data_block;
        let root = root_bytes(raw);
        let root_hdr = validate_node(&root, None, self.blocks_count, first_data)?;
        let max_u32_excl = u64::from(u32::MAX) + 1;

        if root_hdr.depth == 0 {
            for i in 0..usize::from(root_hdr.entries) {
                let ext = decode_extent(&root, i)?;
                let phys_base = ext.physical()?;
                let len = ext.len();
                for off in 0..u32::from(len) {
                    let phys = phys_base.checked_add(off).ok_or(FsError::Invalid)?;
                    self.push_ordinary_owner(journal, work, phys)?;
                    *inode_blocks = inode_blocks.checked_add(1).ok_or(FsError::Invalid)?;
                }
            }
            return Ok(());
        }

        let mut stack = [WalkFrame {
            block: None,
            depth: 0,
            entries: 0,
            next_idx: 0,
            min_logical: 0,
            max_logical_excl: max_u32_excl,
        }; (EXT4_EXT_MAX_DEPTH as usize) + 1];
        stack[0] = WalkFrame {
            block: None,
            depth: root_hdr.depth,
            entries: root_hdr.entries,
            next_idx: 0,
            min_logical: 0,
            max_logical_excl: max_u32_excl,
        };
        let mut sp = 1usize;
        let mut last_leaf_end: u64 = 0;

        while sp > 0 {
            let top = &mut stack[sp - 1];
            if top.next_idx >= top.entries {
                sp -= 1;
                continue;
            }
            let idx_pos = usize::from(top.next_idx);
            let parent_block = top.block;
            let parent_depth = top.depth;
            let parent_entries = usize::from(top.entries);
            let parent_min = top.min_logical;
            let parent_max = top.max_logical_excl;
            top.next_idx += 1;

            let (idx_entry, next_idx_logical) = if let Some(pb) = parent_block {
                self.read_tree_block(overlay, post_images, pb, scratch)?;
                let cur = decode_idx(scratch.block(), idx_pos)?;
                let next_l = if idx_pos + 1 < parent_entries {
                    u64::from(decode_idx(scratch.block(), idx_pos + 1)?.logical)
                } else {
                    parent_max
                };
                (cur, next_l)
            } else {
                let cur = decode_idx(&root, idx_pos)?;
                let next_l = if idx_pos + 1 < parent_entries {
                    u64::from(decode_idx(&root, idx_pos + 1)?.logical)
                } else {
                    parent_max
                };
                (cur, next_l)
            };

            let child_min = u64::from(idx_entry.logical);
            if child_min < parent_min
                || child_min >= next_idx_logical
                || next_idx_logical > parent_max
            {
                return Err(FsError::Invalid);
            }
            let child_block = idx_entry.leaf_block()?;

            work.account_mapping_block(self.block_size as usize)?;
            self.push_ordinary_owner(journal, work, child_block)?;
            *inode_blocks = inode_blocks.checked_add(1).ok_or(FsError::Invalid)?;

            self.read_tree_block(overlay, post_images, child_block, scratch)?;
            let child_hdr = validate_node(
                scratch.block(),
                Some(parent_depth - 1),
                self.blocks_count,
                first_data,
            )?;

            if child_hdr.depth == 0 {
                for i in 0..usize::from(child_hdr.entries) {
                    let ext = decode_extent(scratch.block(), i)?;
                    let ext_start = u64::from(ext.logical);
                    let ext_end = ext.logical_end()?;
                    if ext_start < child_min
                        || ext_end > next_idx_logical
                        || ext_start < last_leaf_end
                    {
                        return Err(FsError::Invalid);
                    }
                    last_leaf_end = ext_end;
                    let phys_base = ext.physical()?;
                    let len = ext.len();
                    for off in 0..u32::from(len) {
                        let phys = phys_base.checked_add(off).ok_or(FsError::Invalid)?;
                        self.push_ordinary_owner(journal, work, phys)?;
                        *inode_blocks = inode_blocks.checked_add(1).ok_or(FsError::Invalid)?;
                    }
                }
            } else {
                let first_child_idx = decode_idx(scratch.block(), 0)?;
                if u64::from(first_child_idx.logical) < child_min
                    || u64::from(first_child_idx.logical) >= next_idx_logical
                {
                    return Err(FsError::Invalid);
                }
                if sp >= stack.len() {
                    return Err(FsError::Invalid);
                }
                stack[sp] = WalkFrame {
                    block: Some(child_block),
                    depth: child_hdr.depth,
                    entries: child_hdr.entries,
                    next_idx: 0,
                    min_logical: child_min,
                    max_logical_excl: next_idx_logical,
                };
                sp += 1;
            }
        }
        Ok(())
    }
}

/// Pre-allocated in-memory JBD2 transaction builder for ext4 extent-tree
/// mutations. Prepares all pre-images and post-images (1..=6 homes) in memory
/// BEFORE any disk I/O so OOM/validation failures never touch disk and every
/// metadata update commits atomically through `commit_metadata_transaction_with_data`.
struct ExtentTxBuilder {
    block_size: usize,
    count: usize,
    homes: [u32; JOURNAL_MAX_METADATA_BLOCKS],
    post_images: Ext2BlockBuf,
    pre_images: Ext2BlockBuf,
    alloc_or_free_phys: u32,
    free_count: u32,
    mapping_delta: i8,
    quota: Ext2AllocationQuota,
    sb_free_blocks: Option<u32>,
    gd_update: Option<(usize, Ext2GroupDesc)>,
}

impl ExtentTxBuilder {
    fn try_new(block_size: usize) -> Result<Self, FsError> {
        let total = block_size
            .checked_mul(JOURNAL_MAX_METADATA_BLOCKS)
            .ok_or(FsError::Invalid)?;
        let post_images = Ext2BlockBuf::try_new_zeroed(total)?;
        let pre_images = Ext2BlockBuf::try_new_zeroed(total)?;
        Ok(Self {
            block_size,
            count: 0,
            homes: [0u32; JOURNAL_MAX_METADATA_BLOCKS],
            post_images,
            pre_images,
            alloc_or_free_phys: 0,
            free_count: 0,
            mapping_delta: 0,
            quota: Ext2AllocationQuota::from_reservation(),
            sb_free_blocks: None,
            gd_update: None,
        })
    }

    fn stage_home(&mut self, home: u32, pre: &[u8], post: &[u8]) -> Result<(), FsError> {
        if self.count >= JOURNAL_MAX_METADATA_BLOCKS
            || pre.len() < self.block_size
            || post.len() < self.block_size
        {
            return Err(FsError::NotSupported);
        }
        if self.homes[..self.count].contains(&home) {
            return Err(FsError::Invalid);
        }
        let start = self.count * self.block_size;
        let end = start + self.block_size;
        self.homes[self.count] = home;
        self.pre_images[start..end].copy_from_slice(&pre[..self.block_size]);
        self.post_images[start..end].copy_from_slice(&post[..self.block_size]);
        self.count += 1;
        Ok(())
    }

    /// Stage a 1-block allocation (orders 0: bitmap, 1: GD, 2: SB) in memory
    /// without mutating disk or in-memory counters.
    fn stage_block_alloc(
        &mut self,
        fs: &Ext2Fs,
        journal: &Ext2Journal,
        candidate: u32,
        quota: Ext2AllocationQuota,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        fs.check_allocation_budget_with_reserve(1, quota.may_use_reserve)?;
        self.quota = quota;
        let sb = *fs.superblock.read();
        if sb.free_blocks_count == 0
            || candidate < sb.first_data_block
            || candidate >= sb.blocks_count
            || fs.is_structural_metadata_block(candidate)?
            || journal.contains_physical(candidate)
        {
            return Err(FsError::NoSpace);
        }
        let rel = candidate - sb.first_data_block;
        let group = usize::try_from(rel / sb.blocks_per_group).map_err(|_| FsError::Invalid)?;
        let bit = usize::try_from(rel % sb.blocks_per_group).map_err(|_| FsError::Invalid)?;
        let desc = *fs.group_descs.read().get(group).ok_or(FsError::Invalid)?;
        if desc.free_blocks_count == 0 {
            return Err(FsError::NoSpace);
        }

        // Order 0: block bitmap
        fs.read_physical_block(desc.block_bitmap, scratch.block_mut())?;
        let pre_bm = scratch.block();
        let mask = 1u8 << (bit % 8);
        if (pre_bm[bit / 8] & mask) != 0 {
            return Err(FsError::NoSpace);
        }
        let mut post_bm = Ext2BlockBuf::try_new_zeroed(self.block_size)?;
        post_bm.copy_from_slice(&pre_bm[..self.block_size]);
        post_bm[bit / 8] |= mask;
        self.stage_home(desc.block_bitmap, pre_bm, &post_bm)?;

        // Order 1: group descriptor
        let mut new_gd = desc;
        new_gd.free_blocks_count = new_gd
            .free_blocks_count
            .checked_sub(1)
            .ok_or(FsError::Invalid)?;
        let gd_target = fs.group_desc_write_target(group)?;
        fs.read_physical_block(gd_target.block, scratch.block_mut())?;
        let pre_gd = scratch.block();
        let mut post_gd = Ext2BlockBuf::try_new_zeroed(self.block_size)?;
        post_gd.copy_from_slice(&pre_gd[..self.block_size]);
        let gd_bytes = unsafe {
            core::slice::from_raw_parts(
                &new_gd as *const Ext2GroupDesc as *const u8,
                size_of::<Ext2GroupDesc>(),
            )
        };
        post_gd[gd_target.offset..gd_target.offset + size_of::<Ext2GroupDesc>()]
            .copy_from_slice(gd_bytes);
        self.stage_home(gd_target.block, pre_gd, &post_gd)?;

        // Order 2: superblock
        let mut new_sb = sb;
        new_sb.free_blocks_count = new_sb
            .free_blocks_count
            .checked_sub(1)
            .ok_or(FsError::Invalid)?;
        let (sb_home, sb_off) = fs.superblock_home_target();
        fs.read_physical_block(sb_home, scratch.block_mut())?;
        let pre_sb = scratch.block();
        let mut post_sb = Ext2BlockBuf::try_new_zeroed(self.block_size)?;
        post_sb.copy_from_slice(&pre_sb[..self.block_size]);
        let sb_bytes = unsafe {
            core::slice::from_raw_parts(
                &new_sb as *const Ext2Superblock as *const u8,
                size_of::<Ext2Superblock>(),
            )
        };
        post_sb[sb_off..sb_off + size_of::<Ext2Superblock>()].copy_from_slice(sb_bytes);
        self.stage_home(sb_home, pre_sb, &post_sb)?;

        self.alloc_or_free_phys = candidate;
        self.free_count = 0;
        self.sb_free_blocks = Some(new_sb.free_blocks_count);
        self.gd_update = Some((group, new_gd));
        Ok(())
    }

    /// Stage a 1-block free (orders 0: bitmap, 1: GD, 2: SB) in memory without
    /// mutating disk or in-memory counters.
    fn stage_block_free(
        &mut self,
        fs: &Ext2Fs,
        physical: u32,
        count: u32,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        let sb = *fs.superblock.read();
        if physical < sb.first_data_block || physical >= sb.blocks_count {
            return Err(FsError::Invalid);
        }
        let rel = physical - sb.first_data_block;
        let group = usize::try_from(rel / sb.blocks_per_group).map_err(|_| FsError::Invalid)?;
        let bit = usize::try_from(rel % sb.blocks_per_group).map_err(|_| FsError::Invalid)?;
        if count == 0
            || count > EXTENT_FREE_MAX
            || count > sb.blocks_per_group - bit as u32
            || physical
                .checked_add(count)
                .is_none_or(|end| end > sb.blocks_count)
        {
            return Err(FsError::Invalid);
        }
        let desc = *fs.group_descs.read().get(group).ok_or(FsError::Invalid)?;

        // Order 0: block bitmap
        fs.read_physical_block(desc.block_bitmap, scratch.block_mut())?;
        let pre_bm = scratch.block();
        let mut post_bm = Ext2BlockBuf::try_new_zeroed(self.block_size)?;
        post_bm.copy_from_slice(&pre_bm[..self.block_size]);
        for pos in bit..bit + count as usize {
            let mask = 1u8 << (pos % 8);
            let byte = post_bm.get_mut(pos / 8).ok_or(FsError::Invalid)?;
            if *byte & mask == 0 {
                return Err(FsError::Invalid);
            }
            *byte &= !mask;
        }
        self.stage_home(desc.block_bitmap, pre_bm, &post_bm)?;

        // Order 1: group descriptor
        let mut new_gd = desc;
        new_gd.free_blocks_count = new_gd
            .free_blocks_count
            .checked_add(count as u16)
            .ok_or(FsError::Invalid)?;
        let gd_target = fs.group_desc_write_target(group)?;
        fs.read_physical_block(gd_target.block, scratch.block_mut())?;
        let pre_gd = scratch.block();
        let mut post_gd = Ext2BlockBuf::try_new_zeroed(self.block_size)?;
        post_gd.copy_from_slice(&pre_gd[..self.block_size]);
        let gd_bytes = unsafe {
            core::slice::from_raw_parts(
                &new_gd as *const Ext2GroupDesc as *const u8,
                size_of::<Ext2GroupDesc>(),
            )
        };
        post_gd[gd_target.offset..gd_target.offset + size_of::<Ext2GroupDesc>()]
            .copy_from_slice(gd_bytes);
        self.stage_home(gd_target.block, pre_gd, &post_gd)?;

        // Order 2: superblock
        let mut new_sb = sb;
        new_sb.free_blocks_count = new_sb
            .free_blocks_count
            .checked_add(count)
            .ok_or(FsError::Invalid)?;
        let (sb_home, sb_off) = fs.superblock_home_target();
        fs.read_physical_block(sb_home, scratch.block_mut())?;
        let pre_sb = scratch.block();
        let mut post_sb = Ext2BlockBuf::try_new_zeroed(self.block_size)?;
        post_sb.copy_from_slice(&pre_sb[..self.block_size]);
        let sb_bytes = unsafe {
            core::slice::from_raw_parts(
                &new_sb as *const Ext2Superblock as *const u8,
                size_of::<Ext2Superblock>(),
            )
        };
        post_sb[sb_off..sb_off + size_of::<Ext2Superblock>()].copy_from_slice(sb_bytes);
        self.stage_home(sb_home, pre_sb, &post_sb)?;

        self.alloc_or_free_phys = physical;
        self.free_count = count;
        self.sb_free_blocks = Some(new_sb.free_blocks_count);
        self.gd_update = Some((group, new_gd));
        Ok(())
    }

    /// Prune the rightmost empty leaf during truncate or orphan cleanup without
    /// ever publishing an empty internal node. Works at the lowest branching
    /// index (or the inline root); the chain below its last entry consists
    /// entirely of single-child indexes.
    ///
    /// Note: this helper is rightmost-only. Interior `punch_hole` operations
    /// continue to reject emptying a leaf under a unary external index (which
    /// may be left on a retained branch after sibling rotation) with
    /// `FsError::NotSupported`.
    fn stage_empty_branch(
        &mut self,
        fs: &Ext2Fs,
        journal: &Ext2Journal,
        path: &[ExtentPathLevel],
        raw: &mut Ext2InodeRaw,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        let last = path.len() - 1;
        let pivot = path[..last]
            .iter()
            .rposition(|level| level.idx_pos != 0)
            .unwrap_or(0);
        let parent = path[pivot];
        let pos = parent.idx_pos;
        let depth = (last - pivot) as u16;
        let first_data = fs.superblock.read().first_data_block;
        let mut root = root_bytes(raw);
        let mut external = if let Some(block) = parent.block {
            if journal.contains_physical(block) || fs.is_structural_metadata_block(block)? {
                return Err(FsError::Invalid);
            }
            let mut pre = Ext2BlockBuf::try_new_zeroed(self.block_size)?;
            fs.read_physical_block(block, &mut pre)?;
            let mut post = Ext2BlockBuf::try_new_zeroed(self.block_size)?;
            post.copy_from_slice(&pre);
            Some((block, pre, post))
        } else {
            None
        };
        let node: &mut [u8] = match &mut external {
            Some((_, _, post)) => post,
            None => &mut root,
        };
        let mut ph = validate_node(node, Some(depth), fs.blocks_count, first_data)?;
        let mut right = decode_idx(node, pos)?;
        let block = right.leaf_block()?;
        if usize::from(ph.entries) != pos + 1
            || Some(block) != path[pivot + 1].block
            || journal.contains_physical(block)
            || fs.is_structural_metadata_block(block)?
        {
            return Err(FsError::Invalid);
        }
        if depth == 1 {
            self.stage_index_free(fs, journal, block, raw, scratch)?;
            shift_entries_left(node, pos + 1, pos, 1);
            ph.entries -= 1;
            if ph.entries == 0 {
                ph.depth = 0;
            }
        } else {
            let mut right_pre = Ext2BlockBuf::try_new_zeroed(self.block_size)?;
            fs.read_physical_block(block, &mut right_pre)?;
            let mut rh = validate_node(&right_pre, Some(depth - 1), fs.blocks_count, first_data)?;
            let child = decode_idx(&right_pre, 0)?;
            if rh.entries != 1
                || Some(child.leaf_block()?) != path[pivot + 2].block
                || child.logical < right.logical
            {
                return Err(FsError::Invalid);
            }
            if pos == 0 {
                // The entire root is a single chain. Lift one edge into the inode.
                self.stage_index_free(fs, journal, block, raw, scratch)?;
                encode_idx(node, 0, child);
                ph.depth -= 1;
            } else {
                let left = decode_idx(node, pos - 1)?;
                let left_block = left.leaf_block()?;
                if left_block == block
                    || journal.contains_physical(left_block)
                    || fs.is_structural_metadata_block(left_block)?
                {
                    return Err(FsError::Invalid);
                }
                let mut pre = Ext2BlockBuf::try_new_zeroed(self.block_size)?;
                fs.read_physical_block(left_block, &mut pre)?;
                let mut lh = validate_node(&pre, Some(depth - 1), fs.blocks_count, first_data)?;
                let mut post = Ext2BlockBuf::try_new_zeroed(self.block_size)?;
                post.copy_from_slice(&pre);
                let n = usize::from(lh.entries);
                let tail = decode_idx(&pre, n - 1)?;
                if tail.logical < left.logical || tail.logical >= right.logical {
                    return Err(FsError::Invalid);
                }
                let fits_six = fs.nojournal
                    || journal
                        .first
                        .checked_add(JOURNAL_MAX_METADATA_BLOCKS as u32 + 2)
                        .is_some_and(|end| end <= journal.max_len);
                // Even a 1 KiB external node has room for two index entries.
                // Prefer rotation when an external pivot cannot fit six homes
                // in a small journal (5-home `max_len == 8`) and the left
                // sibling has an entry to spare.
                if n == 1 || (lh.entries < lh.max && (parent.block.is_none() || fits_six)) {
                    // The left sibling takes the single remaining edge. Free
                    // only the right index, keeping the child fully reachable.
                    // Bitmap, GD, SB, left, parent and inode fit six homes.
                    self.stage_index_free(fs, journal, block, raw, scratch)?;
                    lh.max = lh.max.max(2);
                    encode_idx(&mut post, n, child);
                    lh.entries += 1;
                    shift_entries_left(node, pos + 1, pos, 1);
                    ph.entries -= 1;
                } else {
                    // Rotate one edge into the right sibling. No space changes
                    // hands (3 homes inline, 4 homes external). The next
                    // iteration branches one level deeper.
                    let mut right_post = Ext2BlockBuf::try_new_zeroed(self.block_size)?;
                    right_post.copy_from_slice(&right_pre);
                    rh.max = rh.max.max(2);
                    rh.entries = 2;
                    encode_header(&mut right_post, rh);
                    encode_idx(&mut right_post, 0, tail);
                    encode_idx(&mut right_post, 1, child);
                    self.stage_home(block, &right_pre, &right_post)?;
                    shift_entries_left(&mut post, n, n - 1, 1);
                    lh.entries -= 1;
                    right.logical = tail.logical;
                    encode_idx(node, pos, right);
                }
                encode_header(&mut post, lh);
                self.stage_home(left_block, &pre, &post)?;
            }
        }
        encode_header(node, ph);
        if let Some((home, pre, post)) = external {
            self.stage_home(home, &pre, &post)?;
        } else {
            write_root_bytes(raw, &root);
        }
        Ok(())
    }

    fn stage_index_free(
        &mut self,
        fs: &Ext2Fs,
        journal: &Ext2Journal,
        block: u32,
        raw: &mut Ext2InodeRaw,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        if journal.contains_physical(block) || fs.is_structural_metadata_block(block)? {
            return Err(FsError::Invalid);
        }
        self.stage_block_free(fs, block, 1, scratch)?;
        self.mapping_delta = -1;
        raw.blocks_lo = raw
            .blocks_lo
            .checked_sub(inode_block_units(raw, fs.block_size))
            .ok_or(FsError::Invalid)?;
        Ok(())
    }

    /// Stage the inode table block as the final home (`index == count - 1`) and
    /// preflight journal / nojournal checkpoint capacity before any on-disk
    /// ordered-data write occurs.
    fn stage_inode_preflight(
        &mut self,
        fs: &Ext2Fs,
        journal: &Ext2Journal,
        inode_target: InodeWriteTarget,
        new_raw: &Ext2InodeRaw,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        fs.read_physical_block(inode_target.block, scratch.block_mut())?;
        let pre_ino = scratch.block();
        let mut post_ino = Ext2BlockBuf::try_new_zeroed(self.block_size)?;
        post_ino.copy_from_slice(&pre_ino[..self.block_size]);
        post_ino[inode_target.start..inode_target.start + size_of::<Ext2InodeRaw>()]
            .copy_from_slice(Ext2Fs::inode_bytes(new_raw));
        self.stage_home(inode_target.block, pre_ino, &post_ino)?;

        // Preflight the staged metadata block count (+ descriptor + commit) against
        // journal capacity before invoking the transactional writer so a too-small
        // journal fails cleanly with `NotSupported` without poisoning `io_faulted`.
        if !fs.nojournal {
            let needed = u32::try_from(self.count)
                .ok()
                .and_then(|count| count.checked_add(2))
                .and_then(|blocks| journal.first.checked_add(blocks));
            if needed.is_none_or(|end| end > journal.max_len) {
                return Err(FsError::NotSupported);
            }
        }
        Ok(())
    }

    /// Commit a previously staged inode transaction with zero heap allocation,
    /// returning the full [`super::JournalTxFailure`] so callers can preserve
    /// committed progress on post-commit checkpoint errors.
    #[allow(clippy::too_many_arguments)]
    fn commit_staged_inode_outcome(
        self,
        fs: &Ext2Fs,
        journal: &mut Ext2Journal,
        inode_no: u32,
        raw_guard: &mut Ext2InodeRaw,
        new_raw: &Ext2InodeRaw,
        ordered_data: Option<(u32, &[u8])>,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), super::JournalTxFailure> {
        let used_bytes = self.count * self.block_size;
        let plan = ExtentJournalPlan {
            inode_number: inode_no,
            old_inode: *raw_guard,
            metadata_count: self.count,
            homes: self.homes,
            post_images: &self.post_images[..used_bytes],
            pre_images: &self.pre_images[..used_bytes],
            alloc_or_free_phys: self.alloc_or_free_phys,
            free_count: self.free_count,
            mapping_delta: self.mapping_delta,
        };
        match fs.commit_metadata_transaction_with_data_quota(
            journal,
            JournalMetadataPlan::Extent(&plan),
            ordered_data,
            self.quota,
            scratch,
        ) {
            Ok(()) => {
                if let Some(sb_free) = self.sb_free_blocks {
                    fs.superblock.write().free_blocks_count = sb_free;
                }
                if let Some((group, new_gd)) = self.gd_update {
                    fs.group_descs.write()[group] = new_gd;
                }
                *raw_guard = *new_raw;
                Ok(())
            }
            Err(mut failure) => {
                if failure.committed {
                    if let Some(sb_free) = self.sb_free_blocks {
                        fs.superblock.write().free_blocks_count = sb_free;
                    }
                    if let Some((group, new_gd)) = self.gd_update {
                        fs.group_descs.write()[group] = new_gd;
                    }
                    *raw_guard = *new_raw;
                    failure.error = FsError::Io;
                }
                if failure.poison {
                    fs.io_faulted.store(true, Ordering::Release);
                    if Ext2Fs::is_clean_presubmit_error(failure.error) {
                        failure.error = FsError::Io;
                    }
                }
                Err(failure)
            }
        }
    }

    /// Commit a previously staged inode transaction with zero heap allocation.
    #[allow(clippy::too_many_arguments)]
    fn commit_staged_inode(
        self,
        fs: &Ext2Fs,
        journal: &mut Ext2Journal,
        inode_no: u32,
        raw_guard: &mut Ext2InodeRaw,
        new_raw: &Ext2InodeRaw,
        ordered_data: Option<(u32, &[u8])>,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        self.commit_staged_inode_outcome(
            fs,
            journal,
            inode_no,
            raw_guard,
            new_raw,
            ordered_data,
            scratch,
        )
        .map_err(|failure| failure.error)
    }

    /// Stage the inode table block as the final home (`index == count - 1`) and
    /// commit atomically through JBD2 (`commit_metadata_transaction_with_data`),
    /// preserving whether the transaction committed before a post-commit error.
    #[allow(clippy::too_many_arguments)]
    fn commit_with_inode_outcome(
        mut self,
        fs: &Ext2Fs,
        journal: &mut Ext2Journal,
        inode_no: u32,
        inode_target: InodeWriteTarget,
        raw_guard: &mut Ext2InodeRaw,
        new_raw: &Ext2InodeRaw,
        ordered_data: Option<(u32, &[u8])>,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), super::JournalTxFailure> {
        self.stage_inode_preflight(fs, journal, inode_target, new_raw, scratch)
            .map_err(|error| super::JournalTxFailure {
                error,
                committed: false,
                poison: false,
            })?;
        self.commit_staged_inode_outcome(
            fs,
            journal,
            inode_no,
            raw_guard,
            new_raw,
            ordered_data,
            scratch,
        )
    }

    /// Stage the inode table block as the final home (`index == count - 1`) and
    /// commit atomically through JBD2 (`commit_metadata_transaction_with_data`).
    #[allow(clippy::too_many_arguments)]
    fn commit_with_inode(
        mut self,
        fs: &Ext2Fs,
        journal: &mut Ext2Journal,
        inode_no: u32,
        inode_target: InodeWriteTarget,
        raw_guard: &mut Ext2InodeRaw,
        new_raw: &Ext2InodeRaw,
        ordered_data: Option<(u32, &[u8])>,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        self.stage_inode_preflight(fs, journal, inode_target, new_raw, scratch)?;
        self.commit_staged_inode(
            fs,
            journal,
            inode_no,
            raw_guard,
            new_raw,
            ordered_data,
            scratch,
        )
    }
}

impl Ext2Fs {
    /// Bound a physical prefix or suffix to one bitmap, one descriptor and
    /// one superblock update. Tail removal starts from the last occupied group.
    fn extent_free_run(
        &self,
        first: u32,
        len: u32,
        tail: bool,
        journal: &Ext2Journal,
    ) -> Result<(u32, u16), FsError> {
        let sb = *self.superblock.read();
        let end = first.checked_add(len).ok_or(FsError::Invalid)?;
        if first < sb.first_data_block
            || len == 0
            || end > sb.blocks_count
            || sb.blocks_per_group == 0
        {
            return Err(FsError::Invalid);
        }
        let remaining = if tail {
            1 + (end - 1 - sb.first_data_block) % sb.blocks_per_group
        } else {
            sb.blocks_per_group - (first - sb.first_data_block) % sb.blocks_per_group
        };
        let count = len.min(remaining).min(EXTENT_FREE_MAX);
        let start = if tail { end - count } else { first };
        for block in start..start + count {
            if journal.contains_physical(block) || self.is_structural_metadata_block(block)? {
                return Err(FsError::Invalid);
            }
        }
        Ok((start, count as u16))
    }

    /// Read-only search for a free physical block candidate (preferring
    /// `hint_phys` for contiguous extent coalescing) without mutating disk or
    /// in-memory counters.
    fn extent_find_free_block_candidate(
        &self,
        journal: &Ext2Journal,
        hint_phys: Option<u32>,
        quota: Ext2AllocationQuota,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<u32, FsError> {
        self.check_allocation_budget_with_reserve(1, quota.may_use_reserve)?;
        let sb = *self.superblock.read();
        if sb.free_blocks_count == 0 {
            return Err(FsError::NoSpace);
        }
        let groups = self.group_descs.read().len();

        if let Some(candidate) = hint_phys {
            if candidate >= sb.first_data_block
                && candidate < sb.blocks_count
                && !self.is_structural_metadata_block(candidate)?
                && !journal.contains_physical(candidate)
            {
                let rel = candidate - sb.first_data_block;
                let group = (rel / sb.blocks_per_group) as usize;
                let bit = (rel % sb.blocks_per_group) as usize;
                let desc = self.group_descs.read()[group];
                if desc.free_blocks_count > 0 {
                    self.read_physical_block(desc.block_bitmap, scratch.block_mut())?;
                    let mask = 1u8 << (bit % 8);
                    if (scratch.block()[bit / 8] & mask) == 0 {
                        return Ok(candidate);
                    }
                }
            }
        }

        for group in 0..groups {
            let desc = self.group_descs.read()[group];
            if desc.free_blocks_count == 0 {
                continue;
            }
            let group_start = sb
                .first_data_block
                .checked_add(
                    (group as u32)
                        .checked_mul(sb.blocks_per_group)
                        .ok_or(FsError::Invalid)?,
                )
                .ok_or(FsError::Invalid)?;
            let group_blocks = cmp::min(
                sb.blocks_per_group,
                sb.blocks_count.saturating_sub(group_start),
            );
            self.read_physical_block(desc.block_bitmap, scratch.block_mut())?;
            for bit in 0..group_blocks as usize {
                let byte = scratch.block()[bit / 8];
                let mask = 1u8 << (bit % 8);
                if (byte & mask) != 0 {
                    continue;
                }
                let candidate = group_start + bit as u32;
                if self.is_structural_metadata_block(candidate)?
                    || journal.contains_physical(candidate)
                {
                    continue;
                }
                return Ok(candidate);
            }
        }
        Err(FsError::NoSpace)
    }

    /// Grow the extent tree root depth by 1 (`depth -> depth + 1`), moving all
    /// inline root entries into a newly allocated external extent block in ONE
    /// atomic JBD2 transaction (5 homes: bitmap, GD, SB, new child, inode).
    fn extent_grow_root_depth(
        &self,
        inode_no: u32,
        raw: &mut Ext2InodeRaw,
        journal: &mut Ext2Journal,
        inode_target: InodeWriteTarget,
        quota: Ext2AllocationQuota,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        let block_size = self.block_size as usize;
        let (first_data, creator_os) = {
            let sb = self.superblock.read();
            (sb.first_data_block, sb.creator_os)
        };
        let inode_uid = raw.owner_ids(creator_os).0;
        let root = root_bytes(raw);
        let root_hdr = validate_node(&root, None, self.blocks_count, first_data)?;
        // Cap writable tree growth at depth 0 -> 1 (up to 4 * 340 = 1,360 extents
        // on 4 KiB blocks, covering up to 174 GiB per file) so every split and
        // truncate step fits atomically inside `JOURNAL_MAX_METADATA_BLOCKS` (6)
        // and never leaves an empty external internal index node on disk.
        if root_hdr.depth != 0 || root_hdr.entries == 0 {
            return Err(FsError::NotSupported);
        }

        self.check_mapping_budget_for(1, quota, inode_uid)?;
        let new_block = self.extent_find_free_block_candidate(journal, None, quota, scratch)?;
        let ext_max = max_entries_for_len(block_size);

        let mut tx = ExtentTxBuilder::try_new(block_size)?;
        tx.mapping_delta = 1;
        tx.stage_block_alloc(self, journal, new_block, quota, scratch)?;

        // Read current disk contents of `new_block` for authentic pre-image hash,
        // then build the new child extent block carrying all prior root entries.
        let mut child_pre = Ext2BlockBuf::try_new_zeroed(block_size)?;
        self.read_physical_block(new_block, &mut child_pre)?;
        let mut child_post = Ext2BlockBuf::try_new_zeroed(block_size)?;
        encode_header(
            &mut child_post,
            Ext4ExtentHeader {
                magic: EXT4_EXT_MAGIC,
                entries: root_hdr.entries,
                max: ext_max,
                depth: root_hdr.depth,
                generation: root_hdr.generation,
            },
        );
        let copy_len = usize::from(root_hdr.entries) * EXT4_EXT_ENTRY_SIZE;
        child_post[EXT4_EXT_HEADER_SIZE..EXT4_EXT_HEADER_SIZE + copy_len]
            .copy_from_slice(&root[EXT4_EXT_HEADER_SIZE..EXT4_EXT_HEADER_SIZE + copy_len]);
        let first_logical = if root_hdr.depth == 0 {
            decode_extent(&root, 0)?.logical
        } else {
            decode_idx(&root, 0)?.logical
        };
        tx.stage_home(new_block, &child_pre, &child_post)?;

        // Rewrite inode inline root to depth + 1 pointing to `new_block`.
        let mut next_raw = *raw;
        let mut new_root = [0u8; 60];
        encode_header(
            &mut new_root,
            Ext4ExtentHeader {
                magic: EXT4_EXT_MAGIC,
                entries: 1,
                max: EXT4_EXT_ROOT_MAX_ENTRIES,
                depth: root_hdr.depth + 1,
                generation: root_hdr.generation,
            },
        );
        encode_idx(
            &mut new_root,
            0,
            Ext4ExtentIdx {
                logical: first_logical,
                leaf_lo: new_block,
                leaf_hi: 0,
            },
        );
        write_root_bytes(&mut next_raw, &new_root);
        let units = inode_block_units(&next_raw, self.block_size);
        next_raw.blocks_lo = next_raw
            .blocks_lo
            .checked_add(units)
            .ok_or(FsError::Invalid)?;

        tx.commit_with_inode(
            self,
            journal,
            inode_no,
            inode_target,
            raw,
            &next_raw,
            None,
            scratch,
        )
    }

    /// Split a full external extent node at `path[level_idx]` into left + right
    /// siblings and insert the right sibling's index entry into its parent in
    /// ONE atomic JBD2 transaction (6 homes for depth-1 leaf split: bitmap, GD,
    /// SB, right sibling, left sibling, inode).
    #[allow(clippy::too_many_arguments)]
    fn extent_split_node(
        &self,
        inode_no: u32,
        raw: &mut Ext2InodeRaw,
        journal: &mut Ext2Journal,
        inode_target: InodeWriteTarget,
        path: &[ExtentPathLevel],
        level_idx: usize,
        quota: Ext2AllocationQuota,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        if level_idx == 0 {
            return self.extent_grow_root_depth(
                inode_no,
                raw,
                journal,
                inode_target,
                quota,
                scratch,
            );
        }

        let parent_level = path[level_idx - 1];
        let parent_full = if let Some(pb) = parent_level.block {
            self.read_physical_block(pb, scratch.block_mut())?;
            let ph = decode_header(scratch.block())?;
            ph.entries >= ph.max
        } else {
            let root = root_bytes(raw);
            let ph = decode_header(&root)?;
            ph.entries >= ph.max
        };
        if parent_full {
            return self.extent_split_node(
                inode_no,
                raw,
                journal,
                inode_target,
                path,
                level_idx - 1,
                quota,
                scratch,
            );
        }

        // Splitting an external node whose parent is ALSO an external index block
        // touches 7 distinct homes (bitmap + GD + SB + right + left + parent + inode),
        // which exceeds `JOURNAL_MAX_METADATA_BLOCKS` (6). Fail closed cleanly
        // BEFORE mutating anything on disk or in memory.
        if parent_level.block.is_some() {
            return Err(FsError::NotSupported);
        }

        let block_size = self.block_size as usize;
        let node_block = path[level_idx].block.ok_or(FsError::Invalid)?;

        let mut left_pre = Ext2BlockBuf::try_new_zeroed(block_size)?;
        self.read_physical_block(node_block, &mut left_pre)?;
        let mut left_hdr = decode_header(&left_pre)?;
        let total = usize::from(left_hdr.entries);
        if total < 2 || left_hdr.max < 2 {
            return Err(FsError::Invalid);
        }

        let creator_os = self.superblock.read().creator_os;
        let inode_uid = raw.owner_ids(creator_os).0;
        self.check_mapping_budget_for(1, quota, inode_uid)?;
        let right_block =
            self.extent_find_free_block_candidate(journal, Some(node_block + 1), quota, scratch)?;
        let mut tx = ExtentTxBuilder::try_new(block_size)?;
        tx.mapping_delta = 1;
        tx.stage_block_alloc(self, journal, right_block, quota, scratch)?;

        let split_at = total / 2;
        let right_count = total - split_at;
        let src_start = EXT4_EXT_HEADER_SIZE + split_at * EXT4_EXT_ENTRY_SIZE;
        let copy_len = right_count * EXT4_EXT_ENTRY_SIZE;

        // Stage right sibling.
        let mut right_pre = Ext2BlockBuf::try_new_zeroed(block_size)?;
        self.read_physical_block(right_block, &mut right_pre)?;
        let mut right_post = Ext2BlockBuf::try_new_zeroed(block_size)?;
        encode_header(
            &mut right_post,
            Ext4ExtentHeader {
                magic: EXT4_EXT_MAGIC,
                entries: right_count as u16,
                max: left_hdr.max,
                depth: left_hdr.depth,
                generation: left_hdr.generation,
            },
        );
        right_post[EXT4_EXT_HEADER_SIZE..EXT4_EXT_HEADER_SIZE + copy_len]
            .copy_from_slice(&left_pre[src_start..src_start + copy_len]);
        let right_first_logical = if left_hdr.depth == 0 {
            decode_extent(&right_post, 0)?.logical
        } else {
            decode_idx(&right_post, 0)?.logical
        };
        tx.stage_home(right_block, &right_pre, &right_post)?;

        // Stage shrunk left sibling.
        let mut left_post = Ext2BlockBuf::try_new_zeroed(block_size)?;
        left_post.copy_from_slice(&left_pre);
        left_post[src_start..src_start + copy_len].fill(0);
        left_hdr.entries = split_at as u16;
        encode_header(&mut left_post, left_hdr);
        tx.stage_home(node_block, &left_pre, &left_post)?;

        // Update inline root parent & inode i_blocks.
        let mut next_raw = *raw;
        let insert_at = parent_level.idx_pos + 1;
        let new_idx = Ext4ExtentIdx {
            logical: right_first_logical,
            leaf_lo: right_block,
            leaf_hi: 0,
        };
        let mut root = root_bytes(&next_raw);
        let mut ph = decode_header(&root)?;
        shift_entries_right(&mut root, usize::from(ph.entries), insert_at, 1);
        encode_idx(&mut root, insert_at, new_idx);
        ph.entries += 1;
        encode_header(&mut root, ph);
        write_root_bytes(&mut next_raw, &root);

        let units = inode_block_units(&next_raw, self.block_size);
        next_raw.blocks_lo = next_raw
            .blocks_lo
            .checked_add(units)
            .ok_or(FsError::Invalid)?;

        tx.commit_with_inode(
            self,
            journal,
            inode_no,
            inode_target,
            raw,
            &next_raw,
            None,
            scratch,
        )
    }

    /// Walk from root to the leaf covering (or enclosing) `file_block`, returning
    /// the path and depth + 1 length.
    fn extent_find_path(
        &self,
        raw: &Ext2InodeRaw,
        file_block: u32,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<([ExtentPathLevel; (EXT4_EXT_MAX_DEPTH as usize) + 1], usize), FsError> {
        let first_data = self.superblock.read().first_data_block;
        let mut path = [ExtentPathLevel {
            block: None,
            idx_pos: 0,
        }; (EXT4_EXT_MAX_DEPTH as usize) + 1];

        let root = root_bytes(raw);
        let mut hdr = validate_node(&root, None, self.blocks_count, first_data)?;
        if hdr.depth == 0 {
            path[0] = ExtentPathLevel {
                block: None,
                idx_pos: 0,
            };
            return Ok((path, 1));
        }

        // `validate_node` guarantees `hdr.entries > 0` for `hdr.depth > 0`.
        let pos0 = search_idx(&root, hdr.entries, file_block)?.unwrap_or(0);
        path[0] = ExtentPathLevel {
            block: None,
            idx_pos: pos0,
        };
        let mut cur_block = decode_idx(&root, pos0)?.leaf_block()?;
        let mut level = 1usize;
        let mut expected_depth = hdr.depth - 1;

        loop {
            self.read_physical_block(cur_block, scratch.block_mut())?;
            hdr = validate_node(
                scratch.block(),
                Some(expected_depth),
                self.blocks_count,
                first_data,
            )?;
            if hdr.depth == 0 {
                path[level] = ExtentPathLevel {
                    block: Some(cur_block),
                    idx_pos: 0,
                };
                return Ok((path, level + 1));
            }
            let pos = search_idx(scratch.block(), hdr.entries, file_block)?.unwrap_or(0);
            path[level] = ExtentPathLevel {
                block: Some(cur_block),
                idx_pos: pos,
            };
            cur_block = decode_idx(scratch.block(), pos)?.leaf_block()?;
            level += 1;
            expected_depth -= 1;
        }
    }

    /// Stage any ancestor index `ei_block` decreases into `tx` and `next_raw`
    /// atomically alongside a leaf insertion.
    fn stage_fixup_min_logical(
        &self,
        tx: &mut ExtentTxBuilder,
        next_raw: &mut Ext2InodeRaw,
        path: &[ExtentPathLevel],
        new_min_logical: u32,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        if path.len() <= 1 {
            return Ok(());
        }
        let block_size = self.block_size as usize;
        for level in (0..path.len() - 1).rev() {
            let p = path[level];
            if let Some(pb) = p.block {
                let mut pre = Ext2BlockBuf::try_new_zeroed(block_size)?;
                self.read_physical_block(pb, &mut pre)?;
                let mut idx = decode_idx(&pre, p.idx_pos)?;
                if new_min_logical < idx.logical {
                    let mut post = Ext2BlockBuf::try_new_zeroed(block_size)?;
                    post.copy_from_slice(&pre);
                    idx.logical = new_min_logical;
                    encode_idx(&mut post, p.idx_pos, idx);
                    tx.stage_home(pb, &pre, &post)?;
                } else {
                    break;
                }
            } else {
                let mut root = root_bytes(next_raw);
                let mut idx = decode_idx(&root, p.idx_pos)?;
                if new_min_logical < idx.logical {
                    idx.logical = new_min_logical;
                    encode_idx(&mut root, p.idx_pos, idx);
                    write_root_bytes(next_raw, &root);
                }
            }
            if p.idx_pos != 0 {
                break;
            }
        }
        Ok(())
    }

    /// Write a chunk or, without data, reserve one unwritten block. Return
    /// the next logical block, skipping whole written runs on preallocation.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn extent_mutate_block_locked(
        &self,
        inode: &Ext2Inode,
        raw_guard: &mut Ext2InodeRaw,
        journal: &mut Ext2Journal,
        inode_target: InodeWriteTarget,
        scratch: &mut Ext2MutationScratch,
        file_block: u32,
        ts: u32,
        write: Option<ExtentWrite<'_>>,
        quota: Ext2AllocationQuota,
    ) -> Result<ExtentMutateOutcome, FsError> {
        let next_block = u64::from(file_block) + 1;
        let block_size = self.block_size as usize;

        if journal.pending_txs > 0 {
            self.checkpoint_pending_journal(journal, scratch)?;
        }

        // Loop handles retries after an atomic root-grow or leaf-split.
        for _ in 0..8 {
            let (path, path_len) = self.extent_find_path(raw_guard, file_block, scratch)?;
            let leaf_block = path[path_len - 1].block;

            let (existing_slot, hint_phys) = if let Some(lb) = leaf_block {
                self.read_physical_block(lb, scratch.block_mut())?;
                let hdr = decode_header(scratch.block())?;
                let found = search_leaf(scratch.block(), hdr.entries, file_block)?;
                let pos = leaf_insert_pos(scratch.block(), hdr.entries, file_block)?;
                let hint = if pos > 0 {
                    let prev = decode_extent(scratch.block(), pos - 1)?;
                    prev.physical()
                        .ok()
                        .and_then(|p| p.checked_add(u32::from(prev.len())))
                } else {
                    None
                };
                (found, hint)
            } else {
                let root = root_bytes(raw_guard);
                let hdr = decode_header(&root)?;
                let found = search_leaf(&root, hdr.entries, file_block)?;
                let pos = leaf_insert_pos(&root, hdr.entries, file_block)?;
                let hint = if pos > 0 {
                    let prev = decode_extent(&root, pos - 1)?;
                    prev.physical()
                        .ok()
                        .and_then(|p| p.checked_add(u32::from(prev.len())))
                } else {
                    None
                };
                (found, hint)
            };

            let (tx, mut next_raw, phys) = if let Some((slot, ext)) = existing_slot {
                if write.is_none() {
                    return Ok(ExtentMutateOutcome {
                        next_block: ext.logical_end()?,
                        post_commit_err: None,
                    });
                }
                let phys = ext
                    .physical()?
                    .checked_add(file_block - ext.logical)
                    .ok_or(FsError::Invalid)?;

                if !ext.is_unwritten() {
                    let ExtentWrite {
                        cursor,
                        offset_in_block,
                        chunk,
                        published_size,
                        preserve_mapped_cache,
                        expected_dirty_gen,
                    } = write.ok_or(FsError::Invalid)?;
                    // Existing written extent: prepare full block payload and commit
                    // ordered data + inode size/mtime atomically through JBD2.
                    let mut data_buf = Ext2BlockBuf::try_new_zeroed(block_size)?;
                    if chunk.len() == block_size {
                        data_buf.copy_from_slice(chunk);
                    } else {
                        self.read_block(phys, &mut data_buf)?;
                        data_buf[offset_in_block..offset_in_block + chunk.len()]
                            .copy_from_slice(chunk);
                    }
                    let mut next_raw = *raw_guard;
                    next_raw.size_lo = published_size as u32;
                    next_raw.size_high_or_dir_acl = (published_size >> 32) as u32;
                    next_raw.mtime = ts;
                    next_raw.ctime = ts;
                    let post_commit_err =
                        if Self::inode_bytes(&next_raw) != Self::inode_bytes(raw_guard) {
                            let tx = ExtentTxBuilder::try_new(block_size)?;
                            match tx.commit_with_inode_outcome(
                                self,
                                journal,
                                inode.ino,
                                inode_target,
                                raw_guard,
                                &next_raw,
                                Some((phys, &data_buf)),
                                scratch,
                            ) {
                                Ok(()) => None,
                                Err(failure) if failure.committed => Some(failure.error),
                                Err(failure) => return Err(failure.error),
                            }
                        } else {
                            if let Err(error) = self.write_block(phys, &data_buf) {
                                if !Self::is_clean_presubmit_error(error) {
                                    self.io_faulted.store(true, Ordering::Release);
                                }
                                return Err(error);
                            }
                            if let Err(error) = self.flush_internal_barrier() {
                                self.io_faulted.store(true, Ordering::Release);
                                return Err(if Self::is_clean_presubmit_error(error) {
                                    FsError::Io
                                } else {
                                    error
                                });
                            }
                            None
                        };
                    let logical_size = inode.size.load(Ordering::Acquire).max(published_size);
                    inode.size.store(logical_size, Ordering::Release);
                    let _ = inode.publish_cached_write_inner(
                        cursor,
                        chunk,
                        super::DirtyPublishMode::ClearIfGen(expected_dirty_gen),
                        !preserve_mapped_cache,
                    );
                    return Ok(ExtentMutateOutcome {
                        next_block,
                        post_commit_err,
                    });
                }

                // Existing unwritten extent: check if leaf has space to split before writing.
                let extra = usize::from(file_block > ext.logical)
                    + usize::from(next_block < ext.logical_end()?);
                let needs_split = if let Some(lb) = leaf_block {
                    self.read_physical_block(lb, scratch.block_mut())?;
                    let hdr = decode_header(scratch.block())?;
                    usize::from(hdr.entries) + extra > usize::from(hdr.max)
                } else {
                    let root = root_bytes(raw_guard);
                    let hdr = decode_header(&root)?;
                    usize::from(hdr.entries) + extra > usize::from(hdr.max)
                };
                let initialize_run =
                    needs_split && write.is_some() && ext.len() <= PREALLOC_RUN_BLOCKS;
                if initialize_run {
                    // No spare leaf slots are required to change the whole
                    // run to written. Complete any interrupted checkpoint
                    // before writing, then make every other block durably zero
                    // before the transaction publishes the caller's data.
                    self.finish_retry_checkpoint_if_needed(journal, scratch)?;
                    let base = ext.physical()?;
                    scratch.block_mut().fill(0);
                    let mut wrote_any = false;
                    for offset in 0..u32::from(ext.len()) {
                        let block = base.checked_add(offset).ok_or(FsError::Invalid)?;
                        if block != phys {
                            if let Err(error) = self.write_block(block, scratch.block()) {
                                // Sibling blocks still belong to an UNWRITTEN extent on
                                // disk (reads always return zero), so clean pre-submit
                                // transient pressure keeps the mount healthy and retries
                                // cleanly; only hard/ambiguous device errors poison.
                                if !Self::is_clean_presubmit_error(error) {
                                    self.io_faulted.store(true, Ordering::Release);
                                }
                                return Err(error);
                            }
                            wrote_any = true;
                        }
                    }
                    if wrote_any {
                        if let Err(error) = self.flush_internal_barrier() {
                            if !Self::is_clean_presubmit_error(error) {
                                self.io_faulted.store(true, Ordering::Release);
                            }
                            return Err(error);
                        }
                    }
                } else if needs_split {
                    self.extent_split_node(
                        inode.ino,
                        raw_guard,
                        journal,
                        inode_target,
                        &path[..path_len],
                        path_len - 1,
                        quota,
                        scratch,
                    )?;
                    continue;
                }

                let update_leaf = |buf: &mut [u8]| -> Result<(), FsError> {
                    if initialize_run {
                        encode_extent(
                            buf,
                            slot,
                            Ext4Extent::written(ext.logical, ext.len(), ext.physical()?),
                        );
                    } else {
                        let mut hdr = decode_header(buf)?;
                        if !try_isolate_unwritten_block(
                            buf,
                            &mut hdr,
                            slot,
                            file_block,
                            write.is_none(),
                        )? {
                            return Err(FsError::Invalid);
                        }
                    }
                    Ok(())
                };
                let mut tx = ExtentTxBuilder::try_new(block_size)?;
                let mut next_raw = *raw_guard;
                if let Some(lb) = leaf_block {
                    let mut leaf_pre = Ext2BlockBuf::try_new_zeroed(block_size)?;
                    self.read_physical_block(lb, &mut leaf_pre)?;
                    let mut leaf_post = Ext2BlockBuf::try_new_zeroed(block_size)?;
                    leaf_post.copy_from_slice(&leaf_pre);
                    update_leaf(&mut leaf_post)?;
                    tx.stage_home(lb, &leaf_pre, &leaf_post)?;
                } else {
                    let mut root = root_bytes(&next_raw);
                    update_leaf(&mut root)?;
                    write_root_bytes(&mut next_raw, &root);
                }

                (tx, next_raw, phys)
            } else {
                // Hole: find a free physical block candidate read-only, probe in-memory
                // whether it fits/coalesces in the leaf; if full, split/grow atomically
                // BEFORE allocating the data block.
                let phys =
                    self.extent_find_free_block_candidate(journal, hint_phys, quota, scratch)?;

                let mut leaf_pre_opt: Option<(u32, Ext2BlockBuf, Ext2BlockBuf)> = None;
                let mut next_raw = *raw_guard;
                let mut leaf_min_logical = file_block;
                let fits = if let Some(lb) = leaf_block {
                    let mut leaf_pre = Ext2BlockBuf::try_new_zeroed(block_size)?;
                    self.read_physical_block(lb, &mut leaf_pre)?;
                    let mut leaf_post = Ext2BlockBuf::try_new_zeroed(block_size)?;
                    leaf_post.copy_from_slice(&leaf_pre);
                    let mut hdr = decode_header(&leaf_post)?;
                    let ok = try_insert_block_in_leaf(
                        &mut leaf_post,
                        &mut hdr,
                        file_block,
                        phys,
                        write.is_none(),
                    )?;
                    if ok {
                        leaf_min_logical = decode_extent(&leaf_post, 0)?.logical;
                        leaf_pre_opt = Some((lb, leaf_pre, leaf_post));
                    }
                    ok
                } else {
                    let mut root = root_bytes(&next_raw);
                    let mut hdr = decode_header(&root)?;
                    let ok = try_insert_block_in_leaf(
                        &mut root,
                        &mut hdr,
                        file_block,
                        phys,
                        write.is_none(),
                    )?;
                    if ok {
                        write_root_bytes(&mut next_raw, &root);
                    }
                    ok
                };

                if !fits {
                    self.extent_split_node(
                        inode.ino,
                        raw_guard,
                        journal,
                        inode_target,
                        &path[..path_len],
                        path_len - 1,
                        quota,
                        scratch,
                    )?;
                    continue;
                }

                let mut tx = ExtentTxBuilder::try_new(block_size)?;
                tx.stage_block_alloc(self, journal, phys, quota, scratch)?;
                if let Some((lb, leaf_pre, leaf_post)) = leaf_pre_opt {
                    tx.stage_home(lb, &leaf_pre, &leaf_post)?;
                    self.stage_fixup_min_logical(
                        &mut tx,
                        &mut next_raw,
                        &path[..path_len],
                        leaf_min_logical,
                        scratch,
                    )?;
                }

                let units = inode_block_units(&next_raw, self.block_size);
                next_raw.blocks_lo = next_raw
                    .blocks_lo
                    .checked_add(units)
                    .ok_or(FsError::Invalid)?;
                (tx, next_raw, phys)
            };
            let data_buf = if let Some(w) = write {
                let mut buf = Ext2BlockBuf::try_new_zeroed(block_size)?;
                buf[w.offset_in_block..w.offset_in_block + w.chunk.len()].copy_from_slice(w.chunk);
                next_raw.size_lo = w.published_size as u32;
                next_raw.size_high_or_dir_acl = (w.published_size >> 32) as u32;
                Some(buf)
            } else {
                None
            };
            next_raw.mtime = ts;
            next_raw.ctime = ts;
            let post_commit_err = match tx.commit_with_inode_outcome(
                self,
                journal,
                inode.ino,
                inode_target,
                raw_guard,
                &next_raw,
                data_buf.as_ref().map(|buf| (phys, &buf[..])),
                scratch,
            ) {
                Ok(()) => None,
                Err(failure) if failure.committed => Some(failure.error),
                Err(failure) => return Err(failure.error),
            };
            if let Some(w) = write {
                let logical_size = inode.size.load(Ordering::Acquire).max(w.published_size);
                inode.size.store(logical_size, Ordering::Release);
                let _ = inode.publish_cached_write_inner(
                    w.cursor,
                    w.chunk,
                    super::DirtyPublishMode::ClearIfGen(w.expected_dirty_gen),
                    !w.preserve_mapped_cache,
                );
            }
            return Ok(ExtentMutateOutcome {
                next_block,
                post_commit_err,
            });
        }

        Err(FsError::NoSpace)
    }

    /// Truncate an `EXT4_EXTENTS_FL` inode down to `new_size` (or grow it sparsely),
    /// reclaiming all data blocks >= `ceil(new_size / block_size)` AND all external
    /// extent metadata blocks that become empty — each step committed atomically
    /// through JBD2 so power loss at any step leaves a consistent filesystem.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn extent_truncate_locked(
        &self,
        inode: &Ext2Inode,
        raw_guard: &mut Ext2InodeRaw,
        journal: &mut Ext2Journal,
        inode_target: InodeWriteTarget,
        scratch: &mut Ext2MutationScratch,
        old_size: u64,
        prev_logical: u64,
        new_size: u64,
        ts: u32,
        slice: &mut ReclaimSlice,
    ) -> Result<(), FsError> {
        let block_size = u64::from(self.block_size);
        let block_size_usize = self.block_size as usize;

        if journal.pending_txs > 0 {
            self.checkpoint_pending_journal(journal, scratch)?;
        }

        if new_size > old_size {
            // Pre-construct and stage the inode transaction BEFORE zeroing any
            // sparse-grow data blocks so transient allocation failures cannot
            // fault the mount after destructive writes.
            let mut next_raw = *raw_guard;
            next_raw.size_lo = new_size as u32;
            next_raw.size_high_or_dir_acl = (new_size >> 32) as u32;
            next_raw.mtime = ts;
            next_raw.ctime = ts;
            let mut tx = ExtentTxBuilder::try_new(block_size_usize)?;
            tx.stage_inode_preflight(self, journal, inode_target, &next_raw, scratch)?;
            // Sparse grow: seek directly across written extents covering `[old_size, new_size)`
            // in O(depth + written extents) time so reads never expose stale disk data
            // beyond prior EOF and large sparse holes never scan block-by-block.
            let mut publication = super::Ext2DataPublication {
                faulted: &self.io_faulted,
                pending: false,
            };
            let start_blk = old_size / block_size;
            let end_blk = new_size.div_ceil(block_size);
            let mut cur_blk = start_blk;
            while cur_blk < end_blk {
                let Ok(cur_u32) = u32::try_from(cur_blk) else {
                    break;
                };
                let Some((ext_logical, ext_phys, ext_len)) = self
                    .next_written_extent_from(raw_guard, cur_u32, scratch)
                    .map_err(|e| publication.fail(e))?
                else {
                    break;
                };
                let ext_start = u64::from(ext_logical);
                if ext_start >= end_blk {
                    break;
                }
                let ext_end = ext_start.saturating_add(u64::from(ext_len));
                let first = cur_blk.max(ext_start);
                let last = end_blk.min(ext_end);
                for blk_idx in first..last {
                    let offset_in_ext = (blk_idx - ext_start) as u32;
                    let phys = ext_phys
                        .checked_add(offset_in_ext)
                        .ok_or_else(|| publication.fail(FsError::Invalid))?;
                    let blk_start = blk_idx * block_size;
                    let z_start = old_size.saturating_sub(blk_start) as usize;
                    let z_end = (new_size.min(blk_start + block_size) - blk_start) as usize;
                    if z_start < z_end {
                        if z_start == 0 && z_end == block_size_usize {
                            scratch.block_mut().fill(0);
                        } else {
                            self.read_block(phys, scratch.block_mut())
                                .map_err(|e| publication.fail(e))?;
                            scratch.block_mut()[z_start..z_end].fill(0);
                        }
                        if let Err(error) = self.write_block(phys, scratch.block()) {
                            if !Self::is_clean_presubmit_error(error) {
                                self.io_faulted.store(true, Ordering::Release);
                            }
                            return Err(publication.fail(error));
                        }
                        publication.pending = true;
                    }
                }
                cur_blk = last;
            }
            if publication.pending {
                self.flush_internal_barrier()
                    .map_err(|e| publication.fail(e))?;
            }
            let commit_result = tx.commit_staged_inode_outcome(
                self, journal, inode.ino, raw_guard, &next_raw, None, scratch,
            );
            let committed = match &commit_result {
                Ok(()) => true,
                Err(failure) => failure.committed,
            };
            if committed {
                inode.discard_dirty_from_locked(self, new_size);
                inode.size.store(new_size, Ordering::Release);
                inode.zero_cached_range(old_size, new_size, false);
                if prev_logical > new_size {
                    inode.zero_cached_range(new_size, prev_logical, true);
                }
            }
            if let Err(failure) = commit_result {
                return Err(publication.fail(failure.error));
            }
            publication.pending = false;
            return Ok(());
        }

        let first_freed: u64 = new_size.div_ceil(block_size);
        let first_data = self.superblock.read().first_data_block;
        let mut disk_size = old_size;
        let mut cached_upper = prev_logical.max(old_size);
        let mut committed_any_step = false;

        // Remove bounded rightmost data runs and empty external extent nodes.
        loop {
            let mut path = [ExtentPathLevel {
                block: None,
                idx_pos: 0,
            }; (EXT4_EXT_MAX_DEPTH as usize) + 1];
            let root = root_bytes(raw_guard);
            let root_hdr = validate_node(&root, None, self.blocks_count, first_data)?;
            if root_hdr.entries == 0 {
                break;
            }

            if !slice.take() {
                return Ok(());
            }
            let mut path_len = 1usize;
            if root_hdr.depth == 0 {
                path[0] = ExtentPathLevel {
                    block: None,
                    idx_pos: usize::from(root_hdr.entries - 1),
                };
            } else {
                let pos0 = usize::from(root_hdr.entries - 1);
                path[0] = ExtentPathLevel {
                    block: None,
                    idx_pos: pos0,
                };
                let mut cur_block = decode_idx(&root, pos0)?.leaf_block()?;
                let mut expected_depth = root_hdr.depth - 1;
                loop {
                    self.read_physical_block(cur_block, scratch.block_mut())?;
                    let hdr = validate_node(
                        scratch.block(),
                        Some(expected_depth),
                        self.blocks_count,
                        first_data,
                    )?;
                    if hdr.entries == 0 {
                        path[path_len] = ExtentPathLevel {
                            block: Some(cur_block),
                            idx_pos: 0,
                        };
                        path_len += 1;
                        break;
                    }
                    let last_idx = usize::from(hdr.entries - 1);
                    path[path_len] = ExtentPathLevel {
                        block: Some(cur_block),
                        idx_pos: last_idx,
                    };
                    path_len += 1;
                    if hdr.depth == 0 {
                        break;
                    }
                    cur_block = decode_idx(scratch.block(), last_idx)?.leaf_block()?;
                    expected_depth -= 1;
                }
            }

            let leaf_level = path[path_len - 1];
            let units = inode_block_units(raw_guard, self.block_size);

            if let Some(lb) = leaf_level.block {
                let mut leaf_pre = Ext2BlockBuf::try_new_zeroed(block_size_usize)?;
                self.read_physical_block(lb, &mut leaf_pre)?;
                let mut hdr = decode_header(&leaf_pre)?;
                if hdr.entries == 0 {
                    self.check_reclaim_journal_capacity(raw_guard, journal)?;
                    let mut tx = ExtentTxBuilder::try_new(block_size_usize)?;
                    let mut next_raw = *raw_guard;
                    tx.stage_empty_branch(
                        self,
                        journal,
                        &path[..path_len],
                        &mut next_raw,
                        scratch,
                    )?;
                    tx.commit_with_inode(
                        self,
                        journal,
                        inode.ino,
                        inode_target,
                        raw_guard,
                        &next_raw,
                        None,
                        scratch,
                    )?;
                    continue;
                }
                if hdr.depth == 0 {
                    let last = usize::from(hdr.entries - 1);
                    let ext = decode_extent(&leaf_pre, last)?;
                    let ext_len = ext.len();
                    let ext_end = ext.logical_end()?;
                    if ext_end <= first_freed {
                        break;
                    }
                    self.check_reclaim_journal_capacity(raw_guard, journal)?;
                    // Free one group-local suffix of this extent.
                    let phys_base = ext.physical()?;
                    let tail_len = (ext_end - first_freed).min(u64::from(ext_len)) as u32;
                    let first_phys = phys_base
                        .checked_add(u32::from(ext_len) - tail_len)
                        .ok_or(FsError::Invalid)?;
                    let (freed_phys, count) =
                        self.extent_free_run(first_phys, tail_len, true, journal)?;
                    let freed_units = units
                        .checked_mul(u32::from(count))
                        .ok_or(FsError::Invalid)?;
                    let mut leaf_post = Ext2BlockBuf::try_new_zeroed(block_size_usize)?;
                    leaf_post.copy_from_slice(&leaf_pre);
                    if ext_len == count {
                        let off = EXT4_EXT_HEADER_SIZE + last * EXT4_EXT_ENTRY_SIZE;
                        leaf_post[off..off + EXT4_EXT_ENTRY_SIZE].fill(0);
                        hdr.entries -= 1;
                        encode_header(&mut leaf_post, hdr);
                    } else {
                        let updated = if ext.is_unwritten() {
                            Ext4Extent::unwritten(ext.logical, ext_len - count, phys_base)?
                        } else {
                            Ext4Extent::written(ext.logical, ext_len - count, phys_base)
                        };
                        encode_extent(&mut leaf_post, last, updated);
                    }
                    let first_freed_blk = ext_end - u64::from(count);
                    let step_size = disk_size
                        .min(first_freed_blk.saturating_mul(block_size))
                        .max(new_size);
                    let mut next_raw = *raw_guard;
                    next_raw.blocks_lo = next_raw
                        .blocks_lo
                        .checked_sub(freed_units)
                        .ok_or(FsError::Invalid)?;
                    next_raw.size_lo = step_size as u32;
                    next_raw.size_high_or_dir_acl = (step_size >> 32) as u32;
                    next_raw.mtime = ts;
                    next_raw.ctime = ts;
                    let mut tx = ExtentTxBuilder::try_new(block_size_usize)?;
                    tx.stage_block_free(self, freed_phys, u32::from(count), scratch)?;
                    tx.stage_home(lb, &leaf_pre, &leaf_post)?;
                    let before = raw_guard.blocks_lo;
                    let result = tx.commit_with_inode(
                        self,
                        journal,
                        inode.ino as u32,
                        inode_target,
                        raw_guard,
                        &next_raw,
                        None,
                        scratch,
                    );
                    if raw_guard.blocks_lo != before {
                        inode.publish_freed_run(self, ext_end, count);
                        inode.discard_dirty_from_locked(self, step_size);
                        inode.sync_dirty_ts_after_metadata_change(ts);
                        let prev_size = inode.size.swap(step_size, Ordering::AcqRel);
                        let clear_end = cached_upper.max(prev_size);
                        if clear_end > step_size {
                            inode.zero_cached_range(step_size, clear_end, true);
                        }
                        cached_upper = step_size;
                        disk_size = step_size;
                        committed_any_step = true;
                    }
                    result?;
                    continue;
                }
                break;
            } else {
                // Depth-0 inline root: same group-local suffix as an external leaf.
                let mut root_buf = root_bytes(raw_guard);
                let mut hdr = decode_header(&root_buf)?;
                let last = usize::from(hdr.entries - 1);
                let ext = decode_extent(&root_buf, last)?;
                let ext_len = ext.len();
                let ext_end = ext.logical_end()?;
                if ext_end <= first_freed {
                    break;
                }
                let phys_base = ext.physical()?;
                let tail_len = (ext_end - first_freed).min(u64::from(ext_len)) as u32;
                let first_phys = phys_base
                    .checked_add(u32::from(ext_len) - tail_len)
                    .ok_or(FsError::Invalid)?;
                let (freed_phys, count) =
                    self.extent_free_run(first_phys, tail_len, true, journal)?;
                let freed_units = units
                    .checked_mul(u32::from(count))
                    .ok_or(FsError::Invalid)?;
                if ext_len == count {
                    let off = EXT4_EXT_HEADER_SIZE + last * EXT4_EXT_ENTRY_SIZE;
                    root_buf[off..off + EXT4_EXT_ENTRY_SIZE].fill(0);
                    hdr.entries -= 1;
                    encode_header(&mut root_buf, hdr);
                } else {
                    let updated = if ext.is_unwritten() {
                        Ext4Extent::unwritten(ext.logical, ext_len - count, phys_base)?
                    } else {
                        Ext4Extent::written(ext.logical, ext_len - count, phys_base)
                    };
                    encode_extent(&mut root_buf, last, updated);
                }
                let first_freed_blk = ext_end - u64::from(count);
                let step_size = disk_size
                    .min(first_freed_blk.saturating_mul(block_size))
                    .max(new_size);
                let mut next_raw = *raw_guard;
                write_root_bytes(&mut next_raw, &root_buf);
                next_raw.blocks_lo = next_raw
                    .blocks_lo
                    .checked_sub(freed_units)
                    .ok_or(FsError::Invalid)?;
                next_raw.size_lo = step_size as u32;
                next_raw.size_high_or_dir_acl = (step_size >> 32) as u32;
                next_raw.mtime = ts;
                next_raw.ctime = ts;
                let mut tx = ExtentTxBuilder::try_new(block_size_usize)?;
                tx.stage_block_free(self, freed_phys, u32::from(count), scratch)?;
                let before = raw_guard.blocks_lo;
                let result = tx.commit_with_inode(
                    self,
                    journal,
                    inode.ino as u32,
                    inode_target,
                    raw_guard,
                    &next_raw,
                    None,
                    scratch,
                );
                if raw_guard.blocks_lo != before {
                    inode.publish_freed_run(self, ext_end, count);
                    inode.discard_dirty_from_locked(self, step_size);
                    inode.sync_dirty_ts_after_metadata_change(ts);
                    let prev_size = inode.size.swap(step_size, Ordering::AcqRel);
                    let clear_end = cached_upper.max(prev_size);
                    if clear_end > step_size {
                        inode.zero_cached_range(step_size, clear_end, true);
                    }
                    cached_upper = step_size;
                    disk_size = step_size;
                    committed_any_step = true;
                }
                result?;
            }
        }

        // Pre-allocate and stage the final inode transaction AND prepare any
        // retained partial-block zeroed image BEFORE touching disk so NoMem,
        // Busy, NotSupported, or VirtIO DMA precommit failure never corrupts
        // bytes below the preserved EOF.
        let need_final_tx = disk_size != new_size || !committed_any_step;
        let mut tail_buf = None;
        let mut tail_phys = 0u32;
        let offset_in_block = (new_size % block_size) as usize;
        if offset_in_block != 0 && new_size < disk_size {
            let file_block = u32::try_from(new_size / block_size).map_err(|_| FsError::Invalid)?;
            if let Some(phys) = self.map_extent_block(raw_guard, file_block, &[], &[], scratch)? {
                let mut buf = Ext2BlockBuf::try_new_zeroed(block_size_usize)?;
                self.read_block(phys, &mut buf)?;
                buf[offset_in_block..].fill(0);
                tail_phys = phys;
                tail_buf = Some(buf);
            }
        }
        let final_tx = if need_final_tx {
            let mut next_raw = *raw_guard;
            next_raw.size_lo = new_size as u32;
            next_raw.size_high_or_dir_acl = (new_size >> 32) as u32;
            next_raw.mtime = ts;
            next_raw.ctime = ts;
            let mut tx = ExtentTxBuilder::try_new(block_size_usize)?;
            tx.stage_inode_preflight(self, journal, inode_target, &next_raw, scratch)?;
            Some((tx, next_raw))
        } else {
            None
        };

        // Publish final size, timestamps, and ordered partial-block zeroing
        // atomically through JBD2 (`ordered_data` writes the zeroed tail block
        // before the ordering barrier and poisons on mid-write failure).
        let result = if let Some((tx, next_raw)) = final_tx {
            let ordered = tail_buf.as_deref().map(|bytes| (tail_phys, bytes));
            let res = tx.commit_staged_inode(
                self,
                journal,
                inode.ino as u32,
                raw_guard,
                &next_raw,
                ordered,
                scratch,
            );
            if res.is_err()
                && (disk_size == new_size
                    || raw_guard.size_lo != next_raw.size_lo
                    || raw_guard.size_high_or_dir_acl != next_raw.size_high_or_dir_acl)
            {
                return res;
            }
            res
        } else {
            Ok(())
        };
        if tail_buf.is_some() {
            inode.zero_cached_range(new_size, first_freed * block_size, false);
        }
        inode.discard_dirty_from_locked(self, new_size);
        inode.sync_dirty_ts_after_metadata_change(ts);
        let prev_size = inode.size.swap(new_size, Ordering::AcqRel);
        let zero_end = cached_upper.max(prev_size);
        if zero_end > new_size {
            inode.zero_cached_range(new_size, zero_end, true);
        }
        result
    }

    /// Punch a hole in `[offset, punch_end)` on an `EXT4_EXTENTS_FL` inode
    /// (`FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE`): zeroes any partial
    /// head/tail blocks in place and reclaims all fully covered data blocks
    /// (plus any external extent leaf blocks that become empty) atomically
    /// through JBD2 while leaving `i_size` unchanged.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn extent_punch_hole_locked(
        &self,
        inode: &Ext2Inode,
        raw_guard: &mut Ext2InodeRaw,
        journal: &mut Ext2Journal,
        inode_target: InodeWriteTarget,
        scratch: &mut Ext2MutationScratch,
        offset: u64,
        punch_end: u64,
        ts: u32,
        quota: Ext2AllocationQuota,
        slice: &mut ReclaimSlice,
    ) -> Result<(), FsError> {
        let block_size = u64::from(self.block_size);
        let block_size_usize = self.block_size as usize;

        if offset >= punch_end {
            return Ok(());
        }

        if journal.pending_txs > 0 {
            self.checkpoint_pending_journal(journal, scratch)?;
        }

        // 1. Ordered-data zeroing of partial head/tail blocks in place,
        //    updating `PAGE_CACHE` incrementally per exact mutated sub-range so
        //    mid-operation errors never corrupt un-punched cached blocks.
        //    Once the first partial block is mutated, `zeroed_guard` poisons
        //    fail-closed if any intervening lookup, read, write, or barrier fails.
        let mut zeroed_guard = super::Ext2DataPublication {
            faulted: &self.io_faulted,
            pending: false,
        };
        let head_off = (offset % block_size) as usize;
        if head_off != 0 {
            let head_blk = u32::try_from(offset / block_size).map_err(|_| FsError::Invalid)?;
            let head_end = (punch_end
                .min((u64::from(head_blk) + 1).saturating_mul(block_size))
                .saturating_sub(u64::from(head_blk).saturating_mul(block_size)))
                as usize;
            if let Some(phys) = self.map_extent_block(raw_guard, head_blk, &[], &[], scratch)? {
                self.read_block(phys, scratch.block_mut())?;
                scratch.block_mut()[head_off..head_end].fill(0);
                if let Err(error) = self.write_block(phys, scratch.block()) {
                    if !Self::is_clean_presubmit_error(error) {
                        self.io_faulted.store(true, Ordering::Release);
                    }
                    return Err(error);
                }
                inode.zero_cached_range(
                    offset,
                    u64::from(head_blk)
                        .saturating_mul(block_size)
                        .saturating_add(head_end as u64),
                    false,
                );
                zeroed_guard.pending = true;
            }
        }
        let tail_off = (punch_end % block_size) as usize;
        if tail_off != 0 && (head_off == 0 || punch_end / block_size != offset / block_size) {
            let tail_blk = u32::try_from(punch_end / block_size).map_err(|_| FsError::Invalid)?;
            let tail_phys = match self.map_extent_block(raw_guard, tail_blk, &[], &[], scratch) {
                Ok(phys) => phys,
                Err(error) => {
                    if zeroed_guard.pending && Self::is_clean_presubmit_error(error) {
                        return Err(FsError::Io);
                    }
                    return Err(error);
                }
            };
            if let Some(phys) = tail_phys {
                if let Err(error) = self.read_block(phys, scratch.block_mut()) {
                    if zeroed_guard.pending && Self::is_clean_presubmit_error(error) {
                        return Err(FsError::Io);
                    }
                    return Err(error);
                }
                scratch.block_mut()[..tail_off].fill(0);
                if let Err(error) = self.write_block(phys, scratch.block()) {
                    if zeroed_guard.pending || !Self::is_clean_presubmit_error(error) {
                        self.io_faulted.store(true, Ordering::Release);
                        return Err(if Self::is_clean_presubmit_error(error) {
                            FsError::Io
                        } else {
                            error
                        });
                    }
                    return Err(error);
                }
                inode.zero_cached_range(
                    u64::from(tail_blk).saturating_mul(block_size),
                    punch_end,
                    false,
                );
                zeroed_guard.pending = true;
            }
        }
        let zeroed_any = zeroed_guard.pending;
        if zeroed_guard.pending {
            if let Err(error) = self.flush_internal_barrier() {
                return Err(if Self::is_clean_presubmit_error(error) {
                    FsError::Io
                } else {
                    error
                });
            }
            zeroed_guard.pending = false;
        }

        // 2. Reclaim every fully aligned block in `[full_start, full_end)`.
        let full_start = offset.div_ceil(block_size);
        let full_end = punch_end / block_size;
        let units = inode_block_units(raw_guard, self.block_size);
        let mut freed_any = false;

        let mut cursor_blk = full_start;
        while cursor_blk < full_end {
            let Ok(cur_u32) = u32::try_from(cursor_blk) else {
                break;
            };
            let Some((ext_logical, _ext_phys, ext_len)) =
                self.next_any_extent_from(raw_guard, cur_u32, scratch)?
            else {
                break;
            };
            let ext_start = u64::from(ext_logical);
            if ext_start >= full_end {
                break;
            }
            let ext_end = ext_start.saturating_add(u64::from(ext_len));
            let cut_start = ext_start.max(cursor_blk);
            let cut_end = ext_end.min(full_end);
            if cut_start >= cut_end {
                cursor_blk = ext_end;
                continue;
            }

            if !slice.take() {
                let rem_blocks = full_end.saturating_sub(cut_start).min(u64::from(u32::MAX));
                let ext_rem = cut_end.saturating_sub(cut_start).min(u64::from(u32::MAX));
                slice.note_progress_floor((rem_blocks << 32) | ext_rem);
                return Ok(());
            }
            let target_blk = u32::try_from(cut_start).map_err(|_| FsError::Invalid)?;
            let (path, path_len) = self.extent_find_path(raw_guard, target_blk, scratch)?;
            let leaf_level = path[path_len - 1];

            let mut leaf_pre = Ext2BlockBuf::try_new_zeroed(block_size_usize)?;
            let mut root_buf = root_bytes(raw_guard);
            let leaf_slice: &[u8] = if let Some(lb) = leaf_level.block {
                self.read_physical_block(lb, &mut leaf_pre)?;
                &leaf_pre
            } else {
                &root_buf
            };
            let mut hdr = decode_header(leaf_slice)?;
            let Some(ext_idx) = (0..usize::from(hdr.entries)).find(|&i| {
                decode_extent(leaf_slice, i)
                    .ok()
                    .is_some_and(|e| e.logical == ext_logical)
            }) else {
                return Err(FsError::Invalid);
            };
            let ext = decode_extent(leaf_slice, ext_idx)?;
            let len = ext.len();
            let phys_base = ext.physical()?;
            let is_unwritten = ext.is_unwritten();

            // Splitting an extent strictly in the middle needs one extra slot in the leaf.
            let is_middle_split = ext_start < cut_start && cut_end < ext_end;
            if is_middle_split && hdr.entries >= hdr.max {
                self.extent_split_node(
                    inode.ino as u32,
                    raw_guard,
                    journal,
                    inode_target,
                    &path[..path_len],
                    path_len - 1,
                    quota,
                    scratch,
                )?;
                continue;
            }

            let make_ext = |logical: u32, elen: u16, phys: u32| -> Result<Ext4Extent, FsError> {
                if is_unwritten {
                    Ext4Extent::unwritten(logical, elen, phys)
                } else {
                    Ok(Ext4Extent::written(logical, elen, phys))
                }
            };

            // Trim from the right when a suffix spans several groups, so a
            // group boundary never forces an extra split in a full leaf.
            let suffix = cut_start != ext_start && cut_end == ext_end;
            let first_phys = phys_base
                .checked_add(u32::try_from(cut_start - ext_start).map_err(|_| FsError::Invalid)?)
                .ok_or(FsError::Invalid)?;
            let (freed_phys, count) = self.extent_free_run(
                first_phys,
                u32::try_from(cut_end - cut_start).map_err(|_| FsError::Invalid)?,
                suffix,
                journal,
            )?;
            let freed_logical = if suffix {
                ext_end - u64::from(count)
            } else {
                cut_start
            };
            let after = freed_logical + u64::from(count);
            let freed_units = units
                .checked_mul(u32::from(count))
                .ok_or(FsError::Invalid)?;
            let next_cursor = if suffix { cursor_blk } else { after };
            let edit_leaf = |bytes: &mut [u8], hdr: &mut Ext4ExtentHeader| -> Result<(), FsError> {
                if count == len {
                    shift_entries_left(bytes, usize::from(hdr.entries), ext_idx, 1);
                    hdr.entries -= 1;
                    encode_header(bytes, *hdr);
                } else if cut_start == ext_start {
                    let right = make_ext(
                        u32::try_from(after).map_err(|_| FsError::Invalid)?,
                        len - count,
                        phys_base
                            .checked_add(u32::from(count))
                            .ok_or(FsError::Invalid)?,
                    )?;
                    encode_extent(bytes, ext_idx, right);
                } else if suffix {
                    encode_extent(
                        bytes,
                        ext_idx,
                        make_ext(ext.logical, len - count, phys_base)?,
                    );
                } else {
                    let left_len =
                        u16::try_from(cut_start - ext_start).map_err(|_| FsError::Invalid)?;
                    let left = make_ext(ext.logical, left_len, phys_base)?;
                    let right = make_ext(
                        u32::try_from(after).map_err(|_| FsError::Invalid)?,
                        u16::try_from(ext_end - after).map_err(|_| FsError::Invalid)?,
                        freed_phys
                            .checked_add(u32::from(count))
                            .ok_or(FsError::Invalid)?,
                    )?;
                    shift_entries_right(bytes, usize::from(hdr.entries), ext_idx + 1, 1);
                    encode_extent(bytes, ext_idx, left);
                    encode_extent(bytes, ext_idx + 1, right);
                    hdr.entries += 1;
                    encode_header(bytes, *hdr);
                }
                Ok(())
            };

            let emptied_external_leaf = if let Some(lb) = leaf_level.block {
                // Fail closed BEFORE committing an external leaf with `entries == 0`
                // if its external parent index has only 1 entry (cannot be unlinked
                // without leaving an invalid empty external internal node; deep
                // branch pruning is rightmost-only for truncate/orphan reclaim, so
                // interior or post-rotation unary branches intentionally return
                // `NotSupported` here).
                if count == len && hdr.entries == 1 {
                    let parent = path[path_len - 2];
                    if let Some(pb) = parent.block {
                        self.read_physical_block(pb, scratch.block_mut())?;
                        if decode_header(scratch.block())?.entries <= 1 {
                            return Err(FsError::NotSupported);
                        }
                    }
                }

                let mut leaf_post = Ext2BlockBuf::try_new_zeroed(block_size_usize)?;
                leaf_post.copy_from_slice(&leaf_pre);

                edit_leaf(&mut leaf_post, &mut hdr)?;
                let mut next_raw = *raw_guard;
                next_raw.blocks_lo = next_raw
                    .blocks_lo
                    .checked_sub(freed_units)
                    .ok_or(FsError::Invalid)?;
                next_raw.mtime = ts;
                next_raw.ctime = ts;
                let mut tx = ExtentTxBuilder::try_new(block_size_usize)?;
                tx.stage_block_free(self, freed_phys, u32::from(count), scratch)?;
                tx.stage_home(lb, &leaf_pre, &leaf_post)?;

                // Keep parent `ei_block` synchronized with the leaf's first extent
                // (`e2fsck` `PR_1_EXTENT_INDEX_START_INVALID` invariant).
                let mut need_ancestor_fixup: Option<u32> = None;
                if ext_idx == 0 && hdr.entries > 0 {
                    let new_first = decode_extent(&leaf_post, 0)?.logical;
                    if new_first != ext.logical {
                        let parent = path[path_len - 2];
                        if let Some(pb) = parent.block {
                            let mut p_pre = Ext2BlockBuf::try_new_zeroed(block_size_usize)?;
                            self.read_physical_block(pb, &mut p_pre)?;
                            let mut idx = decode_idx(&p_pre, parent.idx_pos)?;
                            if idx.logical != new_first {
                                let mut p_post = Ext2BlockBuf::try_new_zeroed(block_size_usize)?;
                                p_post.copy_from_slice(&p_pre);
                                idx.logical = new_first;
                                encode_idx(&mut p_post, parent.idx_pos, idx);
                                tx.stage_home(pb, &p_pre, &p_post)?;
                                if path_len > 2 && parent.idx_pos == 0 {
                                    need_ancestor_fixup = Some(new_first);
                                }
                            }
                        } else {
                            let mut rbuf = root_bytes(&next_raw);
                            let mut idx = decode_idx(&rbuf, parent.idx_pos)?;
                            if idx.logical != new_first {
                                idx.logical = new_first;
                                encode_idx(&mut rbuf, parent.idx_pos, idx);
                                write_root_bytes(&mut next_raw, &rbuf);
                            }
                        }
                    }
                }

                let prev_blocks_lo = raw_guard.blocks_lo;
                let commit_res = tx.commit_with_inode(
                    self,
                    journal,
                    inode.ino as u32,
                    inode_target,
                    raw_guard,
                    &next_raw,
                    None,
                    scratch,
                );
                if commit_res.is_ok() || raw_guard.blocks_lo != prev_blocks_lo {
                    inode.zero_cached_range(
                        freed_logical.saturating_mul(block_size),
                        after.saturating_mul(block_size),
                        false,
                    );
                }
                commit_res?;

                // For depth >= 2 trees where the parent's slot 0 advanced,
                // propagate `new_first` upward to ancestor index blocks.
                if let Some(new_first) = need_ancestor_fixup {
                    let mut fix_tx = ExtentTxBuilder::try_new(block_size_usize)?;
                    let mut fix_raw = *raw_guard;
                    for lvl in (0..path_len - 2).rev() {
                        let anc = path[lvl];
                        if let Some(ab) = anc.block {
                            let mut a_pre = Ext2BlockBuf::try_new_zeroed(block_size_usize)?;
                            self.read_physical_block(ab, &mut a_pre)?;
                            let mut idx = decode_idx(&a_pre, anc.idx_pos)?;
                            if idx.logical != new_first {
                                let mut a_post = Ext2BlockBuf::try_new_zeroed(block_size_usize)?;
                                a_post.copy_from_slice(&a_pre);
                                idx.logical = new_first;
                                encode_idx(&mut a_post, anc.idx_pos, idx);
                                fix_tx.stage_home(ab, &a_pre, &a_post)?;
                            }
                        } else {
                            let mut rbuf = root_bytes(&fix_raw);
                            let mut idx = decode_idx(&rbuf, anc.idx_pos)?;
                            if idx.logical != new_first {
                                idx.logical = new_first;
                                encode_idx(&mut rbuf, anc.idx_pos, idx);
                                write_root_bytes(&mut fix_raw, &rbuf);
                            }
                        }
                        if anc.idx_pos != 0 {
                            break;
                        }
                    }
                    fix_tx.commit_with_inode(
                        self,
                        journal,
                        inode.ino as u32,
                        inode_target,
                        raw_guard,
                        &fix_raw,
                        None,
                        scratch,
                    )?;
                }

                hdr.entries == 0
            } else {
                edit_leaf(&mut root_buf, &mut hdr)?;
                let mut next_raw = *raw_guard;
                write_root_bytes(&mut next_raw, &root_buf);
                next_raw.blocks_lo = next_raw
                    .blocks_lo
                    .checked_sub(freed_units)
                    .ok_or(FsError::Invalid)?;
                next_raw.mtime = ts;
                next_raw.ctime = ts;
                let mut tx = ExtentTxBuilder::try_new(block_size_usize)?;
                tx.stage_block_free(self, freed_phys, u32::from(count), scratch)?;
                let prev_blocks_lo = raw_guard.blocks_lo;
                let commit_res = tx.commit_with_inode(
                    self,
                    journal,
                    inode.ino as u32,
                    inode_target,
                    raw_guard,
                    &next_raw,
                    None,
                    scratch,
                );
                if commit_res.is_ok() || raw_guard.blocks_lo != prev_blocks_lo {
                    inode.zero_cached_range(
                        freed_logical.saturating_mul(block_size),
                        after.saturating_mul(block_size),
                        false,
                    );
                }
                commit_res?;
                false
            };
            freed_any = true;
            cursor_blk = next_cursor;

            // Unlink and reclaim an external extent leaf that just became empty.
            if emptied_external_leaf {
                if let Some(lb) = leaf_level.block {
                    let parent = path[path_len - 2];
                    let can_unlink = if let Some(pb) = parent.block {
                        self.read_physical_block(pb, scratch.block_mut())?;
                        decode_header(scratch.block())?.entries > 1
                    } else {
                        true
                    };
                    if can_unlink {
                        let mut tx = ExtentTxBuilder::try_new(block_size_usize)?;
                        tx.mapping_delta = -1;
                        tx.stage_block_free(self, lb, 1, scratch)?;
                        let mut next_raw = *raw_guard;
                        let mut unlink_ancestor_fixup: Option<u32> = None;
                        if let Some(pb) = parent.block {
                            let mut p_pre = Ext2BlockBuf::try_new_zeroed(block_size_usize)?;
                            self.read_physical_block(pb, &mut p_pre)?;
                            let mut p_post = Ext2BlockBuf::try_new_zeroed(block_size_usize)?;
                            p_post.copy_from_slice(&p_pre);
                            let mut ph = decode_header(&p_post)?;
                            shift_entries_left(
                                &mut p_post,
                                usize::from(ph.entries),
                                parent.idx_pos,
                                1,
                            );
                            ph.entries -= 1;
                            encode_header(&mut p_post, ph);
                            tx.stage_home(pb, &p_pre, &p_post)?;
                            if path_len > 2 && parent.idx_pos == 0 && ph.entries > 0 {
                                unlink_ancestor_fixup = Some(decode_idx(&p_post, 0)?.logical);
                            }
                        } else {
                            let mut rbuf = root_bytes(&next_raw);
                            let mut ph = decode_header(&rbuf)?;
                            shift_entries_left(
                                &mut rbuf,
                                usize::from(ph.entries),
                                parent.idx_pos,
                                1,
                            );
                            ph.entries -= 1;
                            if ph.entries == 0 {
                                ph.depth = 0;
                            }
                            encode_header(&mut rbuf, ph);
                            write_root_bytes(&mut next_raw, &rbuf);
                        }
                        next_raw.blocks_lo = next_raw
                            .blocks_lo
                            .checked_sub(units)
                            .ok_or(FsError::Invalid)?;
                        next_raw.mtime = ts;
                        next_raw.ctime = ts;
                        tx.commit_with_inode(
                            self,
                            journal,
                            inode.ino as u32,
                            inode_target,
                            raw_guard,
                            &next_raw,
                            None,
                            scratch,
                        )?;
                        if let Some(new_first) = unlink_ancestor_fixup {
                            let mut fix_tx = ExtentTxBuilder::try_new(block_size_usize)?;
                            let mut fix_raw = *raw_guard;
                            for lvl in (0..path_len - 2).rev() {
                                let anc = path[lvl];
                                if let Some(ab) = anc.block {
                                    let mut a_pre = Ext2BlockBuf::try_new_zeroed(block_size_usize)?;
                                    self.read_physical_block(ab, &mut a_pre)?;
                                    let mut idx = decode_idx(&a_pre, anc.idx_pos)?;
                                    if idx.logical != new_first {
                                        let mut a_post =
                                            Ext2BlockBuf::try_new_zeroed(block_size_usize)?;
                                        a_post.copy_from_slice(&a_pre);
                                        idx.logical = new_first;
                                        encode_idx(&mut a_post, anc.idx_pos, idx);
                                        fix_tx.stage_home(ab, &a_pre, &a_post)?;
                                    }
                                } else {
                                    let mut rbuf = root_bytes(&fix_raw);
                                    let mut idx = decode_idx(&rbuf, anc.idx_pos)?;
                                    if idx.logical != new_first {
                                        idx.logical = new_first;
                                        encode_idx(&mut rbuf, anc.idx_pos, idx);
                                        write_root_bytes(&mut fix_raw, &rbuf);
                                    }
                                }
                                if anc.idx_pos != 0 {
                                    break;
                                }
                            }
                            fix_tx.commit_with_inode(
                                self,
                                journal,
                                inode.ino as u32,
                                inode_target,
                                raw_guard,
                                &fix_raw,
                                None,
                                scratch,
                            )?;
                        }
                    }
                }
            }
        }

        if zeroed_any && !freed_any {
            let mut next_raw = *raw_guard;
            next_raw.mtime = ts;
            next_raw.ctime = ts;
            let tx = ExtentTxBuilder::try_new(block_size_usize)?;
            tx.commit_with_inode(
                self,
                journal,
                inode.ino as u32,
                inode_target,
                raw_guard,
                &next_raw,
                None,
                scratch,
            )?;
        }

        inode.zero_cached_range(offset, punch_end, false);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use block::{Bio, BlockDevice, BlockError, DurabilityGuarantee};

    struct MemBlockDev {
        data: Mutex<Vec<u8>>,
        durable: Mutex<Vec<u8>>,
        before_bitmap: Mutex<Option<Vec<u8>>>,
        before_block: Mutex<Option<(u32, Vec<u8>)>>,
        write_count: AtomicUsize,
        coalesce: bool,
        pressure: Mutex<Option<(usize, usize, BlockError)>>,
        failed_ops: Mutex<Option<Vec<(bool, u64, usize)>>>,
        fail_read_sector: core::sync::atomic::AtomicU64,
        #[cfg(feature = "host_harness")]
        pause_bitmap: AtomicUsize,
    }

    impl MemBlockDev {
        fn new(bytes: Vec<u8>) -> Self {
            Self {
                durable: Mutex::new(bytes.clone()),
                data: Mutex::new(bytes),
                before_bitmap: Mutex::new(None),
                before_block: Mutex::new(None),
                write_count: AtomicUsize::new(0),
                coalesce: false,
                pressure: Mutex::new(None),
                failed_ops: Mutex::new(None),
                fail_read_sector: core::sync::atomic::AtomicU64::new(u64::MAX),
                #[cfg(feature = "host_harness")]
                pause_bitmap: AtomicUsize::new(0),
            }
        }

        fn durable_snapshot(&self) -> Vec<u8> {
            self.durable.lock().clone()
        }

        fn before_request(&self) -> Result<(), BlockError> {
            if let Some((skip, remaining, error)) = self.pressure.lock().as_mut() {
                if *skip > 0 {
                    *skip -= 1;
                } else if *remaining > 0 {
                    *remaining -= 1;
                    return Err(*error);
                }
            }
            Ok(())
        }

        fn record_failure(&self, is_flush: bool, sector: u64, len: usize) {
            if let Some(log) = self.failed_ops.lock().as_mut() {
                log.try_reserve(1).unwrap();
                // lint-fallible: PREALLOCATED(one test failure log entry)
                log.push((is_flush, sector, len));
            }
        }
    }

    impl BlockDevice for MemBlockDev {
        fn name(&self) -> &str {
            "ext4test0"
        }
        fn supports_coalesced_write(&self) -> bool {
            self.coalesce
        }
        fn sector_size(&self) -> u32 {
            512
        }
        fn capacity_sectors(&self) -> u64 {
            (self.data.lock().len() / 512) as u64
        }
        fn is_read_only(&self) -> bool {
            false
        }
        fn durability(&self) -> DurabilityGuarantee {
            DurabilityGuarantee::FlushBarrier
        }
        fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
            if sector == self.fail_read_sector.load(Ordering::Acquire) {
                return Err(BlockError::Io);
            }
            let off = (sector as usize) * 512;
            let guard = self.data.lock();
            if off + buf.len() > guard.len() {
                return Err(BlockError::Invalid);
            }
            buf.copy_from_slice(&guard[off..off + buf.len()]);
            Ok(buf.len())
        }
        fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
            if let Err(err) = self.before_request() {
                self.record_failure(false, sector, buf.len());
                return Err(err);
            }
            let off = (sector as usize) * 512;
            let mut guard = self.data.lock();
            if off + buf.len() > guard.len() {
                return Err(BlockError::Invalid);
            }
            if off == 2 * 4096 {
                #[cfg(feature = "host_harness")]
                if self
                    .pause_bitmap
                    .compare_exchange(1, 2, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    extern crate std;
                    let start = std::time::Instant::now();
                    while self.pause_bitmap.load(Ordering::Acquire) == 2 {
                        assert!(
                            start.elapsed() < std::time::Duration::from_secs(10),
                            "other mount blocked"
                        );
                        std::thread::yield_now();
                    }
                }
                if let Some(snap) = self.before_bitmap.lock().as_mut() {
                    if snap.is_empty() {
                        snap.try_reserve_exact(guard.len()).unwrap();
                        // lint-fallible: PREALLOCATED(image length reserved above)
                        snap.extend_from_slice(&guard);
                    }
                }
            }
            if let Some((target_block, snap)) = self.before_block.lock().as_mut() {
                if off == (*target_block as usize) * 4096 && snap.is_empty() {
                    snap.try_reserve_exact(guard.len()).unwrap();
                    // lint-fallible: PREALLOCATED(image length reserved above)
                    snap.extend_from_slice(&guard);
                }
            }
            guard[off..off + buf.len()].copy_from_slice(buf);
            // lint-fetch-add: allow
            self.write_count.fetch_add(1, Ordering::Relaxed);
            Ok(buf.len())
        }
        fn flush(&self) -> Result<(), BlockError> {
            if let Err(err) = self.before_request() {
                self.record_failure(true, 0, 0);
                return Err(err);
            }
            let live = self.data.lock();
            self.durable.lock().copy_from_slice(&live);
            Ok(())
        }
        fn submit_bio(&self, _bio: Bio) -> Result<(), BlockError> {
            Err(BlockError::NotSupported)
        }
    }

    /// Build a minimal valid 4 KiB-block ext4 image with `EXTENTS | 64BIT | FLEX_BG`,
    /// 64-byte group descriptors, 256-byte inodes, extent-mapped root dir & journal inode.
    fn build_ext4_test_image() -> Vec<u8> {
        build_ext4_seeded_image(1)
    }

    fn build_ext4_seeded_image(seed_blocks: u16) -> Vec<u8> {
        build_ext4_seeded_image_with_journal(seed_blocks, 16)
    }

    fn build_ext4_seeded_image_with_journal(seed_blocks: u16, journal_blocks: u32) -> Vec<u8> {
        const BLK: usize = 4096;
        let total_blocks = 128 + u32::from(seed_blocks - 1);
        const INODE_SIZE: u16 = 256;
        const INODES_COUNT: u32 = 64;
        const JOURNAL_START: u32 = 12;
        const ROOT_DIR_BLOCK: u32 = 10;
        const SEED_FILE_BLOCK: u32 = 11;

        let mut img = Vec::new();
        img.try_reserve_exact(total_blocks as usize * BLK).unwrap();
        img.resize(total_blocks as usize * BLK, 0u8);

        // Superblock at byte 1024 (block 0).
        let mut sb = Ext2Superblock {
            inodes_count: INODES_COUNT,
            blocks_count: total_blocks,
            r_blocks_count: 0,
            free_blocks_count: total_blocks - (JOURNAL_START + journal_blocks),
            free_inodes_count: INODES_COUNT - 11,
            first_data_block: 0,
            log_block_size: 2, // 4096
            log_frag_size: 2,
            blocks_per_group: total_blocks,
            frags_per_group: total_blocks,
            inodes_per_group: INODES_COUNT,
            mtime: 0,
            wtime: 0,
            mnt_count: 0,
            max_mnt_count: -1,
            magic: EXT2_SUPER_MAGIC,
            state: 1,
            errors: 1,
            minor_rev_level: 0,
            lastcheck: 0,
            checkinterval: 0,
            creator_os: EXT2_OS_LINUX,
            rev_level: 1,
            def_resuid: 0,
            def_resgid: 0,
            first_ino: 11,
            inode_size: INODE_SIZE,
            block_group_nr: 0,
            feature_compat: EXT3_FEATURE_COMPAT_HAS_JOURNAL,
            feature_incompat: EXT2_FEATURE_INCOMPAT_FILETYPE
                | EXT4_FEATURE_INCOMPAT_EXTENTS
                | EXT4_FEATURE_INCOMPAT_64BIT
                | EXT4_FEATURE_INCOMPAT_FLEX_BG,
            feature_ro_compat: EXT2_FEATURE_RO_COMPAT_SPARSE_SUPER
                | EXT2_FEATURE_RO_COMPAT_LARGE_FILE
                | EXT4_FEATURE_RO_COMPAT_HUGE_FILE
                | EXT4_FEATURE_RO_COMPAT_DIR_NLINK
                | EXT4_FEATURE_RO_COMPAT_EXTRA_ISIZE,
            uuid: [0x42; 16],
            volume_name: [0; 16],
            last_mounted: [0; 64],
            algo_bitmap: 0,
            prealloc_blocks: 0,
            prealloc_dir_blocks: 0,
            reserved_gdt_blocks: 0,
            journal_uuid: [0; 16],
            journal_inum: 8,
            journal_dev: 0,
            last_orphan: 0,
            _padding: [0; 788],
        };
        // Set s_desc_size = 64 at `_padding[18..20]`.
        sb._padding[18..20].copy_from_slice(&64u16.to_le_bytes());
        let sb_bytes =
            unsafe { core::slice::from_raw_parts(&sb as *const Ext2Superblock as *const u8, 1024) };
        img[1024..2048].copy_from_slice(sb_bytes);

        // Block 1: 64-byte group descriptor (low 32 bytes populated, high 32 bytes zero).
        // Layout:
        // 0: superblock, 1: BGDT, 2: block bitmap, 3: inode bitmap, 4..8: inode table (64 * 256 / 4096 = 4 blocks)
        // 8..10: unused structural gap? Keep tightly packed:
        // 0: SB, 1: BGDT, 2: blk_bmp, 3: ino_bmp, 4..8: inode_table (4..=7), 10: root dir, 11: seed file, 12..28: journal.
        // Mark blocks 0..28 allocated except 8..10 -> let's pack tightly:
        // 0: SB, 1: BGDT, 2: blk_bmp, 3: ino_bmp, 4..8: inode_table (blocks 4,5,6,7),
        // 8: root dir, 9: seed file, 10..26: journal (16 blocks).
        let root_dir_blk: u32 = 8;
        let j_start: u32 = 10;
        let seed_blk: u32 = if seed_blocks == 1 {
            9
        } else {
            j_start + journal_blocks
        };
        let used_blocks: u32 = if seed_blocks == 1 {
            10 + journal_blocks
        } else {
            9 + journal_blocks + u32::from(seed_blocks)
        };
        let _ = (ROOT_DIR_BLOCK, SEED_FILE_BLOCK, JOURNAL_START);

        // Account for the variable-length seed and the journal.
        sb.free_blocks_count = total_blocks - used_blocks;
        let sb_bytes =
            unsafe { core::slice::from_raw_parts(&sb as *const Ext2Superblock as *const u8, 1024) };
        img[1024..2048].copy_from_slice(sb_bytes);

        let gd = Ext2GroupDesc {
            block_bitmap: 2,
            inode_bitmap: 3,
            inode_table: 4,
            free_blocks_count: (total_blocks - used_blocks) as u16,
            free_inodes_count: (INODES_COUNT - 11) as u16,
            used_dirs_count: 1,
            pad: 0,
            reserved: [0; 12],
        };
        let gd_bytes =
            unsafe { core::slice::from_raw_parts(&gd as *const Ext2GroupDesc as *const u8, 32) };
        img[BLK..BLK + 32].copy_from_slice(gd_bytes);

        // Keep the journal at `j_start..j_start + journal_blocks` and put a large seed beyond it.
        for b in (0..9)
            .chain(j_start..j_start + journal_blocks)
            .chain(seed_blk..seed_blk + u32::from(seed_blocks))
        {
            let b = b as usize;
            img[2 * BLK + b / 8] |= 1u8 << (b % 8);
        }
        // Block 3: inode bitmap (reserved 1..=10 + inode 12 = seed.bin; inode 11 free).
        for bit in 0..10usize {
            img[3 * BLK + bit / 8] |= 1u8 << (bit % 8);
        }
        img[3 * BLK + 11 / 8] |= 1u8 << (11 % 8);

        let write_inode = |img: &mut [u8], ino: u32, raw: &Ext2InodeRaw| {
            let idx = (ino - 1) as usize;
            let off = 4 * BLK + idx * (INODE_SIZE as usize);
            img[off..off + size_of::<Ext2InodeRaw>()].copy_from_slice(Ext2Fs::inode_bytes(raw));
        };

        let make_extent_root = |ext: Ext4Extent| -> [u32; 15] {
            let mut buf = [0u8; 60];
            encode_header(
                &mut buf,
                Ext4ExtentHeader {
                    magic: EXT4_EXT_MAGIC,
                    entries: 1,
                    max: 4,
                    depth: 0,
                    generation: 0,
                },
            );
            encode_extent(&mut buf, 0, ext);
            bytes_to_block_words(&buf)
        };

        // Inode 2: root directory with EXT4_EXTENTS_FL.
        let mut root_raw = Ext2InodeRaw::default();
        root_raw.mode = EXT2_S_IFDIR | 0o755;
        root_raw.links_count = 2;
        root_raw.size_lo = BLK as u32;
        root_raw.blocks_lo = (BLK / 512) as u32;
        root_raw.flags = EXT4_EXTENTS_FL;
        root_raw.block = make_extent_root(Ext4Extent::written(0, 1, root_dir_blk));
        write_inode(&mut img, 2, &root_raw);

        // Inode 8: journal inode with EXT4_EXTENTS_FL (1 contiguous extent).
        let mut j_raw = Ext2InodeRaw::default();
        j_raw.mode = EXT2_S_IFREG | 0o600;
        j_raw.links_count = 1;
        j_raw.size_lo = journal_blocks * BLK as u32;
        j_raw.blocks_lo = journal_blocks * (BLK / 512) as u32;
        j_raw.flags = EXT4_EXTENTS_FL;
        j_raw.block = make_extent_root(Ext4Extent::written(0, journal_blocks as u16, j_start));
        write_inode(&mut img, 8, &j_raw);

        // Inode 12: pre-seeded file "seed.bin" with EXT4_EXTENTS_FL.
        let mut seed_raw = Ext2InodeRaw::default();
        seed_raw.mode = EXT2_S_IFREG | 0o644;
        seed_raw.links_count = 1;
        seed_raw.size_lo = if seed_blocks == 1 {
            16
        } else {
            u32::from(seed_blocks) * BLK as u32
        };
        seed_raw.blocks_lo = u32::from(seed_blocks) * (BLK / 512) as u32;
        seed_raw.flags = EXT4_EXTENTS_FL;
        seed_raw.block = make_extent_root(Ext4Extent::written(0, seed_blocks, seed_blk));
        write_inode(&mut img, 12, &seed_raw);
        img[seed_blk as usize * BLK..seed_blk as usize * BLK + 16]
            .copy_from_slice(b"EXT4-SEED-OKAY!!");

        // Root directory entries: ".", "..", "seed.bin".
        let dir = &mut img[root_dir_blk as usize * BLK..(root_dir_blk as usize + 1) * BLK];
        // "." (12 bytes)
        dir[0..4].copy_from_slice(&2u32.to_le_bytes());
        dir[4..6].copy_from_slice(&12u16.to_le_bytes());
        dir[6] = 1;
        dir[7] = EXT2_FT_DIR;
        dir[8] = b'.';
        // ".." (12 bytes)
        dir[12..16].copy_from_slice(&2u32.to_le_bytes());
        dir[16..18].copy_from_slice(&12u16.to_le_bytes());
        dir[18] = 2;
        dir[19] = EXT2_FT_DIR;
        dir[20..22].copy_from_slice(b"..");
        // "seed.bin" (remaining bytes)
        dir[24..28].copy_from_slice(&12u32.to_le_bytes());
        dir[28..30].copy_from_slice(&((BLK - 24) as u16).to_le_bytes());
        dir[30] = 8;
        dir[31] = EXT2_FT_REG_FILE;
        dir[32..40].copy_from_slice(b"seed.bin");

        // JBD2 v2 superblock at journal block 0 (clean: s_start = 0).
        let jsb = &mut img[j_start as usize * BLK..(j_start as usize + 1) * BLK];
        jsb[0..4].copy_from_slice(&JBD2_MAGIC.to_be_bytes());
        jsb[4..8].copy_from_slice(&JBD2_SUPERBLOCK_V2.to_be_bytes());
        jsb[12..16].copy_from_slice(&(BLK as u32).to_be_bytes());
        jsb[16..20].copy_from_slice(&journal_blocks.to_be_bytes());
        jsb[20..24].copy_from_slice(&1u32.to_be_bytes()); // s_first = 1
        jsb[24..28].copy_from_slice(&1u32.to_be_bytes()); // s_sequence = 1
        jsb[28..32].copy_from_slice(&0u32.to_be_bytes()); // s_start = 0
        jsb[48..64].copy_from_slice(&[0x42; 16]); // s_uuid matches sb.uuid
        jsb[64..68].copy_from_slice(&1u32.to_be_bytes()); // s_nr_users = 1

        img
    }

    // Three data blocks in three leaves. The final branch has one child.
    // Higher depths add a chain above the fork so the pivot can be external.
    fn deep_extent_image(depth: u16, left_max: u16) -> Vec<u8> {
        deep_extent_image_with_journal(depth, left_max, 16)
    }

    fn deep_extent_image_with_journal(depth: u16, left_max: u16, journal_blocks: u32) -> Vec<u8> {
        const BLK: usize = 4096;
        let mut img = build_ext4_seeded_image_with_journal(3, journal_blocks);
        let seed_blk = 10 + journal_blocks;
        let base_node = (seed_blk + 3) as usize;
        let extra = usize::from(depth - 2);
        let nodes = 5 + extra;
        let free = img.len() / BLK - (12 + journal_blocks as usize) - nodes;
        let sb = 1024 + core::mem::offset_of!(Ext2Superblock, free_blocks_count);
        let gd = BLK + core::mem::offset_of!(Ext2GroupDesc, free_blocks_count);
        img[sb..sb + 4].copy_from_slice(&(free as u32).to_le_bytes());
        img[gd..gd + 2].copy_from_slice(&(free as u16).to_le_bytes());
        for b in base_node..base_node + nodes {
            img[2 * BLK + b / 8] |= 1 << (b % 8);
        }
        let header = |depth, entries, max| Ext4ExtentHeader {
            magic: EXT4_EXT_MAGIC,
            depth,
            entries,
            max,
            generation: 0,
        };
        let index = |buf: &mut [u8], level, max, links: &[(u32, u32)]| {
            encode_header(buf, header(level, links.len() as u16, max));
            for (pos, &(logical, leaf_lo)) in links.iter().enumerate() {
                encode_idx(
                    buf,
                    pos,
                    Ext4ExtentIdx {
                        logical,
                        leaf_lo,
                        leaf_hi: 0,
                    },
                );
            }
        };
        let max = max_entries_for_len(BLK);
        let left_idx = base_node as u32;
        let leaf0 = left_idx + 1;
        let right_idx = left_idx + 2;
        let leaf1 = left_idx + 3;
        let leaf2 = left_idx + 4;
        let chain_start = base_node + 5;
        let mut root = [0u8; 60];
        let fork = [(0, left_idx), (2, right_idx)];
        if extra == 0 {
            index(&mut root, depth, 4, &fork);
        } else {
            index(&mut root, depth, 4, &[(0, chain_start as u32)]);
            for n in 0..extra {
                let block = chain_start + n;
                let buf = &mut img[block * BLK..(block + 1) * BLK];
                if n + 1 == extra {
                    index(buf, 2, max, &fork);
                } else {
                    index(buf, depth - 1 - n as u16, max, &[(0, block as u32 + 1)]);
                }
            }
        }
        index(
            &mut img[left_idx as usize * BLK..(left_idx as usize + 1) * BLK],
            1,
            left_max,
            &[(0, leaf0), (1, leaf1)],
        );
        index(
            &mut img[right_idx as usize * BLK..(right_idx as usize + 1) * BLK],
            1,
            max,
            &[(2, leaf2)],
        );
        for (logical, block) in [(0, leaf0), (1, leaf1), (2, leaf2)] {
            let b = block as usize;
            let buf = &mut img[b * BLK..(b + 1) * BLK];
            encode_header(buf, header(0, 1, max));
            encode_extent(buf, 0, Ext4Extent::written(logical, 1, seed_blk + logical));
        }
        let off = 4 * BLK + 11 * 256;
        let file = &mut img[off..off + 256];
        let count = core::mem::offset_of!(Ext2InodeRaw, blocks_lo);
        file[count..count + 4].copy_from_slice(&(((3 + nodes) * 8) as u32).to_le_bytes());
        let tree = core::mem::offset_of!(Ext2InodeRaw, block);
        file[tree..tree + 60].copy_from_slice(&root);
        img[(seed_blk as usize + 1) * BLK] = 0x5a;
        img
    }

    /// Build a depth-5 tree whose branching pivot starts at the inline root
    /// (depth 5) and whose left sibling chain is full (`max = 2`, 2 entries)
    /// at every internal level 4..=1, while the rightmost branch is unary all
    /// the way down to logical block 5. Emptying logical block 5 triggers four
    /// consecutive rotations (an entire 4-step `ReclaimSlice` with zero
    /// `blocks_lo` change) before freeing the empty leaf on the next slice.
    fn nested_full_deep_extent_image() -> (Vec<u8>, u64, u32, u32) {
        const BLK: usize = 4096;
        const DATA_BLOCKS: u16 = 6;
        let mut img = build_ext4_seeded_image(DATA_BLOCKS);
        let max = max_entries_for_len(BLK);
        let mut next_node = 26u32 + u32::from(DATA_BLOCKS);
        let alloc_node = |img: &mut [u8], next_node: &mut u32| -> u32 {
            let b = *next_node;
            *next_node += 1;
            let idx = b as usize;
            img[2 * BLK + idx / 8] |= 1u8 << (idx % 8);
            b
        };
        let write_idx = |img: &mut [u8], block: u32, level: u16, cap: u16, links: &[(u32, u32)]| {
            let b = block as usize;
            let buf = &mut img[b * BLK..(b + 1) * BLK];
            encode_header(
                buf,
                Ext4ExtentHeader {
                    magic: EXT4_EXT_MAGIC,
                    depth: level,
                    entries: links.len() as u16,
                    max: cap,
                    generation: 0,
                },
            );
            for (pos, &(logical, leaf_lo)) in links.iter().enumerate() {
                encode_idx(
                    buf,
                    pos,
                    Ext4ExtentIdx {
                        logical,
                        leaf_lo,
                        leaf_hi: 0,
                    },
                );
            }
        };
        let write_leaf = |img: &mut [u8], block: u32, logical: u32| {
            let b = block as usize;
            let buf = &mut img[b * BLK..(b + 1) * BLK];
            encode_header(
                buf,
                Ext4ExtentHeader {
                    magic: EXT4_EXT_MAGIC,
                    depth: 0,
                    entries: 1,
                    max,
                    generation: 0,
                },
            );
            encode_extent(buf, 0, Ext4Extent::written(logical, 1, 26 + logical));
        };
        let unary_chain =
            |img: &mut [u8], next_node: &mut u32, top_depth: u16, logical: u32| -> u32 {
                let mut child = alloc_node(img, next_node);
                write_leaf(img, child, logical);
                for lvl in 1..=top_depth {
                    let parent = alloc_node(img, next_node);
                    write_idx(img, parent, lvl, max, &[(logical, child)]);
                    child = parent;
                }
                child
            };

        let a3 = unary_chain(&mut img, &mut next_node, 3, 0);
        let a2 = unary_chain(&mut img, &mut next_node, 2, 1);
        let a1 = unary_chain(&mut img, &mut next_node, 1, 2);
        let a0 = alloc_node(&mut img, &mut next_node);
        write_leaf(&mut img, a0, 3);
        let b0 = alloc_node(&mut img, &mut next_node);
        write_leaf(&mut img, b0, 4);

        let b1 = alloc_node(&mut img, &mut next_node);
        write_idx(&mut img, b1, 1, 2, &[(3, a0), (4, b0)]);
        let b2 = alloc_node(&mut img, &mut next_node);
        write_idx(&mut img, b2, 2, 2, &[(2, a1), (3, b1)]);
        let b3 = alloc_node(&mut img, &mut next_node);
        write_idx(&mut img, b3, 3, 2, &[(1, a2), (2, b2)]);
        let l4 = alloc_node(&mut img, &mut next_node);
        write_idx(&mut img, l4, 4, 2, &[(0, a3), (1, b3)]);

        let r4 = unary_chain(&mut img, &mut next_node, 4, 5);
        let nodes = next_node - (26 + u32::from(DATA_BLOCKS));
        let total_blocks = (u32::from(DATA_BLOCKS) + nodes) as u64;
        let free = img.len() / BLK - (25 + u32::from(DATA_BLOCKS) as usize) - nodes as usize;
        let sb = 1024 + core::mem::offset_of!(Ext2Superblock, free_blocks_count);
        let gd = BLK + core::mem::offset_of!(Ext2GroupDesc, free_blocks_count);
        img[sb..sb + 4].copy_from_slice(&(free as u32).to_le_bytes());
        img[gd..gd + 2].copy_from_slice(&(free as u16).to_le_bytes());

        let mut root = [0u8; 60];
        encode_header(
            &mut root,
            Ext4ExtentHeader {
                magic: EXT4_EXT_MAGIC,
                depth: 5,
                entries: 2,
                max: 4,
                generation: 0,
            },
        );
        encode_idx(
            &mut root,
            0,
            Ext4ExtentIdx {
                logical: 0,
                leaf_lo: l4,
                leaf_hi: 0,
            },
        );
        encode_idx(
            &mut root,
            1,
            Ext4ExtentIdx {
                logical: 5,
                leaf_lo: r4,
                leaf_hi: 0,
            },
        );
        let off = 4 * BLK + 11 * 256;
        let file = &mut img[off..off + 256];
        let count = core::mem::offset_of!(Ext2InodeRaw, blocks_lo);
        file[count..count + 4].copy_from_slice(&((total_blocks as u32) * 8).to_le_bytes());
        let tree = core::mem::offset_of!(Ext2InodeRaw, block);
        file[tree..tree + 60].copy_from_slice(&root);
        for logical in 0..u32::from(DATA_BLOCKS) {
            img[(26 + logical as usize) * BLK] = 0x40 + logical as u8;
        }
        (img, total_blocks, l4, r4)
    }

    #[test]
    fn deep_extent_unlink_reclaims_orphan_and_allows_remount() {
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        for depth in [2u16, 5u16] {
            let total_reclaimed = 8 + u64::from(depth - 2);
            let dev = Arc::try_new(MemBlockDev::new(deep_extent_image(depth, 340))).unwrap();
            let fs = Ext2Fs::mount(dev.clone()).unwrap();
            let root = fs.root_inode();
            let free = fs.statfs().unwrap().f_bfree;
            fs.unlink(
                &root,
                "seed.bin",
                12,
                Some(false),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
            assert_eq!(fs.superblock.read().last_orphan, 12);
            assert_eq!(fs.statfs().unwrap().f_bfree, free);
            // Execute exactly one bounded 4-step orphan-worker slice and assert
            // partial reclamation with the orphan still chained.
            fs.reap_released_orphan(12);
            let mid_free = fs.statfs().unwrap().f_bfree;
            assert!(
                mid_free > free && mid_free < free + total_reclaimed,
                "depth {depth}: expected partial orphan reclaim, got {mid_free} (base {free}, total +{total_reclaimed})"
            );
            assert_eq!(fs.superblock.read().last_orphan, 12);
            fs.sync().expect("reclaim deep orphan completely");
            assert_eq!(fs.superblock.read().last_orphan, 0);
            assert_eq!(fs.statfs().unwrap().f_bfree, free + total_reclaimed);
            fs.create(
                &root,
                "again",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
            fs.shutdown_sync().unwrap();
            drop(root);
            drop(fs);
            let mounted = Ext2Fs::mount(dev).unwrap();
            assert_eq!(mounted.superblock.read().last_orphan, 0);
            assert!(mounted.lookup(&mounted.root_inode(), "again").is_ok());
            assert_eq!(mounted.statfs().unwrap().f_bfree, free + total_reclaimed);
        }
    }

    #[test]
    fn deep_extent_truncate_preserves_prefix_and_replays_prune() {
        const FALLOC_FL_KEEP_SIZE: i32 = 0x01;
        const FALLOC_FL_PUNCH_HOLE: i32 = 0x02;
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        for depth in 2..=5u16 {
            let nodes = 5 + u64::from(depth - 2);
            let total_blocks = 3 + nodes;
            for left_max in [2u16, 340u16] {
                let dev =
                    Arc::try_new(MemBlockDev::new(deep_extent_image(depth, left_max))).unwrap();
                let fs = Ext2Fs::mount(dev.clone()).unwrap();
                let file = fs.lookup(&fs.root_inode(), "seed.bin").unwrap();
                let free = fs.statfs().unwrap().f_bfree;
                let inode = file.as_any().downcast_ref::<Ext2Inode>().unwrap();

                // Step 1: free logical block 2, leaving rightmost leaf (33) empty.
                let mut slice = ReclaimSlice {
                    left: 1,
                    restart: false,
                    progress_metric: None,
                };
                inode
                    .truncate_slice(8192, false, false, &mut slice)
                    .unwrap();
                assert!(slice.restart);
                assert_eq!(file.stat().unwrap().size, 8192);
                assert_eq!(file.stat().unwrap().blocks, (total_blocks - 1) * 8);
                assert_eq!(fs.statfs().unwrap().f_bfree, free + 1);

                // Step 2: run the single structural prune/rotate transaction and
                // snapshot right before checkpointing its target metadata home.
                let trigger_block = if left_max == 2 { 31 } else { 2 };
                *dev.before_block.lock() = Some((trigger_block, Vec::new()));
                let mut step2 = ReclaimSlice {
                    left: 1,
                    restart: false,
                    progress_metric: None,
                };
                inode
                    .truncate_slice(8192, false, false, &mut step2)
                    .unwrap();
                assert!(step2.restart);
                let snapshot = dev.before_block.lock().take().unwrap().1;
                assert!(!snapshot.is_empty());

                // Verify live structural outcome of Step 2 immediately.
                let mut blk = [0u8; 4096];
                if left_max == 2 {
                    // Rotation: no block freed, right sibling (31) holds 2 entries
                    // starting at logical 1, left sibling (29) holds 1 entry.
                    assert_eq!(fs.statfs().unwrap().f_bfree, free + 1);
                    assert_eq!(file.stat().unwrap().blocks, (total_blocks - 1) * 8);
                    fs.read_block(29, &mut blk).unwrap();
                    assert_eq!(decode_header(&blk).unwrap().entries, 1);
                    fs.read_block(31, &mut blk).unwrap();
                    assert_eq!(decode_header(&blk).unwrap().entries, 2);
                    assert_eq!(decode_idx(&blk, 0).unwrap().logical, 1);
                    assert_eq!(decode_idx(&blk, 1).unwrap().logical, 2);
                } else {
                    // Absorption: right sibling (31) freed, left sibling (29) now
                    // holds 3 entries [0, 1, 2].
                    assert_eq!(fs.statfs().unwrap().f_bfree, free + 2);
                    assert_eq!(file.stat().unwrap().blocks, (total_blocks - 2) * 8);
                    fs.read_block(29, &mut blk).unwrap();
                    assert_eq!(decode_header(&blk).unwrap().entries, 3);
                    assert_eq!(decode_idx(&blk, 2).unwrap().logical, 2);
                }

                // Finish pruning to 8192 on the live mount.
                file.truncate(8192).unwrap();
                if depth == 5 && left_max == 2 {
                    // After rotation and leaf prune, both retained external level-1
                    // indexes are unary, so interior hole punching fails closed
                    // without corrupting retained data or accounting.
                    let post_free = fs.statfs().unwrap().f_bfree;
                    assert_eq!(
                        file.fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, 4096, 4096),
                        Err(FsError::NotSupported)
                    );
                    assert_eq!(fs.statfs().unwrap().f_bfree, post_free);
                    let mut check = [0u8; 1];
                    assert_eq!(file.read_at(4096, &mut check), Ok(1));
                    assert_eq!(check, [0x5a]);
                }
                file.truncate(0).unwrap();
                assert_eq!(file.stat().unwrap().blocks, 0);
                assert_eq!(fs.statfs().unwrap().f_bfree, free + total_blocks);
                drop(file);
                drop(fs);

                // Remount from the pre-checkpoint crash snapshot and verify JBD2
                // actually replayed Step 2 BEFORE any further mutation.
                let rec_dev = Arc::try_new(MemBlockDev::new(snapshot)).unwrap();
                let recovered = Ext2Fs::mount(rec_dev.clone()).unwrap();
                let prefix = recovered
                    .lookup(&recovered.root_inode(), "seed.bin")
                    .unwrap();
                assert_eq!(prefix.stat().unwrap().size, 8192);
                if left_max == 2 {
                    assert_eq!(recovered.statfs().unwrap().f_bfree, free + 1);
                    assert_eq!(prefix.stat().unwrap().blocks, (total_blocks - 1) * 8);
                    recovered.read_block(29, &mut blk).unwrap();
                    assert_eq!(decode_header(&blk).unwrap().entries, 1);
                    recovered.read_block(31, &mut blk).unwrap();
                    assert_eq!(decode_header(&blk).unwrap().entries, 2);
                    assert_eq!(decode_idx(&blk, 0).unwrap().logical, 1);
                } else {
                    assert_eq!(recovered.statfs().unwrap().f_bfree, free + 2);
                    assert_eq!(prefix.stat().unwrap().blocks, (total_blocks - 2) * 8);
                    recovered.read_block(29, &mut blk).unwrap();
                    assert_eq!(decode_header(&blk).unwrap().entries, 3);
                }

                // Verify both preserved prefix blocks, mutate block 1, remount,
                // verify persistence, then reclaim all remaining blocks.
                let mut hdr_bytes = [0u8; 16];
                assert_eq!(prefix.read_at(0, &mut hdr_bytes), Ok(16));
                assert_eq!(&hdr_bytes, b"EXT4-SEED-OKAY!!");
                let mut data = [0u8; 1];
                assert_eq!(prefix.read_at(4096, &mut data), Ok(1));
                assert_eq!(data, [0x5a]);
                assert_eq!(prefix.write_at(4096, &[0x3c]), Ok(1));
                recovered.shutdown_sync().unwrap();
                drop(prefix);
                drop(recovered);

                let remounted = Ext2Fs::mount(rec_dev).unwrap();
                let mutated = remounted
                    .lookup(&remounted.root_inode(), "seed.bin")
                    .unwrap();
                assert_eq!(mutated.stat().unwrap().size, 8192);
                assert_eq!(mutated.read_at(0, &mut hdr_bytes), Ok(16));
                assert_eq!(&hdr_bytes, b"EXT4-SEED-OKAY!!");
                assert_eq!(mutated.read_at(4096, &mut data), Ok(1));
                assert_eq!(data, [0x3c]);
                mutated.truncate(0).unwrap();
                assert_eq!(mutated.stat().unwrap().blocks, 0);
                assert_eq!(remounted.statfs().unwrap().f_bfree, free + total_blocks);
            }
        }
    }

    #[test]
    fn deep_extent_consecutive_rotations_and_branching_pivot_above_depth_two() {
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let (img, total_blocks, l4_block, r4_block) = nested_full_deep_extent_image();
        let dev = Arc::try_new(MemBlockDev::new(img)).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let file = fs.lookup(&fs.root_inode(), "seed.bin").unwrap();
        let free = fs.statfs().unwrap().f_bfree;
        let inode = file.as_any().downcast_ref::<Ext2Inode>().unwrap();

        // Step 1: empty the rightmost leaf (logical block 5).
        let mut first = ReclaimSlice {
            left: 1,
            restart: false,
            progress_metric: None,
        };
        inode
            .truncate_slice(5 * 4096, false, false, &mut first)
            .unwrap();
        assert!(first.restart);
        assert_eq!(fs.statfs().unwrap().f_bfree, free + 1);
        assert_eq!(file.stat().unwrap().blocks, (total_blocks - 1) * 8);

        // Step 2: a full 4-step slice executes 4 consecutive rotations across
        // depths 5 -> 4 -> 3 -> 2 with zero block frees, capturing the first
        // rotation's pre-checkpoint snapshot on `r4_block`.
        *dev.before_block.lock() = Some((r4_block, Vec::new()));
        let mut rot_slice = ReclaimSlice::new();
        inode
            .truncate_slice(5 * 4096, false, false, &mut rot_slice)
            .unwrap();
        assert!(rot_slice.restart);
        assert_eq!(fs.statfs().unwrap().f_bfree, free + 1);
        assert_eq!(file.stat().unwrap().blocks, (total_blocks - 1) * 8);
        let rot_snap = dev.before_block.lock().take().unwrap().1;
        assert!(!rot_snap.is_empty());

        // Step 3: full `truncate(5 * 4096)` via `ReclaimSlice::run` must finish
        // without hitting the stall detector and free the empty leaf.
        file.truncate(5 * 4096).unwrap();
        assert_eq!(fs.statfs().unwrap().f_bfree, free + 2);
        assert_eq!(file.stat().unwrap().blocks, (total_blocks - 2) * 8);
        for logical in 0..5u64 {
            let mut b = [0u8; 1];
            assert_eq!(file.read_at(logical * 4096, &mut b), Ok(1));
            assert_eq!(b, [0x40 + logical as u8]);
        }
        file.truncate(0).unwrap();
        assert_eq!(file.stat().unwrap().blocks, 0);
        assert_eq!(fs.statfs().unwrap().f_bfree, free + total_blocks);
        drop(file);
        drop(fs);

        // Recover from the mid-rotation snapshot and verify JBD2 actually
        // replayed the first rotation BEFORE any further truncation.
        let recovered = Ext2Fs::mount(Arc::try_new(MemBlockDev::new(rot_snap)).unwrap()).unwrap();
        let rec_file = recovered
            .lookup(&recovered.root_inode(), "seed.bin")
            .unwrap();
        assert_eq!(recovered.statfs().unwrap().f_bfree, free + 1);
        assert_eq!(rec_file.stat().unwrap().blocks, (total_blocks - 1) * 8);
        let rec_inode = rec_file.as_any().downcast_ref::<Ext2Inode>().unwrap();
        let rec_root = root_bytes(&rec_inode.raw.read());
        assert_eq!(decode_idx(&rec_root, 1).unwrap().logical, 1);
        let mut blk = [0u8; 4096];
        recovered.read_block(l4_block, &mut blk).unwrap();
        assert_eq!(decode_header(&blk).unwrap().entries, 1);
        recovered.read_block(r4_block, &mut blk).unwrap();
        assert_eq!(decode_header(&blk).unwrap().entries, 2);
        assert_eq!(decode_idx(&blk, 0).unwrap().logical, 1);
        assert_eq!(decode_idx(&blk, 1).unwrap().logical, 5);
        for logical in 0..5u64 {
            let mut b = [0u8; 1];
            assert_eq!(rec_file.read_at(logical * 4096, &mut b), Ok(1));
            assert_eq!(b, [0x40 + logical as u8]);
        }
        rec_file.truncate(0).unwrap();
        assert_eq!(rec_file.stat().unwrap().blocks, 0);
        assert_eq!(recovered.statfs().unwrap().f_bfree, free + total_blocks);
    }

    #[test]
    fn deep_extent_small_journal_capacity_prevents_stranded_orphan() {
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // Depth-2 tree fits within a 5-home (`max_len == 8`) journal: direct
        // truncates (`4096` and `0`) and unlink orphan cleanup all succeed.
        let dev2_trunc =
            Arc::try_new(MemBlockDev::new(deep_extent_image_with_journal(2, 340, 8))).unwrap();
        let fs2_trunc = Ext2Fs::mount(dev2_trunc.clone()).unwrap();
        let free2_trunc = fs2_trunc.statfs().unwrap().f_bfree;
        let file2 = fs2_trunc
            .lookup(&fs2_trunc.root_inode(), "seed.bin")
            .unwrap();
        file2.truncate(4096).unwrap();
        assert_eq!(file2.stat().unwrap().size, 4096);
        let mut hdr = [0u8; 16];
        assert_eq!(file2.read_at(0, &mut hdr), Ok(16));
        assert_eq!(&hdr, b"EXT4-SEED-OKAY!!");
        file2.truncate(0).unwrap();
        assert_eq!(file2.stat().unwrap().blocks, 0);
        assert_eq!(fs2_trunc.statfs().unwrap().f_bfree, free2_trunc + 8);
        fs2_trunc.shutdown_sync().unwrap();
        drop((file2, fs2_trunc));
        let remount2_trunc = Ext2Fs::mount(dev2_trunc).unwrap();
        assert_eq!(remount2_trunc.statfs().unwrap().f_bfree, free2_trunc + 8);

        let dev2 =
            Arc::try_new(MemBlockDev::new(deep_extent_image_with_journal(2, 340, 8))).unwrap();
        let fs2 = Ext2Fs::mount(dev2.clone()).unwrap();
        let free2 = fs2.statfs().unwrap().f_bfree;
        fs2.unlink(
            &fs2.root_inode(),
            "seed.bin",
            12,
            Some(false),
            &crate::topology::write().setup(0, 0),
        )
        .unwrap();
        fs2.sync()
            .expect("reclaim depth-two orphan on max_len=8 journal");
        assert_eq!(fs2.superblock.read().last_orphan, 0);
        assert_eq!(fs2.statfs().unwrap().f_bfree, free2 + 8);
        fs2.shutdown_sync().unwrap();
        drop(fs2);
        let remount2 = Ext2Fs::mount(dev2).unwrap();
        assert_eq!(remount2.statfs().unwrap().f_bfree, free2 + 8);

        // Depth-3 tree with an external pivot requires up to 6 homes for full
        // reclamation: both `unlink` and destructive `truncate` (`4096`, `0`)
        // fail closed on `max_len == 8` BEFORE committing any destructive step,
        // leaving the file intact across retries and remount.
        let dev3 =
            Arc::try_new(MemBlockDev::new(deep_extent_image_with_journal(3, 340, 8))).unwrap();
        let fs3 = Ext2Fs::mount(dev3.clone()).unwrap();
        let free3 = fs3.statfs().unwrap().f_bfree;
        let file3 = fs3.lookup(&fs3.root_inode(), "seed.bin").unwrap();
        let blocks3 = file3.stat().unwrap().blocks;
        assert_eq!(
            fs3.unlink(
                &fs3.root_inode(),
                "seed.bin",
                12,
                Some(false),
                &crate::topology::write().setup(0, 0),
            ),
            Err(FsError::NotSupported)
        );
        assert_eq!(fs3.superblock.read().last_orphan, 0);
        assert_eq!(file3.truncate(4096), Err(FsError::NotSupported));
        assert_eq!(file3.truncate(0), Err(FsError::NotSupported));
        // Retry remains consistent and non-destructive.
        assert_eq!(file3.truncate(4096), Err(FsError::NotSupported));
        assert_eq!(file3.stat().unwrap().size, 12288);
        assert_eq!(file3.stat().unwrap().blocks, blocks3);
        assert_eq!(fs3.statfs().unwrap().f_bfree, free3);
        let mut b = [0u8; 1];
        assert_eq!(file3.read_at(4096, &mut b), Ok(1));
        assert_eq!(b, [0x5a]);
        fs3.shutdown_sync().unwrap();
        drop(file3);
        drop(fs3);
        let remount3 = Ext2Fs::mount(dev3).unwrap();
        assert_eq!(remount3.superblock.read().last_orphan, 0);
        let rf3 = remount3.lookup(&remount3.root_inode(), "seed.bin").unwrap();
        assert_eq!(rf3.stat().unwrap().size, 12288);
        assert_eq!(rf3.stat().unwrap().blocks, blocks3);
        assert_eq!(remount3.statfs().unwrap().f_bfree, free3);
        assert_eq!(rf3.read_at(4096, &mut b), Ok(1));
        assert_eq!(b, [0x5a]);
    }

    #[test]
    fn deep_extent_stage_empty_branch_rejects_malformed_inputs() {
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = Arc::try_new(MemBlockDev::new(deep_extent_image(2, 340))).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let file = fs.lookup(&fs.root_inode(), "seed.bin").unwrap();
        let inode = file.as_any().downcast_ref::<Ext2Inode>().unwrap();
        let mut slice = ReclaimSlice {
            left: 1,
            restart: false,
            progress_metric: None,
        };
        inode
            .truncate_slice(8192, false, false, &mut slice)
            .unwrap();
        let baseline_disk = dev.data.lock().clone();
        let writes_before = dev.write_count.load(Ordering::Acquire);
        let base_raw = *inode.raw.read();
        let valid_path = [
            ExtentPathLevel {
                block: None,
                idx_pos: 1,
            },
            ExtentPathLevel {
                block: Some(31),
                idx_pos: 0,
            },
            ExtentPathLevel {
                block: Some(33),
                idx_pos: 0,
            },
        ];
        // This white-box test mutates `dev.data` directly behind `Ext2Fs`, so
        // disable the post-mount metadata read cache for raw disk injection.
        fs.meta_cache_enabled.store(false, Ordering::Release);
        let mut scratch = Ext2MutationScratch::try_new(fs.block_size).unwrap();
        let journal = fs.journal.lock();
        let journal = journal.as_ref().unwrap();

        // 1) Mismatched child pointer at pivot + 1 and pivot + 2.
        for bad_path in [
            [
                valid_path[0],
                ExtentPathLevel {
                    block: Some(30),
                    idx_pos: 0,
                },
                valid_path[2],
            ],
            [
                valid_path[0],
                valid_path[1],
                ExtentPathLevel {
                    block: Some(32),
                    idx_pos: 0,
                },
            ],
        ] {
            let mut tx = ExtentTxBuilder::try_new(4096).unwrap();
            let mut raw = base_raw;
            assert_eq!(
                tx.stage_empty_branch(&fs, journal, &bad_path, &mut raw, &mut scratch),
                Err(FsError::Invalid)
            );
            assert_eq!(*dev.data.lock(), baseline_disk);
        }

        // 2) Reserved/journal blocks rejected by `stage_index_free`.
        for reserved in [0u32, 1, 2, 10, 15] {
            let mut tx = ExtentTxBuilder::try_new(4096).unwrap();
            let mut raw = base_raw;
            assert_eq!(
                tx.stage_index_free(&fs, journal, reserved, &mut raw, &mut scratch),
                Err(FsError::Invalid)
            );
            assert_eq!(*dev.data.lock(), baseline_disk);
        }

        // 3) Insufficient `blocks_lo` rejected without underflow.
        {
            let mut tx = ExtentTxBuilder::try_new(4096).unwrap();
            let mut raw = base_raw;
            raw.blocks_lo = 0;
            assert_eq!(
                tx.stage_empty_branch(&fs, journal, &valid_path, &mut raw, &mut scratch),
                Err(FsError::Invalid)
            );
            assert_eq!(*dev.data.lock(), baseline_disk);
        }

        // 4) Non-unary right sibling (`rh.entries != 1`).
        {
            let mut bad_right = [0u8; 4096];
            fs.read_block(31, &mut bad_right).unwrap();
            let mut rh = decode_header(&bad_right).unwrap();
            rh.entries = 2;
            encode_header(&mut bad_right, rh);
            encode_idx(
                &mut bad_right,
                1,
                Ext4ExtentIdx {
                    logical: 3,
                    leaf_lo: 34,
                    leaf_hi: 0,
                },
            );
            dev.data.lock()[31 * 4096..32 * 4096].copy_from_slice(&bad_right);
            let injected = dev.data.lock().clone();
            let mut tx = ExtentTxBuilder::try_new(4096).unwrap();
            let mut raw = base_raw;
            assert_eq!(
                tx.stage_empty_branch(&fs, journal, &valid_path, &mut raw, &mut scratch),
                Err(FsError::Invalid)
            );
            assert_eq!(*dev.data.lock(), injected);
            dev.data.lock().copy_from_slice(&baseline_disk);
        }

        // 5) `child.logical < right.logical`.
        {
            let mut bad_right = [0u8; 4096];
            fs.read_block(31, &mut bad_right).unwrap();
            encode_idx(
                &mut bad_right,
                0,
                Ext4ExtentIdx {
                    logical: 1,
                    leaf_lo: 33,
                    leaf_hi: 0,
                },
            );
            dev.data.lock()[31 * 4096..32 * 4096].copy_from_slice(&bad_right);
            let injected = dev.data.lock().clone();
            let mut tx = ExtentTxBuilder::try_new(4096).unwrap();
            let mut raw = base_raw;
            assert_eq!(
                tx.stage_empty_branch(&fs, journal, &valid_path, &mut raw, &mut scratch),
                Err(FsError::Invalid)
            );
            assert_eq!(*dev.data.lock(), injected);
            dev.data.lock().copy_from_slice(&baseline_disk);
        }

        // 6) `tail.logical >= right.logical`.
        {
            let mut bad_left = [0u8; 4096];
            fs.read_block(29, &mut bad_left).unwrap();
            encode_idx(
                &mut bad_left,
                1,
                Ext4ExtentIdx {
                    logical: 2,
                    leaf_lo: 32,
                    leaf_hi: 0,
                },
            );
            dev.data.lock()[29 * 4096..30 * 4096].copy_from_slice(&bad_left);
            let injected = dev.data.lock().clone();
            let mut tx = ExtentTxBuilder::try_new(4096).unwrap();
            let mut raw = base_raw;
            assert_eq!(
                tx.stage_empty_branch(&fs, journal, &valid_path, &mut raw, &mut scratch),
                Err(FsError::Invalid)
            );
            assert_eq!(*dev.data.lock(), injected);
            dev.data.lock().copy_from_slice(&baseline_disk);
        }

        // 7) Aliased sibling blocks (`left_block == block`).
        {
            let mut raw = base_raw;
            let mut root = root_bytes(&raw);
            encode_idx(
                &mut root,
                0,
                Ext4ExtentIdx {
                    logical: 0,
                    leaf_lo: 31,
                    leaf_hi: 0,
                },
            );
            write_root_bytes(&mut raw, &root);
            let mut tx = ExtentTxBuilder::try_new(4096).unwrap();
            assert_eq!(
                tx.stage_empty_branch(&fs, journal, &valid_path, &mut raw, &mut scratch),
                Err(FsError::Invalid)
            );
            assert_eq!(*dev.data.lock(), baseline_disk);
        }

        // 8) Cleared allocation bit in block bitmap for target index block 31.
        {
            dev.data.lock()[2 * 4096 + 31 / 8] &= !(1u8 << (31 % 8));
            let injected = dev.data.lock().clone();
            let mut tx = ExtentTxBuilder::try_new(4096).unwrap();
            let mut raw = base_raw;
            assert_eq!(
                tx.stage_empty_branch(&fs, journal, &valid_path, &mut raw, &mut scratch),
                Err(FsError::Invalid)
            );
            assert_eq!(*dev.data.lock(), injected);
            dev.data.lock().copy_from_slice(&baseline_disk);
        }

        assert_eq!(dev.write_count.load(Ordering::Acquire), writes_before);
        assert_eq!(*dev.data.lock(), baseline_disk);
    }

    #[test]
    fn ext4_extent_node_encode_decode_and_validation() {
        let mut buf = [0u8; 60];
        encode_header(
            &mut buf,
            Ext4ExtentHeader {
                magic: EXT4_EXT_MAGIC,
                entries: 2,
                max: 4,
                depth: 0,
                generation: 0,
            },
        );
        encode_extent(&mut buf, 0, Ext4Extent::written(0, 4, 100));
        encode_extent(&mut buf, 1, Ext4Extent::unwritten(10, 3, 200).unwrap());

        let hdr = validate_node(&buf, Some(0), 500, 0).expect("valid leaf node");
        assert_eq!(hdr.entries, 2);
        let e0 = decode_extent(&buf, 0).unwrap();
        assert!(!e0.is_unwritten());
        assert_eq!(e0.len(), 4);
        assert_eq!(e0.physical().unwrap(), 100);
        let e1 = decode_extent(&buf, 1).unwrap();
        assert!(e1.is_unwritten());
        assert_eq!(e1.len(), 3);
        assert_eq!(e1.physical().unwrap(), 200);

        // Overlapping extents must be rejected.
        encode_extent(&mut buf, 1, Ext4Extent::written(3, 2, 200));
        assert_eq!(validate_node(&buf, Some(0), 500, 0), Err(FsError::Invalid));

        // Bad magic must be rejected.
        buf[0] = 0;
        assert_eq!(validate_node(&buf, Some(0), 500, 0), Err(FsError::Invalid));
    }

    #[test]
    fn ext4_extent_leaf_coalesce_and_unwritten_conversion() {
        let mut buf = [0u8; 60];
        let mut hdr = Ext4ExtentHeader {
            magic: EXT4_EXT_MAGIC,
            entries: 0,
            max: 4,
            depth: 0,
            generation: 0,
        };
        encode_header(&mut buf, hdr);

        // Insert block 0 -> phys 10, then block 1 -> phys 11 (right-extend),
        // then block 3 -> phys 13, then block 2 -> phys 12 (double-merge!).
        assert!(try_insert_block_in_leaf(&mut buf, &mut hdr, 0, 10, false).unwrap());
        assert!(try_insert_block_in_leaf(&mut buf, &mut hdr, 1, 11, false).unwrap());
        assert_eq!(hdr.entries, 1);
        assert_eq!(decode_extent(&buf, 0).unwrap().len(), 2);

        assert!(try_insert_block_in_leaf(&mut buf, &mut hdr, 3, 13, false).unwrap());
        assert_eq!(hdr.entries, 2);
        assert!(try_insert_block_in_leaf(&mut buf, &mut hdr, 2, 12, false).unwrap());
        assert_eq!(hdr.entries, 1);
        let merged = decode_extent(&buf, 0).unwrap();
        assert_eq!(merged.logical, 0);
        assert_eq!(merged.len(), 4);
        assert_eq!(merged.physical().unwrap(), 10);

        // Unwritten extent [10..15) split around logical 12 -> 3 pieces!
        encode_extent(&mut buf, 1, Ext4Extent::unwritten(10, 5, 50).unwrap());
        hdr.entries = 2;
        encode_header(&mut buf, hdr);
        assert!(try_isolate_unwritten_block(&mut buf, &mut hdr, 1, 12, false).unwrap());
        assert_eq!(hdr.entries, 4);
        let p0 = decode_extent(&buf, 1).unwrap();
        let p1 = decode_extent(&buf, 2).unwrap();
        let p2 = decode_extent(&buf, 3).unwrap();
        assert!(p0.is_unwritten() && p0.logical == 10 && p0.len() == 2);
        assert!(
            !p1.is_unwritten() && p1.logical == 12 && p1.len() == 1 && p1.physical().unwrap() == 52
        );
        assert!(
            p2.is_unwritten() && p2.logical == 13 && p2.len() == 2 && p2.physical().unwrap() == 53
        );
    }

    #[cfg(feature = "host_harness")]
    fn unlink_does_not_hold_topology_during_reclaim() {
        extern crate std;
        let dev = Arc::try_new(MemBlockDev::new(build_ext4_seeded_image(4096))).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let vfs = crate::manager::Vfs::new();
        let ram = crate::ramfs::RamFs::try_new().unwrap();
        ram.create(
            &ram.root_inode(),
            "disk",
            FileMode::directory(0o755),
            &crate::topology::write().setup(0, 0),
        )
        .unwrap();
        vfs.mount_in_namespace(&kernel_core::ROOT_MNT_NAMESPACE, "/", ram)
            .unwrap();
        vfs.mount_in_namespace(&kernel_core::ROOT_MNT_NAMESPACE, "/disk", fs.clone())
            .unwrap();
        let free = fs.statfs().unwrap().f_bfree;
        let sequence = || fs.journal.lock().as_ref().unwrap().next_sequence;
        let before = sequence();
        vfs.unlink_trusted("/disk/seed.bin", Some(false)).unwrap();
        assert_eq!(
            sequence().wrapping_sub(before),
            1,
            "unlink commits only the namespace"
        );
        assert_eq!(fs.superblock.read().last_orphan, 12);
        assert_eq!(fs.statfs().unwrap().f_bfree, free);

        // Hosted tests have no system kthreads. Run the same worker body and
        // stop its first bitmap checkpoint until a different mount returns stat.
        dev.pause_bitmap.store(1, Ordering::Release);
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| fs.reap_released_orphan(12));
            let start = std::time::Instant::now();
            while dev.pause_bitmap.load(Ordering::Acquire) != 2 {
                assert!(
                    start.elapsed() < std::time::Duration::from_secs(10),
                    "no reclaim checkpoint"
                );
                std::thread::yield_now();
            }
            let stat = vfs.stat_trusted("/").unwrap();
            assert!(stat.mode.is_dir());
            assert!(!worker.is_finished());
            dev.pause_bitmap.store(3, Ordering::Release);
            // lint-fallible: INFALLIBLE-OK(host test thread join waits for the worker)
            worker.join().unwrap();
        });
        assert_eq!(
            sequence().wrapping_sub(before),
            6,
            "unlink, four runs with monotonic size, inode"
        );
        assert_eq!(fs.statfs().unwrap().f_bfree, free + 4096);
        assert_eq!(fs.superblock.read().last_orphan, 0);
    }

    fn reclaim_restarts_and_partial_tail() {
        let dev = Arc::try_new(MemBlockDev::new(build_ext4_seeded_image(1025))).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let file = fs.lookup(&fs.root_inode(), "seed.bin").unwrap();
        let inode = file.as_any().downcast_ref::<Ext2Inode>().unwrap();
        // Model a writer repeatedly replacing the last block in the unlocked
        // interval. The caller must be able to retry instead of looping forever.
        let mut turns = 0;
        let result = ReclaimSlice::run(inode, false, |slice| {
            turns += 1;
            assert!(turns <= 10);
            slice.left = 1;
            inode.truncate_slice(0, false, false, slice)?;
            assert!(slice.restart);
            file.write_at(1024 * 4096, &[0x37])?;
            Ok(())
        });
        assert_eq!(result, Err(FsError::Again));
        file.truncate(4096).unwrap();
        // Reject the final inode transaction in preflight BEFORE zeroing the
        // retained block. Old EOF and original contents must remain intact on
        // both cache and disk across remount.
        let saved_len = {
            let mut journal = fs.journal.lock();
            let state = journal.as_mut().unwrap();
            let saved = state.max_len;
            state.max_len = state.first + 2;
            saved
        };
        assert_eq!(file.truncate(8), Err(FsError::NotSupported));
        fs.journal.lock().as_mut().unwrap().max_len = saved_len;
        assert_eq!(file.stat().unwrap().size, 4096);
        let mut data = [0xff; 16];
        assert_eq!(file.read_at(0, &mut data), Ok(16));
        assert_eq!(&data, b"EXT4-SEED-OKAY!!");
        drop(file);
        drop(fs);
        let fs = Ext2Fs::mount(dev).unwrap();
        let file = fs.lookup(&fs.root_inode(), "seed.bin").unwrap();
        let mut durable = [0xff; 16];
        assert_eq!(file.read_at(0, &mut durable), Ok(16));
        assert_eq!(durable, data);
        file.truncate(0).unwrap();
    }

    fn large_extent_reclaim_and_replay() {
        let dev = Arc::try_new(MemBlockDev::new(build_ext4_seeded_image(4096))).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).expect("mount contiguous 4096-block seed");
        let file = fs.lookup(&fs.root_inode(), "seed.bin").unwrap();
        let free = fs.statfs().unwrap().f_bfree;
        let before = fs.journal.lock().as_ref().unwrap().next_sequence;
        *dev.before_bitmap.lock() = Some(Vec::new());
        file.truncate(0).unwrap();
        let after = fs.journal.lock().as_ref().unwrap().next_sequence;
        assert_eq!(
            after.wrapping_sub(before),
            4,
            "four runs with monotonic size publication"
        );
        assert_eq!(fs.statfs().unwrap().f_bfree, free + 4096);
        assert_eq!(file.stat().unwrap().blocks, 0);
        drop(file);
        drop(fs);
        let snapshot = dev.before_bitmap.lock().take().unwrap();
        assert!(!snapshot.is_empty(), "missing pre-checkpoint image");
        drop(dev);
        let mut device = MemBlockDev::new(snapshot);
        device.coalesce = true;
        let device = Arc::try_new(device).unwrap();
        let recovered = Ext2Fs::mount(device.clone()).expect("replay batch");
        assert_eq!(recovered.statfs().unwrap().f_bfree, free + 1024);
        let seed = recovered
            .lookup(&recovered.root_inode(), "seed.bin")
            .unwrap();
        assert_eq!(seed.stat().unwrap().blocks, 3072 * 8);
        assert_eq!(seed.stat().unwrap().size, 3072 * 4096);

        // Stop after one slice, as on a retryable NoMem or yield boundary.
        // Monotonic i_size shrink must hide the freed tail behind EOF instead
        // of exposing a zero hole, and writeback must never revive stale data.
        let inode = seed.as_any().downcast_ref::<Ext2Inode>().unwrap();
        let tail = 3000 * 4096;
        let keep = 1000 * 4096;
        mm::publish_heap_budgets();
        assert_eq!(seed.write_buffered_at(tail, &[0x77; 4096]), Ok(4096));
        assert_eq!(seed.write_buffered_at(keep, &[0x44; 4096]), Ok(4096));
        assert_eq!(recovered.dirty_pages_total.load(Ordering::Acquire), 2);
        let mut slice = ReclaimSlice {
            left: 1,
            restart: false,
            progress_metric: None,
        };
        inode.truncate_slice(0, false, false, &mut slice).unwrap();
        assert!(slice.restart);
        assert!(inode.write_lock.try_lock().is_some());
        assert!(inode.raw.try_write().is_some());
        assert!(recovered.meta_lock.try_lock().is_some());
        assert!(recovered.journal.try_lock().is_some());
        assert_eq!(recovered.dirty_pages_total.load(Ordering::Acquire), 1);
        assert_eq!(seed.stat().unwrap().size, 2048 * 4096);
        let mut byte = [0xff];
        assert_eq!(seed.read_at(keep, &mut byte), Ok(1));
        assert_eq!(byte, [0x44]);
        assert_eq!(seed.read_at(tail, &mut byte), Ok(0));
        seed.flush_buffered().unwrap();
        assert_eq!(recovered.statfs().unwrap().f_bfree, free + 2048);
        drop(seed);
        drop(recovered);
        let recovered = Ext2Fs::mount(device).expect("remount partial truncate");
        let seed = recovered
            .lookup(&recovered.root_inode(), "seed.bin")
            .unwrap();
        assert_eq!(seed.stat().unwrap().size, 2048 * 4096);
        assert_eq!(seed.read_at(tail, &mut byte), Ok(0));
        assert_eq!(seed.read_at(keep, &mut byte), Ok(1));
        assert_eq!(byte, [0x44]);
        seed.truncate(0).unwrap();
        assert_eq!(recovered.statfs().unwrap().f_bfree, free + 4096);
    }

    #[test]
    fn ext4_extent_preallocation_bounds_runs_without_exhausting_leaf_slots() {
        let mut leaf = [0u8; 4096];
        let mut hdr = Ext4ExtentHeader {
            magic: EXT4_EXT_MAGIC,
            entries: 0,
            max: max_entries_for_len(leaf.len()),
            depth: 0,
            generation: 0,
        };
        encode_header(&mut leaf, hdr);
        assert_eq!(preallocation_leaves(128, 4096), Ok(0));
        assert_eq!(preallocation_leaves(129, 4096), Ok(1));
        assert_eq!(preallocation_leaves(340 * 32 + 1, 4096), Ok(2));
        assert_eq!(preallocation_leaves(850 * 32, 4096), Ok(4));
        assert_eq!(
            preallocation_leaves(850 * 32 + 1, 4096),
            Err(FsError::OpNotSupp)
        );
        // Fill a 4 MiB region. Bridge a gap first to exercise both neighbors.
        for logical in [0, 2, 1].into_iter().chain(3..1024) {
            assert!(
                try_insert_block_in_leaf(&mut leaf, &mut hdr, logical, 100 + logical, true)
                    .unwrap()
            );
        }
        assert_eq!(hdr.entries, 32);
        for i in 0..usize::from(hdr.entries) {
            let ext = decode_extent(&leaf, i).unwrap();
            assert!(ext.is_unwritten());
            assert_eq!(ext.len(), PREALLOC_RUN_BLOCKS);
            assert_eq!(ext.logical, i as u32 * u32::from(PREALLOC_RUN_BLOCKS));
            assert_eq!(ext.physical().unwrap(), 100 + ext.logical);
        }
    }

    #[test]
    fn ext4_extent_fallocate_survives_remount_and_full_disk() {
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut image = build_ext4_test_image();
        // The free data area after the 16-block journal contains old bytes.
        image[28 * PAGE_SIZE..].fill(0xa5);
        let mut dev = MemBlockDev::new(image);
        dev.coalesce = true;
        let dev = Arc::try_new(dev).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let root = fs.root_inode();
        let file = fs
            .create(
                &root,
                "kept",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
        let filler = fs
            .create(
                &root,
                "other",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
        let free = fs.statfs().unwrap().f_bfree;
        let len = 4 * PAGE_SIZE as u64;
        assert_eq!(file.fallocate(1, 0, 1 << 30), Err(FsError::OpNotSupp));
        assert_eq!(
            file.fallocate(0, 0, (free + 1) * PAGE_SIZE as u64),
            Err(FsError::NoSpace)
        );
        assert_eq!(fs.statfs().unwrap().f_bfree, free);
        file.fallocate(1, 1, len - 1).unwrap();
        for i in [6, 8, 10] {
            file.fallocate(1, i * PAGE_SIZE as u64, 1).unwrap();
        }
        assert_eq!(file.stat().unwrap().size, 0);
        assert_eq!(fs.statfs().unwrap().f_bfree, free - 7);
        // All four inline slots are occupied. No metadata or data block
        // remains available for the first write after remount.
        for i in 0..free - 7 {
            assert_eq!(
                filler.write_at(i * PAGE_SIZE as u64, &[0x5a; PAGE_SIZE]),
                Ok(PAGE_SIZE)
            );
        }
        assert_eq!(fs.statfs().unwrap().f_bfree, 0);
        fs.sync().unwrap();
        drop((file, filler, root, fs));
        let fs = Ext2Fs::mount(dev).unwrap();
        let file = fs.lookup(&fs.root_inode(), "kept").unwrap();
        assert_eq!(file.stat().unwrap().size, 0);
        assert_eq!(
            file.write_buffered_at(2 * PAGE_SIZE as u64 + 1, b"x"),
            Ok(1)
        );
        file.fallocate(0, 0, len).unwrap();
        assert_eq!(file.stat().unwrap().size, len);
        let mut buf = [0xff; PAGE_SIZE];
        assert_eq!(file.read_at(0, &mut buf), Ok(PAGE_SIZE));
        assert_eq!(buf, [0; PAGE_SIZE]);
        assert_eq!(file.read_at(2 * PAGE_SIZE as u64, &mut buf), Ok(PAGE_SIZE));
        assert_eq!(&buf[..3], b"\0x\0");
        assert_eq!(file.write_buffered_at(0, b"a"), Ok(1));
        assert_eq!(file.write_buffered_at(1, b"b"), Ok(1));
        assert_eq!(fs.dirty_pages_total.load(Ordering::Acquire), 1);
        assert_eq!(
            file.write_buffered_at(len, &[1; PAGE_SIZE]),
            Err(FsError::NoSpace)
        );
        assert_eq!(fs.dirty_pages_total.load(Ordering::Acquire), 0);
        assert!(fs.dirty_inodes.lock().is_empty());
        assert_eq!(file.fallocate(0, len, 1), Err(FsError::NoSpace));
        assert_eq!(file.stat().unwrap().size, len);
        assert_eq!(file.read_at(0, &mut buf[..2]), Ok(2));
        assert_eq!(&buf[..2], b"ab");
        file.truncate(0).unwrap();
        assert_eq!(fs.statfs().unwrap().f_bfree, 7);
    }

    #[test]
    fn ext4_extent_fallocate_preserves_existing_data_and_releases_split_leaf() {
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = Arc::try_new(MemBlockDev::new(build_ext4_test_image())).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let file = fs.lookup(&fs.root_inode(), "seed.bin").unwrap();
        let len = 10 * PAGE_SIZE as u64;
        let free = fs.statfs().unwrap().f_bfree;
        for i in [2, 4, 6, 8] {
            file.fallocate(1, i * PAGE_SIZE as u64, 1).unwrap();
        }
        file.fallocate(0, 0, len).unwrap();
        file.fallocate(1, 0, len).unwrap();
        assert_eq!(file.stat().unwrap().size, len);
        assert_eq!(fs.statfs().unwrap().f_bfree, free - 10);
        let mut buf = [0; 16];
        assert_eq!(file.read_at(0, &mut buf), Ok(16));
        assert_eq!(&buf, b"EXT4-SEED-OKAY!!");
        assert_eq!(file.write_at(len - 1, b"y"), Ok(1));
        fs.sync().unwrap();
        drop((file, fs));
        let fs = Ext2Fs::mount(dev).unwrap();
        let file = fs.lookup(&fs.root_inode(), "seed.bin").unwrap();
        assert_eq!(file.read_at(len - 2, &mut buf[..2]), Ok(2));
        assert_eq!(&buf[..2], b"\0y");
        file.truncate(0).unwrap();
        assert_eq!(fs.statfs().unwrap().f_bfree, free + 1);

        // KEEP_SIZE blocks allocated beyond EOF must be reclaimable by PUNCH_HOLE.
        let base_free = fs.statfs().unwrap().f_bfree;
        file.fallocate(1, 0, 2 * PAGE_SIZE as u64).unwrap();
        assert_eq!(file.stat().unwrap().size, 0);
        assert_eq!(fs.statfs().unwrap().f_bfree, base_free - 2);
        file.fallocate(3, 0, PAGE_SIZE as u64).unwrap();
        assert_eq!(file.stat().unwrap().size, 0);
        assert_eq!(fs.statfs().unwrap().f_bfree, base_free - 1);
        file.fallocate(3, PAGE_SIZE as u64, PAGE_SIZE as u64)
            .unwrap();
        assert_eq!(fs.statfs().unwrap().f_bfree, base_free);

        // Preallocating over an existing long (>32 blocks) unwritten extent must
        // skip it intact rather than splitting it block-by-block.
        let long_len: u16 = PREALLOC_RUN_BLOCKS + 2;
        {
            let ext2_inode = file.as_any().downcast_ref::<Ext2Inode>().unwrap();
            let mut raw = ext2_inode.raw.write();
            let mut root = root_bytes(&raw);
            let mut hdr = decode_header(&root).unwrap();
            hdr.entries = 1;
            hdr.depth = 0;
            encode_header(&mut root, hdr);
            encode_extent(
                &mut root,
                0,
                Ext4Extent::unwritten(0, long_len, 28).unwrap(),
            );
            write_root_bytes(&mut raw, &root);
            raw.blocks_lo = u32::from(long_len) * (fs.block_size / 512);
        }
        file.fallocate(1, 0, u64::from(long_len) * PAGE_SIZE as u64)
            .unwrap();
        {
            let ext2_inode = file.as_any().downcast_ref::<Ext2Inode>().unwrap();
            let mut raw = ext2_inode.raw.write();
            let mut root = root_bytes(&raw);
            let mut hdr = decode_header(&root).unwrap();
            assert_eq!(hdr.depth, 0);
            assert_eq!(hdr.entries, 1);
            let ext = decode_extent(&root, 0).unwrap();
            assert!(ext.is_unwritten());
            assert_eq!(ext.len(), long_len);
            // Restore empty inline root so teardown matches the synthetic disk image.
            hdr.entries = 0;
            encode_header(&mut root, hdr);
            write_root_bytes(&mut raw, &root);
            raw.blocks_lo = 0;
        }
    }

    #[test]
    fn ext4_extent_live_mount_write_grow_truncate_and_remount() {
        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        large_extent_reclaim_and_replay();
        reclaim_restarts_and_partial_tail();
        #[cfg(feature = "host_harness")]
        unlink_does_not_hold_topology_during_reclaim();
        let dev = Arc::new(MemBlockDev::new(build_ext4_test_image()));
        let fs = Ext2Fs::mount(dev.clone()).expect("mount ext4 extent image");
        assert_eq!(fs.fs_type(), "ext4");

        // 1) Read pre-seeded extent-mapped file via extent map + block read.
        let root = fs.root_inode();
        let seed = fs.lookup(&root, "seed.bin").expect("lookup seed.bin");
        let seed_ext2 = seed.as_any().downcast_ref::<Ext2Inode>().unwrap();
        let seed_phys = fs
            .map_file_block(&seed_ext2.raw.read(), 0)
            .expect("map seed.bin block 0")
            .expect("seed.bin block 0 mapped");
        let mut blk_buf = [0u8; 4096];
        fs.read_block(seed_phys, &mut blk_buf).unwrap();
        assert_eq!(&blk_buf[..16], b"EXT4-SEED-OKAY!!");

        let baseline_free = fs.statfs().unwrap().f_bfree;

        // 2) Create a new file and write 6 non-contiguous sparse blocks (0, 2, 4, 6, 8, 10)
        //    so the inline 4-entry extent root MUST grow from depth 0 -> depth 1!
        let file = fs
            .create(
                &root,
                "grown.bin",
                FileMode::regular(0o644),
                &crate::topology::write().setup(0, 0),
            )
            .expect("create grown.bin");
        let file_ino = file.ino();

        for (i, blk) in [0u64, 2, 4, 6, 8, 10].iter().enumerate() {
            let payload = [(b'A' + i as u8); 16];
            assert_eq!(file.write_at(blk * 4096, &payload).unwrap(), 16);
        }
        fs.sync().expect("sync grown.bin");

        // Verify root grew to depth 1 and all 6 extents + sparse holes map accurately.
        let ext2_file = file.as_any().downcast_ref::<Ext2Inode>().unwrap();
        let raw_snap = *ext2_file.raw.read();
        let root_hdr = decode_header(&root_bytes(&raw_snap)).unwrap();
        assert_eq!(
            root_hdr.depth, 1,
            "6 non-contiguous extents must grow root to depth 1"
        );

        for (i, blk) in [0u32, 2, 4, 6, 8, 10].iter().enumerate() {
            let phys = fs
                .map_file_block(&raw_snap, *blk)
                .expect("map extent block")
                .expect("written extent must map");
            fs.read_block(phys, &mut blk_buf).unwrap();
            assert_eq!(&blk_buf[..16], &[(b'A' + i as u8); 16]);
            // Odd gap blocks must map as sparse holes (`None`).
            if *blk < 10 {
                assert_eq!(fs.map_file_block(&raw_snap, *blk + 1).unwrap(), None);
            }
        }

        // 3) Truncate to 0 and verify ALL 6 data blocks + 1 external extent block are reclaimed!
        file.truncate(0).expect("truncate grown.bin to 0");
        fs.sync().expect("sync after truncate");
        let after_trunc_free = fs.statfs().unwrap().f_bfree;
        assert_eq!(
            after_trunc_free, baseline_free,
            "truncate(0) must reclaim both data blocks and external extent block"
        );
        let post_hdr = decode_header(&root_bytes(&ext2_file.raw.read())).unwrap();
        assert_eq!(post_hdr.depth, 0);
        assert_eq!(post_hdr.entries, 0);

        // 4) Unlink and remount from persisted image to verify complete mount-time ownership proof!
        drop(file);
        fs.unlink(
            &root,
            "grown.bin",
            file_ino,
            Some(false),
            &crate::topology::write().setup(0, 0),
        )
        .expect("unlink grown.bin");
        fs.shutdown_sync().expect("shutdown_sync");
        drop(root);
        drop(seed);
        drop(fs);

        let remounted = Ext2Fs::mount(dev).expect("remount ext4 image cleanly");
        assert_eq!(remounted.fs_type(), "ext4");
        assert_eq!(remounted.statfs().unwrap().f_bfree, baseline_free);
    }

    #[test]
    fn ext4_extent_punch_hole_reclaims_blocks_splits_extent_and_seek_data_hole() {
        const FALLOC_FL_KEEP_SIZE: i32 = 0x01;
        const FALLOC_FL_PUNCH_HOLE: i32 = 0x02;

        let _heap_guard = crate::HEAP_TEST_LOCK.lock();
        let dev = Arc::new(MemBlockDev::new(build_ext4_test_image()));
        let fs = Ext2Fs::mount(dev.clone()).expect("mount ext4 extent image");
        let root = fs.root_inode();
        let baseline_free = fs.statfs().unwrap().f_bfree;

        let file = fs
            .create(
                &root,
                "punch_ext.bin",
                FileMode::regular(0o644),
                &crate::topology::write().setup(0, 0),
            )
            .expect("create punch_ext.bin");

        // Write 6 contiguous 4 KiB blocks (coalesced into a single extent [0..6)).
        let mut page = [0u8; 4096];
        for blk in 0..6u64 {
            page.fill(b'a' + blk as u8);
            assert_eq!(file.write_at(blk * 4096, &page).unwrap(), 4096);
        }
        fs.sync().expect("sync 6-block extent");
        assert_eq!(file.stat().unwrap().size, 6 * 4096);
        assert_eq!(file.stat().unwrap().blocks, 6 * 8);
        assert_eq!(fs.statfs().unwrap().f_bfree, baseline_free - 6);
        assert_eq!(file.seek_hole(0), Ok(6 * 4096));

        let sequence = || fs.journal.lock().as_ref().unwrap().next_sequence;
        let before = sequence();
        // 1) Punch middle blocks [2*4096 .. 4*4096): splits single extent [0..6)
        //    into [0..2) and [4..6), reclaiming 2 physical blocks.
        file.fallocate(
            FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
            2 * 4096,
            2 * 4096,
        )
        .expect("punch middle of extent");
        assert_eq!(sequence().wrapping_sub(before), 1);
        assert_eq!(file.stat().unwrap().size, 6 * 4096);
        assert_eq!(file.stat().unwrap().blocks, 4 * 8);
        assert_eq!(fs.statfs().unwrap().f_bfree, baseline_free - 4);
        assert_eq!(file.seek_hole(0), Ok(2 * 4096));
        assert_eq!(file.seek_data(2 * 4096), Ok(4 * 4096));

        let mut verify = [0u8; 4096];
        assert_eq!(file.read_at(2 * 4096, &mut verify).unwrap(), 4096);
        assert!(verify.iter().all(|&b| b == 0));
        assert_eq!(file.read_at(3 * 4096, &mut verify).unwrap(), 4096);
        assert!(verify.iter().all(|&b| b == 0));

        // 2) Unaligned punch [500 .. 4096 + 500): zeroes [500..4096) in block 0
        //    and [0..500) in block 1 without freeing either block.
        file.fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, 500, 4096)
            .expect("unaligned partial punch");
        assert_eq!(file.stat().unwrap().blocks, 4 * 8);
        assert_eq!(file.read_at(0, &mut verify).unwrap(), 4096);
        assert!(verify[..500].iter().all(|&b| b == b'a'));
        assert!(verify[500..].iter().all(|&b| b == 0));
        assert_eq!(file.read_at(4096, &mut verify).unwrap(), 4096);
        assert!(verify[..500].iter().all(|&b| b == 0));
        assert!(verify[500..].iter().all(|&b| b == b'b'));

        // 3) Punch all remaining blocks using a huge length (1 TiB): clamps at
        //    i_size and reclaims all 4 blocks; zero-length fallocate returns EINVAL.
        assert_eq!(
            file.fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, 0, 0),
            Err(FsError::Invalid)
        );
        file.fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, 0, 1u64 << 40)
            .expect("punch entire extent file with huge length");
        assert_eq!(file.stat().unwrap().size, 6 * 4096);
        assert_eq!(file.stat().unwrap().blocks, 0);
        assert_eq!(fs.statfs().unwrap().f_bfree, baseline_free);
        assert_eq!(file.seek_data(0), Err(FsError::NoDevice));
        assert_eq!(file.seek_hole(0), Ok(0));

        // 4) Depth-1 external leaf: punching block 0 must update parent `ei_block` to 2.
        let deep = fs
            .create(
                &root,
                "punch_depth1.bin",
                FileMode::regular(0o644),
                &crate::topology::write().setup(0, 0),
            )
            .expect("create punch_depth1.bin");
        for (i, blk) in [0u64, 2, 4, 6, 8, 10].iter().enumerate() {
            let payload = [(b'K' + i as u8); 16];
            assert_eq!(deep.write_at(blk * 4096, &payload).unwrap(), 16);
        }
        fs.sync().expect("sync punch_depth1.bin");
        deep.fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, 0, 4096)
            .expect("punch first block of depth-1 leaf");
        let deep_ext2 = deep.as_any().downcast_ref::<Ext2Inode>().unwrap();
        let deep_root = root_bytes(&deep_ext2.raw.read());
        let deep_hdr = decode_header(&deep_root).unwrap();
        assert_eq!(deep_hdr.depth, 1);
        assert_eq!(
            decode_idx(&deep_root, 0).unwrap().logical,
            2,
            "parent index ei_block must advance when external leaf slot 0 is removed"
        );
        assert_eq!(deep.seek_data(0), Ok(2 * 4096));

        // 5) Clean remount verifies persisted extent tree & block accounting.
        drop((file, deep, root));
        fs.shutdown_sync().expect("shutdown_sync");
        drop(fs);
        let remounted = Ext2Fs::mount(dev).expect("remount ext4 after PUNCH_HOLE");
        let rf = remounted
            .lookup(&remounted.root_inode(), "punch_ext.bin")
            .unwrap();
        assert_eq!(rf.stat().unwrap().size, 6 * 4096);
        assert_eq!(rf.stat().unwrap().blocks, 0);
        let rd = remounted
            .lookup(&remounted.root_inode(), "punch_depth1.bin")
            .unwrap();
        assert_eq!(rd.seek_data(0), Ok(2 * 4096));
    }

    #[test]
    fn extent_checkpoint_pressure_and_standalone_overwrite_fault_semantics() {
        const FALLOC_FL_KEEP_SIZE: i32 = 0x01;
        const FALLOC_FL_PUNCH_HOLE: i32 = 0x02;
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // 1) Extent mutation, truncate, and punch_hole encountering a pending
        //    delayed checkpoint under transient pressure must stay healthy,
        //    retain the pending epoch, and avoid running the dependent extent
        //    mutation prematurely.
        let mut raw_dev = MemBlockDev::new(build_ext4_test_image());
        raw_dev.coalesce = true;
        let dev = Arc::try_new(raw_dev).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).expect("mount coalescing ext4");
        let root = fs.root_inode();
        let file = {
            let topology = crate::topology::write();
            let ctx = topology.setup(0, 0);
            fs.create(&root, "ext_ckpt.bin", FileMode::regular(0o644), &ctx)
                .expect("create ext_ckpt.bin")
        };
        assert_eq!(file.write_at(0, &[0x61u8; 4096]), Ok(4096));
        assert_eq!(file.write_at(4096, &[0x62u8; 4096]), Ok(4096));

        // Create a fresh pending delayed epoch (FileCreate is delayed on 4 KiB
        // coalescing devices) before invoking extent operations.
        let _other = {
            let topology = crate::topology::write();
            let ctx = topology.setup(0, 0);
            fs.create(&root, "pending_tx.bin", FileMode::regular(0o644), &ctx)
                .expect("create pending_tx.bin")
        };
        let pending = fs.pending_checkpoint_count.load(Ordering::Acquire);
        assert!(pending > 0);

        // Exhaust checkpoint retries during extent write, truncate, and punch_hole.
        *dev.pressure.lock() = Some((0, 4, BlockError::Busy));
        assert_eq!(file.write_at(8192, &[0x63u8; 4096]), Err(FsError::Again));
        assert_eq!(fs.ensure_io_healthy(), Ok(()));
        assert!(fs.retry_checkpoint.load(Ordering::Acquire));
        assert_eq!(fs.pending_checkpoint_count.load(Ordering::Acquire), pending);
        assert_eq!(file.stat().unwrap().size, 8192);

        *dev.pressure.lock() = Some((0, 4, BlockError::NoMem));
        assert_eq!(file.truncate(4096), Err(FsError::NoMem));
        assert_eq!(fs.ensure_io_healthy(), Ok(()));
        assert_eq!(file.stat().unwrap().size, 8192);

        *dev.pressure.lock() = Some((0, 4, BlockError::Busy));
        assert_eq!(
            file.fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, 0, 4096),
            Err(FsError::Again)
        );
        assert_eq!(fs.ensure_io_healthy(), Ok(()));
        let mut check = [0u8; 16];
        assert_eq!(file.read_at(0, &mut check), Ok(16));
        assert_eq!(check, [0x61u8; 16]);

        // Clearing pressure allows extent write to finish the interrupted
        // checkpoint and proceed cleanly.
        *dev.pressure.lock() = None;
        assert_eq!(file.write_at(8192, &[0x63u8; 4096]), Ok(4096));
        assert_eq!(fs.ensure_io_healthy(), Ok(()));
        assert!(!fs.retry_checkpoint.load(Ordering::Acquire));
        assert_eq!(file.stat().unwrap().size, 12288);

        // 2) Standalone unchanged-inode extent overwrite:
        //    - Pre-submission `Busy` on `write_block` keeps the mount healthy.
        //    - Failed `flush_device` AFTER `write_block` MUST poison fail-closed.
        let ext2_inode = file.as_any().downcast_ref::<Ext2Inode>().unwrap();
        let same_ts = ext2_inode.raw.read().mtime;
        assert_eq!(file.write_buffered_at(0, &[0x77u8; 4096]), Ok(4096));
        {
            let mut dirty = ext2_inode.dirty.write();
            dirty.ts = same_ts;
            dirty.ts_dirty = false;
        }
        *dev.pressure.lock() = Some((0, 4, BlockError::Busy));
        assert_eq!(
            ext2_inode.flush_dirty_to_disk_with_fs(&fs),
            Err(FsError::Again)
        );
        assert_eq!(fs.ensure_io_healthy(), Ok(()));
        assert!(!ext2_inode.dirty.read().is_empty());

        // Now let `write_block` succeed (skip=1) and exhaust `flush_device` with
        // `NoMem`: the mount MUST poison fail-closed and normalize to `FsError::Io`
        // because storage already changed.
        *dev.pressure.lock() = Some((1, 4, BlockError::NoMem));
        assert_eq!(
            ext2_inode.flush_dirty_to_disk_with_fs(&fs),
            Err(FsError::Io)
        );
        assert!(fs.io_faulted.load(Ordering::Acquire));
        assert_eq!(fs.ensure_io_healthy(), Err(FsError::Io));

        // 3) Committed extent append whose eager home-block installation hits
        //    exhausted `Busy`: must preserve committed progress (size/offset),
        //    poison fail-closed, surface `FsError::Io` (NEVER `FsError::Again`)
        //    on `O_APPEND | O_SYNC`, and replay the committed append on remount.
        {
            let mut raw_dev2 = MemBlockDev::new(build_ext4_test_image());
            raw_dev2.coalesce = true;
            let dev2 = Arc::try_new(raw_dev2).unwrap();
            let fs2 = Ext2Fs::mount(dev2.clone()).expect("mount ext4 for committed append test");
            let root2 = fs2.root_inode();
            let f2 = {
                let topology = crate::topology::write();
                let ctx = topology.setup(0, 0);
                fs2.create(
                    &root2,
                    "ext_commit_busy.bin",
                    FileMode::regular(0o644),
                    &ctx,
                )
                .expect("create ext_commit_busy.bin")
            };
            assert_eq!(FileSystem::shutdown_sync(&*fs2), Ok(()));
            let fd = crate::traits::PreparedFileHandle::try_new()
                .unwrap()
                .bind_filesystem(fs2.clone())
                .finalize(
                    f2.clone(),
                    OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_APPEND | OpenFlags::O_SYNC),
                    true,
                );
            let handle = fd
                .as_any()
                .downcast_ref::<crate::traits::FileHandle>()
                .unwrap();

            // Coalesced eager extent allocation via default `write_batch_sync`:
            // op 0 = data write, op 1 = journal precommit, op 2 = precommit flush,
            // op 3 = commit block, op 4 = commit flush (now committed & durable!),
            // op 5 = first home-block write. Exhaust `Busy` at op 5!
            *dev2.failed_ops.lock() = Some(Vec::new());
            *dev2.pressure.lock() = Some((5, 4, BlockError::Busy));
            assert_eq!(handle.write(&[0x88u8; 4096]), Err(FsError::Io));
            assert_eq!(
                handle.current_offset(),
                4096,
                "shared offset must advance past committed extent append"
            );
            assert!(fs2.io_faulted.load(Ordering::Acquire));
            assert_eq!(f2.stat().err(), Some(FsError::Io));
            assert_eq!(
                f2.as_any()
                    .downcast_ref::<Ext2Inode>()
                    .unwrap()
                    .size
                    .load(Ordering::Acquire),
                4096
            );
            let failed = dev2.failed_ops.lock().take().unwrap();
            assert_eq!(fs2.superblock_home_target().0, 0);
            assert_eq!(fs2.group_descs.read()[0].block_bitmap, 2);
            // Verify all 4 injected failures targeted the exact coalesced eager
            // home-block write (blocks 0..3: superblock + GD + block bitmap = 12 KiB).
            assert_eq!(
                failed,
                [(false, 0, 3 * 4096); 4],
                "skip=5 must target exact coalesced eager home-block write (blocks 0..3)"
            );

            // Remount a FRESH device constructed from the durable snapshot
            // captured immediately after the injected home-write failure
            // (proving the commit block itself was durably flushed before homes).
            let crash_snap = dev2.durable_snapshot();
            drop((fd, f2, root2, fs2));
            let rec_dev = Arc::try_new(MemBlockDev::new(crash_snap)).unwrap();
            let rec_fs = Ext2Fs::mount(rec_dev).expect("remount replays committed extent append");
            let rec_file = rec_fs
                .lookup(&rec_fs.root_inode(), "ext_commit_busy.bin")
                .expect("lookup ext_commit_busy.bin");
            assert_eq!(rec_file.stat().unwrap().size, 4096);
            let mut verify = [0u8; 4096];
            assert_eq!(rec_file.read_at(0, &mut verify), Ok(4096));
            assert!(verify.iter().all(|&b| b == 0x88));
        }

        // 4) Extent sparse growth pre-stages its metadata transaction BEFORE
        //    zeroing any blocks: if reading the inode table block during
        //    `stage_inode_preflight` fails, `truncate` aborts with zero device
        //    writes and leaves the mount healthy; likewise, clean pre-submit
        //    `Busy` on the first sparse-grow data write returns `Again` cleanly
        //    and retries to completion.
        {
            let dev3 = Arc::try_new(MemBlockDev::new(build_ext4_test_image())).unwrap();
            let fs3 = Ext2Fs::mount(dev3.clone()).expect("mount ext4 for sparse grow");
            let root3 = fs3.root_inode();
            let f3 = {
                let topology = crate::topology::write();
                let ctx = topology.setup(0, 0);
                fs3.create(&root3, "ext_grow.bin", FileMode::regular(0o644), &ctx)
                    .expect("create ext_grow.bin")
            };
            assert_eq!(f3.write_at(0, &[0x4bu8; 4096]), Ok(4096));
            assert_eq!(f3.truncate(1024), Ok(()));
            assert_eq!(FileSystem::shutdown_sync(&*fs3), Ok(()));
            let ino = f3.stat().unwrap().ino as u32;
            let inode_target = fs3.inode_write_target(ino).expect("inode target");
            let inode_sector = u64::from(inode_target.block) * (4096 / 512);

            let writes_before = dev3.write_count.load(Ordering::Acquire);
            fs3.meta_cache_enabled.store(false, Ordering::Release);
            dev3.fail_read_sector.store(inode_sector, Ordering::Release);
            assert_eq!(f3.truncate(2048), Err(FsError::Io));
            assert_eq!(
                dev3.write_count.load(Ordering::Acquire),
                writes_before,
                "stage_inode_preflight failure must occur before any sparse-grow data write"
            );
            assert_eq!(fs3.ensure_io_healthy(), Ok(()));
            dev3.fail_read_sector.store(u64::MAX, Ordering::Release);
            fs3.meta_cache_enabled.store(true, Ordering::Release);

            let raw3 = *f3.as_any().downcast_ref::<Ext2Inode>().unwrap().raw.read();
            let mut sc3 = Ext2MutationScratch::try_new(4096).unwrap();
            let data_phys = fs3
                .map_extent_block(&raw3, 0, &[], &[], &mut sc3)
                .unwrap()
                .expect("mapped data block 0");
            let data_sector = u64::from(data_phys) * (4096 / 512);
            // Plant non-zero stale bytes beyond EOF on disk so the sparse-grow
            // zeroing write is genuinely required to produce clean zeroes.
            {
                let mut disk = dev3.data.lock();
                let off = (data_phys as usize) * 4096;
                disk[off + 1024..off + 2048].fill(0xee);
            }

            *dev3.failed_ops.lock() = Some(Vec::new());
            *dev3.pressure.lock() = Some((0, 4, BlockError::Busy));
            assert_eq!(f3.truncate(2048), Err(FsError::Again));
            assert_eq!(dev3.write_count.load(Ordering::Acquire), writes_before);
            assert_eq!(fs3.ensure_io_healthy(), Ok(()));
            let grow_failed = dev3.failed_ops.lock().take().unwrap();
            assert_eq!(
                grow_failed,
                [(false, data_sector, 4096); 4],
                "sparse-grow Busy must target the retained extent's mapped data block"
            );
            *dev3.pressure.lock() = None;

            assert_eq!(f3.truncate(2048), Ok(()));
            assert_eq!(FileSystem::shutdown_sync(&*fs3), Ok(()));
            let mut verify = [0u8; 2048];
            assert_eq!(f3.read_at(0, &mut verify), Ok(2048));
            assert!(verify[..1024].iter().all(|&b| b == 0x4b));
            assert!(verify[1024..2048].iter().all(|&b| b == 0x00));
        }

        // 5) [B-R6-3] Transient `Busy` on the 2nd sibling block while zeroing an
        //    unwritten extent (with full inline root so it cannot split) must
        //    NOT poison the mount because the extent remains unwritten on disk;
        //    clearing pressure and retrying succeeds cleanly.
        {
            let dev4 = Arc::try_new(MemBlockDev::new(build_ext4_seeded_image(32))).unwrap();
            let fs4 = Ext2Fs::mount(dev4.clone()).expect("mount ext4 for unwritten sibling");
            let root4 = fs4.root_inode();
            let f4 = {
                let topology = crate::topology::write();
                let ctx = topology.setup(0, 0);
                fs4.create(&root4, "unwritten_sib.bin", FileMode::regular(0o644), &ctx)
                    .expect("create unwritten_sib.bin")
            };
            // Populate 3 disjoint written extents in the inline root (slots 0..3),
            // leaving slot 3 for a 3-block unwritten extent (blocks 6, 7, 8).
            assert_eq!(f4.write_at(0, &[0x11u8; 4096]), Ok(4096));
            assert_eq!(f4.write_at(2 * 4096, &[0x22u8; 4096]), Ok(4096));
            assert_eq!(f4.write_at(4 * 4096, &[0x33u8; 4096]), Ok(4096));
            f4.fallocate(0, 6 * 4096, 3 * 4096)
                .expect("fallocate 3-block unwritten extent in 4th root slot");
            assert_eq!(FileSystem::shutdown_sync(&*fs4), Ok(()));

            // Resolve exact physical blocks of the 3-block unwritten extent (logical 6, 7, 8)
            // directly from the inline extent root (slot 3) and plant stale non-zero bytes
            // in siblings 6 & 8 on disk before triggering sibling zeroing.
            let sib6_phys = {
                let ext2_ino = f4.as_any().downcast_ref::<Ext2Inode>().unwrap();
                let raw = *ext2_ino.raw.read();
                let mut raw_bytes = [0u8; 60];
                for (i, &w) in raw.block.iter().enumerate() {
                    raw_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                }
                let ext = decode_extent(&raw_bytes, 3).expect("decode unwritten slot 3");
                assert_eq!(ext.logical, 6);
                assert!(ext.is_unwritten());
                assert_eq!(ext.len(), 3);
                ext.physical().expect("unwritten start physical block")
            };
            let sib8_phys = sib6_phys + 2;
            let sib8_sector = u64::from(sib8_phys) * 8;
            {
                let mut data = dev4.data.lock();
                let mut durable = dev4.durable.lock();
                let off6 = (sib6_phys as usize) * 4096;
                let off8 = (sib8_phys as usize) * 4096;
                data[off6..off6 + 4096].fill(0xde);
                durable[off6..off6 + 4096].fill(0xde);
                data[off8..off8 + 4096].fill(0xad);
                durable[off8..off8 + 4096].fill(0xad);
            }

            // Writing the middle block (logical 7) of a 3-block unwritten extent
            // with full inline root initializes siblings 6 & 8 first:
            // skip=1 lets sibling 6 succeed, then exhausts `Busy` on sibling 8!
            *dev4.failed_ops.lock() = Some(Vec::new());
            *dev4.pressure.lock() = Some((1, 4, BlockError::Busy));
            assert_eq!(f4.write_at(7 * 4096, &[0x55u8; 4096]), Err(FsError::Again));
            assert_eq!(
                fs4.ensure_io_healthy(),
                Ok(()),
                "transient Busy during unwritten-extent sibling zeroing must NOT poison mount"
            );
            let failed_sib8 = dev4.failed_ops.lock().take().unwrap();
            assert_eq!(
                failed_sib8,
                alloc::vec![(false, sib8_sector, 4096); 4],
                "all 4 bounded retry failures must target logical block 8's exact sector"
            );
            *dev4.pressure.lock() = None;

            // Unwritten semantics before retry: logical 6 & 8 still read as zeroes even
            // though sibling 8's backing sector on disk still holds stale 0xad.
            assert!(
                dev4.data.lock()[(sib8_phys as usize) * 4096..(sib8_phys as usize + 1) * 4096]
                    .iter()
                    .all(|&b| b == 0xad)
            );
            let mut pre6 = [0xffu8; 4096];
            let mut pre8 = [0xffu8; 4096];
            assert_eq!(f4.read_at(6 * 4096, &mut pre6), Ok(4096));
            assert_eq!(f4.read_at(8 * 4096, &mut pre8), Ok(4096));
            assert!(pre6.iter().all(|&b| b == 0));
            assert!(pre8.iter().all(|&b| b == 0));

            assert_eq!(f4.write_at(7 * 4096, &[0x55u8; 4096]), Ok(4096));
            assert_eq!(FileSystem::shutdown_sync(&*fs4), Ok(()));
            // Remount durable snapshot and verify siblings 6 & 8 are durably zeroed.
            let remount_dev4 = Arc::try_new(MemBlockDev::new(dev4.durable_snapshot())).unwrap();
            let remount_fs4 = Ext2Fs::mount(remount_dev4).expect("remount durable snapshot");
            let remount_f4 = remount_fs4
                .lookup(&remount_fs4.root_inode(), "unwritten_sib.bin")
                .expect("lookup unwritten_sib.bin");
            let mut b6 = [0xffu8; 4096];
            let mut b7 = [0u8; 4096];
            let mut b8 = [0xffu8; 4096];
            assert_eq!(remount_f4.read_at(6 * 4096, &mut b6), Ok(4096));
            assert_eq!(remount_f4.read_at(7 * 4096, &mut b7), Ok(4096));
            assert_eq!(remount_f4.read_at(8 * 4096, &mut b8), Ok(4096));
            assert!(b6.iter().all(|&b| b == 0));
            assert!(b7.iter().all(|&b| b == 0x55));
            assert!(b8.iter().all(|&b| b == 0));
        }

        // 6) [C43] Eager `nojournal` metadata-only extent sparse growth (no mapped
        //    blocks in `[8192, 12288)`): exhausting `Busy` or `NoMem` on the
        //    pre-home flush MUST NOT poison a healthy mount, MUST emit zero writes,
        //    MUST preserve durable size 8192, and MUST succeed on retry.
        for err in [BlockError::Busy, BlockError::NoMem] {
            let expected = match err {
                BlockError::Busy => FsError::Again,
                BlockError::NoMem => FsError::NoMem,
                _ => unreachable!(),
            };
            let dev5 = Arc::try_new(MemBlockDev::new(build_ext4_seeded_image(2))).unwrap();
            let key5 = Arc::as_ptr(&dev5) as *const () as usize;
            let opts5 = super::Ext2MountOptions {
                nojournal: true,
                async_commit: false,
                nobarrier: false,
            };
            let fs5 =
                Ext2Fs::mount_with_options(dev5.clone(), key5, 0, opts5).expect("mount nojournal");
            let seed = fs5
                .lookup(&fs5.root_inode(), "seed.bin")
                .expect("lookup seed.bin");
            assert_eq!(seed.stat().unwrap().size, 8192);
            assert_eq!(fs5.pending_checkpoint_count.load(Ordering::Acquire), 0);

            let writes_before = dev5.write_count.load(Ordering::Acquire);
            *dev5.failed_ops.lock() = Some(Vec::new());
            *dev5.pressure.lock() = Some((0, 4, err));
            assert_eq!(
                seed.truncate(12288),
                Err(expected),
                "metadata-only nojournal sparse extent growth must stay retryable on pre-home flush {err:?}"
            );
            let failed_flushes = dev5.failed_ops.lock().take().unwrap();
            assert_eq!(
                failed_flushes,
                alloc::vec![(true, 0, 0); 4],
                "all 4 exhausted transient errors must target the pre-home Flush barrier"
            );
            assert_eq!(
                dev5.write_count.load(Ordering::Acquire),
                writes_before,
                "pre-home flush exhaustion must emit zero writes"
            );
            assert_eq!(
                fs5.ensure_io_healthy(),
                Ok(()),
                "metadata-only nojournal sparse extent growth must NOT poison healthy mount"
            );
            // Durable image still has size 8192.
            let mid_dev = Arc::try_new(MemBlockDev::new(dev5.durable_snapshot())).unwrap();
            let mid_fs = Ext2Fs::mount(mid_dev).expect("remount unchanged snapshot");
            assert_eq!(
                mid_fs
                    .lookup(&mid_fs.root_inode(), "seed.bin")
                    .unwrap()
                    .stat()
                    .unwrap()
                    .size,
                8192
            );

            // Clear pressure and retry cleanly to 12288.
            *dev5.pressure.lock() = None;
            assert_eq!(seed.truncate(12288), Ok(()));
            assert_eq!(FileSystem::shutdown_sync(&*fs5), Ok(()));
            let final_dev = Arc::try_new(MemBlockDev::new(dev5.durable_snapshot())).unwrap();
            let final_fs = Ext2Fs::mount(final_dev).expect("remount grown snapshot");
            assert_eq!(
                final_fs
                    .lookup(&final_fs.root_inode(), "seed.bin")
                    .unwrap()
                    .stat()
                    .unwrap()
                    .size,
                12288
            );
        }
    }
}
