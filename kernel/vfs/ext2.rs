//! Ext2 filesystem implementation with write support
//!
//! Provides ext2 filesystem support:
//! - Mount and validate superblock
//! - Directory traversal and lookup
//! - File reading with page cache integration
//! - In-place writes to already-mapped blocks
//! - Ordered-data JBD2 transactions for direct-block allocation on Ext3 images
//!
//! Based on ext2 specification (https://www.nongnu.org/ext2-doc/)

use crate::traits::{FileHandle, FileSystem, Inode, PreparedFileHandle};
use crate::types::{DirEntry, FileMode, FileType, FsError, OpenFlags, Stat, TimeSpec};
use alloc::string::String;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use block::BlockDevice;
use core::any::Any;
use core::cmp;
use core::mem::size_of;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use kernel_core::FileDescriptor;
use kernel_crypto::sha256::Sha256;
use mm::{
    buddy_allocator, page_cache, HeapClass, HeapReservation, PageCacheEntry, PAGE_CACHE, PAGE_SIZE,
    PHYSICAL_MEMORY_OFFSET,
};
use spin::{Mutex, RwLock};

// ============================================================================
// Constants
// ============================================================================

/// Ext2 magic number
pub const EXT2_SUPER_MAGIC: u16 = 0xEF53;

/// Only the Linux creator layout defines the UID/GID high halves we write.
const EXT2_OS_LINUX: u32 = 0;

/// Read one mount metadata buffer while allowing only the block errors that
/// may be transient during device publication. The closure is deliberately
/// injected so hosted tests can exercise the retry boundary without a guest.
fn read_mount_metadata_with_retry<F>(mut read: F, buffer: &mut [u8]) -> Result<(), FsError>
where
    F: FnMut(&mut [u8]) -> Result<usize, block::BlockError>,
{
    const MOUNT_READ_RETRIES: usize = 3;
    for attempt in 0..MOUNT_READ_RETRIES {
        match read(buffer) {
            Ok(length) if length == buffer.len() => return Ok(()),
            Ok(_) => return Err(FsError::Io),
            Err(block::BlockError::Busy | block::BlockError::NoMem | block::BlockError::Io)
                if attempt + 1 < MOUNT_READ_RETRIES =>
            {
                core::hint::spin_loop();
            }
            Err(_) => return Err(FsError::Io),
        }
    }
    Err(FsError::Io)
}

/// Superblock offset from partition start
pub const SUPERBLOCK_OFFSET: u64 = 1024;

/// Root inode number
pub const EXT2_ROOT_INO: u32 = 2;

/// Number of direct blocks in inode
pub const EXT2_NDIR_BLOCKS: usize = 12;

/// Indirect block index
pub const EXT2_IND_BLOCK: usize = 12;

/// Double indirect block index
pub const EXT2_DIND_BLOCK: usize = 13;

/// Triple indirect block index
pub const EXT2_TIND_BLOCK: usize = 14;

const EXT2_FEATURE_INCOMPAT_FILETYPE: u32 = 0x0000_0002;
const EXT3_FEATURE_INCOMPAT_RECOVER: u32 = 0x0000_0004;
const EXT4_FEATURE_INCOMPAT_EXTENTS: u32 = 0x0000_0040;
const EXT4_FEATURE_INCOMPAT_64BIT: u32 = 0x0000_0080;
const EXT4_FEATURE_INCOMPAT_FLEX_BG: u32 = 0x0000_0200;
const EXT2_SUPPORTED_INCOMPAT: u32 = EXT2_FEATURE_INCOMPAT_FILETYPE
    | EXT3_FEATURE_INCOMPAT_RECOVER
    | EXT4_FEATURE_INCOMPAT_EXTENTS
    | EXT4_FEATURE_INCOMPAT_64BIT
    | EXT4_FEATURE_INCOMPAT_FLEX_BG;
const EXT3_FEATURE_COMPAT_HAS_JOURNAL: u32 = 0x0000_0004;
const EXT2_FEATURE_COMPAT_RESIZE_INODE: u32 = 0x0000_0010;
const EXT2_FEATURE_RO_COMPAT_SPARSE_SUPER: u32 = 0x0000_0001;
const EXT2_FEATURE_RO_COMPAT_LARGE_FILE: u32 = 0x0000_0002;
const EXT2_FEATURE_RO_COMPAT_BTREE_DIR: u32 = 0x0000_0004;
const EXT4_FEATURE_RO_COMPAT_HUGE_FILE: u32 = 0x0000_0008;
const EXT4_FEATURE_RO_COMPAT_DIR_NLINK: u32 = 0x0000_0020;
const EXT4_FEATURE_RO_COMPAT_EXTRA_ISIZE: u32 = 0x0000_0040;
const EXT3_SUPPORTED_RO_COMPAT: u32 = EXT2_FEATURE_RO_COMPAT_SPARSE_SUPER
    | EXT2_FEATURE_RO_COMPAT_LARGE_FILE
    | EXT2_FEATURE_RO_COMPAT_BTREE_DIR
    | EXT4_FEATURE_RO_COMPAT_HUGE_FILE
    | EXT4_FEATURE_RO_COMPAT_DIR_NLINK
    | EXT4_FEATURE_RO_COMPAT_EXTRA_ISIZE;

const JBD2_MAGIC: u32 = 0xC03B_3998;
const JBD2_DESCRIPTOR_BLOCK: u32 = 1;
const JBD2_COMMIT_BLOCK: u32 = 2;
const JBD2_SUPERBLOCK_V2: u32 = 4;

const JBD2_FEATURE_INCOMPAT_REVOKE: u32 = 0x0000_0001;
/// Zero-OS private writer-intent format. Active transactions without this bit
/// are rejected because standard JBD2 post-images contain no trustworthy old
/// state from which to validate a torn checkpoint.
const JBD2_FEATURE_INCOMPAT_ZERO_INTENT: u32 = 0x8000_0000;
const JBD2_SUPPORTED_INCOMPAT: u32 =
    JBD2_FEATURE_INCOMPAT_REVOKE | JBD2_FEATURE_INCOMPAT_ZERO_INTENT;

const JBD2_FLAG_ESCAPE: u16 = 0x0001;
const JBD2_FLAG_SAME_UUID: u16 = 0x0002;
const JBD2_FLAG_LAST_TAG: u16 = 0x0008;

/// Maximum metadata blocks a single JBD2 transaction may touch.  The
/// direct-allocation grammar uses exactly `DIRECT_ALLOCATION_METADATA_BLOCKS`;
/// the FileCreate grammar (`Ext2Fs::create`) may touch up to this many homes
/// (5 when the new and parent inodes share one inode-table block, or 6 when
/// they are distinct: inode bitmap, group descriptor, superblock, new-inode
/// table block, parent-inode table block, parent dir data block).
const JOURNAL_MAX_METADATA_BLOCKS: usize = 6;
/// Fixed metadata-block count for the direct-allocation grammar (block bitmap,
/// group descriptor, superblock, inode table).  Kept distinct from the
/// `JOURNAL_MAX_METADATA_BLOCKS` ceiling so that raising the FileCreate limit
/// does not silently grow this grammar's on-disk transaction size, its
/// recovery candidate count, or its self-test fixtures.
const DIRECT_ALLOCATION_METADATA_BLOCKS: usize = 4;
/// Mount-time minimum journal capacity: the journal must hold the largest
/// always-supported transaction (direct allocation).  FileCreate transactions
/// are capacity-checked at create time and return `NotSupported` when the
/// journal cannot hold a 6-block transaction, so they do not raise this floor
/// (and images with small journals — including the R180-6 synthetic test
/// image, `s_maxlen == 8` — remain mountable).
const JOURNAL_TRANSACTION_BLOCKS: u32 = 1 + DIRECT_ALLOCATION_METADATA_BLOCKS as u32 + 1;
const MAX_JOURNAL_BLOCKS: usize = 16 * 1024;

// hostile-but-geometrically-valid images must not turn mount or
// recovery into an effectively unbounded metadata walk.  These budgets are
// derived from the already-supported 64K-group geometry rather than from file
// size: resize-inode validation may inspect and retain at most 64 pointer-owned
// blocks per group (16 MiB each of on-disk work and u32 ownership state).
// Recovery of a newly published
// indirect tree is bounded by the same 16 MiB metadata-work envelope and a
// 4 MiB reference vector.  Images exceeding a budget fail closed at mount;
// ordinary file-size/read limits are unchanged.
const MAX_EXT2_GROUPS: u32 = 65_536;
const MAX_RESIZE_POINTER_WORDS: usize = MAX_EXT2_GROUPS as usize * 64;
const MAX_RESIZE_RESERVED_BLOCKS: usize = MAX_RESIZE_POINTER_WORDS;
const MAX_RECOVERY_MAPPING_SCAN_BYTES: usize = MAX_EXT2_GROUPS as usize * 256;
const MAX_RECOVERY_REFERENCED_BLOCKS: usize = MAX_JOURNAL_BLOCKS * 64;
const MAX_RECOVERY_CHANGED_BITMAPS: usize = JOURNAL_MAX_METADATA_BLOCKS;
const MAX_OWNERSHIP_REFERENCES: usize = MAX_EXT2_GROUPS as usize * 64;
const MAX_OWNERSHIP_INODES: u32 = MAX_EXT2_GROUPS * 64;
const MAX_OWNERSHIP_BITMAP_BYTES: usize = MAX_EXT2_GROUPS as usize * 1024;
const MAX_OWNERSHIP_MAPPING_BYTES: usize = MAX_EXT2_GROUPS as usize * 1024;
const MAX_OWNERSHIP_INODE_TABLE_BYTES: usize = MAX_EXT2_GROUPS as usize * 1024;
const MAX_SPARSE_GAP_MAPPING_NODES: usize = 4096;
// This is a retained-plan limit, not a logical-gap limit.  The
// plan retains only compact u32 physical IDs; at most two partial-block ranges
// live in stack-side boundary records.  This preserves the original 65,536
// actual-target contract within HeapClass::FilesystemIo's byte envelope.
const MAX_SPARSE_GAP_DATA_BLOCKS: usize = 65_536;
// The validation/count and exact-collection passes must observe
// the same ordered pointer graph.  Allocation-bitmap revalidation alone cannot
// distinguish a same-count substitution with another inode's allocated block.
const SPARSE_GAP_TRANSCRIPT_DOMAIN: &[u8] = b"Zero-OS ext2 sparse-gap transcript v1\0";

const JBD2_HEADER_BYTES: usize = 12;
const JBD2_TAG_BYTES: usize = 8;
const JBD2_SUPER_BLOCKSIZE_OFFSET: usize = 12;
const JBD2_SUPER_MAXLEN_OFFSET: usize = 16;
const JBD2_SUPER_FIRST_OFFSET: usize = 20;
const JBD2_SUPER_SEQUENCE_OFFSET: usize = 24;
const JBD2_SUPER_START_OFFSET: usize = 28;
const JBD2_SUPER_ERRNO_OFFSET: usize = 32;
const JBD2_SUPER_FEATURE_COMPAT_OFFSET: usize = 36;
const JBD2_SUPER_FEATURE_INCOMPAT_OFFSET: usize = 40;
const JBD2_SUPER_FEATURE_RO_COMPAT_OFFSET: usize = 44;
const JBD2_SUPER_UUID_OFFSET: usize = 48;
const JBD2_SUPER_NR_USERS_OFFSET: usize = 64;

mod extents;
mod namespace;
mod tree;
use namespace::{NamespaceExtra, NamespacePlan};
use tree::{TreeCursor, TreeEdge, TreePlan};

// Page-cache identities belong to object lifetimes, never reusable inode numbers.
static NEXT_EXT2_CACHE_ID: AtomicU64 = AtomicU64::new(1);

const ZERO_INTENT_MAGIC: [u8; 4] = *b"ZJ01";
const ZERO_INTENT_VERSION: u16 = 1;
const ZERO_INTENT_KIND_INODE_UPDATE: u8 = 1;
const ZERO_INTENT_KIND_DIRECT_ALLOCATION: u8 = 2;
const ZERO_INTENT_KIND_FILE_CREATE: u8 = 3;
const ZERO_INTENT_KIND_FILE_RENAME: u8 = 4;
/// EXT2-MUT: free one direct block. Same four homes as direct allocation.
const ZERO_INTENT_KIND_DIRECT_FREE: u8 = 5;
/// EXT2-MUT: lower an inode's size without freeing a block.
const ZERO_INTENT_KIND_INODE_SHRINK: u8 = 6;
/// EXT2-MUT: attach an all-zero single-indirect mapping block. Four homes.
const ZERO_INTENT_KIND_INDIRECT_ROOT_ALLOCATION: u8 = 7;
/// EXT2-MUT: detach and free an all-zero single-indirect mapping block.
const ZERO_INTENT_KIND_INDIRECT_ROOT_FREE: u8 = 8;
/// EXT2-MUT: allocate a data block through the mapping block. Five homes.
const ZERO_INTENT_KIND_INDIRECT_DATA_ALLOCATION: u8 = 9;
/// EXT2-MUT: free a data block through the mapping block. Five homes.
const ZERO_INTENT_KIND_INDIRECT_DATA_FREE: u8 = 10;
/// N4: update inode attributes (`mode` perm bits, `uid`/`gid`, `atime`/`mtime`/`ctime`)
/// without altering file type, size, link count, flags, or block mappings. One home.
const ZERO_INTENT_KIND_INODE_SETATTR: u8 = 20;
/// Atomic ext4 extent-tree metadata mutation (1..=6 homes: optional bitmap, GD, SB,
/// extent tree node(s), and inode table block as the final home).
const ZERO_INTENT_KIND_EXTENT_MUTATION: u8 = 21;

/// N4: Single source of truth for inode file types accepted by both
/// `Ext2Inode::setattr_mutation` and `validate_intent_inode_transition` so
/// every committed `InodeSetAttr` journal record is guaranteed replayable.
#[inline]
const fn ext2_setattr_kind_supported(kind: u16) -> bool {
    matches!(kind, EXT2_S_IFREG | EXT2_S_IFDIR | EXT2_S_IFLNK)
}

/// N4: Encode POSIX signed 64-bit seconds into Ext2/Ext3's 32-bit signed on-disk
/// timestamp (`i32::MIN..=i32::MAX`). Rejects out-of-range values instead of wrapping.
#[inline]
fn encode_ext2_timestamp(sec: i64) -> Result<u32, FsError> {
    i32::try_from(sec)
        .map(|signed| signed as u32)
        .map_err(|_| FsError::Invalid)
}

/// N4: Decode Ext2/Ext3's 32-bit signed on-disk timestamp into POSIX `i64` seconds,
/// preserving pre-epoch timestamps (e.g. `-1`) identically across `setattr`/`stat`.
#[inline]
fn decode_ext2_timestamp(raw: u32) -> i64 {
    (raw as i32) as i64
}
/// Metadata homes of an indirect data transaction: bitmap, group descriptor,
/// superblock, mapping block, inode.
const INDIRECT_DATA_METADATA_BLOCKS: usize = 5;
const ZERO_INTENT_MAGIC_OFFSET: usize = JBD2_HEADER_BYTES;
const ZERO_INTENT_VERSION_OFFSET: usize = 16;
const ZERO_INTENT_KIND_OFFSET: usize = 18;
const ZERO_INTENT_COUNT_OFFSET: usize = 19;
const ZERO_INTENT_INODE_OFFSET: usize = 20;
const ZERO_INTENT_FILE_BLOCK_OFFSET: usize = 24;
const ZERO_INTENT_PHYSICAL_OFFSET: usize = 28;
const ZERO_INTENT_PREIMAGE_HASHES_OFFSET: usize = 32;
const ZERO_INTENT_PREIMAGE_HASH_BYTES: usize = JOURNAL_MAX_METADATA_BLOCKS * 32;
const ZERO_INTENT_OLD_INODE_OFFSET: usize =
    ZERO_INTENT_PREIMAGE_HASHES_OFFSET + ZERO_INTENT_PREIMAGE_HASH_BYTES;
const ZERO_INTENT_DIGEST_OFFSET: usize = ZERO_INTENT_OLD_INODE_OFFSET + size_of::<Ext2InodeRaw>();
const ZERO_INTENT_END: usize = ZERO_INTENT_DIGEST_OFFSET + 32;
// FileCreate intent payload.  The digest occupies [ZERO_INTENT_DIGEST_OFFSET,
// ZERO_INTENT_END) exactly as for the other two kinds, so INODE_UPDATE and
// DIRECT_ALLOCATION keep their on-disk format byte-for-byte.  The two extra
// FILE_CREATE fields live in the trailing zero region that `decode_commit_intent`
// already requires to be zero for the other kinds; only FILE_CREATE writes them
// and only FILE_CREATE relaxes the trailing-zero check to start at
// `ZERO_INTENT_FILE_CREATE_END`.  `finish_transaction_digest` already hashes
// [ZERO_INTENT_END..], so new_ino/parent_ino are inside the authenticated digest.
const ZERO_INTENT_NEW_INO_OFFSET: usize = ZERO_INTENT_END;
const ZERO_INTENT_PARENT_INO_OFFSET: usize = ZERO_INTENT_NEW_INO_OFFSET + 4;
const ZERO_INTENT_FILE_CREATE_END: usize = ZERO_INTENT_PARENT_INO_OFFSET + 4;
// FileRename intent payload (lives in the same trailing region, after the
// FILE_CREATE fields).  Stores dir_off, rec_len, old_name_len, old_name so
// recovery can reverse the in-place name rewrite.  new_name is NOT stored:
// it is the post-image state, authenticated by the dir-block preimage hash.
// `finish_transaction_digest` hashes [ZERO_INTENT_END..], so these fields are
// inside the authenticated digest.
const ZERO_INTENT_RENAME_DIR_OFF_OFFSET: usize = ZERO_INTENT_FILE_CREATE_END;
const ZERO_INTENT_RENAME_REC_LEN_OFFSET: usize = ZERO_INTENT_RENAME_DIR_OFF_OFFSET + 4;
const ZERO_INTENT_RENAME_OLD_NAME_LEN_OFFSET: usize = ZERO_INTENT_RENAME_REC_LEN_OFFSET + 2;
const ZERO_INTENT_RENAME_OLD_NAME_OFFSET: usize = ZERO_INTENT_RENAME_OLD_NAME_LEN_OFFSET + 1;
const ZERO_INTENT_FILE_RENAME_END: usize = ZERO_INTENT_RENAME_OLD_NAME_OFFSET + 255;
const ZERO_INTENT_HASH_DOMAIN: &[u8] = b"Zero-OS ext3 journal intent v1\0";
const _: () = assert!(size_of::<Ext2InodeRaw>() == 128);
const _: () = assert!(ZERO_INTENT_END <= 1024);
const _: () = assert!(ZERO_INTENT_FILE_CREATE_END <= 1024);
const _: () = assert!(ZERO_INTENT_FILE_RENAME_END <= 1024);

/// Validate the complete half-open write range before Ext2 can
/// modify any block. The caller decides whether each mapped or direct-hole
/// block is supported; this keeps an unsupported indirect hole from appearing
/// after an earlier chunk has already reached persistent storage.
fn preflight_write_range<F>(
    offset: u64,
    len: usize,
    block_size: u64,
    mut is_mapped: F,
) -> Result<u64, FsError>
where
    F: FnMut(u32) -> Result<bool, FsError>,
{
    if block_size == 0 || block_size > u32::MAX as u64 {
        return Err(FsError::Invalid);
    }
    let len = u64::try_from(len).map_err(|_| FsError::Invalid)?;
    let end_offset = offset.checked_add(len).ok_or(FsError::Invalid)?;
    if len == 0 {
        return Ok(end_offset);
    }

    let first_block = u32::try_from(offset / block_size).map_err(|_| FsError::Invalid)?;
    let last_block = u32::try_from((end_offset - 1) / block_size).map_err(|_| FsError::Invalid)?;
    for file_block in first_block..=last_block {
        if !is_mapped(file_block)? {
            return Err(FsError::NotSupported);
        }
    }
    Ok(end_offset)
}

/// One reusable block-sized allocation for an entire ext2
/// write/append mutation. Every metadata/data RMW after the first persistent
/// write borrows this buffer instead of allocating another Vec.
struct Ext2MutationScratch {
    block: Vec<u8>,
    // Field order is load-bearing: the backing allocation is destroyed before
    // its transient heap reservation is released.
    _reservation: Option<HeapReservation>,
}

impl Ext2MutationScratch {
    fn validated_block_size(block_size: u32) -> Result<usize, FsError> {
        if !(1024..=65536).contains(&block_size) || size_of::<Ext2Superblock>() > 1024 {
            return Err(FsError::Invalid);
        }
        Ok(block_size as usize)
    }

    fn try_new(block_size: u32) -> Result<Self, FsError> {
        let block_size = Self::validated_block_size(block_size)?;
        let mut block = Vec::new();
        block
            .try_reserve_exact(block_size)
            .map_err(|_| FsError::NoMem)?;
        block.resize(block_size, 0);
        Ok(Self {
            block,
            _reservation: None,
        })
    }

    /// Reserve the allocator footprint before runtime filesystem I/O
    /// allocates its block scratch.  Hosted/early construction retains
    /// `try_new`; production mutation paths use this admitted constructor.
    fn try_new_admitted(block_size: u32) -> Result<Self, FsError> {
        let block_size = Self::validated_block_size(block_size)?;
        let estimated = mm::vec_charge_bytes::<u8>(block_size).map_err(|_| FsError::NoMem)?;
        let mut reservation =
            mm::try_reserve_heap(HeapClass::FilesystemIo, estimated).map_err(|_| FsError::NoMem)?;
        let mut block = Vec::new();
        block
            .try_reserve_exact(block_size)
            .map_err(|_| FsError::NoMem)?;
        let actual = mm::vec_charge_bytes::<u8>(block.capacity()).map_err(|_| FsError::NoMem)?;
        reservation.resize(actual).map_err(|_| FsError::NoMem)?;
        block.resize(block_size, 0);
        Ok(Self {
            block,
            _reservation: Some(reservation),
        })
    }

    #[inline]
    fn block(&self) -> &[u8] {
        &self.block
    }

    #[inline]
    fn block_mut(&mut self) -> &mut [u8] {
        &mut self.block
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.block.capacity()
    }
}

#[derive(Clone, Copy)]
enum Ext2WriteMode {
    Positioned(u64),
    Append,
}

#[derive(Clone, Copy)]
struct InodeWriteTarget {
    block: u32,
    start: usize,
    copy_len: usize,
}

/// Boot-time boundary probes for the allocation-free write preflight.
#[doc(hidden)]
pub fn run_ext2_direct_write_preflight_self_test() {
    const BLOCK_SIZE: u64 = 4096;
    const DIRECT_LIMIT: u64 = BLOCK_SIZE * EXT2_NDIR_BLOCKS as u64;

    let mut mapped_blocks = 0u32;
    assert_eq!(
        preflight_write_range(0, DIRECT_LIMIT as usize, BLOCK_SIZE, |block| {
            assert_eq!(block, mapped_blocks);
            mapped_blocks += 1;
            Ok(true)
        }),
        Ok(DIRECT_LIMIT)
    );
    assert_eq!(mapped_blocks, EXT2_NDIR_BLOCKS as u32);
    assert_eq!(
        preflight_write_range(DIRECT_LIMIT - 1, 1, BLOCK_SIZE, |block| Ok(block == 11)),
        Ok(DIRECT_LIMIT)
    );
    assert_eq!(
        preflight_write_range(DIRECT_LIMIT - 1, 2, BLOCK_SIZE, |block| Ok(block == 11)),
        Err(FsError::NotSupported)
    );
    assert_eq!(
        preflight_write_range(11 * BLOCK_SIZE, 1, BLOCK_SIZE, |_| Ok(false)),
        Err(FsError::NotSupported)
    );
    assert_eq!(
        preflight_write_range(
            DIRECT_LIMIT - BLOCK_SIZE / 2,
            BLOCK_SIZE as usize,
            BLOCK_SIZE,
            |block| Ok(block == 11),
        ),
        Err(FsError::NotSupported)
    );
    assert_eq!(
        preflight_write_range(u64::MAX - 1, 2, BLOCK_SIZE, |_| Ok(true)),
        Err(FsError::Invalid)
    );
    assert_eq!(
        preflight_write_range(0, 1, u64::MAX, |_| Ok(true)),
        Err(FsError::Invalid)
    );
    assert_eq!(
        preflight_write_range(DIRECT_LIMIT, 1, BLOCK_SIZE, |block| Ok(block == 12)),
        Ok(DIRECT_LIMIT + 1)
    );
    assert_eq!(
        preflight_write_range(DIRECT_LIMIT, BLOCK_SIZE as usize + 1, BLOCK_SIZE, |block| {
            Ok(block != 13)
        }),
        Err(FsError::NotSupported)
    );
}

/// Boot-time probes for RF178-39's allocation discipline and fallible lossy
/// directory-name decoder. Pointer/capacity stability proves buffer reuse does
/// not grow the Vec after the pre-mutation allocation succeeds.
#[doc(hidden)]
pub fn run_ext2_mutation_scratch_self_test() {
    assert!(matches!(
        Ext2MutationScratch::try_new(1023),
        Err(FsError::Invalid)
    ));
    assert!(matches!(
        Ext2MutationScratch::try_new(65537),
        Err(FsError::Invalid)
    ));

    for block_size in [1024u32, 4096, 65536] {
        let mut scratch = Ext2MutationScratch::try_new(block_size).expect("ext2 mutation scratch");
        let ptr = scratch.block.as_ptr();
        let capacity = scratch.block.capacity();
        scratch.block_mut().fill(0xA5);
        assert_eq!(scratch.block().len(), block_size as usize);
        assert_eq!(scratch.block.as_ptr(), ptr);
        assert_eq!(scratch.block.capacity(), capacity);
        scratch.block_mut().fill(0);
        assert_eq!(scratch.block.as_ptr(), ptr);
        assert_eq!(scratch.block.capacity(), capacity);
        scratch.block_mut().fill(u8::MAX);
        assert_eq!(
            Ext2Fs::bitmap_free_count(scratch.block(), block_size * 8),
            Ok(0)
        );
        scratch.block_mut()[block_size as usize - 1] &= 0x7F;
        assert_eq!(
            Ext2Fs::bitmap_free_count(scratch.block(), block_size * 8),
            Ok(1)
        );
    }

    assert_eq!(
        fallible_lossy_name("zero-OS".as_bytes()).expect("valid UTF-8 name"),
        "zero-OS"
    );
    assert_eq!(
        fallible_lossy_name("零-OS".as_bytes()).expect("valid multibyte UTF-8 name"),
        "零-OS"
    );
    assert_eq!(
        fallible_lossy_name(&[b'a', 0xF0, b'(', 0x8C, b'(', b'z']).expect("invalid UTF-8 name"),
        "a\u{FFFD}(\u{FFFD}(z"
    );
    assert_eq!(
        fallible_lossy_name(&[0xE2, 0x82]).expect("truncated UTF-8 name"),
        "\u{FFFD}"
    );
    assert_eq!(
        fallible_lossy_name(&[0x80, 0x80]).expect("consecutive invalid UTF-8 bytes"),
        "\u{FFFD}\u{FFFD}"
    );

    // The trace oracle and the journal crash oracle each own device
    // images plus filesystem Arcs.  Bound the trace oracle's lifetime so its
    // retained allocations are destroyed before the crash suite constructs a
    // second filesystem.  Runtime tests must exercise production allocation
    // behavior without manufacturing an impossible co-residency peak.
    {
        struct TraceBlockDevice {
            bytes: Mutex<Vec<u8>>,
            writes: AtomicU64,
        }

        impl BlockDevice for TraceBlockDevice {
            fn name(&self) -> &str {
                "ext2-rf178-39-trace"
            }

            fn sector_size(&self) -> u32 {
                512
            }

            fn capacity_sectors(&self) -> u64 {
                (self.bytes.lock().len() / 512) as u64
            }

            fn submit_bio(&self, _bio: block::Bio) -> Result<(), block::BlockError> {
                Err(block::BlockError::NotSupported)
            }

            fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, block::BlockError> {
                let start = usize::try_from(sector)
                    .ok()
                    .and_then(|sector| sector.checked_mul(512))
                    .ok_or(block::BlockError::Invalid)?;
                let end = start
                    .checked_add(buf.len())
                    .ok_or(block::BlockError::Invalid)?;
                let bytes = self.bytes.lock();
                let source = bytes.get(start..end).ok_or(block::BlockError::Invalid)?;
                buf.copy_from_slice(source);
                Ok(buf.len())
            }

            fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, block::BlockError> {
                let start = usize::try_from(sector)
                    .ok()
                    .and_then(|sector| sector.checked_mul(512))
                    .ok_or(block::BlockError::Invalid)?;
                let end = start
                    .checked_add(buf.len())
                    .ok_or(block::BlockError::Invalid)?;
                let mut bytes = self.bytes.lock();
                let target = bytes
                    .get_mut(start..end)
                    .ok_or(block::BlockError::Invalid)?;
                target.copy_from_slice(buf);
                self.writes
                    .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |writes| {
                        writes.checked_add(1)
                    })
                    .expect("ext2 trace write counter overflow");
                Ok(buf.len())
            }

            fn flush(&self) -> Result<(), block::BlockError> {
                Ok(())
            }
        }

        let mut device_bytes = Vec::new();
        device_bytes
            .try_reserve_exact(8 * 1024)
            .expect("trace block-device bytes");
        device_bytes.resize(8 * 1024, 0);
        device_bytes[2 * 1024] |= 1 << 1;
        let inode2_tail_start = 3 * 1024 + 256 + size_of::<Ext2InodeRaw>();
        device_bytes[inode2_tail_start..inode2_tail_start + 128].fill(0xA5);
        let device = Arc::try_new(TraceBlockDevice {
            bytes: Mutex::new(device_bytes),
            writes: AtomicU64::new(0),
        })
        .expect("trace block device");
        let dev: Arc<dyn BlockDevice> = device.clone();

        // SAFETY: Ext2Superblock contains only integer fields and byte arrays.
        let mut superblock: Ext2Superblock = unsafe { core::mem::zeroed() };
        superblock.inodes_count = 8;
        superblock.blocks_count = 8;
        superblock.free_blocks_count = 2;
        superblock.first_data_block = 1;
        superblock.blocks_per_group = 8;
        superblock.inodes_per_group = 8;
        let mut group_descs = Vec::new();
        group_descs
            .try_reserve_exact(1)
            .expect("trace group descriptor");
        group_descs.push(Ext2GroupDesc {
            inode_bitmap: 2,
            inode_table: 3,
            free_blocks_count: 2,
            ..Ext2GroupDesc::default()
        });
        let fs = Arc::try_new(Ext2Fs {
            fs_id: crate::identity::allocate_fs_id().expect("self-test filesystem ID"),
            dev,
            superblock: RwLock::new(superblock),
            group_descs: RwLock::new(group_descs),
            block_size: 1024,
            sector_size: 512,
            blocks_count: 8,
            blocks_per_group: 8,
            inodes_per_group: 8,
            inode_size: 256,
            root: RwLock::new(None),
            inode_cache: WeakArcCache::new(),
            orphan_lock: Mutex::new(()),
            meta_lock: Mutex::new(()),
            journal: Mutex::new(None),
            resize_reserved_blocks: RwLock::new(Vec::new()),
            io_faulted: AtomicBool::new(false),
            mapping_bytes: AtomicUsize::new(0),
            self_ref: Mutex::new(None),
            meta_cache: Mutex::new(MetadataBlockCache::new()),
            meta_cache_enabled: AtomicBool::new(false),
            pending_checkpoint: Mutex::new(PendingCheckpointBuffer::new()),
            pending_checkpoint_count: AtomicUsize::new(0),
            last_sync_ms: AtomicU64::new(0),
            dirty_pages_total: AtomicUsize::new(0),
            dirty_inodes: Mutex::new(Vec::new()),
            group_desc_size: size_of::<Ext2GroupDesc>(),
            _mount_lease: None,
        })
        .expect("trace ext2 filesystem");
        let mut raw = Ext2InodeRaw::default();
        raw.mode = EXT2_S_IFREG | 0o644;
        raw.size_lo = 1;
        raw.links_count = 1;
        raw.blocks_lo = 2;
        raw.block[0] = 5;
        let inode = fs
            .inode_cache
            .get_or_try_insert_with(2, || fs.new_inode_from_raw(2, raw))
            .expect("trace canonical inode");

        let inode_target = fs.inode_write_target(2).expect("trace inode target");
        let mut inode_scratch =
            Ext2MutationScratch::try_new(1024).expect("trace inode mutation scratch");
        fs.write_inode_raw_locked(inode_target, &raw, &mut inode_scratch)
            .expect("first trace inode RMW");
        let mut next_raw = raw;
        next_raw.size_lo = 2;
        fs.write_inode_raw_locked(inode_target, &next_raw, &mut inode_scratch)
            .expect("second trace inode RMW");
        assert_eq!(device.writes.load(Ordering::Relaxed), 2);
        assert_eq!(inode.write_at(0, b"A"), Err(FsError::ReadOnly));
        assert_eq!(inode.append_write(b"B"), Err(FsError::ReadOnly));
        assert_eq!(device.writes.load(Ordering::Relaxed), 2);
        assert_eq!(inode.raw.read().block, raw.block);
        assert_eq!(inode.raw.read().blocks_lo, raw.blocks_lo);
        assert!(
            device.bytes.lock()[inode2_tail_start..inode2_tail_start + 128]
                .iter()
                .all(|&byte| byte == 0xA5)
        );

        // Recovery may update only the base inode record.  A valid
        // mapped-inode after-image passes, but changing one byte in the 128-byte
        // implementation-specific tail fails before any device write.
        let mut journal_blocks = Vec::new();
        journal_blocks
            .try_reserve_exact(1)
            .expect("trace journal block map");
        journal_blocks.push(6);
        let trace_journal = Ext2Journal {
            blocks: journal_blocks,
            mapping_blocks: Vec::new(),
            owned_blocks: Vec::new(),
            max_len: 1,
            first: 0,
            next_sequence: 0,
            start: 0,
            tail_logical: 0,
            pending_txs: 0,
            uuid: [0xA5; 16],
            feature_incompat: 0,
            superblock_image: Ext2BlockBuf::empty(),
            tx_images: Ext2BlockBuf::empty(),
            checkpoint_buf: Ext2BlockBuf::empty(),
        };
        let entry = JournalOverlayEntry {
            home: 3,
            log: 0,
            flags: JBD2_FLAG_LAST_TAG,
            order: 0,
            image_offset: 0,
        };
        {
            let mut bytes = device.bytes.lock();
            let home = bytes[3 * 1024..4 * 1024].to_vec();
            bytes[6 * 1024..7 * 1024].copy_from_slice(&home);
            let mut logged = next_raw;
            logged.size_lo = 3;
            logged.ctime = 7;
            logged.mtime = 7;
            let logged_bytes = unsafe {
                core::slice::from_raw_parts(
                    &logged as *const Ext2InodeRaw as *const u8,
                    size_of::<Ext2InodeRaw>(),
                )
            };
            bytes[6 * 1024 + 256..6 * 1024 + 256 + logged_bytes.len()]
                .copy_from_slice(logged_bytes);
        }
        let mut entries = [entry];
        let post_images = fs
            .freeze_recovery_post_images(&trace_journal, &mut entries)
            .expect("freeze trace recovery image");
        let mut preimage_hashes = [[0u8; 32]; JOURNAL_MAX_METADATA_BLOCKS];
        preimage_hashes[0] = Sha256::digest(&device.bytes.lock()[3 * 1024..4 * 1024]);
        let intent = JournalCommitIntent {
            kind: ZERO_INTENT_KIND_INODE_UPDATE,
            metadata_count: 1,
            inode_number: 2,
            file_block: u32::MAX,
            physical: 0,
            preimage_hashes,
            old_inode: next_raw,
            new_ino: 0,
            parent_ino: 0,
            rename_dir_off: 0,
            rename_rec_len: 0,
            rename_old_name_len: 0,
            rename_old_name: [0; 255],
            namespace: NamespaceExtra::default(),
            tree_level: 0,
        };
        let writes_before_recovery_validation = device.writes.load(Ordering::Relaxed);
        assert!(fs
            .validate_recovery_grammar(&entries, &post_images, Some(&intent))
            .is_ok());
        device.bytes.lock()[6 * 1024 + 256 + size_of::<Ext2InodeRaw>()] ^= 1;
        assert!(
            fs.validate_recovery_grammar(&entries, &post_images, Some(&intent))
                .is_ok(),
            "validation must keep consuming the frozen post-image"
        );
        let mut hostile_entries = [entry];
        let hostile_post_images = fs
            .freeze_recovery_post_images(&trace_journal, &mut hostile_entries)
            .expect("freeze hostile trace recovery image");
        assert!(fs
            .validate_recovery_grammar(&hostile_entries, &hostile_post_images, Some(&intent))
            .is_err());
        assert_eq!(
            device.writes.load(Ordering::Relaxed),
            writes_before_recovery_validation
        );

        let mut hole_raw = raw;
        hole_raw.size_lo = 1024;
        let hole_inode = fs
            .inode_cache
            .get_or_try_insert_with(3, || fs.new_inode_from_raw(3, hole_raw))
            .expect("trace hole inode");
        let writes_before_reject = device.writes.load(Ordering::Relaxed);
        let bytes_before_reject = device.bytes.lock().clone();
        assert_eq!(hole_inode.write_at(1023, b"XY"), Err(FsError::ReadOnly));
        assert_eq!(
            device.writes.load(Ordering::Relaxed),
            writes_before_reject,
            "plain-Ext2 rejection must occur before any device write"
        );
        assert_eq!(*device.bytes.lock(), bytes_before_reject);
        assert_eq!(hole_inode.raw.read().block, hole_raw.block);
        assert_eq!(hole_inode.raw.read().blocks_lo, hole_raw.blocks_lo);

        // An ambiguous inode-table-block write poisons the whole mount: regular
        // data and metadata entry points must not keep trusting neighbor inodes.
        fs.io_faulted.store(true, Ordering::Release);
        let inode_dyn: Arc<dyn Inode> = inode.clone();
        assert!(matches!(inode.stat(), Err(FsError::Io)));
        assert!(matches!(
            inode.clone().open(
                OpenFlags::new(OpenFlags::O_RDONLY),
                PreparedFileHandle::try_new()
                    .expect("poisoned-open descriptor preparation")
                    .bind_filesystem(fs.clone()),
            ),
            Err(FsError::Io)
        ));
        assert!(matches!(inode.readdir(0), Err(FsError::Io)));
        assert!(matches!(fs.lookup(&inode_dyn, "missing"), Err(FsError::Io)));
        assert!(matches!(inode.read_at(0, &mut [0u8; 1]), Err(FsError::Io)));
        assert!(matches!(inode.write_at(0, b"Z"), Err(FsError::Io)));
        fs.io_faulted.store(false, Ordering::Release);
    }

    run_ext2_journal_transaction_self_test();
}

/// Hosted/boot-time crash probes for R180-6's ordered-data JBD2 transaction.
#[doc(hidden)]
pub fn run_ext2_journal_transaction_self_test() {
    const BLOCK_SIZE: usize = 1024;
    const BLOCKS: usize = 32;
    const FILE_INO: u32 = 12;
    const JOURNAL_INO: u32 = 8;
    const JOURNAL_FIRST_PHYS: u32 = 8;
    const FIRST_FREE_BLOCK: u32 = 16;
    const MUTATION_OPS: u64 = 17;

    struct CrashState {
        live: Vec<u8>,
        durable: Vec<u8>,
    }

    struct CrashBlockDevice {
        state: Mutex<CrashState>,
        read_only: bool,
        operation: AtomicU64,
        fail_at: AtomicU64,
        persist_write_at: AtomicU64,
        error_after_write_at: AtomicU64,
        torn_write_at: AtomicU64,
        torn_write_len: AtomicU64,
        torn_observed_sector: AtomicU64,
        short_read_sector: AtomicU64,
        failed: AtomicBool,
    }

    impl CrashBlockDevice {
        fn new(image: Vec<u8>) -> Self {
            Self::with_read_only(image, false)
        }

        fn new_read_only(image: Vec<u8>) -> Self {
            Self::with_read_only(image, true)
        }

        fn with_read_only(image: Vec<u8>, read_only: bool) -> Self {
            Self {
                state: Mutex::new(CrashState {
                    live: image.clone(),
                    durable: image,
                }),
                read_only,
                operation: AtomicU64::new(0),
                fail_at: AtomicU64::new(0),
                persist_write_at: AtomicU64::new(0),
                error_after_write_at: AtomicU64::new(0),
                torn_write_at: AtomicU64::new(0),
                torn_write_len: AtomicU64::new(0),
                torn_observed_sector: AtomicU64::new(u64::MAX),
                short_read_sector: AtomicU64::new(u64::MAX),
                failed: AtomicBool::new(false),
            }
        }

        fn arm(&self, fail_at: u64, persist_write_at: u64) {
            self.operation.store(0, Ordering::Release);
            self.fail_at.store(fail_at, Ordering::Release);
            self.persist_write_at
                .store(persist_write_at, Ordering::Release);
            self.error_after_write_at.store(0, Ordering::Release);
            self.torn_write_at.store(0, Ordering::Release);
            self.torn_write_len.store(0, Ordering::Release);
            self.torn_observed_sector.store(u64::MAX, Ordering::Release);
            self.short_read_sector.store(u64::MAX, Ordering::Release);
            self.failed.store(false, Ordering::Release);
        }

        fn arm_write_then_error(&self, operation: u64, persist: bool) {
            self.operation.store(0, Ordering::Release);
            self.fail_at.store(0, Ordering::Release);
            self.persist_write_at
                .store(if persist { operation } else { 0 }, Ordering::Release);
            self.error_after_write_at
                .store(operation, Ordering::Release);
            self.torn_write_at.store(0, Ordering::Release);
            self.torn_write_len.store(0, Ordering::Release);
            self.torn_observed_sector.store(u64::MAX, Ordering::Release);
            self.failed.store(false, Ordering::Release);
        }

        fn arm_torn_write(&self, operation: u64, durable_prefix: usize) {
            assert!(operation != 0);
            assert!(durable_prefix < BLOCK_SIZE);
            self.operation.store(0, Ordering::Release);
            self.fail_at.store(0, Ordering::Release);
            self.persist_write_at.store(0, Ordering::Release);
            self.error_after_write_at.store(0, Ordering::Release);
            self.torn_write_at.store(operation, Ordering::Release);
            self.torn_write_len.store(
                u64::try_from(durable_prefix).expect("torn-write prefix fits u64"),
                Ordering::Release,
            );
            self.torn_observed_sector.store(u64::MAX, Ordering::Release);
            self.short_read_sector.store(u64::MAX, Ordering::Release);
            self.failed.store(false, Ordering::Release);
        }

        fn observed_torn_sector(&self) -> Option<u64> {
            match self.torn_observed_sector.load(Ordering::Acquire) {
                u64::MAX => None,
                sector => Some(sector),
            }
        }

        fn arm_short_read(&self, sector: u64) {
            self.short_read_sector.store(sector, Ordering::Release);
        }

        fn begin_mutation(&self) -> Result<u64, block::BlockError> {
            if self.failed.load(Ordering::Acquire) {
                return Err(block::BlockError::Io);
            }
            let operation = self
                .operation
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |value| {
                    value.checked_add(1)
                })
                .map_err(|_| block::BlockError::Io)?
                + 1;
            let fail_at = self.fail_at.load(Ordering::Acquire);
            if fail_at != 0 && operation == fail_at {
                self.failed.store(true, Ordering::Release);
                return Err(block::BlockError::Io);
            }
            Ok(operation)
        }

        fn durable_snapshot(&self) -> Vec<u8> {
            self.state.lock().durable.clone()
        }
    }

    impl BlockDevice for CrashBlockDevice {
        fn name(&self) -> &str {
            "ext3-r180-6-crash"
        }

        fn sector_size(&self) -> u32 {
            512
        }

        fn capacity_sectors(&self) -> u64 {
            (self.state.lock().live.len() / 512) as u64
        }

        fn is_read_only(&self) -> bool {
            self.read_only
        }

        fn submit_bio(&self, _bio: block::Bio) -> Result<(), block::BlockError> {
            Err(block::BlockError::NotSupported)
        }

        fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, block::BlockError> {
            let start = usize::try_from(sector)
                .ok()
                .and_then(|sector| sector.checked_mul(512))
                .ok_or(block::BlockError::Invalid)?;
            let end = start
                .checked_add(buf.len())
                .ok_or(block::BlockError::Invalid)?;
            let state = self.state.lock();
            buf.copy_from_slice(
                state
                    .live
                    .get(start..end)
                    .ok_or(block::BlockError::Invalid)?,
            );
            if sector == self.short_read_sector.load(Ordering::Acquire) {
                Ok(buf.len().saturating_sub(1))
            } else {
                Ok(buf.len())
            }
        }

        fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, block::BlockError> {
            if self.read_only {
                return Err(block::BlockError::ReadOnly);
            }
            let start = usize::try_from(sector)
                .ok()
                .and_then(|sector| sector.checked_mul(512))
                .ok_or(block::BlockError::Invalid)?;
            let end = start
                .checked_add(buf.len())
                .ok_or(block::BlockError::Invalid)?;
            let operation = self.begin_mutation()?;
            let mut state = self.state.lock();
            if operation == self.torn_write_at.load(Ordering::Acquire) {
                self.torn_observed_sector.store(sector, Ordering::Release);
                let prefix = usize::try_from(self.torn_write_len.load(Ordering::Acquire))
                    .map_err(|_| block::BlockError::Invalid)?;
                let live = state
                    .live
                    .get_mut(start..start + prefix)
                    .ok_or(block::BlockError::Invalid)?;
                live.copy_from_slice(buf.get(..prefix).ok_or(block::BlockError::Invalid)?);
                let durable = state
                    .durable
                    .get_mut(start..start + prefix)
                    .ok_or(block::BlockError::Invalid)?;
                durable.copy_from_slice(buf.get(..prefix).ok_or(block::BlockError::Invalid)?);
                self.failed.store(true, Ordering::Release);
                return Ok(prefix);
            }
            state
                .live
                .get_mut(start..end)
                .ok_or(block::BlockError::Invalid)?
                .copy_from_slice(buf);
            if operation == self.persist_write_at.load(Ordering::Acquire) {
                state
                    .durable
                    .get_mut(start..end)
                    .ok_or(block::BlockError::Invalid)?
                    .copy_from_slice(buf);
            }
            if operation == self.error_after_write_at.load(Ordering::Acquire) {
                self.failed.store(true, Ordering::Release);
                return Err(block::BlockError::Io);
            }
            Ok(buf.len())
        }

        fn flush(&self) -> Result<(), block::BlockError> {
            if self.read_only {
                return Err(block::BlockError::ReadOnly);
            }
            self.begin_mutation()?;
            let mut state = self.state.lock();
            let CrashState { live, durable } = &mut *state;
            durable.copy_from_slice(live);
            Ok(())
        }
    }

    struct SecondReadMutationDevice {
        inner: Arc<CrashBlockDevice>,
        target_sector: u64,
        target_reads: AtomicU64,
        enabled: AtomicBool,
        mutation_offset: usize,
        replacement: u32,
    }

    impl BlockDevice for SecondReadMutationDevice {
        fn name(&self) -> &str {
            "ext3-frozen-recovery-probe"
        }

        fn sector_size(&self) -> u32 {
            self.inner.sector_size()
        }

        fn capacity_sectors(&self) -> u64 {
            self.inner.capacity_sectors()
        }

        fn is_read_only(&self) -> bool {
            self.inner.is_read_only()
        }

        fn submit_bio(&self, bio: block::Bio) -> Result<(), block::BlockError> {
            self.inner.submit_bio(bio)
        }

        fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, block::BlockError> {
            let read = self.inner.read_sync(sector, buf)?;
            if self.enabled.load(Ordering::Acquire)
                && sector == self.target_sector
                && buf.len() == BLOCK_SIZE
            {
                // lint-fetch-add: allow (bounded test-only fault-injection read counter)
                let prior = self.target_reads.fetch_add(1, Ordering::AcqRel);
                if prior != 0 {
                    let end = self
                        .mutation_offset
                        .checked_add(size_of::<u32>())
                        .ok_or(block::BlockError::Invalid)?;
                    buf.get_mut(self.mutation_offset..end)
                        .ok_or(block::BlockError::Invalid)?
                        .copy_from_slice(&self.replacement.to_le_bytes());
                }
            }
            Ok(read)
        }

        fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, block::BlockError> {
            self.inner.write_sync(sector, buf)
        }

        fn flush(&self) -> Result<(), block::BlockError> {
            self.inner.flush()
        }
    }

    struct JournalReadCountDevice {
        inner: Arc<CrashBlockDevice>,
        logical_reads: Mutex<[u64; 8]>,
    }

    impl JournalReadCountDevice {
        fn reads(&self) -> [u64; 8] {
            *self.logical_reads.lock()
        }
    }

    impl BlockDevice for JournalReadCountDevice {
        fn name(&self) -> &str {
            "ext3-private-journal-read-count"
        }

        fn sector_size(&self) -> u32 {
            self.inner.sector_size()
        }

        fn capacity_sectors(&self) -> u64 {
            self.inner.capacity_sectors()
        }

        fn is_read_only(&self) -> bool {
            self.inner.is_read_only()
        }

        fn submit_bio(&self, bio: block::Bio) -> Result<(), block::BlockError> {
            self.inner.submit_bio(bio)
        }

        fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, block::BlockError> {
            let read = self.inner.read_sync(sector, buf)?;
            if buf.len() == BLOCK_SIZE {
                let byte_offset = sector.checked_mul(512).ok_or(block::BlockError::Invalid)?;
                if byte_offset % BLOCK_SIZE as u64 == 0 {
                    let physical = byte_offset / BLOCK_SIZE as u64;
                    let first = JOURNAL_FIRST_PHYS as u64;
                    if let Some(logical) = physical.checked_sub(first).filter(|value| *value < 8) {
                        let mut reads = self.logical_reads.lock();
                        let slot = reads
                            .get_mut(
                                usize::try_from(logical).map_err(|_| block::BlockError::Invalid)?,
                            )
                            .ok_or(block::BlockError::Invalid)?;
                        *slot = slot.checked_add(1).ok_or(block::BlockError::Io)?;
                    }
                }
            }
            Ok(read)
        }

        fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, block::BlockError> {
            self.inner.write_sync(sector, buf)
        }

        fn flush(&self) -> Result<(), block::BlockError> {
            self.inner.flush()
        }
    }

    fn copy_struct<T>(image: &mut [u8], offset: usize, value: &T) {
        let bytes =
            unsafe { core::slice::from_raw_parts(value as *const T as *const u8, size_of::<T>()) };
        image[offset..offset + bytes.len()].copy_from_slice(bytes);
    }

    fn read_struct<T: Copy>(image: &[u8], offset: usize) -> T {
        unsafe { core::ptr::read_unaligned(image[offset..].as_ptr() as *const T) }
    }

    fn journal_logical_offset(logical: u32) -> usize {
        assert!(logical < 8);
        usize::try_from(JOURNAL_FIRST_PHYS + logical)
            .expect("journal physical block fits usize")
            .checked_mul(BLOCK_SIZE)
            .expect("journal byte offset fits usize")
    }

    fn journal_sequence(image: &[u8]) -> u32 {
        read_be_u32(
            image,
            journal_logical_offset(0) + JBD2_SUPER_SEQUENCE_OFFSET,
        )
        .expect("journal sequence")
    }

    fn resign_private_transaction(image: &mut [u8], metadata_count: usize) {
        assert!((1..=JOURNAL_MAX_METADATA_BLOCKS).contains(&metadata_count));
        let sequence = journal_sequence(image);
        let mut uuid = [0u8; 16];
        uuid.copy_from_slice(
            &image[journal_logical_offset(0) + JBD2_SUPER_UUID_OFFSET
                ..journal_logical_offset(0) + JBD2_SUPER_UUID_OFFSET + 16],
        );

        let mut hasher = Sha256::new();
        hasher.update(ZERO_INTENT_HASH_DOMAIN);
        hasher.update(&uuid);
        hasher.update(&sequence.to_be_bytes());
        hasher.update(&image[journal_logical_offset(1)..journal_logical_offset(1) + BLOCK_SIZE]);
        for index in 0..metadata_count {
            let logical = u32::try_from(index + 2).expect("transaction logical block fits u32");
            let offset = journal_logical_offset(logical);
            hasher.update(&image[offset..offset + BLOCK_SIZE]);
        }

        let commit_logical =
            u32::try_from(metadata_count + 2).expect("commit logical block fits u32");
        let commit_offset = journal_logical_offset(commit_logical);
        hasher.update(&image[commit_offset..commit_offset + ZERO_INTENT_DIGEST_OFFSET]);
        hasher.update(&[0u8; 32]);
        hasher.update(&image[commit_offset + ZERO_INTENT_END..commit_offset + BLOCK_SIZE]);
        let digest = hasher.finalize();
        image[commit_offset + ZERO_INTENT_DIGEST_OFFSET..commit_offset + ZERO_INTENT_END]
            .copy_from_slice(&digest);
    }

    fn resequence_private_transaction(image: &mut [u8], metadata_count: usize, sequence: u32) {
        assert!((1..=JOURNAL_MAX_METADATA_BLOCKS).contains(&metadata_count));
        write_be_u32(
            image,
            journal_logical_offset(0) + JBD2_SUPER_SEQUENCE_OFFSET,
            sequence,
        )
        .expect("journal superblock sequence");
        write_be_u32(image, journal_logical_offset(1) + 8, sequence)
            .expect("journal descriptor sequence");
        let commit_logical =
            u32::try_from(metadata_count + 2).expect("commit logical block fits u32");
        write_be_u32(image, journal_logical_offset(commit_logical) + 8, sequence)
            .expect("journal commit sequence");
        resign_private_transaction(image, metadata_count);
    }

    fn relocate_private_transaction(
        image: &mut [u8],
        metadata_count: usize,
        start: u32,
        wrap: bool,
    ) {
        assert!((1..=JOURNAL_MAX_METADATA_BLOCKS).contains(&metadata_count));
        assert!((1..8).contains(&start));
        let transaction_blocks = metadata_count + 2;
        let source_start = journal_logical_offset(1);
        let source_end = source_start + transaction_blocks * BLOCK_SIZE;
        // lint-fallible: BOUNDED(journal self-test scaffold; transaction_blocks <= DIRECT_ALLOCATION_METADATA_BLOCKS+2, fixed)
        let source = image[source_start..source_end].to_vec();
        image[journal_logical_offset(1)..journal_logical_offset(0) + 8 * BLOCK_SIZE].fill(0);
        for index in 0..transaction_blocks {
            let index = u32::try_from(index).expect("transaction index fits u32");
            let logical = if wrap {
                1 + (start - 1 + index) % 7
            } else {
                start.checked_add(index).expect("relocated logical block")
            };
            assert!(logical < 8);
            let destination = journal_logical_offset(logical);
            let source_offset =
                usize::try_from(index).expect("transaction source index") * BLOCK_SIZE;
            image[destination..destination + BLOCK_SIZE]
                .copy_from_slice(&source[source_offset..source_offset + BLOCK_SIZE]);
        }
        write_be_u32(
            image,
            journal_logical_offset(0) + JBD2_SUPER_START_OFFSET,
            start,
        )
        .expect("relocated journal start");
    }

    fn mark_block_allocated(image: &mut [u8], block: u32) {
        let bit = block.checked_sub(1).expect("group-zero filesystem block");
        assert_eq!(
            image[3 * BLOCK_SIZE + (bit / 8) as usize] & (1u8 << (bit % 8)),
            0,
            "synthetic block must start free"
        );
        image[3 * BLOCK_SIZE + (bit / 8) as usize] |= 1u8 << (bit % 8);
        let mut superblock: Ext2Superblock = read_struct(image, SUPERBLOCK_OFFSET as usize);
        superblock.free_blocks_count -= 1;
        copy_struct(image, SUPERBLOCK_OFFSET as usize, &superblock);
        let mut desc: Ext2GroupDesc = read_struct(image, 2 * BLOCK_SIZE);
        desc.free_blocks_count -= 1;
        copy_struct(image, 2 * BLOCK_SIZE, &desc);
    }

    fn bitmap_allocated(image: &[u8], block: u32) -> bool {
        let bit = block.checked_sub(1).expect("group-zero filesystem block");
        image[3 * BLOCK_SIZE + (bit / 8) as usize] & (1u8 << (bit % 8)) != 0
    }

    fn bitmap_block_allocated(bitmap: &[u8], block: u32) -> bool {
        let bit = block.checked_sub(1).expect("group-zero filesystem block");
        bitmap[(bit / 8) as usize] & (1u8 << (bit % 8)) != 0
    }

    fn journal_start(image: &[u8]) -> u32 {
        read_be_u32(
            image,
            JOURNAL_FIRST_PHYS as usize * BLOCK_SIZE + JBD2_SUPER_START_OFFSET,
        )
        .expect("journal start")
    }

    fn synthetic_image() -> Vec<u8> {
        let mut image = Vec::new();
        image
            .try_reserve_exact(BLOCKS * BLOCK_SIZE)
            .expect("R180-6 synthetic image");
        image.resize(BLOCKS * BLOCK_SIZE, 0);

        let uuid = [0x5Au8; 16];
        let mut superblock: Ext2Superblock = unsafe { core::mem::zeroed() };
        superblock.inodes_count = 16;
        superblock.blocks_count = BLOCKS as u32;
        superblock.free_blocks_count = 16;
        superblock.free_inodes_count = 5;
        superblock.first_data_block = 1;
        superblock.blocks_per_group = BLOCKS as u32;
        superblock.frags_per_group = BLOCKS as u32;
        superblock.inodes_per_group = 16;
        superblock.magic = EXT2_SUPER_MAGIC;
        superblock.state = 1;
        superblock.rev_level = 1;
        superblock.first_ino = 11;
        superblock.inode_size = size_of::<Ext2InodeRaw>() as u16;
        superblock.feature_compat = EXT3_FEATURE_COMPAT_HAS_JOURNAL;
        superblock.feature_incompat = EXT2_FEATURE_INCOMPAT_FILETYPE;
        superblock.feature_ro_compat = EXT2_FEATURE_RO_COMPAT_SPARSE_SUPER;
        superblock.uuid = [0xA5; 16];
        superblock.journal_uuid = uuid;
        superblock.journal_inum = JOURNAL_INO;
        copy_struct(&mut image, SUPERBLOCK_OFFSET as usize, &superblock);

        let group_desc = Ext2GroupDesc {
            block_bitmap: 3,
            inode_bitmap: 4,
            inode_table: 5,
            free_blocks_count: 16,
            free_inodes_count: 5,
            used_dirs_count: 1,
            ..Ext2GroupDesc::default()
        };
        copy_struct(&mut image, 2 * BLOCK_SIZE, &group_desc);

        for block in 1..FIRST_FREE_BLOCK {
            let bit = block - 1;
            image[3 * BLOCK_SIZE + (bit / 8) as usize] |= 1u8 << (bit % 8);
        }
        for ino in (1..=10).chain(core::iter::once(FILE_INO)) {
            let bit = ino - 1;
            image[4 * BLOCK_SIZE + (bit / 8) as usize] |= 1u8 << (bit % 8);
        }

        let mut root = Ext2InodeRaw::default();
        root.mode = EXT2_S_IFDIR | 0o755;
        root.size_lo = BLOCK_SIZE as u32;
        root.links_count = 2;
        root.blocks_lo = 2;
        root.block[0] = 7;
        copy_struct(
            &mut image,
            5 * BLOCK_SIZE + size_of::<Ext2InodeRaw>(),
            &root,
        );

        let mut file = Ext2InodeRaw::default();
        file.mode = EXT2_S_IFREG | 0o644;
        file.links_count = 1;
        copy_struct(
            &mut image,
            5 * BLOCK_SIZE + (FILE_INO as usize - 1) * size_of::<Ext2InodeRaw>(),
            &file,
        );

        let mut journal_inode = Ext2InodeRaw::default();
        journal_inode.mode = EXT2_S_IFREG | 0o600;
        journal_inode.size_lo = (8 * BLOCK_SIZE) as u32;
        journal_inode.blocks_lo = 16;
        for logical in 0..8usize {
            journal_inode.block[logical] = JOURNAL_FIRST_PHYS + logical as u32;
        }
        copy_struct(
            &mut image,
            5 * BLOCK_SIZE + (JOURNAL_INO as usize - 1) * size_of::<Ext2InodeRaw>(),
            &journal_inode,
        );

        // The ownership oracle also validates directory references. Keep this
        // synthetic root a real directory instead of an all-zero placeholder.
        let directory = &mut image[7 * BLOCK_SIZE..8 * BLOCK_SIZE];
        for (off, ino, name, kind, len) in [
            (0, 2, &b"."[..], EXT2_FT_DIR, 12u16),
            (12, 2, &b".."[..], EXT2_FT_DIR, 12),
            (
                24,
                FILE_INO,
                &b"file"[..],
                EXT2_FT_REG_FILE,
                (BLOCK_SIZE - 24) as u16,
            ),
        ] {
            directory[off..off + 4].copy_from_slice(&ino.to_le_bytes());
            directory[off + 4..off + 6].copy_from_slice(&len.to_le_bytes());
            directory[off + 6] = name.len() as u8;
            directory[off + 7] = kind;
            directory[off + 8..off + 8 + name.len()].copy_from_slice(name);
        }

        let journal_super = &mut image[JOURNAL_FIRST_PHYS as usize * BLOCK_SIZE
            ..(JOURNAL_FIRST_PHYS as usize + 1) * BLOCK_SIZE];
        write_be_u32(journal_super, 0, JBD2_MAGIC).expect("journal magic");
        write_be_u32(journal_super, 4, JBD2_SUPERBLOCK_V2).expect("journal type");
        write_be_u32(
            journal_super,
            JBD2_SUPER_BLOCKSIZE_OFFSET,
            BLOCK_SIZE as u32,
        )
        .expect("journal block size");
        write_be_u32(journal_super, JBD2_SUPER_MAXLEN_OFFSET, 8).expect("journal maxlen");
        write_be_u32(journal_super, JBD2_SUPER_FIRST_OFFSET, 1).expect("journal first");
        write_be_u32(journal_super, JBD2_SUPER_SEQUENCE_OFFSET, 1).expect("journal sequence");
        write_be_u32(journal_super, JBD2_SUPER_START_OFFSET, 0).expect("journal start");
        write_be_u32(
            journal_super,
            JBD2_SUPER_FEATURE_INCOMPAT_OFFSET,
            JBD2_FEATURE_INCOMPAT_REVOKE | JBD2_FEATURE_INCOMPAT_ZERO_INTENT,
        )
        .expect("journal features");
        journal_super[JBD2_SUPER_UUID_OFFSET..JBD2_SUPER_UUID_OFFSET + 16].copy_from_slice(&uuid);
        write_be_u32(journal_super, JBD2_SUPER_NR_USERS_OFFSET, 1).expect("journal users");

        image
    }

    fn mount_image(image: Vec<u8>) -> (Arc<CrashBlockDevice>, Arc<Ext2Fs>, Arc<Ext2Inode>) {
        let device = Arc::try_new(CrashBlockDevice::new(image)).expect("crash block device");
        let (fs, file) = mount_device(&device).expect("mount synthetic Ext3 image");
        (device, fs, file)
    }

    fn mount_device(
        device: &Arc<CrashBlockDevice>,
    ) -> Result<(Arc<Ext2Fs>, Arc<Ext2Inode>), FsError> {
        let dev: Arc<dyn BlockDevice> = device.clone();
        let fs = Ext2Fs::mount(dev)?;
        let file = fs.load_inode(FILE_INO)?;
        Ok((fs, file))
    }

    // The boot oracle executes many independent 64 KiB crash
    // scenarios inside the 1 MiB kernel heap. Each scenario explicitly drops
    // its device image and filesystem/inode Arcs at its last assertion so the
    // test measures production allocation behavior instead of accumulating an
    // impossible whole-suite co-residency peak.

    fn assert_recovered_state(
        fs: &Arc<Ext2Fs>,
        file: &Arc<Ext2Inode>,
        payload: &[u8],
        allocated_blocks: usize,
    ) {
        assert_recovered_state_with_tail(fs, file, payload, allocated_blocks, true);
    }

    fn assert_recovered_state_with_tail(
        fs: &Arc<Ext2Fs>,
        file: &Arc<Ext2Inode>,
        payload: &[u8],
        allocated_blocks: usize,
        require_zero_tail: bool,
    ) {
        let raw = *file.raw.read();
        assert_eq!(raw.size_lo as usize, payload.len());
        assert_eq!(raw.size_high_or_dir_acl, 0);
        assert_eq!(file.size.load(Ordering::Acquire) as usize, payload.len());
        assert_eq!(raw.blocks_lo as usize, allocated_blocks * 2);
        for index in 0..EXT2_NDIR_BLOCKS {
            let expected = if index < allocated_blocks {
                FIRST_FREE_BLOCK + index as u32
            } else {
                0
            };
            assert_eq!(raw.block[index], expected);
        }
        assert_eq!(
            fs.superblock.read().free_blocks_count,
            16 - allocated_blocks as u32
        );
        assert_ne!(
            fs.superblock.read().feature_incompat & EXT3_FEATURE_INCOMPAT_RECOVER,
            0
        );
        assert_eq!(
            fs.group_descs.read()[0].free_blocks_count,
            16 - allocated_blocks as u16
        );
        assert_eq!(fs.journal.lock().as_ref().expect("journal").start, 0);

        let mut metadata =
            Ext2MutationScratch::try_new(BLOCK_SIZE as u32).expect("metadata verification scratch");
        fs.read_physical_block(3, metadata.block_mut())
            .expect("read recovered block bitmap");
        for index in 0..2usize {
            assert_eq!(
                bitmap_block_allocated(metadata.block(), FIRST_FREE_BLOCK + index as u32),
                index < allocated_blocks
            );
        }
        fs.read_physical_block(JOURNAL_FIRST_PHYS, metadata.block_mut())
            .expect("read recovered journal superblock");
        assert_eq!(
            read_be_u32(metadata.block(), JBD2_SUPER_START_OFFSET).expect("journal start"),
            0
        );

        for block_index in 0..allocated_blocks {
            let mut block =
                Ext2MutationScratch::try_new(BLOCK_SIZE as u32).expect("verification scratch");
            fs.read_block(FIRST_FREE_BLOCK + block_index as u32, block.block_mut())
                .expect("read allocated data block");
            let start = block_index * BLOCK_SIZE;
            let end = cmp::min(start + BLOCK_SIZE, payload.len());
            assert_eq!(&block.block()[..end - start], &payload[start..end]);
            if require_zero_tail {
                assert!(block.block()[end - start..].iter().all(|byte| *byte == 0));
            }
        }
    }

    fn assert_unallocated(fs: &Arc<Ext2Fs>, file: &Arc<Ext2Inode>) {
        assert_recovered_state(fs, file, &[], 0);
    }

    fn assert_retry_then_clean_mount(
        image: Vec<u8>,
        payload: &[u8],
        allocated_blocks: usize,
        require_zero_tail: bool,
    ) {
        let (retry_device, retry_fs, retry_file) = mount_image(image);
        assert_recovered_state_with_tail(
            &retry_fs,
            &retry_file,
            payload,
            allocated_blocks,
            require_zero_tail,
        );
        let converged = retry_device.durable_snapshot();
        assert_eq!(journal_start(&converged), 0);
        drop(retry_file);
        drop(retry_fs);
        drop(retry_device);

        let (clean_device, clean_fs, clean_file) = mount_image(converged.clone());
        assert_recovered_state_with_tail(
            &clean_fs,
            &clean_file,
            payload,
            allocated_blocks,
            require_zero_tail,
        );
        assert_eq!(
            clean_device.operation.load(Ordering::Acquire),
            0,
            "a third mount of the converged image must not write"
        );
        assert_eq!(clean_device.durable_snapshot(), converged);
    }

    let base = synthetic_image();
    for group in [0, 1, 3, 5, 7, 9, 25, 27, 49] {
        assert!(Ext2Fs::group_has_superblock(group, true));
    }
    for group in [2, 4, 6, 8, 10, 11, 13, 17] {
        assert!(!Ext2Fs::group_has_superblock(group, true));
    }
    assert!(Ext2Fs::group_has_superblock(65_535, false));

    // Stock e2fsprogs internal journals leave s_journal_uuid zero
    // and copy the filesystem UUID into the JBD2 superblock.  Mount must bind
    // that form before upgrading the clean legacy journal to the private
    // intent grammar and marking the filesystem as recovery-aware.
    let mut standard_internal = base.clone();
    let mut standard_super: Ext2Superblock =
        read_struct(&standard_internal, SUPERBLOCK_OFFSET as usize);
    standard_super.journal_uuid = [0; 16];
    let standard_uuid = standard_super.uuid;
    copy_struct(
        &mut standard_internal,
        SUPERBLOCK_OFFSET as usize,
        &standard_super,
    );
    let journal_super_offset = JOURNAL_FIRST_PHYS as usize * BLOCK_SIZE;
    standard_internal[journal_super_offset + JBD2_SUPER_UUID_OFFSET
        ..journal_super_offset + JBD2_SUPER_UUID_OFFSET + 16]
        .copy_from_slice(&standard_uuid);
    write_be_u32(
        &mut standard_internal,
        journal_super_offset + JBD2_SUPER_FEATURE_INCOMPAT_OFFSET,
        JBD2_FEATURE_INCOMPAT_REVOKE,
    )
    .expect("standard internal journal feature field");
    let standard_device = Arc::try_new(CrashBlockDevice::new(standard_internal))
        .expect("standard internal journal device");
    let dev: Arc<dyn BlockDevice> = standard_device.clone();
    let standard_fs = Ext2Fs::mount(dev).expect("mount standard internal journal identity");
    let standard_durable = standard_device.durable_snapshot();
    let durable_super: Ext2Superblock = read_struct(&standard_durable, SUPERBLOCK_OFFSET as usize);
    assert_eq!(durable_super.journal_uuid, [0; 16]);
    assert_ne!(
        durable_super.feature_incompat & EXT3_FEATURE_INCOMPAT_RECOVER,
        0
    );
    assert_eq!(
        read_be_u32(
            &standard_durable[journal_super_offset..journal_super_offset + BLOCK_SIZE],
            JBD2_SUPER_FEATURE_INCOMPAT_OFFSET,
        )
        .expect("upgraded standard journal feature"),
        JBD2_FEATURE_INCOMPAT_REVOKE | JBD2_FEATURE_INCOMPAT_ZERO_INTENT
    );
    drop(standard_fs);
    drop(standard_durable);
    drop(standard_device);

    // A cleared explicit field is not permission to accept an unrelated or
    // absent journal identity.  All rejection variants must occur pre-write.
    let mut fallback_mismatch = base.clone();
    let mut mismatch_super: Ext2Superblock =
        read_struct(&fallback_mismatch, SUPERBLOCK_OFFSET as usize);
    mismatch_super.journal_uuid = [0; 16];
    copy_struct(
        &mut fallback_mismatch,
        SUPERBLOCK_OFFSET as usize,
        &mismatch_super,
    );
    let mismatch_device = Arc::try_new(CrashBlockDevice::new(fallback_mismatch))
        .expect("fallback UUID mismatch device");
    let dev: Arc<dyn BlockDevice> = mismatch_device.clone();
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Invalid)));
    assert_eq!(mismatch_device.operation.load(Ordering::Acquire), 0);
    drop(mismatch_device);

    let mut zero_identity = base.clone();
    let mut zero_super: Ext2Superblock = read_struct(&zero_identity, SUPERBLOCK_OFFSET as usize);
    zero_super.uuid = [0; 16];
    zero_super.journal_uuid = [0; 16];
    copy_struct(&mut zero_identity, SUPERBLOCK_OFFSET as usize, &zero_super);
    zero_identity[journal_super_offset + JBD2_SUPER_UUID_OFFSET
        ..journal_super_offset + JBD2_SUPER_UUID_OFFSET + 16]
        .fill(0);
    let zero_device =
        Arc::try_new(CrashBlockDevice::new(zero_identity)).expect("zero journal identity device");
    let dev: Arc<dyn BlockDevice> = zero_device.clone();
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Invalid)));
    assert_eq!(zero_device.operation.load(Ordering::Acquire), 0);
    drop(zero_device);

    let mut zero_jbd_uuid = base.clone();
    zero_jbd_uuid[journal_super_offset + JBD2_SUPER_UUID_OFFSET
        ..journal_super_offset + JBD2_SUPER_UUID_OFFSET + 16]
        .fill(0);
    let zero_jbd_device =
        Arc::try_new(CrashBlockDevice::new(zero_jbd_uuid)).expect("zero JBD2 UUID device");
    let dev: Arc<dyn BlockDevice> = zero_jbd_device.clone();
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Invalid)));
    assert_eq!(zero_jbd_device.operation.load(Ordering::Acquire), 0);
    drop(zero_jbd_device);

    let mut explicit_mismatch = base.clone();
    explicit_mismatch[journal_super_offset + JBD2_SUPER_UUID_OFFSET
        ..journal_super_offset + JBD2_SUPER_UUID_OFFSET + 16]
        .fill(0xC3);
    let explicit_device = Arc::try_new(CrashBlockDevice::new(explicit_mismatch))
        .expect("explicit UUID mismatch device");
    let dev: Arc<dyn BlockDevice> = explicit_device.clone();
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Invalid)));
    assert_eq!(explicit_device.operation.load(Ordering::Acquire), 0);
    drop(explicit_device);

    // Plain Ext2 cannot make data+inode persistence atomic.  A
    // writable device therefore fails at mount, while an explicitly read-only
    // export remains inspectable and rejects mutation before device I/O.
    let mut plain = base.clone();
    let mut plain_super: Ext2Superblock = read_struct(&plain, SUPERBLOCK_OFFSET as usize);
    plain_super.feature_compat &= !EXT3_FEATURE_COMPAT_HAS_JOURNAL;
    plain_super.feature_incompat &= !EXT3_FEATURE_INCOMPAT_RECOVER;
    plain_super.journal_uuid = [0; 16];
    plain_super.journal_inum = 0;
    // REGRESSION: clearing HAS_JOURNAL alone does not produce a valid
    // plain ext2 image.  The synthetic journal inode has zero links and still
    // owns blocks 8 through 15, so the complete ownership scan correctly rejects it.
    // Model journal removal fully: retain inode 8's reserved bitmap bit, clear
    // its inode contents, release its data blocks, and reconcile both free-block
    // counters.  Free-block contents need not be erased by ext2.
    const SYNTHETIC_JOURNAL_BLOCKS: u32 = 8;
    let journal_inode_offset =
        5 * BLOCK_SIZE + (JOURNAL_INO as usize - 1) * size_of::<Ext2InodeRaw>();
    copy_struct(&mut plain, journal_inode_offset, &Ext2InodeRaw::default());
    for block in JOURNAL_FIRST_PHYS..JOURNAL_FIRST_PHYS + SYNTHETIC_JOURNAL_BLOCKS {
        let bit = block - 1;
        plain[3 * BLOCK_SIZE + (bit / 8) as usize] &= !(1u8 << (bit % 8));
    }
    plain_super.free_blocks_count = plain_super
        .free_blocks_count
        .checked_add(SYNTHETIC_JOURNAL_BLOCKS)
        .expect("plain ext2 free-block count");
    copy_struct(&mut plain, SUPERBLOCK_OFFSET as usize, &plain_super);
    let mut plain_desc: Ext2GroupDesc = read_struct(&plain, 2 * BLOCK_SIZE);
    plain_desc.free_blocks_count = plain_desc
        .free_blocks_count
        .checked_add(SYNTHETIC_JOURNAL_BLOCKS as u16)
        .expect("plain ext2 group free-block count");
    copy_struct(&mut plain, 2 * BLOCK_SIZE, &plain_desc);
    let writable_plain =
        Arc::try_new(CrashBlockDevice::new(plain.clone())).expect("writable plain Ext2 device");
    let dev: Arc<dyn BlockDevice> = writable_plain;
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::NotSupported)));

    let read_only_plain = Arc::try_new(CrashBlockDevice::new_read_only(plain.clone()))
        .expect("read-only plain Ext2 device");
    let before = read_only_plain.durable_snapshot();
    let dev: Arc<dyn BlockDevice> = read_only_plain.clone();
    let read_only_fs = Ext2Fs::mount(dev).expect("mount read-only plain Ext2");
    let read_only_file = read_only_fs
        .load_inode(FILE_INO)
        .expect("load read-only plain Ext2 file");
    assert_eq!(read_only_file.write_at(0, b"X"), Err(FsError::ReadOnly));
    assert_eq!(read_only_plain.operation.load(Ordering::Acquire), 0);
    assert_eq!(read_only_plain.durable_snapshot(), before);
    drop(read_only_file);
    drop(read_only_fs);
    drop(read_only_plain);
    drop(before);

    // Plain read-only ext2 is not exempt from ownership validation.
    // Make the ordinary file alias the root directory's allocated data block;
    // the mount must reject the duplicate owner before exposing either inode.
    let file_offset = 5 * BLOCK_SIZE + (FILE_INO as usize - 1) * size_of::<Ext2InodeRaw>();
    let mut aliased_file: Ext2InodeRaw = read_struct(&plain, file_offset);
    aliased_file.size_lo = 1;
    aliased_file.blocks_lo = (BLOCK_SIZE / 512) as u32;
    aliased_file.block[0] = 7;
    copy_struct(&mut plain, file_offset, &aliased_file);
    let aliased_plain = Arc::try_new(CrashBlockDevice::new_read_only(plain))
        .expect("aliased read-only plain Ext2 device");
    let dev: Arc<dyn BlockDevice> = aliased_plain.clone();
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Invalid)));
    assert_eq!(aliased_plain.operation.load(Ordering::Acquire), 0);
    drop(aliased_plain);

    // A clean journal does not make ordinary inode mappings trustworthy.  A
    // free, structural, or journal-owned target must fail the full ownership
    // scan before mounting marks RECOVER on this initially clean image.
    for physical in [FIRST_FREE_BLOCK, 3, JOURNAL_FIRST_PHYS] {
        let mut hostile = base.clone();
        let file_offset = 5 * BLOCK_SIZE + (FILE_INO as usize - 1) * size_of::<Ext2InodeRaw>();
        let mut hostile_file: Ext2InodeRaw = read_struct(&hostile, file_offset);
        hostile_file.size_lo = 1;
        hostile_file.blocks_lo = (BLOCK_SIZE / 512) as u32;
        hostile_file.block[0] = physical;
        copy_struct(&mut hostile, file_offset, &hostile_file);
        let device = Arc::try_new(CrashBlockDevice::new(hostile.clone()))
            .expect("hostile clean-mount ownership device");
        let dev: Arc<dyn BlockDevice> = device.clone();
        assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Invalid)));
        assert_eq!(device.operation.load(Ordering::Acquire), 0);
        assert_eq!(device.durable_snapshot(), hostile);
    }

    // An allocated bitmap bit with no graph owner is equally invalid: free
    // counters alone cannot justify handing the block to no inode at all.
    let mut unowned_bitmap = base.clone();
    mark_block_allocated(&mut unowned_bitmap, FIRST_FREE_BLOCK);
    let unowned_device =
        Arc::try_new(CrashBlockDevice::new(unowned_bitmap.clone())).expect("unowned bitmap device");
    let dev: Arc<dyn BlockDevice> = unowned_device.clone();
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Invalid)));
    assert_eq!(unowned_device.operation.load(Ordering::Acquire), 0);
    assert_eq!(unowned_device.durable_snapshot(), unowned_bitmap);
    drop(unowned_device);
    drop(unowned_bitmap);

    // Device-special inode block words encode a device number, not filesystem
    // ownership.  The complete scan must accept the word even when it equals a
    // structural block and leave the existing structural owner unique.
    let mut special_file = base.clone();
    let file_offset = 5 * BLOCK_SIZE + (FILE_INO as usize - 1) * size_of::<Ext2InodeRaw>();
    let mut special: Ext2InodeRaw = read_struct(&special_file, file_offset);
    special.mode = 0x2000 | 0o600;
    special.block[0] = 3;
    copy_struct(&mut special_file, file_offset, &special);
    let special_device =
        Arc::try_new(CrashBlockDevice::new(special_file)).expect("special-file ownership device");
    mount_device(&special_device).expect("mount special-file ownership image");
    assert_eq!(special_device.operation.load(Ordering::Acquire), 2);
    drop(special_device);

    // Ordinary single-indirect provenance covers the mapping node and every
    // child.  A fully allocated tree mounts; structural, journal, and free
    // children all fail before RECOVER is written.
    let mut valid_indirect = base.clone();
    mark_block_allocated(&mut valid_indirect, FIRST_FREE_BLOCK);
    mark_block_allocated(&mut valid_indirect, FIRST_FREE_BLOCK + 1);
    valid_indirect
        [FIRST_FREE_BLOCK as usize * BLOCK_SIZE..FIRST_FREE_BLOCK as usize * BLOCK_SIZE + 4]
        .copy_from_slice(&(FIRST_FREE_BLOCK + 1).to_le_bytes());
    let mut indirect_file: Ext2InodeRaw = read_struct(&valid_indirect, file_offset);
    indirect_file.size_lo = (13 * BLOCK_SIZE) as u32;
    indirect_file.blocks_lo = (2 * BLOCK_SIZE / 512) as u32;
    indirect_file.block[EXT2_IND_BLOCK] = FIRST_FREE_BLOCK;
    copy_struct(&mut valid_indirect, file_offset, &indirect_file);
    let valid_indirect_device = Arc::try_new(CrashBlockDevice::new(valid_indirect))
        .expect("valid ordinary indirect device");
    let (valid_indirect_fs, _) =
        mount_device(&valid_indirect_device).expect("mount valid ordinary indirect image");
    let mut indirect_scratch =
        Ext2MutationScratch::try_new(BLOCK_SIZE as u32).expect("ordinary indirect scratch");
    assert_eq!(
        valid_indirect_fs.map_file_block_with_scratch(
            &indirect_file,
            EXT2_NDIR_BLOCKS as u32,
            &mut indirect_scratch,
        ),
        Ok(Some(FIRST_FREE_BLOCK + 1))
    );
    assert_eq!(valid_indirect_device.operation.load(Ordering::Acquire), 2);
    drop(indirect_scratch);
    drop(valid_indirect_fs);
    drop(valid_indirect_device);

    for child in [3, JOURNAL_FIRST_PHYS, FIRST_FREE_BLOCK + 1] {
        let mut hostile_indirect = base.clone();
        mark_block_allocated(&mut hostile_indirect, FIRST_FREE_BLOCK);
        hostile_indirect
            [FIRST_FREE_BLOCK as usize * BLOCK_SIZE..FIRST_FREE_BLOCK as usize * BLOCK_SIZE + 4]
            .copy_from_slice(&child.to_le_bytes());
        let mut raw: Ext2InodeRaw = read_struct(&hostile_indirect, file_offset);
        raw.size_lo = (13 * BLOCK_SIZE) as u32;
        raw.blocks_lo = (2 * BLOCK_SIZE / 512) as u32;
        raw.block[EXT2_IND_BLOCK] = FIRST_FREE_BLOCK;
        copy_struct(&mut hostile_indirect, file_offset, &raw);
        let device = Arc::try_new(CrashBlockDevice::new(hostile_indirect.clone()))
            .expect("hostile ordinary indirect device");
        let dev: Arc<dyn BlockDevice> = device.clone();
        assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Invalid)));
        assert_eq!(device.operation.load(Ordering::Acquire), 0);
        assert_eq!(device.durable_snapshot(), hostile_indirect);
    }

    // Exercise double-indirect journal mapping ownership without constructing
    // a hundreds-of-block journal: both mapping levels must be retained as
    // journal-owned metadata, and a structural root must fail immediately.
    let (mapping_device, mapping_fs, _mapping_file) = mount_image(base.clone());
    {
        let mut state = mapping_device.state.lock();
        state.live[17 * BLOCK_SIZE..17 * BLOCK_SIZE + 4].copy_from_slice(&18u32.to_le_bytes());
        state.live[18 * BLOCK_SIZE..18 * BLOCK_SIZE + 4].copy_from_slice(&19u32.to_le_bytes());
    }
    let mut mapping_inode = Ext2InodeRaw::default();
    mapping_inode.block[EXT2_DIND_BLOCK] = 17;
    let mut mapping_scratch =
        Ext2MutationScratch::try_new(BLOCK_SIZE as u32).expect("journal mapping scratch");
    let mut mapping_blocks = Vec::new();
    mapping_blocks
        .try_reserve_exact(2)
        .expect("double-indirect ownership vector");
    assert_eq!(
        mapping_fs.map_journal_file_block(
            &mapping_inode,
            EXT2_NDIR_BLOCKS as u32 + (BLOCK_SIZE / 4) as u32,
            &mut mapping_scratch,
            &mut mapping_blocks,
        ),
        Ok(19)
    );
    assert_eq!(mapping_blocks, [17, 18]);
    mapping_inode.block[EXT2_DIND_BLOCK] = 3;
    mapping_blocks.clear();
    assert_eq!(
        mapping_fs.map_journal_file_block(
            &mapping_inode,
            EXT2_NDIR_BLOCKS as u32 + (BLOCK_SIZE / 4) as u32,
            &mut mapping_scratch,
            &mut mapping_blocks,
        ),
        Err(FsError::Invalid)
    );
    let journal_guard = mapping_fs.journal.lock();
    let journal = journal_guard.as_ref().expect("mapping test journal");
    let mut recovery_scratch =
        JournalRecoveryScratch::try_new(BLOCK_SIZE as u32).expect("mapping recovery scratch");
    let mut recovery_references = Vec::new();
    let mut recovery_mapping_blocks = Vec::new();
    let mut exhausted_scan = MAX_RECOVERY_MAPPING_SCAN_BYTES;
    assert!(matches!(
        mapping_fs.collect_recovery_mapping_tree(
            journal,
            &[],
            &[],
            17,
            1,
            &mut exhausted_scan,
            &mut recovery_references,
            &mut recovery_mapping_blocks,
            &mut recovery_scratch,
        ),
        Err(FsError::NotSupported)
    ));
    drop(journal_guard);
    drop(recovery_mapping_blocks);
    drop(recovery_references);
    drop(recovery_scratch);
    drop(mapping_blocks);
    drop(mapping_scratch);
    drop(_mapping_file);
    drop(mapping_fs);
    drop(mapping_device);

    // A clean allocation establishes the exact fixed operation sequence used
    // by the exhaustive crash-boundary loop below.
    let (device, fs, file) = mount_image(base.clone());
    device.arm(0, 0);
    let payload = b"ordered-data";
    assert_eq!(file.write_at(0, payload), Ok(payload.len()));
    assert_eq!(device.operation.load(Ordering::Acquire), MUTATION_OPS);
    assert_recovered_state(&fs, &file, payload, 1);
    assert_eq!(journal_start(&device.durable_snapshot()), 0);
    let allocated_base = device.durable_snapshot();
    drop(file);
    drop(fs);
    drop(device);

    // A huge logical gap with absent indirect roots retains only its one
    // mapped direct target.  The explicit caps apply to actual retained nodes
    // and targets, and reject the next retention once the cap is full.
    let (budget_device, budget_fs, budget_file) = mount_image(allocated_base.clone());
    budget_device.arm(0, 0);
    let budget_raw = *budget_file.raw.read();
    let ptrs = (BLOCK_SIZE / 4) as u64;
    let supported_blocks = EXT2_NDIR_BLOCKS as u64 + ptrs + ptrs * ptrs;
    let journal_guard = budget_fs.journal.lock();
    let journal = journal_guard.as_ref().expect("sparse budget journal");
    let mut sparse_mapping_scratch =
        Ext2MutationScratch::try_new_admitted(BLOCK_SIZE as u32).expect("sparse mapping scratch");
    let sparse_targets = budget_fs
        .preflight_sparse_gap(
            &budget_raw,
            payload.len() as u64,
            supported_blocks * BLOCK_SIZE as u64,
            journal,
            &mut sparse_mapping_scratch,
        )
        .expect("actual-target sparse preflight");
    assert_eq!(sparse_targets.targets.len(), 1);
    assert_eq!(sparse_targets.targets[0], FIRST_FREE_BLOCK);
    assert_eq!(
        sparse_targets.boundaries[0],
        Some(SparseGapTarget {
            physical: FIRST_FREE_BLOCK,
            start: payload.len() as u32,
            end: BLOCK_SIZE as u32,
        })
    );
    assert_eq!(sparse_targets.boundaries[1], None);
    drop(sparse_targets);

    // Exercise both retained-plan boundaries without constructing
    // cap-sized vectors in the 2 MiB boot heap.  The charge helper is pure and
    // also proves the maximum block-size transaction fits its dedicated class.
    let mut saturated = SparseGapCounts {
        mapping_nodes: MAX_SPARSE_GAP_MAPPING_NODES,
        branch_nodes: MAX_SPARSE_GAP_MAPPING_NODES,
        data_targets: MAX_SPARSE_GAP_DATA_BLOCKS,
        boundary_targets: 2,
    };
    assert_eq!(saturated.account_mapping_node(None), Err(FsError::NoMem));
    assert_eq!(
        saturated.account_data_target(
            SparseGapTarget {
                physical: FIRST_FREE_BLOCK,
                start: 0,
                end: BLOCK_SIZE as u32,
            },
            BLOCK_SIZE as u32,
        ),
        Err(FsError::NoMem)
    );
    assert!(matches!(
        sparse_gap_plan_charge_bytes(SparseGapCounts {
            mapping_nodes: MAX_SPARSE_GAP_MAPPING_NODES + 1,
            branch_nodes: 0,
            data_targets: 0,
            boundary_targets: 0,
        }),
        Err(FsError::NoMem)
    ));
    assert!(matches!(
        sparse_gap_plan_charge_bytes(SparseGapCounts {
            mapping_nodes: 0,
            branch_nodes: 0,
            data_targets: MAX_SPARSE_GAP_DATA_BLOCKS + 1,
            boundary_targets: 0,
        }),
        Err(FsError::NoMem)
    ));
    let maximum_sparse_charge =
        sparse_gap_max_live_charge_bytes(65_536).expect("maximum sparse-gap live charge");
    assert_eq!(
        HeapClass::FilesystemIo.limit_bytes() - maximum_sparse_charge,
        8_128
    );
    assert_eq!(budget_device.operation.load(Ordering::Acquire), 0);
    drop(journal_guard);
    drop(sparse_mapping_scratch);
    drop(budget_file);
    drop(budget_fs);
    drop(budget_device);

    // The two sparse-gap passes must commit to the exact same
    // ordered pointer graph, not merely the same counts.  Block 16 contains
    // this inode's live first-block data.  After the clean mount, simulate a
    // faulty or mutable device that presents a newly allocated 17 -> 18
    // indirect mapping on pass one and substitutes live block 16 on pass two.
    // The old count-only check would accept and zero block 16.
    let substitution_inner = Arc::try_new(CrashBlockDevice::new(allocated_base.clone()))
        .expect("sparse substitution inner device");
    let substitution_device = Arc::try_new(SecondReadMutationDevice {
        inner: substitution_inner.clone(),
        target_sector: ((FIRST_FREE_BLOCK as u64 + 1) * BLOCK_SIZE as u64) / 512,
        target_reads: AtomicU64::new(0),
        enabled: AtomicBool::new(false),
        mutation_offset: 0,
        replacement: FIRST_FREE_BLOCK,
    })
    .expect("sparse substitution device");
    let dev: Arc<dyn BlockDevice> = substitution_device.clone();
    let substitution_fs = Ext2Fs::mount(dev).expect("mount sparse substitution image");
    let substitution_file = substitution_fs
        .load_inode(FILE_INO)
        .expect("load sparse substitution file");
    {
        let mut state = substitution_inner.state.lock();
        let CrashState { live, durable } = &mut *state;
        for image in [live, durable] {
            mark_block_allocated(image, FIRST_FREE_BLOCK + 1);
            mark_block_allocated(image, FIRST_FREE_BLOCK + 2);
            image[(FIRST_FREE_BLOCK as usize + 1) * BLOCK_SIZE
                ..(FIRST_FREE_BLOCK as usize + 1) * BLOCK_SIZE + size_of::<u32>()]
                .copy_from_slice(&(FIRST_FREE_BLOCK + 2).to_le_bytes());
            image[(FIRST_FREE_BLOCK as usize + 2) * BLOCK_SIZE
                ..(FIRST_FREE_BLOCK as usize + 3) * BLOCK_SIZE]
                .fill(0xA5);
        }
    }
    substitution_inner.arm(0, 0);
    substitution_device.target_reads.store(0, Ordering::Release);
    substitution_device.enabled.store(true, Ordering::Release);
    let before_substitution = substitution_inner.durable_snapshot();
    let mut substitution_raw = *substitution_file.raw.read();
    substitution_raw.size_lo = (EXT2_NDIR_BLOCKS * BLOCK_SIZE) as u32;
    substitution_raw.blocks_lo = (3 * BLOCK_SIZE / 512) as u32;
    substitution_raw.block[EXT2_IND_BLOCK] = FIRST_FREE_BLOCK + 1;
    let _substitution_meta = substitution_fs.meta_lock.lock();
    let substitution_journal_guard = substitution_fs.journal.lock();
    let substitution_journal = substitution_journal_guard
        .as_ref()
        .expect("sparse substitution journal");
    let mut substitution_scratch = Ext2MutationScratch::try_new_admitted(BLOCK_SIZE as u32)
        .expect("sparse substitution scratch");
    assert!(matches!(
        substitution_fs.preflight_sparse_gap(
            &substitution_raw,
            (EXT2_NDIR_BLOCKS * BLOCK_SIZE) as u64,
            ((EXT2_NDIR_BLOCKS + 1) * BLOCK_SIZE) as u64,
            substitution_journal,
            &mut substitution_scratch,
        ),
        Err(FsError::Invalid)
    ));
    assert_eq!(
        substitution_device.target_reads.load(Ordering::Acquire),
        2,
        "sparse transcript mismatch must stop before bitmap revalidation"
    );
    assert_eq!(substitution_inner.operation.load(Ordering::Acquire), 0);
    assert_eq!(substitution_inner.durable_snapshot(), before_substitution);
    assert!(substitution_inner.state.lock().live
        [FIRST_FREE_BLOCK as usize * BLOCK_SIZE..(FIRST_FREE_BLOCK as usize + 1) * BLOCK_SIZE]
        .iter()
        .eq(before_substitution[FIRST_FREE_BLOCK as usize * BLOCK_SIZE
            ..(FIRST_FREE_BLOCK as usize + 1) * BLOCK_SIZE]
            .iter()));
    drop(substitution_scratch);
    drop(substitution_journal_guard);
    drop(_substitution_meta);
    drop(substitution_file);
    drop(substitution_fs);
    drop(substitution_device);
    drop(substitution_inner);

    // Sparse-gap discovery must finish before zeroing its first target.  The
    // first direct mapping is valid, but a later structural target poisons the
    // complete request without issuing data or journal I/O.
    let (device, _fs, file) = mount_image(allocated_base.clone());
    file.raw.write().block[1] = 3;
    device.arm(0, 0);
    assert_eq!(
        file.write_at((2 * BLOCK_SIZE) as u64, b"Z"),
        Err(FsError::Invalid)
    );
    assert_eq!(device.operation.load(Ordering::Acquire), 0);
    drop(file);
    drop(_fs);
    drop(device);

    // One write crosses the single/double boundary and allocates both paths.
    let mut indirect_hole = base.clone();
    let file_offset = 5 * BLOCK_SIZE + (FILE_INO as usize - 1) * size_of::<Ext2InodeRaw>();
    let mut sparse_file: Ext2InodeRaw = read_struct(&indirect_hole, file_offset);
    let single_indirect_end = (EXT2_NDIR_BLOCKS + BLOCK_SIZE / 4) * BLOCK_SIZE;
    sparse_file.size_lo = (single_indirect_end + BLOCK_SIZE) as u32;
    copy_struct(&mut indirect_hole, file_offset, &sparse_file);
    let (device, _fs, file) = mount_image(indirect_hole);
    device.arm(0, 0);
    let mut cross_direct_limit = Vec::new();
    cross_direct_limit
        .try_reserve_exact(BLOCK_SIZE + 1)
        .expect("indirect/double-indirect boundary payload");
    cross_direct_limit.resize(BLOCK_SIZE + 1, 0xCC);
    assert_eq!(
        file.write_at(
            (single_indirect_end - BLOCK_SIZE) as u64,
            &cross_direct_limit
        ),
        Ok(BLOCK_SIZE + 1)
    );
    assert!(device.operation.load(Ordering::Acquire) > 0);
    drop(cross_direct_limit);
    drop(file);
    drop(_fs);
    drop(device);

    // Every write/flush boundary before the durable commit recovers to no
    // allocation; every boundary after it recovers all four metadata images.
    for fail_at in 1..=MUTATION_OPS {
        let (device, _fs, file) = mount_image(base.clone());
        device.arm(fail_at, 0);
        let result = file.write_at(0, payload);
        if fail_at <= 10 {
            assert_eq!(result, Err(FsError::Io));
        } else {
            assert_eq!(result, Ok(payload.len()));
        }
        let crashed = device.durable_snapshot();
        let (_recovery_device, recovered_fs, recovered_file) = mount_image(crashed);
        if fail_at <= 10 {
            assert_unallocated(&recovered_fs, &recovered_file);
        } else {
            assert_recovered_state(&recovered_fs, &recovered_file, payload, 1);
        }
    }

    // A failed commit flush is ambiguous: the commit block may already have
    // reached stable media. The syscall reports no bytes, the live mount is
    // poisoned, and remount recovery is authoritative.
    let (device, _fs, file) = mount_image(base.clone());
    device.arm(10, 9);
    assert_eq!(file.write_at(0, payload), Err(FsError::Io));
    let ambiguous_commit = device.durable_snapshot();
    assert_ne!(journal_start(&ambiguous_commit), 0);
    let active_allocation_log = ambiguous_commit.clone();
    let (_device, recovered_fs, recovered_file) = mount_image(ambiguous_commit);
    assert_recovered_state(&recovered_fs, &recovered_file, payload, 1);
    drop(recovered_file);
    drop(recovered_fs);
    drop(_device);
    drop(file);
    drop(_fs);
    drop(device);

    // Persist exactly the first checkpoint home write, then fail the second.
    // The crash image is intentionally inconsistent before recovery.
    let (device, _fs, file) = mount_image(base.clone());
    device.arm(12, 11);
    assert_eq!(file.write_at(0, payload), Ok(payload.len()));
    let partial_home = device.durable_snapshot();
    assert!(bitmap_allocated(&partial_home, FIRST_FREE_BLOCK));
    let partial_inode: Ext2InodeRaw = read_struct(
        &partial_home,
        5 * BLOCK_SIZE + (FILE_INO as usize - 1) * size_of::<Ext2InodeRaw>(),
    );
    assert_eq!(partial_inode.block[0], 0);
    assert_ne!(journal_start(&partial_home), 0);
    let (_device, recovered_fs, recovered_file) = mount_image(partial_home);
    assert_recovered_state(&recovered_fs, &recovered_file, payload, 1);
    drop(recovered_file);
    drop(recovered_fs);
    drop(_device);
    drop(file);
    drop(_fs);
    drop(device);

    // Both the clear write and its flush can fail after checkpoint. The
    // durable start pointer keeps the committed transaction replayable.
    for fail_at in [16u64, 17] {
        let (device, _fs, file) = mount_image(base.clone());
        device.arm(fail_at, 0);
        assert_eq!(file.write_at(0, payload), Ok(payload.len()));
        let uncleared = device.durable_snapshot();
        assert_ne!(journal_start(&uncleared), 0);
        let (_device, recovered_fs, recovered_file) = mount_image(uncleared);
        assert_recovered_state(&recovered_fs, &recovered_file, payload, 1);
    }

    // A second transaction that dies before its commit returns the exact first
    // block prefix. Recovery retains the first mapping and discards the second.
    let mut two_blocks = Vec::new();
    two_blocks
        .try_reserve_exact(2 * BLOCK_SIZE)
        .expect("two-block payload");
    two_blocks.resize(2 * BLOCK_SIZE, 0x31);
    two_blocks[BLOCK_SIZE..].fill(0x52);
    let (device, _fs, file) = mount_image(base.clone());
    device.arm(MUTATION_OPS + 9, 0);
    assert_eq!(file.write_at(0, &two_blocks), Ok(BLOCK_SIZE));
    let second_uncommitted = device.durable_snapshot();
    assert_ne!(journal_start(&second_uncommitted), 0);
    let (_device, recovered_fs, recovered_file) = mount_image(second_uncommitted);
    assert_recovered_state(&recovered_fs, &recovered_file, &two_blocks[..BLOCK_SIZE], 1);
    drop(recovered_file);
    drop(recovered_fs);
    drop(_device);
    drop(file);
    drop(_fs);
    drop(device);
    drop(two_blocks);

    // Mapped-block appends must journal the inode-table after-image as well;
    // otherwise a power cut can tear i_size or a neighboring inode even though
    // the data block itself was ordered. One metadata image yields 11 mutation
    // operations (ordered data write folded before the journal pre-commit flush)
    // with the commit-flush PONR at operation 7.
    const MAPPED_MUTATION_OPS: u64 = 11;
    let mut mapped_payload = Vec::new();
    mapped_payload
        .try_reserve_exact(payload.len() + 1)
        .expect("mapped append payload");
    mapped_payload.extend_from_slice(payload);
    mapped_payload.push(b'!');
    let (device, fs, file) = mount_image(allocated_base.clone());
    device.arm(0, 0);
    assert_eq!(
        file.append_write(b"!"),
        Ok((1, mapped_payload.len() as u64))
    );
    assert_eq!(
        device.operation.load(Ordering::Acquire),
        MAPPED_MUTATION_OPS
    );
    assert_recovered_state(&fs, &file, &mapped_payload, 1);
    drop(file);
    drop(fs);
    drop(device);

    let mut sparse_payload = Vec::new();
    sparse_payload
        .try_reserve_exact(101)
        .expect("sparse extension payload");
    sparse_payload.resize(101, 0);
    sparse_payload[..payload.len()].copy_from_slice(payload);
    sparse_payload[100] = b'Z';
    let (device, fs, file) = mount_image(allocated_base.clone());
    device.arm(0, 0);
    assert_eq!(file.write_at(100, b"Z"), Ok(1));
    assert_recovered_state(&fs, &file, &sparse_payload, 1);
    assert_eq!(device.operation.load(Ordering::Acquire), 13);
    drop(file);
    drop(fs);
    drop(device);
    for fail_at in 1..=13u64 {
        let (device, _fs, file) = mount_image(allocated_base.clone());
        device.arm(fail_at, 0);
        let result = file.write_at(100, b"Z");
        if fail_at <= 9 {
            assert_eq!(result, Err(FsError::Io));
        } else {
            assert_eq!(result, Ok(1));
        }
        let crashed = device.durable_snapshot();
        let (_device, recovered_fs, recovered_file) = mount_image(crashed);
        if fail_at <= 9 {
            assert_recovered_state_with_tail(&recovered_fs, &recovered_file, payload, 1, false);
        } else {
            assert_recovered_state(&recovered_fs, &recovered_file, &sparse_payload, 1);
        }
    }
    drop(sparse_payload);

    for fail_at in 1..=MAPPED_MUTATION_OPS {
        let (device, _fs, file) = mount_image(allocated_base.clone());
        device.arm(fail_at, 0);
        let result = file.append_write(b"!");
        if fail_at <= 7 {
            assert_eq!(result, Err(FsError::Io));
        } else {
            assert_eq!(result, Ok((1, mapped_payload.len() as u64)));
        }
        let crashed = device.durable_snapshot();
        let (_device, recovered_fs, recovered_file) = mount_image(crashed);
        if fail_at <= 7 {
            assert_recovered_state_with_tail(&recovered_fs, &recovered_file, payload, 1, false);
        } else {
            assert_recovered_state(&recovered_fs, &recovered_file, &mapped_payload, 1);
        }
    }

    // A block driver may complete a commit write to stable media and still
    // return EIO. Recovery, not the syscall return, owns that ambiguity.
    let (device, _fs, file) = mount_image(allocated_base.clone());
    device.arm_write_then_error(6, true);
    assert_eq!(file.append_write(b"!"), Err(FsError::Io));
    let committed_after_error = device.durable_snapshot();
    assert_ne!(journal_start(&committed_after_error), 0);
    let (_device, recovered_fs, recovered_file) = mount_image(committed_after_error);
    assert_recovered_state(&recovered_fs, &recovered_file, &mapped_payload, 1);
    drop(recovered_file);
    drop(recovered_fs);
    drop(_device);
    drop(file);
    drop(_fs);
    drop(device);

    // Build an active, committed mapped-inode transaction and inject every
    // recovery-side home/flush/clear failure. The active tail must survive and
    // make the next mount converge to the committed state.
    let (device, _fs, file) = mount_image(allocated_base.clone());
    device.arm(7, 6);
    assert_eq!(file.append_write(b"!"), Err(FsError::Io));
    let active_mapped_log = device.durable_snapshot();
    assert_ne!(journal_start(&active_mapped_log), 0);
    drop(file);
    drop(_fs);
    drop(device);
    for recovery_fail_at in 1..=4u64 {
        let recovery_device = Arc::try_new(CrashBlockDevice::new(active_mapped_log.clone()))
            .expect("recovery device");
        recovery_device.arm(recovery_fail_at, 0);
        let dev: Arc<dyn BlockDevice> = recovery_device.clone();
        assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Io)));
        let retry_image = recovery_device.durable_snapshot();
        let (_device, recovered_fs, recovered_file) = mount_image(retry_image);
        assert_recovered_state(&recovered_fs, &recovered_file, &mapped_payload, 1);
    }
    let recovery_device =
        Arc::try_new(CrashBlockDevice::new(active_mapped_log.clone())).expect("recovery device");
    recovery_device.arm_write_then_error(1, true);
    let dev: Arc<dyn BlockDevice> = recovery_device.clone();
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Io)));
    let retry_image = recovery_device.durable_snapshot();
    let (_device, recovered_fs, recovered_file) = mount_image(retry_image);
    assert_recovered_state(&recovered_fs, &recovered_file, &mapped_payload, 1);
    drop(recovered_file);
    drop(recovered_fs);
    drop(_device);
    drop(recovery_device);

    // A short device completion can persist any strict prefix of a home block.
    // Exercise the bytes immediately before/inside/after the changed inode
    // field and both sides of the 512-byte sector boundary.  The first remount
    // fails at the torn write, the second converges from the still-active
    // private transaction, and a third mount must be entirely read-only.
    let inode_offset_in_block = ((FILE_INO as usize - 1) * size_of::<Ext2InodeRaw>()) % BLOCK_SIZE;
    let inode_size_offset = inode_offset_in_block
        .checked_add(core::mem::offset_of!(Ext2InodeRaw, size_lo))
        .expect("inode size offset");
    for durable_prefix in [
        inode_size_offset,
        inode_size_offset + 1,
        inode_size_offset + size_of::<u32>(),
        511,
        512,
        513,
        BLOCK_SIZE - 1,
    ] {
        let torn_device = Arc::try_new(CrashBlockDevice::new(active_mapped_log.clone()))
            .expect("torn inode-home device");
        torn_device.arm_torn_write(1, durable_prefix);
        let dev: Arc<dyn BlockDevice> = torn_device.clone();
        assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Io)));
        assert_eq!(
            torn_device.observed_torn_sector(),
            Some((6 * BLOCK_SIZE / 512) as u64),
            "inode-home fault injection must hit the inode-table home"
        );
        let torn = torn_device.durable_snapshot();
        assert_ne!(journal_start(&torn), 0);
        assert_retry_then_clean_mount(torn, &mapped_payload, 1, true);
    }

    // Repeat the torn-home proof for every home in the four-image allocation
    // transaction.  Each row straddles the field changed in that home plus the
    // sector boundary, so bitmap, descriptor, superblock, and inode-table
    // checkpoints are all covered independently.
    let allocation_boundaries = [
        [1usize, 2, 3, 511, 512, 513, BLOCK_SIZE - 1],
        [
            core::mem::offset_of!(Ext2GroupDesc, free_blocks_count),
            core::mem::offset_of!(Ext2GroupDesc, free_blocks_count) + 1,
            core::mem::offset_of!(Ext2GroupDesc, free_blocks_count) + size_of::<u16>(),
            511,
            512,
            513,
            BLOCK_SIZE - 1,
        ],
        [
            core::mem::offset_of!(Ext2Superblock, free_blocks_count),
            core::mem::offset_of!(Ext2Superblock, free_blocks_count) + 1,
            core::mem::offset_of!(Ext2Superblock, free_blocks_count) + size_of::<u32>(),
            511,
            512,
            513,
            BLOCK_SIZE - 1,
        ],
        [
            inode_size_offset,
            inode_size_offset + 1,
            inode_size_offset + size_of::<u32>(),
            511,
            512,
            513,
            BLOCK_SIZE - 1,
        ],
    ];
    let allocation_home_blocks = [3u32, 2, 1, 6];
    for (home_index, boundaries) in allocation_boundaries.iter().enumerate() {
        for durable_prefix in boundaries.iter().copied() {
            let torn_device = Arc::try_new(CrashBlockDevice::new(active_allocation_log.clone()))
                .expect("torn allocation-home device");
            torn_device.arm_torn_write(
                u64::try_from(home_index + 1).expect("recovery home operation fits u64"),
                durable_prefix,
            );
            let dev: Arc<dyn BlockDevice> = torn_device.clone();
            assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Io)));
            assert_eq!(
                torn_device.observed_torn_sector(),
                Some(
                    u64::from(allocation_home_blocks[home_index])
                        * u64::try_from(BLOCK_SIZE / 512).expect("sectors per block fit u64")
                ),
                "allocation-home fault injection must hit the claimed writer-order home"
            );
            let torn = torn_device.durable_snapshot();
            assert_ne!(journal_start(&torn), 0);
            assert_retry_then_clean_mount(torn, payload, 1, true);
        }
    }

    // Recovery has already flushed the checkpoint before it clears the
    // journal superblock.  Tear that clear around both big-endian state words
    // and sector boundaries.  Whether the durable prefix still describes the
    // old active tail or the fully cleared one, the next mount must converge
    // and the following clean mount must issue no writes.
    for durable_prefix in [
        1usize,
        JBD2_SUPER_SEQUENCE_OFFSET,
        JBD2_SUPER_SEQUENCE_OFFSET + 3,
        JBD2_SUPER_SEQUENCE_OFFSET + 4,
        JBD2_SUPER_START_OFFSET + 3,
        JBD2_SUPER_START_OFFSET + 4,
        511,
        512,
        513,
        BLOCK_SIZE - 1,
    ] {
        let torn_device = Arc::try_new(CrashBlockDevice::new(active_mapped_log.clone()))
            .expect("torn journal-clear device");
        torn_device.arm_torn_write(3, durable_prefix);
        let dev: Arc<dyn BlockDevice> = torn_device.clone();
        assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Io)));
        assert_eq!(
            torn_device.observed_torn_sector(),
            Some(u64::from(JOURNAL_FIRST_PHYS) * (BLOCK_SIZE / 512) as u64),
            "journal-clear fault injection must hit the journal superblock"
        );
        assert_retry_then_clean_mount(torn_device.durable_snapshot(), &mapped_payload, 1, true);
    }

    // A sequence increment can carry across every byte of the big-endian word.
    // Re-sign the complete active transaction at 0x00ff_ffff, then tear each
    // strict interior prefix while recovery publishes 0x0100_0000.  The mixed
    // sequence no longer authenticates the old tail, but checkpointed homes are
    // already durable; retry must clear it safely and a third mount stays clean.
    const CARRY_SEQUENCE: u32 = 0x00FF_FFFF;
    const CARRIED_SEQUENCE: u32 = 0x0100_0000;
    for sequence_prefix in 1..size_of::<u32>() {
        let mut carry_image = active_mapped_log.clone();
        resequence_private_transaction(&mut carry_image, 1, CARRY_SEQUENCE);
        let durable_prefix = JBD2_SUPER_SEQUENCE_OFFSET + sequence_prefix;
        let torn_device = Arc::try_new(CrashBlockDevice::new(carry_image))
            .expect("sequence-carry journal-clear device");
        torn_device.arm_torn_write(3, durable_prefix);
        let dev: Arc<dyn BlockDevice> = torn_device.clone();
        assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Io)));
        assert_eq!(
            torn_device.observed_torn_sector(),
            Some(u64::from(JOURNAL_FIRST_PHYS) * (BLOCK_SIZE / 512) as u64),
            "sequence-carry fault injection must hit the journal superblock"
        );
        let torn = torn_device.durable_snapshot();
        let mut expected = CARRY_SEQUENCE.to_be_bytes();
        expected[..sequence_prefix]
            .copy_from_slice(&CARRIED_SEQUENCE.to_be_bytes()[..sequence_prefix]);
        let observed_sequence = read_be_u32(
            &torn,
            journal_logical_offset(0) + JBD2_SUPER_SEQUENCE_OFFSET,
        )
        .expect("torn carried sequence");
        assert_eq!(observed_sequence, u32::from_be_bytes(expected));
        assert_ne!(observed_sequence, CARRY_SEQUENCE);
        assert_ne!(observed_sequence, CARRIED_SEQUENCE);
        assert_ne!(journal_start(&torn), 0);
        assert_retry_then_clean_mount(torn, &mapped_payload, 1, true);
    }

    // The checkpoint validator is byte-granular, including sector boundaries.
    // Exercise differences that straddle 511/512/513 independently of the
    // synthetic filesystem's naturally early metadata fields.
    let pre_boundary = [0u8; BLOCK_SIZE];
    let mut post_boundary = pre_boundary;
    post_boundary[511..514].copy_from_slice(&[0xA1, 0xB2, 0xC3]);
    for split in [511usize, 512, 513, 514] {
        let mut current = pre_boundary;
        current[..split].copy_from_slice(&post_boundary[..split]);
        assert!(Ext2Fs::checkpoint_matches_single_prefix(
            &current,
            &pre_boundary,
            &post_boundary,
        ));
    }
    let mut impossible_boundary = pre_boundary;
    impossible_boundary[700] = 1;
    assert!(!Ext2Fs::checkpoint_matches_single_prefix(
        &impossible_boundary,
        &pre_boundary,
        &post_boundary,
    ));

    // Every private-transaction control/data block is captured exactly once.
    // For the four-image case logical block 3 is both the one-image commit
    // candidate and the second raw image; the captured candidate must be reused.
    let counted_inner = Arc::try_new(CrashBlockDevice::new(active_mapped_log.clone()))
        .expect("one-image read-count inner device");
    let counted_device = Arc::try_new(JournalReadCountDevice {
        inner: counted_inner,
        logical_reads: Mutex::new([0; 8]),
    })
    .expect("one-image read-count device");
    let dev: Arc<dyn BlockDevice> = counted_device.clone();
    let counted_fs = Ext2Fs::mount(dev).expect("mount one-image read-count probe");
    let counted_file = counted_fs
        .load_inode(FILE_INO)
        .expect("load one-image read-count file");
    assert_recovered_state(&counted_fs, &counted_file, &mapped_payload, 1);
    assert_eq!(&counted_device.reads()[1..7], &[1, 1, 1, 0, 0, 0]);
    drop(counted_file);
    drop(counted_fs);
    drop(counted_device);

    let counted_inner = Arc::try_new(CrashBlockDevice::new(active_allocation_log.clone()))
        .expect("four-image read-count inner device");
    let counted_device = Arc::try_new(JournalReadCountDevice {
        inner: counted_inner,
        logical_reads: Mutex::new([0; 8]),
    })
    .expect("four-image read-count device");
    let dev: Arc<dyn BlockDevice> = counted_device.clone();
    let counted_fs = Ext2Fs::mount(dev).expect("mount four-image read-count probe");
    let counted_file = counted_fs
        .load_inode(FILE_INO)
        .expect("load four-image read-count file");
    assert_recovered_state(&counted_fs, &counted_file, payload, 1);
    assert_eq!(&counted_device.reads()[1..7], &[1, 1, 1, 1, 1, 1]);
    drop(counted_file);
    drop(counted_fs);
    drop(counted_device);

    // After the 32-bit sequence wraps, the unused four-image commit slot can
    // contain a fully formed historical commit with the same sequence.  Its
    // digest belongs to a different descriptor/data set and must neither make
    // the current one-image transaction ambiguous nor cause logical block 6 to
    // be read once the exact one-image descriptor and digest have validated.
    let mut wrapped_one = active_mapped_log.clone();
    resequence_private_transaction(&mut wrapped_one, 1, 0);
    let mut stale_four = active_allocation_log.clone();
    resequence_private_transaction(&mut stale_four, DIRECT_ALLOCATION_METADATA_BLOCKS, 0);
    let stale_commit =
        stale_four[journal_logical_offset(6)..journal_logical_offset(6) + BLOCK_SIZE].to_vec();
    wrapped_one[journal_logical_offset(6)..journal_logical_offset(6) + BLOCK_SIZE]
        .copy_from_slice(&stale_commit);
    let counted_inner =
        Arc::try_new(CrashBlockDevice::new(wrapped_one)).expect("wrapped one-image inner device");
    let counted_device = Arc::try_new(JournalReadCountDevice {
        inner: counted_inner,
        logical_reads: Mutex::new([0; 8]),
    })
    .expect("wrapped one-image read-count device");
    let dev: Arc<dyn BlockDevice> = counted_device.clone();
    let wrapped_fs = Ext2Fs::mount(dev).expect("mount wrapped one-image transaction");
    let wrapped_file = wrapped_fs
        .load_inode(FILE_INO)
        .expect("load wrapped one-image file");
    assert_recovered_state(&wrapped_fs, &wrapped_file, &mapped_payload, 1);
    assert_eq!(&counted_device.reads()[1..7], &[1, 1, 1, 0, 0, 0]);
    drop(wrapped_file);
    drop(wrapped_fs);
    drop(counted_device);
    drop(stale_commit);
    drop(stale_four);

    // A block device that changes a journal data block on its second read must
    // not substitute an unvalidated image between validation and replay.  The
    // accepted post-image is captured once, then all validators and replay use
    // that immutable copy.
    let mutation_inner = Arc::try_new(CrashBlockDevice::new(active_mapped_log.clone()))
        .expect("frozen recovery inner device");
    let mutation_offset = inode_offset_in_block
        .checked_add(core::mem::offset_of!(Ext2InodeRaw, block))
        .expect("frozen recovery mutation offset");
    let mutation_device = Arc::try_new(SecondReadMutationDevice {
        inner: mutation_inner,
        target_sector: ((JOURNAL_FIRST_PHYS as u64 + 2) * BLOCK_SIZE as u64) / 512,
        target_reads: AtomicU64::new(0),
        enabled: AtomicBool::new(true),
        mutation_offset,
        replacement: JOURNAL_FIRST_PHYS,
    })
    .expect("frozen recovery mutation device");
    let dev: Arc<dyn BlockDevice> = mutation_device.clone();
    let frozen_fs = Ext2Fs::mount(dev).expect("mount with second-read mutation probe");
    let frozen_file = frozen_fs
        .load_inode(FILE_INO)
        .expect("load frozen recovery file");
    assert_recovered_state(&frozen_fs, &frozen_file, &mapped_payload, 1);
    assert_eq!(
        mutation_device.target_reads.load(Ordering::Acquire),
        1,
        "journal post-image must be read exactly once"
    );
    drop(frozen_file);
    drop(frozen_fs);
    drop(mutation_device);

    // The private writer always places the descriptor at `s_first` and never
    // wraps.  Preserve a fully signed one- or four-image transaction while
    // relocating its bytes; mount must reject the superblock location before
    // issuing any home or journal write.
    for (mut relocated, metadata_count, start, wrap) in [
        (active_mapped_log.clone(), 1usize, 4u32, false),
        (
            active_allocation_log.clone(),
            DIRECT_ALLOCATION_METADATA_BLOCKS,
            2u32,
            false,
        ),
        (
            active_allocation_log.clone(),
            DIRECT_ALLOCATION_METADATA_BLOCKS,
            5u32,
            true,
        ),
    ] {
        relocate_private_transaction(&mut relocated, metadata_count, start, wrap);
        let before = relocated.clone();
        let device = Arc::try_new(CrashBlockDevice::new(relocated))
            .expect("relocated private transaction device");
        let dev: Arc<dyn BlockDevice> = device.clone();
        assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Invalid)));
        assert_eq!(device.operation.load(Ordering::Acquire), 0);
        assert_eq!(device.durable_snapshot(), before);
    }

    // A journal with the required tear-safe `s_first == 1` must still reserve
    // enough logical blocks for the writer's maximum four-image transaction.
    // Keep the inode size and s_maxlen consistent at six blocks: descriptor +
    // four images + commit would end at logical block 6, outside [0, 6).
    let mut too_short = active_mapped_log.clone();
    write_be_u32(
        &mut too_short,
        journal_logical_offset(0) + JBD2_SUPER_MAXLEN_OFFSET,
        6,
    )
    .expect("short journal maxlen");
    let journal_inode_offset =
        5 * BLOCK_SIZE + (JOURNAL_INO as usize - 1) * size_of::<Ext2InodeRaw>();
    let mut short_journal_inode: Ext2InodeRaw = read_struct(&too_short, journal_inode_offset);
    short_journal_inode.size_lo = (6 * BLOCK_SIZE) as u32;
    short_journal_inode.blocks_lo = 12;
    short_journal_inode.block[6] = 0;
    short_journal_inode.block[7] = 0;
    copy_struct(&mut too_short, journal_inode_offset, &short_journal_inode);
    let before = too_short.clone();
    let device =
        Arc::try_new(CrashBlockDevice::new(too_short)).expect("too-short private journal device");
    let dev: Arc<dyn BlockDevice> = device.clone();
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Invalid)));
    assert_eq!(device.operation.load(Ordering::Acquire), 0);
    assert_eq!(device.durable_snapshot(), before);
    drop(device);
    drop(before);

    // A bit flip in any authenticated component makes the commit
    // unauthoritative.  With unchanged homes, recovery discards the tail and
    // retains the old inode state; ordered data beyond i_size is not exposed.
    let commit_offset = journal_logical_offset(3);
    let authenticated_corruptions = [
        journal_logical_offset(1) + JBD2_HEADER_BYTES + JBD2_TAG_BYTES + 16,
        commit_offset + ZERO_INTENT_INODE_OFFSET + 3,
        journal_logical_offset(2) + inode_size_offset,
        commit_offset + ZERO_INTENT_DIGEST_OFFSET,
    ];
    for corruption in authenticated_corruptions {
        let mut corrupted = active_mapped_log.clone();
        corrupted[corruption] ^= 1;
        let (device, recovered_fs, recovered_file) = mount_image(corrupted);
        assert_recovered_state_with_tail(&recovered_fs, &recovered_file, payload, 1, false);
        assert_eq!(journal_start(&device.durable_snapshot()), 0);
    }

    // Exercise every authenticated region of the four-image allocation form,
    // including each independent post-image.  An unauthenticated bit flip must
    // discard the tail without exposing the ordered data block through an inode
    // or partially applying any of the four metadata homes.
    let four_commit_offset = journal_logical_offset(6);
    let four_image_corruptions = [
        journal_logical_offset(1) + JBD2_HEADER_BYTES,
        journal_logical_offset(2) + 17,
        journal_logical_offset(3) + 17,
        journal_logical_offset(4) + 17,
        journal_logical_offset(5) + inode_size_offset,
        four_commit_offset + ZERO_INTENT_PHYSICAL_OFFSET,
        four_commit_offset + ZERO_INTENT_DIGEST_OFFSET,
    ];
    for corruption in four_image_corruptions {
        let mut corrupted = active_allocation_log.clone();
        corrupted[corruption] ^= 1;
        let (device, recovered_fs, recovered_file) = mount_image(corrupted);
        assert_unallocated(&recovered_fs, &recovered_file);
        assert_eq!(journal_start(&device.durable_snapshot()), 0);
    }

    // A hostile image author can recompute the transaction digest.  Duplicate
    // two descriptor homes in a four-image allocation and re-sign it; exact tag
    // grammar and home uniqueness must reject it before any persistent write.
    let mut duplicate_four_home = active_allocation_log.clone();
    let first_home = read_be_u32(
        &duplicate_four_home,
        journal_logical_offset(1) + JBD2_HEADER_BYTES,
    )
    .expect("first four-image descriptor home");
    let second_tag = journal_logical_offset(1) + JBD2_HEADER_BYTES + JBD2_TAG_BYTES + 16;
    write_be_u32(&mut duplicate_four_home, second_tag, first_home)
        .expect("duplicate four-image descriptor home");
    resign_private_transaction(&mut duplicate_four_home, DIRECT_ALLOCATION_METADATA_BLOCKS);
    let before = duplicate_four_home.clone();
    let device = Arc::try_new(CrashBlockDevice::new(duplicate_four_home))
        .expect("duplicate four-image home device");
    let dev: Arc<dyn BlockDevice> = device.clone();
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Invalid)));
    assert_eq!(device.operation.load(Ordering::Acquire), 0);
    assert_eq!(device.durable_snapshot(), before);
    drop(device);
    drop(before);

    // Likewise, re-signing a semantically impossible post-image cannot bypass
    // the per-home preimage proof.  Change the logged group free count without
    // changing its committed preimage hash and require fail-closed recovery.
    let mut forged_four_post = active_allocation_log.clone();
    let group_free_offset =
        journal_logical_offset(3) + core::mem::offset_of!(Ext2GroupDesc, free_blocks_count);
    let forged_free = u16::from_le_bytes(
        forged_four_post[group_free_offset..group_free_offset + size_of::<u16>()]
            .try_into()
            .expect("logged group free-count bytes"),
    )
    .checked_sub(1)
    .expect("synthetic logged free count is nonzero");
    forged_four_post[group_free_offset..group_free_offset + size_of::<u16>()]
        .copy_from_slice(&forged_free.to_le_bytes());
    resign_private_transaction(&mut forged_four_post, DIRECT_ALLOCATION_METADATA_BLOCKS);
    let before = forged_four_post.clone();
    let device = Arc::try_new(CrashBlockDevice::new(forged_four_post))
        .expect("forged four-image post-image device");
    let dev: Arc<dyn BlockDevice> = device.clone();
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Invalid)));
    assert_eq!(device.operation.load(Ordering::Acquire), 0);
    assert_eq!(device.durable_snapshot(), before);
    drop(device);
    drop(before);

    // The digest is an integrity check, not an authenticity oracle.  An image
    // author can recompute it, so unchanged bytes in a whole-block log image
    // must still agree with the actual checkpoint home.  Forge a neighboring
    // allocated inode's uid in both the claimed pre- and post-image while the
    // real home remains untouched; exact checkpoint validation must reject it
    // before replay can overwrite that neighbor.
    let mut forged_neighbor = active_mapped_log.clone();
    let neighbor_offset = ((10usize - 1) * size_of::<Ext2InodeRaw>()) % BLOCK_SIZE;
    let neighbor_uid =
        journal_logical_offset(2) + neighbor_offset + core::mem::offset_of!(Ext2InodeRaw, uid);
    forged_neighbor[neighbor_uid..neighbor_uid + size_of::<u16>()]
        .copy_from_slice(&1u16.to_le_bytes());
    let intent_old_inode: Ext2InodeRaw = read_struct(
        &forged_neighbor,
        commit_offset + ZERO_INTENT_OLD_INODE_OFFSET,
    );
    let mut forged_preimage =
        forged_neighbor[journal_logical_offset(2)..journal_logical_offset(2) + BLOCK_SIZE].to_vec();
    copy_struct(
        &mut forged_preimage,
        inode_offset_in_block,
        &intent_old_inode,
    );
    let forged_hash = Sha256::digest(&forged_preimage);
    forged_neighbor[commit_offset + ZERO_INTENT_PREIMAGE_HASHES_OFFSET
        ..commit_offset + ZERO_INTENT_PREIMAGE_HASHES_OFFSET + 32]
        .copy_from_slice(&forged_hash);
    resign_private_transaction(&mut forged_neighbor, 1);
    let before = forged_neighbor.clone();
    let device = Arc::try_new(CrashBlockDevice::new(forged_neighbor))
        .expect("re-signed neighboring-inode forgery device");
    let dev: Arc<dyn BlockDevice> = device.clone();
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::NotSupported)));
    assert_eq!(device.operation.load(Ordering::Acquire), 0);
    assert_eq!(device.durable_snapshot(), before);
    drop(device);
    drop(before);
    drop(forged_preimage);

    // By contrast, recomputing the private digest around a non-writer grammar
    // does not authorize it.  This is the hostile-fixture case: the transaction
    // is structurally committed, but non-zero descriptor padding remains an
    // impossible writer output and fails before the first persistent write.
    let mut hostile_descriptor = active_mapped_log.clone();
    hostile_descriptor[journal_logical_offset(1) + JBD2_HEADER_BYTES + JBD2_TAG_BYTES + 16] = 1;
    resign_private_transaction(&mut hostile_descriptor, 1);
    let before = hostile_descriptor.clone();
    let device = Arc::try_new(CrashBlockDevice::new(hostile_descriptor))
        .expect("hostile signed descriptor device");
    let dev: Arc<dyn BlockDevice> = device.clone();
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::NotSupported)));
    assert_eq!(device.operation.load(Ordering::Acquire), 0);
    assert_eq!(device.durable_snapshot(), before);
    drop(device);
    drop(before);

    // A signed intent for a different inode is likewise not enough: the
    // canonical inode transition and descriptor home must agree exactly.
    let mut hostile_intent = active_mapped_log.clone();
    write_be_u32(
        &mut hostile_intent,
        commit_offset + ZERO_INTENT_INODE_OFFSET,
        FILE_INO + 1,
    )
    .expect("hostile intent inode");
    resign_private_transaction(&mut hostile_intent, 1);
    let before = hostile_intent.clone();
    let device =
        Arc::try_new(CrashBlockDevice::new(hostile_intent)).expect("hostile signed intent device");
    let dev: Arc<dyn BlockDevice> = device.clone();
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::NotSupported)));
    assert_eq!(device.operation.load(Ordering::Acquire), 0);
    assert_eq!(device.durable_snapshot(), before);
    drop(device);
    drop(before);

    // Active legacy JBD2 has no immutable preimage proof and is rejected
    // without writes.  A clean writable legacy journal is upgraded, flushed,
    // reread, and thereafter mounts without another upgrade write.
    let feature_offset = journal_logical_offset(0) + JBD2_SUPER_FEATURE_INCOMPAT_OFFSET;
    let mut active_legacy = active_mapped_log.clone();
    let active_features = read_be_u32(&active_legacy, feature_offset).expect("active features");
    write_be_u32(
        &mut active_legacy,
        feature_offset,
        active_features & !JBD2_FEATURE_INCOMPAT_ZERO_INTENT,
    )
    .expect("active legacy features");
    let before = active_legacy.clone();
    let device =
        Arc::try_new(CrashBlockDevice::new(active_legacy)).expect("active legacy journal device");
    let dev: Arc<dyn BlockDevice> = device.clone();
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::NotSupported)));
    assert_eq!(device.operation.load(Ordering::Acquire), 0);
    assert_eq!(device.durable_snapshot(), before);
    drop(device);
    drop(before);

    let mut clean_legacy = base.clone();
    let clean_features = read_be_u32(&clean_legacy, feature_offset).expect("clean features");
    write_be_u32(
        &mut clean_legacy,
        feature_offset,
        clean_features & !JBD2_FEATURE_INCOMPAT_ZERO_INTENT,
    )
    .expect("clean legacy features");
    let (upgrade_device, upgrade_fs, upgrade_file) = mount_image(clean_legacy);
    assert_unallocated(&upgrade_fs, &upgrade_file);
    assert!(upgrade_device.operation.load(Ordering::Acquire) != 0);
    let upgraded = upgrade_device.durable_snapshot();
    assert_ne!(
        read_be_u32(&upgraded, feature_offset).expect("upgraded features")
            & JBD2_FEATURE_INCOMPAT_ZERO_INTENT,
        0
    );
    drop(upgrade_file);
    drop(upgrade_fs);
    drop(upgrade_device);
    let (clean_device, clean_fs, clean_file) = mount_image(upgraded.clone());
    assert_unallocated(&clean_fs, &clean_file);
    assert_eq!(clean_device.operation.load(Ordering::Acquire), 0);
    assert_eq!(clean_device.durable_snapshot(), upgraded);
    drop(clean_file);
    drop(clean_fs);
    drop(clean_device);
    drop(upgraded);

    // Both an already-private journal and a legacy journal awaiting upgrade
    // must reject a nontrivial `s_first`.  Clearing a multi-byte big-endian
    // start can tear into a value that is neither zero nor `s_first`.
    for legacy in [false, true] {
        let mut unsafe_first = base.clone();
        write_be_u32(
            &mut unsafe_first,
            journal_logical_offset(0) + JBD2_SUPER_FIRST_OFFSET,
            2,
        )
        .expect("unsafe journal first");
        if legacy {
            let features =
                read_be_u32(&unsafe_first, feature_offset).expect("unsafe-first features");
            write_be_u32(
                &mut unsafe_first,
                feature_offset,
                features & !JBD2_FEATURE_INCOMPAT_ZERO_INTENT,
            )
            .expect("unsafe-first legacy features");
        }
        let before = unsafe_first.clone();
        let device =
            Arc::try_new(CrashBlockDevice::new(unsafe_first)).expect("unsafe-first journal device");
        let dev: Arc<dyn BlockDevice> = device.clone();
        assert!(matches!(Ext2Fs::mount(dev), Err(FsError::NotSupported)));
        assert_eq!(device.operation.load(Ordering::Acquire), 0);
        assert_eq!(device.durable_snapshot(), before);
    }

    // Corrupt the committed inode after-image so it points into the journal.
    // Exact grammar validation must reject it before changing the home inode
    // block or clearing the active tail.
    let mut corrupt_overlay = active_mapped_log.clone();
    let inode_log_offset = (JOURNAL_FIRST_PHYS as usize + 2) * BLOCK_SIZE;
    let mut corrupt_inode: Ext2InodeRaw =
        read_struct(&corrupt_overlay, inode_log_offset + inode_offset_in_block);
    corrupt_inode.block[0] = JOURNAL_FIRST_PHYS;
    copy_struct(
        &mut corrupt_overlay,
        inode_log_offset + inode_offset_in_block,
        &corrupt_inode,
    );
    resign_private_transaction(&mut corrupt_overlay, 1);
    let home_before = corrupt_overlay[6 * BLOCK_SIZE..7 * BLOCK_SIZE].to_vec();
    let corrupt_device =
        Arc::try_new(CrashBlockDevice::new(corrupt_overlay)).expect("corrupt overlay device");
    let dev: Arc<dyn BlockDevice> = corrupt_device.clone();
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::NotSupported)));
    assert_eq!(corrupt_device.operation.load(Ordering::Acquire), 0);
    let rejected = corrupt_device.durable_snapshot();
    assert_eq!(&rejected[6 * BLOCK_SIZE..7 * BLOCK_SIZE], &home_before);
    assert_ne!(journal_start(&rejected), 0);
    drop(rejected);
    drop(corrupt_device);
    drop(home_before);

    // A newly published indirect root is not safe merely because the root
    // word itself is in range and allocated.  Validate the mapping block's
    // contents under level-1 provenance before replay: a child pointer into
    // the block bitmap must leave both the home inode and active tail intact.
    let mut corrupt_indirect = active_mapped_log.clone();
    let indirect_root = FIRST_FREE_BLOCK + 1;
    let root_bit = indirect_root - 1;
    corrupt_indirect[3 * BLOCK_SIZE + (root_bit / 8) as usize] |= 1u8 << (root_bit % 8);
    let mut indirect_super: Ext2Superblock =
        read_struct(&corrupt_indirect, SUPERBLOCK_OFFSET as usize);
    indirect_super.free_blocks_count -= 1;
    copy_struct(
        &mut corrupt_indirect,
        SUPERBLOCK_OFFSET as usize,
        &indirect_super,
    );
    let mut indirect_desc: Ext2GroupDesc = read_struct(&corrupt_indirect, 2 * BLOCK_SIZE);
    indirect_desc.free_blocks_count -= 1;
    copy_struct(&mut corrupt_indirect, 2 * BLOCK_SIZE, &indirect_desc);
    corrupt_indirect[indirect_root as usize * BLOCK_SIZE..indirect_root as usize * BLOCK_SIZE + 4]
        .copy_from_slice(&3u32.to_le_bytes());

    // Make the indirect root part of both the real preimage and the committed
    // postimage.  The inode-update intent may then change only size/timestamps,
    // so rejection below necessarily comes from walking the unchanged mapping
    // tree rather than the earlier pointer-transition gate.
    let mut old_indirect_inode: Ext2InodeRaw =
        read_struct(&corrupt_indirect, 6 * BLOCK_SIZE + inode_offset_in_block);
    old_indirect_inode.block[EXT2_IND_BLOCK] = indirect_root;
    old_indirect_inode.blocks_lo += 2;
    copy_struct(
        &mut corrupt_indirect,
        6 * BLOCK_SIZE + inode_offset_in_block,
        &old_indirect_inode,
    );
    let mut indirect_inode: Ext2InodeRaw =
        read_struct(&corrupt_indirect, inode_log_offset + inode_offset_in_block);
    indirect_inode.block[EXT2_IND_BLOCK] = indirect_root;
    indirect_inode.blocks_lo += 2;
    copy_struct(
        &mut corrupt_indirect,
        inode_log_offset + inode_offset_in_block,
        &indirect_inode,
    );
    copy_struct(
        &mut corrupt_indirect,
        commit_offset + ZERO_INTENT_OLD_INODE_OFFSET,
        &old_indirect_inode,
    );
    let indirect_preimage_hash = Sha256::digest(&corrupt_indirect[6 * BLOCK_SIZE..7 * BLOCK_SIZE]);
    corrupt_indirect[commit_offset + ZERO_INTENT_PREIMAGE_HASHES_OFFSET
        ..commit_offset + ZERO_INTENT_PREIMAGE_HASHES_OFFSET + 32]
        .copy_from_slice(&indirect_preimage_hash);
    resign_private_transaction(&mut corrupt_indirect, 1);
    let mut checkpointed_indirect = corrupt_indirect.clone();
    copy_struct(
        &mut checkpointed_indirect,
        6 * BLOCK_SIZE + inode_offset_in_block,
        &indirect_inode,
    );
    let indirect_home_before = corrupt_indirect[6 * BLOCK_SIZE..7 * BLOCK_SIZE].to_vec();
    let indirect_device = Arc::try_new(CrashBlockDevice::new(corrupt_indirect))
        .expect("corrupt indirect overlay device");
    let dev: Arc<dyn BlockDevice> = indirect_device.clone();
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Invalid)));
    assert_eq!(indirect_device.operation.load(Ordering::Acquire), 0);
    let rejected = indirect_device.durable_snapshot();
    assert_eq!(
        &rejected[6 * BLOCK_SIZE..7 * BLOCK_SIZE],
        &indirect_home_before
    );
    assert_ne!(journal_start(&rejected), 0);
    drop(rejected);
    drop(indirect_device);
    drop(indirect_home_before);

    // The same proof is required if the inode-table checkpoint reached stable
    // media before the crash and therefore already equals the after-image.
    // Recovery must not mistake equality for evidence that the indirect tree
    // predates the transaction.
    let checkpointed_device = Arc::try_new(CrashBlockDevice::new(checkpointed_indirect))
        .expect("checkpointed corrupt indirect device");
    let dev: Arc<dyn BlockDevice> = checkpointed_device.clone();
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Invalid)));
    assert_eq!(checkpointed_device.operation.load(Ordering::Acquire), 0);
    assert_ne!(journal_start(&checkpointed_device.durable_snapshot()), 0);
    drop(checkpointed_device);

    // Unsupported checksum-era Ext4 and JBD2 feature bits fail closed before
    // the filesystem object can be published.
    let mut ext4_ro = base.clone();
    let mut superblock: Ext2Superblock = read_struct(&ext4_ro, SUPERBLOCK_OFFSET as usize);
    superblock.feature_ro_compat |= 0x0000_0400;
    copy_struct(&mut ext4_ro, SUPERBLOCK_OFFSET as usize, &superblock);
    let device = Arc::try_new(CrashBlockDevice::new(ext4_ro)).expect("unsupported Ext4 device");
    let dev: Arc<dyn BlockDevice> = device;
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::NotSupported)));

    let mut plain_ext4_ro = synthetic_image();
    let mut superblock: Ext2Superblock = read_struct(&plain_ext4_ro, SUPERBLOCK_OFFSET as usize);
    superblock.feature_compat &= !EXT3_FEATURE_COMPAT_HAS_JOURNAL;
    superblock.feature_ro_compat |= 0x0000_0400;
    superblock.journal_uuid = [0; 16];
    superblock.journal_inum = 0;
    copy_struct(&mut plain_ext4_ro, SUPERBLOCK_OFFSET as usize, &superblock);
    let device =
        Arc::try_new(CrashBlockDevice::new(plain_ext4_ro)).expect("plain unsupported Ext4 device");
    let dev: Arc<dyn BlockDevice> = device;
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::NotSupported)));

    let mut orphaned_plain = synthetic_image();
    let mut superblock: Ext2Superblock = read_struct(&orphaned_plain, SUPERBLOCK_OFFSET as usize);
    superblock.feature_compat &= !EXT3_FEATURE_COMPAT_HAS_JOURNAL;
    superblock.journal_uuid = [0; 16];
    superblock.journal_inum = 0;
    superblock.last_orphan = FILE_INO;
    copy_struct(&mut orphaned_plain, SUPERBLOCK_OFFSET as usize, &superblock);
    let device =
        Arc::try_new(CrashBlockDevice::new(orphaned_plain)).expect("orphaned plain Ext2 device");
    let dev: Arc<dyn BlockDevice> = device;
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::NotSupported)));

    // A resize inode can describe a geometrically valid double-indirect tree
    // whose hostile sparse walk would otherwise inspect hundreds of millions
    // of words.  The claimed ownership count is rejected against the explicit
    // mount budget before any pointer block is followed or retained.
    let mut oversized_resize = synthetic_image();
    let mut resize_super: Ext2Superblock =
        read_struct(&oversized_resize, SUPERBLOCK_OFFSET as usize);
    resize_super.feature_compat |= EXT2_FEATURE_COMPAT_RESIZE_INODE;
    resize_super.reserved_gdt_blocks = 0;
    copy_struct(
        &mut oversized_resize,
        SUPERBLOCK_OFFSET as usize,
        &resize_super,
    );
    let mut resize_inode = Ext2InodeRaw::default();
    resize_inode.mode = EXT2_S_IFREG | 0o600;
    resize_inode.links_count = 1;
    resize_inode.blocks_lo = u32::try_from(MAX_RESIZE_RESERVED_BLOCKS + 1)
        .expect("resize budget fits u32")
        .checked_mul((BLOCK_SIZE / 512) as u32)
        .expect("resize block count fits i_blocks");
    copy_struct(
        &mut oversized_resize,
        5 * BLOCK_SIZE + (7usize - 1) * size_of::<Ext2InodeRaw>(),
        &resize_inode,
    );
    let device = Arc::try_new(CrashBlockDevice::new(oversized_resize))
        .expect("oversized resize-inode device");
    let dev: Arc<dyn BlockDevice> = device;
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::NotSupported)));

    // The BGDT is sector-padded, but a successful short read must never be
    // parsed as a complete descriptor table. The synthetic 1 KiB image places
    // its primary BGDT at block 2, which begins at 512-byte sector 4.
    let device =
        Arc::try_new(CrashBlockDevice::new(synthetic_image())).expect("short-BGDT-read device");
    device.arm_short_read(4);
    let dev: Arc<dyn BlockDevice> = device;
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::Io)));

    let mut unsupported_jbd2 = base;
    write_be_u32(
        &mut unsupported_jbd2,
        JOURNAL_FIRST_PHYS as usize * BLOCK_SIZE + JBD2_SUPER_FEATURE_INCOMPAT_OFFSET,
        JBD2_FEATURE_INCOMPAT_REVOKE | 0x0000_0008,
    )
    .expect("unsupported JBD2 feature");
    let device =
        Arc::try_new(CrashBlockDevice::new(unsupported_jbd2)).expect("unsupported JBD2 device");
    let dev: Arc<dyn BlockDevice> = device;
    assert!(matches!(Ext2Fs::mount(dev), Err(FsError::NotSupported)));

    run_truncate_scenarios(&synthetic_image());
    run_indirect_scenarios(&synthetic_image());
    run_deep_tree_scenarios(&synthetic_image());

    /// Every block the file owns: direct pointers, the mapping block, and its
    /// pointers. It must match the bitmap, the counts and `blocks_lo` exactly.
    fn assert_indirect_consistent(
        fs: &Arc<Ext2Fs>,
        file: &Arc<Ext2Inode>,
        payload: &[u8],
        image: &[u8],
    ) {
        assert_indirect_consistent_except(fs, file, payload, image, 0..0);
    }

    /// `may_be_zero` is the kept block's tail, which a truncate clears before its
    /// first commit. Bytes there may read as zero; every other byte must match.
    fn assert_indirect_consistent_except(
        fs: &Arc<Ext2Fs>,
        file: &Arc<Ext2Inode>,
        payload: &[u8],
        image: &[u8],
        may_be_zero: core::ops::Range<usize>,
    ) {
        let raw = *file.raw.read();
        let size = file.size.load(Ordering::Acquire) as usize;
        assert_eq!(raw.size_lo as usize, size);
        assert_eq!(raw.block[EXT2_DIND_BLOCK], 0);
        assert_eq!(raw.block[EXT2_TIND_BLOCK], 0);
        assert_eq!(
            fs.mapping_bytes.load(Ordering::Acquire),
            usize::from(raw.block[EXT2_IND_BLOCK] != 0) * BLOCK_SIZE
        );
        let mut owned = Vec::new();
        owned.try_reserve_exact(16).expect("owned blocks");
        owned.extend(
            raw.block[..EXT2_NDIR_BLOCKS]
                .iter()
                .copied()
                .filter(|b| *b != 0),
        );
        if raw.block[EXT2_IND_BLOCK] != 0 {
            owned.push(raw.block[EXT2_IND_BLOCK]);
            let mut mapping =
                Ext2MutationScratch::try_new(BLOCK_SIZE as u32).expect("mapping scratch");
            fs.read_block(raw.block[EXT2_IND_BLOCK], mapping.block_mut())
                .expect("read mapping block");
            for pointer in 0..BLOCK_SIZE / 4 {
                let physical = read_u32_le(mapping.block(), pointer).expect("read pointer");
                if physical != 0 {
                    owned.push(physical);
                }
            }
        }
        assert_eq!(raw.blocks_lo as usize, owned.len() * (BLOCK_SIZE / 512));
        for block in FIRST_FREE_BLOCK..FIRST_FREE_BLOCK + 16 {
            assert_eq!(
                bitmap_allocated(image, block),
                owned.contains(&block),
                "bitmap and owners disagree on block {block}"
            );
        }
        assert_eq!(
            fs.superblock.read().free_blocks_count,
            16 - owned.len() as u32
        );
        assert_eq!(
            fs.group_descs.read()[0].free_blocks_count,
            16 - owned.len() as u16
        );
        assert!(size <= payload.len());
        for (position, byte) in disk_bytes(fs, file, 0, size).iter().enumerate() {
            assert!(
                *byte == payload[position] || (*byte == 0 && may_be_zero.contains(&position)),
                "byte {position} of {size} changed"
            );
        }
    }

    // A valid checksum is not authority to redirect a metadata operation.
    // Start with each real committed kind and re-sign the complete forged log.
    // lint-fallible-fn: INFALLIBLE-OK(boot self-test; OOM here is boot-fatal by policy)
    fn reject_resigned_indirect_logs(image: &[u8], seen: &mut [bool; 4]) {
        if journal_start(image) == 0 {
            return;
        }
        for count in [4usize, 5] {
            let commit = journal_logical_offset((count + 2) as u32);
            let kind = image[commit + ZERO_INTENT_KIND_OFFSET];
            if !(7..=10).contains(&kind)
                || seen[(kind - 7) as usize]
                || read_be_u32(image, commit).ok() != Some(JBD2_MAGIC)
                || read_be_u32(image, commit + 4).ok() != Some(JBD2_COMMIT_BLOCK)
                || read_be_u32(image, commit + 8).ok() != Some(journal_sequence(image))
                || image[commit + ZERO_INTENT_COUNT_OFFSET] as usize != count
            {
                continue;
            }
            let mut verified = image.to_vec();
            resign_private_transaction(&mut verified, count);
            if verified[commit..commit + BLOCK_SIZE] != image[commit..commit + BLOCK_SIZE] {
                continue;
            }
            seen[(kind - 7) as usize] = true;
            for field in [ZERO_INTENT_PHYSICAL_OFFSET, ZERO_INTENT_FILE_BLOCK_OFFSET] {
                let mut forged = image.to_vec();
                write_be_u32(
                    &mut forged,
                    commit + field,
                    if field == ZERO_INTENT_PHYSICAL_OFFSET {
                        JOURNAL_FIRST_PHYS
                    } else {
                        u32::MAX
                    },
                )
                .unwrap();
                resign_private_transaction(&mut forged, count);
                let device = Arc::try_new(CrashBlockDevice::new(forged.clone())).unwrap();
                assert!(
                    Ext2Fs::mount(device.clone()).is_err(),
                    "resigned indirect kind {kind} field {field} accepted"
                );
                assert_eq!(device.operation.load(Ordering::Acquire), 0);
                assert_eq!(device.durable_snapshot(), forged);
            }
        }
    }

    // lint-fallible-fn: INFALLIBLE-OK(boot/hosted crash oracle; disposable images)
    fn run_deep_tree_scenarios(empty: &[u8]) {
        let p = (BLOCK_SIZE / 4) as u64;
        let stride = if cfg!(test) { 1 } else { 11 };
        let mut sealed = [false; 2];
        // Only a direct/root transaction fits. The first byte is already durable
        // when the later five-home data attachment fails: return that prefix.
        {
            let (device, fs, file) = mount_image(empty.to_vec());
            fs.journal.lock().as_mut().unwrap().max_len = 7;
            let offset = 12 * BLOCK_SIZE as u64 - 1;
            assert_eq!(file.write_at(offset, b"xy"), Ok(1));
            assert_eq!(disk_bytes(&fs, &file, offset as usize, 1), b"x");
            assert_eq!(file.stat().unwrap().size, offset + 1);
            drop((file, fs, device));
        }
        // Simulate headroom already used by other admitted inodes. At the
        // limit, an overwrite still works; a new branch must fail before even
        // zeroing the old partial EOF block. Freeing restores the headroom.
        for (logical, depth) in [(12, 1), (12 + p, 2), (12 + p + p * p, 3)] {
            let (device, fs, file) = mount_image(empty.to_vec());
            let baseline = MAX_OWNERSHIP_MAPPING_BYTES - depth * BLOCK_SIZE;
            let offset = logical * BLOCK_SIZE as u64 + 17;
            // One remaining mapping block cannot fund a complete triple path.
            // Do not commit even an empty ancestor before reporting exhaustion.
            if depth == 3 {
                fs.mapping_bytes
                    .store(MAX_OWNERSHIP_MAPPING_BYTES - BLOCK_SIZE, Ordering::Release);
                let before = device.durable_snapshot();
                device.arm(0, 0);
                assert_eq!(file.write_at(offset, b"deep"), Err(FsError::NoSpace));
                assert_eq!(device.operation.load(Ordering::Acquire), 0);
                assert_eq!(device.durable_snapshot(), before);
                assert_eq!(
                    fs.mapping_bytes.load(Ordering::Acquire),
                    MAX_OWNERSHIP_MAPPING_BYTES - BLOCK_SIZE
                );
                assert!(!fs.io_faulted.load(Ordering::Acquire));
            }
            fs.mapping_bytes.store(baseline, Ordering::Release);
            assert_eq!(file.write_at(offset, b"deep"), Ok(4));
            assert_eq!(
                fs.mapping_bytes.load(Ordering::Acquire),
                MAX_OWNERSHIP_MAPPING_BYTES
            );
            assert_eq!(file.write_at(offset, b"D"), Ok(1));
            let before = device.durable_snapshot();
            device.arm(0, 0);
            assert_eq!(
                file.write_at((logical + p) * BLOCK_SIZE as u64 + 17, b"x"),
                Err(FsError::NoSpace)
            );
            assert_eq!(device.operation.load(Ordering::Acquire), 0);
            assert_eq!(device.durable_snapshot(), before);
            assert!(!fs.io_faulted.load(Ordering::Acquire));
            file.truncate(0).expect("budget reclaim");
            assert_eq!(fs.mapping_bytes.load(Ordering::Acquire), baseline);
            assert_eq!(file.write_at(offset, b"deep"), Ok(4));
            let image = device.durable_snapshot();
            drop((file, fs, device));
            let (device, fs, file) = mount_image(image);
            assert_eq!(fs.mapping_bytes.load(Ordering::Acquire), depth * BLOCK_SIZE);
            file.truncate(0).expect("remounted budget reclaim");
            assert_eq!(fs.mapping_bytes.load(Ordering::Acquire), 0);
            drop((file, fs, device));
        }
        // Reference admission has the same allocation gate, without needing a
        // multi-million-block fixture: adjust only the reported total here.
        {
            let (device, fs, file) = mount_image(empty.to_vec());
            let old_count = fs.superblock.read().blocks_count;
            {
                let mut sb = fs.superblock.write();
                sb.blocks_count =
                    MAX_OWNERSHIP_REFERENCES as u32 + sb.first_data_block + sb.free_blocks_count;
            }
            device.arm(0, 0);
            assert_eq!(file.write_at(17, b"x"), Err(FsError::NoSpace));
            assert_eq!(device.operation.load(Ordering::Acquire), 0);
            assert!(!fs.io_faulted.load(Ordering::Acquire));
            fs.superblock.write().blocks_count = old_count;
            assert_eq!(file.write_at(17, b"x"), Ok(1));
            drop((file, fs, device));
        }
        for logical in [12, 12 + p, 12 + p + p * p, 12 + p + p * p + p + 1] {
            let depth = if logical < 12 + p {
                1
            } else if logical < 12 + p + p * p {
                2
            } else {
                3
            };
            let offset = logical * BLOCK_SIZE as u64 + 17;
            let (device, fs, file) = mount_image(empty.to_vec());
            assert_eq!(file.write_at(offset, b"deep"), Ok(4));
            assert_eq!(disk_bytes(&fs, &file, offset as usize - 5, 5), [0; 5]);
            assert_eq!(disk_bytes(&fs, &file, offset as usize, 4), b"deep");
            let complete = device.durable_snapshot();
            drop((file, fs, device));
            let (device, fs, file) = mount_image(complete.clone());
            file.truncate(offset + 1).expect("deep partial tail");
            file.truncate(offset + 4).expect("deep sparse grow");
            assert_eq!(disk_bytes(&fs, &file, offset as usize, 4), b"d\0\0\0");
            file.truncate(0).expect("deep postorder reclaim");
            assert_eq!(fs.superblock.read().free_blocks_count, 16);
            assert_eq!(file.raw.read().block, [0; 15]);
            drop((file, fs, device));
            for freeing in [false, true] {
                for persist in [false, true] {
                    let mut boundary = 1;
                    loop {
                        let (device, fs, file) = mount_image(if freeing {
                            complete.clone()
                        } else {
                            empty.to_vec()
                        });
                        device.arm(boundary, if persist { boundary - 1 } else { 0 });
                        if freeing {
                            let _ = file.truncate(0);
                        } else {
                            let _ = file.write_at(offset, b"deep");
                        }
                        assert_eq!(
                            fs.mapping_bytes.load(Ordering::Acquire),
                            (file.raw.read().blocks_lo as usize / (BLOCK_SIZE / 512)).min(depth)
                                * BLOCK_SIZE
                        );
                        let reached = device.failed.load(Ordering::Acquire);
                        let image = device.durable_snapshot();
                        drop((file, fs, device));
                        if cfg!(test) && journal_start(&image) != 0 {
                            for count in [4, 5] {
                                let commit = journal_logical_offset(count + 2);
                                if read_be_u32(&image, commit + 4).ok() != Some(JBD2_COMMIT_BLOCK) {
                                    continue;
                                }
                                let kind = image[commit + ZERO_INTENT_KIND_OFFSET];
                                if !matches!(kind, tree::ATTACH | tree::DETACH)
                                    || image[commit + ZERO_INTENT_COUNT_OFFSET] != count as u8
                                    || read_be_u32(&image, commit + 8).unwrap()
                                        != read_be_u32(
                                            &image,
                                            journal_logical_offset(0) + JBD2_SUPER_SEQUENCE_OFFSET,
                                        )
                                        .unwrap()
                                {
                                    continue;
                                }
                                let mut probe = image.clone();
                                resign_private_transaction(&mut probe, count as usize);
                                if probe
                                    [commit + ZERO_INTENT_DIGEST_OFFSET..commit + ZERO_INTENT_END]
                                    != image[commit + ZERO_INTENT_DIGEST_OFFSET
                                        ..commit + ZERO_INTENT_END]
                                {
                                    continue;
                                }
                                drop(probe);
                                sealed[usize::from(kind == tree::DETACH)] = true;
                                for corrupt in 0..3 {
                                    let mut bad = image.clone();
                                    match corrupt {
                                        0 => bad[commit + ZERO_INTENT_END] = 4,
                                        1 => {
                                            write_be_u32(
                                                &mut bad,
                                                commit + ZERO_INTENT_PHYSICAL_OFFSET,
                                                JOURNAL_FIRST_PHYS,
                                            )
                                            .unwrap();
                                        }
                                        _ => bad[commit + ZERO_INTENT_KIND_OFFSET] = tree::DIR_GROW,
                                    }
                                    resign_private_transaction(&mut bad, count as usize);
                                    let device =
                                        Arc::try_new(CrashBlockDevice::new(bad.clone())).unwrap();
                                    assert!(mount_device(&device).is_err(), "forged tree intent accepted kind={kind} count={count} corrupt={corrupt} boundary={boundary}");
                                    assert_eq!(device.operation.load(Ordering::Acquire), 0);
                                    assert_eq!(device.durable_snapshot(), bad);
                                }
                            }
                        }
                        let (device, fs, file) = mount_image(image);
                        assert_eq!(
                            fs.mapping_bytes.load(Ordering::Acquire),
                            (file.raw.read().blocks_lo as usize / (BLOCK_SIZE / 512)).min(depth)
                                * BLOCK_SIZE
                        );
                        if !freeing && file.stat().unwrap().size != 0 {
                            assert_eq!(disk_bytes(&fs, &file, offset as usize, 4), b"deep");
                        }
                        file.truncate(0)
                            .expect("deep crash retry, including empty mapping chains");
                        assert_eq!(fs.superblock.read().free_blocks_count, 16);
                        assert_eq!(file.raw.read().blocks_lo, 0);
                        assert_eq!(fs.mapping_bytes.load(Ordering::Acquire), 0);
                        drop((file, fs, device));
                        if !reached {
                            break;
                        }
                        boundary += stride;
                        assert!(boundary < 160, "unbounded deep transaction sequence");
                    }
                }
            }
        }
        if cfg!(test) {
            assert_eq!(sealed, [true; 2]);
        }
    }

    /// EXT2-MUT slice 2. The synthetic image has 16 free 1 KiB blocks, enough for 12
    /// direct blocks, the mapping block and three more.
    // lint-fallible-fn: INFALLIBLE-OK(boot self-test; OOM here is boot-fatal by policy)
    fn run_indirect_scenarios(pristine: &[u8]) {
        let mut sealed_kinds = [false; 4];
        const LEN: usize = 14 * BLOCK_SIZE - 100;
        // Free blocks hold stale bytes on real disks. Without this, a mapping block
        // published without being zeroed would pass by accident.
        let mut stale = pristine.to_vec();
        stale[FIRST_FREE_BLOCK as usize * BLOCK_SIZE..].fill(0xEE);
        let empty = &stale[..];
        // The hosted build walks every boundary. The boot oracle samples them, since
        // it repeats on every boot of every kernel.
        let stride: u64 = if cfg!(test) { 1 } else { 7 };
        let mut payload = Vec::new();
        payload.try_reserve_exact(LEN).expect("indirect payload");
        payload.extend((0..LEN).map(|index| (index % 239) as u8 + 1));

        // Past the direct range: the mapping block appears and owns the new blocks.
        let (device, fs, file) = mount_image(empty.to_vec());
        assert_eq!(file.write_at(0, &payload), Ok(LEN));
        let written = device.durable_snapshot();
        assert_ne!(file.raw.read().block[EXT2_IND_BLOCK], 0);
        assert_eq!(fs.superblock.read().free_blocks_count, 1);
        assert_indirect_consistent(&fs, &file, &payload, &written);
        let direct_only = {
            let (device, fs, file) = mount_image(empty.to_vec());
            assert_eq!(
                file.write_at(0, &payload[..EXT2_NDIR_BLOCKS * BLOCK_SIZE]),
                Ok(EXT2_NDIR_BLOCKS * BLOCK_SIZE)
            );
            assert_eq!(file.raw.read().block[EXT2_IND_BLOCK], 0);
            let image = device.durable_snapshot();
            drop(file);
            drop(fs);
            drop(device);
            image
        };
        drop(file);
        drop(fs);
        drop(device);
        let (clean, fs, file) = mount_image(written.clone());
        assert_eq!(clean.operation.load(Ordering::Acquire), 0);
        assert_indirect_consistent(&fs, &file, &payload, &written);
        drop(file);
        drop(fs);
        drop(clean);

        // Out of space: the write stops short with everything it reported durable.
        let (device, fs, file) = mount_image(written.clone());
        let extra = [0x5Au8; 3 * BLOCK_SIZE];
        let short = file.write_at(LEN as u64, &extra).expect("short write");
        assert!(
            short < extra.len(),
            "the image cannot hold three more blocks"
        );
        assert_eq!(fs.superblock.read().free_blocks_count, 0);
        assert_eq!(disk_bytes(&fs, &file, LEN, short), &extra[..short]);
        drop(file);
        drop(fs);
        drop(device);

        // Past the complete tree geometry nothing happens at all.
        let p = (BLOCK_SIZE / 4) as u64;
        let past_limit = (12 + p + p * p + p * p * p) * BLOCK_SIZE as u64;
        let (device, _fs, file) = mount_image(written.clone());
        device.arm(0, 0);
        assert_eq!(file.write_at(past_limit, b"x"), Err(FsError::NotSupported));
        assert_eq!(device.operation.load(Ordering::Acquire), 0);
        drop(file);
        drop(_fs);
        drop(device);

        // A hole inside the mapping block reads as zeros and owns no block.
        let (device, fs, file) = mount_image(empty.to_vec());
        let far = (EXT2_NDIR_BLOCKS + 2) * BLOCK_SIZE;
        assert_eq!(file.write_at(far as u64, b"far"), Ok(3));
        assert_eq!(fs.superblock.read().free_blocks_count, 14);
        assert_eq!(disk_bytes(&fs, &file, far - 8, 8), [0u8; 8]);
        assert_eq!(disk_bytes(&fs, &file, far, 3), b"far");
        file.truncate(0).expect("truncate a sparse indirect file");
        assert_eq!(fs.superblock.read().free_blocks_count, 16);
        assert_eq!(file.raw.read().block[EXT2_IND_BLOCK], 0);
        drop(file);
        drop(fs);
        drop(device);

        // A sparse first write can commit its empty mapping root before any
        // data or size. Retrying truncate(0) after that crash must release it.
        let mut found_empty_root = false;
        for boundary in 1..40 {
            let (device, fs, file) = mount_image(empty.to_vec());
            device.arm(boundary, 0);
            let _ = file.write_at((EXT2_NDIR_BLOCKS * BLOCK_SIZE) as u64, b"x");
            let image = device.durable_snapshot();
            drop((file, fs, device));
            let (_device, fs, file) = mount_image(image);
            if file.size.load(Ordering::Acquire) == 0 && file.raw.read().block[EXT2_IND_BLOCK] != 0
            {
                found_empty_root = true;
                file.truncate(0)
                    .expect("retry zero-size truncate after root attach");
                assert_eq!(
                    file.raw.read().block[EXT2_IND_BLOCK],
                    0,
                    "empty root leaked after truncate(0)"
                );
                assert_eq!(fs.superblock.read().free_blocks_count, 16);
                break;
            }
        }
        assert!(found_empty_root, "matrix missed the root-only crash state");

        // Shrinks that keep the root, drop it, and clear the whole file.
        for (new_size, root_kept, free) in [
            (13 * BLOCK_SIZE - 10, true, 2u32),
            (12 * BLOCK_SIZE + 1, true, 2),
            (12 * BLOCK_SIZE, false, 4),
            (10 * BLOCK_SIZE + 3, false, 5),
            (0, false, 16),
        ] {
            let (device, fs, file) = mount_image(written.clone());
            file.truncate(new_size as u64).expect("indirect truncate");
            assert_eq!(file.size.load(Ordering::Acquire), new_size as u64);
            assert_eq!(file.raw.read().block[EXT2_IND_BLOCK] != 0, root_kept);
            assert_eq!(fs.superblock.read().free_blocks_count, free);
            let image = device.durable_snapshot();
            assert_eq!(journal_start(&image), 0);
            assert_indirect_consistent(&fs, &file, &payload, &image);
            drop(file);
            drop(fs);
            drop(device);
            let (clean, fs, file) = mount_image(image.clone());
            assert_eq!(clean.operation.load(Ordering::Acquire), 0);
            assert_indirect_consistent(&fs, &file, &payload, &image);
            drop(file);
            drop(fs);
            drop(clean);
        }

        // Crashing while growing past the direct range: every crash image mounts,
        // holds a prefix of the payload, and a retry finishes the write.
        const TAIL: usize = EXT2_NDIR_BLOCKS * BLOCK_SIZE;
        for persist_previous in [false, true] {
            let mut fail_at = 1;
            loop {
                let (device, _fs, file) = mount_image(direct_only.clone());
                device.arm(fail_at, if persist_previous { fail_at - 1 } else { 0 });
                let _ = file.write_at(TAIL as u64, &payload[TAIL..]);
                let reached = device.failed.load(Ordering::Acquire);
                let crashed = device.durable_snapshot();
                reject_resigned_indirect_logs(&crashed, &mut sealed_kinds);
                drop(file);
                drop(_fs);
                drop(device);

                let (retry_device, retry_fs, retry_file) = mount_image(crashed);
                let replayed = retry_device.durable_snapshot();
                assert_eq!(journal_start(&replayed), 0);
                assert_indirect_consistent(&retry_fs, &retry_file, &payload, &replayed);
                assert_eq!(
                    retry_file.write_at(TAIL as u64, &payload[TAIL..]),
                    Ok(LEN - TAIL)
                );
                let finished = retry_device.durable_snapshot();
                assert_indirect_consistent(&retry_fs, &retry_file, &payload, &finished);
                assert_eq!(retry_file.size.load(Ordering::Acquire), LEN as u64);
                drop(retry_file);
                drop(retry_fs);
                drop(retry_device);
                if !reached {
                    break;
                }
                fail_at += stride;
                assert!(fail_at < 400, "the growing write never finished");
            }
            assert!(fail_at > 20, "the matrix must cross several transactions");
        }

        // Crashing while shrinking through the mapping block, past the root and into
        // the direct blocks. Replay of every new kind happens here.
        let target = 11 * BLOCK_SIZE + 5;
        let cleared_tail = target..12 * BLOCK_SIZE;
        let mut replayed_logs = 0;
        for persist_previous in [false, true] {
            let mut fail_at = 1;
            loop {
                let (device, _fs, file) = mount_image(written.clone());
                device.arm(fail_at, if persist_previous { fail_at - 1 } else { 0 });
                let _ = file.truncate(target as u64);
                let reached = device.failed.load(Ordering::Acquire);
                let crashed = device.durable_snapshot();
                reject_resigned_indirect_logs(&crashed, &mut sealed_kinds);
                drop(file);
                drop(_fs);
                drop(device);
                if journal_start(&crashed) != 0 {
                    replayed_logs += 1;
                }

                let (retry_device, retry_fs, retry_file) = mount_image(crashed);
                let replayed = retry_device.durable_snapshot();
                assert_eq!(journal_start(&replayed), 0);
                assert_indirect_consistent_except(
                    &retry_fs,
                    &retry_file,
                    &payload,
                    &replayed,
                    cleared_tail.clone(),
                );
                retry_file.truncate(target as u64).expect("truncate retry");
                let finished = retry_device.durable_snapshot();
                assert_indirect_consistent_except(
                    &retry_fs,
                    &retry_file,
                    &payload,
                    &finished,
                    cleared_tail.clone(),
                );
                assert_eq!(retry_file.size.load(Ordering::Acquire), target as u64);
                assert_eq!(retry_file.raw.read().block[EXT2_IND_BLOCK], 0);
                drop(retry_file);
                drop(retry_fs);
                drop(retry_device);
                if !reached {
                    break;
                }
                fail_at += stride;
                assert!(fail_at < 400, "the truncate never finished");
            }
            assert!(fail_at > 20, "the matrix must cross several transactions");
        }
        assert!(replayed_logs > 0, "no boundary left an active indirect log");

        // Recovery refuses transitions no writer produces.
        let (_device, fs, _file) = mount_image(empty.to_vec());
        let mut old = Ext2InodeRaw::default();
        old.mode = EXT2_S_IFREG | 0o644;
        old.links_count = 1;
        old.block[EXT2_IND_BLOCK] = 20;
        old.blocks_lo = 4;
        old.size_lo = (13 * BLOCK_SIZE) as u32;
        let intent = |kind: u8, file_block: u32, physical: u32| JournalCommitIntent {
            kind,
            metadata_count: 5,
            inode_number: FILE_INO,
            file_block,
            physical,
            preimage_hashes: [[0; 32]; JOURNAL_MAX_METADATA_BLOCKS],
            old_inode: old,
            new_ino: 0,
            parent_ino: 0,
            rename_dir_off: 0,
            rename_rec_len: 0,
            rename_old_name_len: 0,
            rename_old_name: [0; 255],
            namespace: NamespaceExtra::default(),
            tree_level: 0,
        };
        let mut valid = old;
        valid.blocks_lo = 2;
        valid.size_lo = (12 * BLOCK_SIZE) as u32;
        let free = ZERO_INTENT_KIND_INDIRECT_DATA_FREE;
        let allocate = ZERO_INTENT_KIND_INDIRECT_DATA_ALLOCATION;
        assert_eq!(
            fs.validate_intent_inode_transition(&intent(free, 12, 21), &valid),
            Ok(())
        );
        let mut wrong_count = valid;
        wrong_count.blocks_lo = 4;
        let mut size_above_block = valid;
        size_above_block.size_lo = (12 * BLOCK_SIZE + 1) as u32;
        let mut moved_root = valid;
        moved_root.block[EXT2_IND_BLOCK] = 22;
        let mut touched_direct = valid;
        touched_direct.block[0] = 23;
        for forged in [wrong_count, size_above_block, moved_root, touched_direct] {
            assert_eq!(
                fs.validate_intent_inode_transition(&intent(free, 12, 21), &forged),
                Err(FsError::NotSupported)
            );
        }
        let past_mapping = (EXT2_NDIR_BLOCKS + BLOCK_SIZE / 4) as u32;
        assert_eq!(
            fs.validate_intent_inode_transition(&intent(free, past_mapping, 21), &valid),
            Err(FsError::NotSupported)
        );
        let mut grew = old;
        grew.blocks_lo = 6;
        grew.size_lo = (13 * BLOCK_SIZE) as u32;
        assert_eq!(
            fs.validate_intent_inode_transition(&intent(allocate, 12, 21), &grew),
            Ok(())
        );
        let mut shrank = grew;
        shrank.size_lo = (12 * BLOCK_SIZE) as u32;
        assert_eq!(
            fs.validate_intent_inode_transition(&intent(allocate, 12, 21), &shrank),
            Err(FsError::NotSupported)
        );
        let mut no_root = old;
        no_root.block[EXT2_IND_BLOCK] = 0;
        let mut root_free_result = no_root;
        root_free_result.blocks_lo = 2;
        root_free_result.size_lo = (13 * BLOCK_SIZE) as u32;
        assert_eq!(
            fs.validate_intent_inode_transition(
                &intent(
                    ZERO_INTENT_KIND_INDIRECT_ROOT_FREE,
                    EXT2_IND_BLOCK as u32,
                    20
                ),
                &root_free_result
            ),
            Err(FsError::NotSupported),
            "a size past the direct range cannot survive losing the root"
        );
        drop(_file);
        drop(fs);
        drop(_device);
        if cfg!(test) {
            assert!(
                sealed_kinds.iter().all(|seen| *seen),
                "missing committed indirect-kind forgery coverage"
            );
        }
    }

    /// EXT2-MUT slice 1. `written` holds a three-block file.
    fn run_truncate_scenarios(empty: &[u8]) {
        const PAYLOAD_LEN: usize = 3 * BLOCK_SIZE - 72;
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(PAYLOAD_LEN)
            .expect("truncate payload");
        payload.extend((0..PAYLOAD_LEN).map(|index| (index % 251) as u8 + 1));
        let free_after_write = {
            let (device, fs, file) = mount_image(empty.to_vec());
            assert_eq!(file.write_at(0, &payload), Ok(PAYLOAD_LEN));
            let free = fs.superblock.read().free_blocks_count;
            let written = device.durable_snapshot();
            drop(file);
            drop(fs);
            drop(device);
            run_truncate_with(&written, &payload, free);
            free
        };
        assert!(free_after_write >= 1);
    }

    /// The whole-file invariant every crash must preserve: the mapped blocks are a
    /// prefix, each is allocated, the free counts match the bitmap, the size is
    /// covered, and the bytes that remain are the original bytes.
    fn assert_truncate_consistent(
        fs: &Arc<Ext2Fs>,
        file: &Arc<Ext2Inode>,
        payload: &[u8],
        image: &[u8],
    ) {
        let raw = *file.raw.read();
        let size = file.size.load(Ordering::Acquire) as usize;
        assert_eq!((raw.size_lo as usize), size);
        assert!(size <= payload.len());
        let mapped = raw.block[..EXT2_NDIR_BLOCKS]
            .iter()
            .filter(|block| **block != 0)
            .count();
        assert_eq!(raw.blocks_lo as usize, mapped * (BLOCK_SIZE / 512));
        assert!(raw.block[..mapped].iter().all(|block| *block != 0));
        assert!(mapped * BLOCK_SIZE >= size);
        let mut allocated = 0u32;
        for block in FIRST_FREE_BLOCK..FIRST_FREE_BLOCK + 8 {
            if bitmap_allocated(image, block) {
                allocated += 1;
                assert!(raw.block[..mapped].contains(&block), "leaked block {block}");
            }
        }
        assert_eq!(allocated as usize, mapped);
        assert_eq!(fs.superblock.read().free_blocks_count, 16 - mapped as u32);
        assert_eq!(
            fs.group_descs.read()[0].free_blocks_count,
            16 - mapped as u16
        );
        assert_eq!(disk_bytes(fs, file, 0, size), &payload[..size]);
    }

    /// File bytes read through the block mapping. The hosted harness has no page
    /// cache backend, so these tests read the disk; the boot probe on the production
    /// image covers the cache path.
    fn disk_bytes(fs: &Arc<Ext2Fs>, file: &Arc<Ext2Inode>, offset: usize, len: usize) -> Vec<u8> {
        let raw = *file.raw.read();
        let mut out = Vec::new();
        out.try_reserve_exact(len).expect("truncate readback");
        let mut block = Ext2MutationScratch::try_new(BLOCK_SIZE as u32).expect("readback block");
        for position in offset..offset + len {
            let mapped = fs
                .map_file_block(&raw, (position / BLOCK_SIZE) as u32)
                .expect("map file block");
            let Some(physical) = mapped else {
                out.push(0);
                continue;
            };
            fs.read_block(physical, block.block_mut())
                .expect("read file block");
            out.push(block.block()[position % BLOCK_SIZE]);
        }
        out
    }

    // lint-fallible-fn: INFALLIBLE-OK(boot self-test; OOM here is boot-fatal by policy)
    fn run_truncate_with(written: &[u8], payload: &[u8], free_after_write: u32) {
        assert_eq!(free_after_write, 13);

        // To zero: every block returns and a clean remount agrees.
        let (device, fs, file) = mount_image(written.to_vec());
        file.truncate(0).expect("truncate to zero");
        assert_eq!(file.size.load(Ordering::Acquire), 0);
        let image = device.durable_snapshot();
        assert_eq!(journal_start(&image), 0);
        assert_truncate_consistent(&fs, &file, payload, &image);
        assert_eq!(fs.superblock.read().free_blocks_count, 16);
        drop(file);
        drop(fs);
        drop(device);
        let (clean, fs, file) = mount_image(image);
        assert_eq!(clean.operation.load(Ordering::Acquire), 0);
        assert_eq!(file.size.load(Ordering::Acquire), 0);
        drop(file);
        drop(fs);
        drop(clean);

        // Inside a block: the tail is gone from disk, so growing back reads zeros
        // rather than the truncated bytes.
        const KEEP: usize = BLOCK_SIZE + 500;
        let (device, fs, file) = mount_image(written.to_vec());
        file.truncate(KEEP as u64).expect("truncate inside a block");
        let mut past_end = [0u8; 16];
        assert_eq!(file.read_at(KEEP as u64, &mut past_end), Ok(0));
        let shrunk = device.durable_snapshot();
        assert_truncate_consistent(&fs, &file, payload, &shrunk);
        let stale = disk_bytes(&fs, &file, KEEP, BLOCK_SIZE - 500);
        assert!(
            stale.iter().all(|byte| *byte == 0),
            "tail must be zero on disk"
        );
        file.truncate(2 * BLOCK_SIZE as u64).expect("grow back");
        let grown = disk_bytes(&fs, &file, KEEP, BLOCK_SIZE - 500);
        assert!(
            grown.iter().all(|byte| *byte == 0),
            "truncated bytes came back"
        );
        assert_eq!(
            disk_bytes(&fs, &file, KEEP - 16, 16),
            &payload[KEEP - 16..KEEP]
        );
        let image = device.durable_snapshot();
        drop(file);
        drop(fs);
        drop(device);
        let (_clean, fs, file) = mount_image(image);
        assert_eq!(file.size.load(Ordering::Acquire), 2 * BLOCK_SIZE as u64);
        let after_remount = disk_bytes(&fs, &file, KEEP, 64);
        assert!(after_remount.iter().all(|byte| *byte == 0));
        drop(file);
        drop(fs);
        drop(_clean);

        // A freed block is reusable, and the file holds only the new bytes.
        let (_device, fs, file) = mount_image(written.to_vec());
        file.truncate(0).expect("truncate before reuse");
        assert_eq!(file.write_at(0, b"reused"), Ok(6));
        assert_eq!(file.size.load(Ordering::Acquire), 6);
        assert_eq!(disk_bytes(&fs, &file, 0, 6), b"reused");
        drop(file);
        drop(fs);
        drop(_device);

        // Ordered tail zeroing has already changed visible data when a later
        // metadata read fails. The mount must stop serving stale cache bytes.
        for failing_home in [3u64, 6u64] {
            let (device, fs, file) = mount_image(written.to_vec());
            let physical = file.raw.read().block[1] as usize;
            device.arm_short_read(failing_home * (BLOCK_SIZE as u64 / 512));
            assert_eq!(file.truncate(KEEP as u64), Err(FsError::Io));
            let durable = device.durable_snapshot();
            assert!(
                durable[physical * BLOCK_SIZE + 500..(physical + 1) * BLOCK_SIZE]
                    .iter()
                    .all(|byte| *byte == 0)
            );
            assert!(
                fs.io_faulted.load(Ordering::Acquire),
                "tail changed on disk but failed truncate left the mount healthy"
            );
            assert_eq!(file.stat().err(), Some(FsError::Io));
        }

        // An attacker can recompute both the intent digest and preimage hashes.
        // Recovery must still refuse a fully sealed shrink of an append-only file.
        for (target, kind, count) in [
            (
                0,
                ZERO_INTENT_KIND_DIRECT_FREE,
                DIRECT_ALLOCATION_METADATA_BLOCKS,
            ),
            (payload.len() as u64 - 1, ZERO_INTENT_KIND_INODE_SHRINK, 1),
        ] {
            let commit = journal_logical_offset((count + 2) as u32);
            let mut active = None;
            for boundary in 1..24 {
                let (device, fs, file) = mount_image(written.to_vec());
                device.arm(boundary, 0);
                let _ = file.truncate(target);
                let image = device.durable_snapshot();
                if journal_start(&image) != 0
                    && read_be_u32(&image, commit).ok() == Some(JBD2_MAGIC)
                    && read_be_u32(&image, commit + 8).ok() == Some(journal_sequence(&image))
                    && image[commit + ZERO_INTENT_KIND_OFFSET] == kind
                {
                    active = Some(image);
                    break;
                }
                drop((file, fs, device));
            }
            let mut image = active.expect("committed truncate intent before checkpoint");
            // Even a payload that fails decoding must not be cleared if the
            // complete transaction is sealed; some homes may be checkpointed.
            let mut malformed = image.clone();
            write_be_u16(
                &mut malformed,
                commit + ZERO_INTENT_VERSION_OFFSET,
                u16::MAX,
            )
            .unwrap();
            resign_private_transaction(&mut malformed, count);
            let device = Arc::try_new(CrashBlockDevice::new(malformed.clone())).unwrap();
            assert!(Ext2Fs::mount(device.clone()).is_err());
            assert_eq!(device.operation.load(Ordering::Acquire), 0);
            assert_eq!(device.durable_snapshot(), malformed);
            let inode_offset = (FILE_INO as usize - 1) * size_of::<Ext2InodeRaw>();
            let inode_home = 5 * BLOCK_SIZE + inode_offset;
            let within_block = inode_offset % BLOCK_SIZE;
            let post = journal_logical_offset((count + 1) as u32) + within_block;
            for offset in [inode_home, post, commit + ZERO_INTENT_OLD_INODE_OFFSET] {
                let mut raw: Ext2InodeRaw = read_struct(&image, offset);
                raw.flags |= EXT2_APPEND_FL;
                copy_struct(&mut image, offset, &raw);
            }
            let preimage = Sha256::digest(&image[6 * BLOCK_SIZE..7 * BLOCK_SIZE]);
            let hash = commit + ZERO_INTENT_PREIMAGE_HASHES_OFFSET + (count - 1) * 32;
            image[hash..hash + 32].copy_from_slice(&preimage);
            resign_private_transaction(&mut image, count);
            let before = image.clone();
            let device = Arc::try_new(CrashBlockDevice::new(image)).expect("sealed shrink forgery");
            let dev: Arc<dyn BlockDevice> = device.clone();
            assert!(
                Ext2Fs::mount(dev).is_err(),
                "recovery accepted append-only truncation"
            );
            assert_eq!(device.operation.load(Ordering::Acquire), 0);
            assert_eq!(device.durable_snapshot(), before);
        }

        // A same-size call changes nothing but succeeds; refusals touch nothing.
        let (device, _fs, file) = mount_image(written.to_vec());
        file.truncate(payload.len() as u64)
            .expect("same-size truncate");
        assert_eq!(
            file.truncate(_fs.tree_block_limit() * BLOCK_SIZE as u64 + 1),
            Err(FsError::NotSupported)
        );
        device.arm(0, 0);
        file.raw.write().flags |= EXT2_APPEND_FL;
        assert_eq!(file.truncate(0), Err(FsError::PermDenied));
        file.raw.write().flags &= !EXT2_APPEND_FL;
        file.raw.write().flags |= EXT2_IMMUTABLE_FL;
        assert_eq!(file.truncate(0), Err(FsError::PermDenied));
        file.raw.write().flags &= !EXT2_IMMUTABLE_FL;
        file.raw.write().block[EXT2_DIND_BLOCK] = FIRST_FREE_BLOCK + 7;
        assert!(file.truncate(0).is_err());
        file.raw.write().block[EXT2_DIND_BLOCK] = 0;
        assert_eq!(device.operation.load(Ordering::Acquire), 0);
        drop(file);
        drop(_fs);
        drop(device);

        // Every write/flush boundary, with and without the previous write reaching
        // media: the remount is consistent and a retry finishes the truncate.
        for persist_previous in [false, true] {
            let mut fail_at = 1;
            loop {
                let (device, _fs, file) = mount_image(written.to_vec());
                let persist = if persist_previous { fail_at - 1 } else { 0 };
                device.arm(fail_at, persist);
                let result = file.truncate(0);
                let reached = device.failed.load(Ordering::Acquire);
                let crashed = device.durable_snapshot();
                drop(file);
                drop(_fs);
                drop(device);

                let (retry_device, retry_fs, retry_file) = mount_image(crashed);
                let replayed = retry_device.durable_snapshot();
                assert_eq!(journal_start(&replayed), 0);
                assert_truncate_consistent(&retry_fs, &retry_file, payload, &replayed);
                retry_file.truncate(0).expect("truncate retry after crash");
                let finished = retry_device.durable_snapshot();
                assert_truncate_consistent(&retry_fs, &retry_file, payload, &finished);
                assert_eq!(retry_file.size.load(Ordering::Acquire), 0);
                assert_eq!(retry_fs.superblock.read().free_blocks_count, 16);
                drop(retry_file);
                drop(retry_fs);
                drop(retry_device);

                if !reached {
                    assert_eq!(result, Ok(()));
                    break;
                }
                fail_at += 1;
                assert!(
                    fail_at < 200,
                    "truncate never finished under the crash matrix"
                );
            }
            assert!(
                fail_at > 20,
                "the crash matrix must reach several transactions"
            );
        }

        // A crash after the commit of the first free, before its checkpoint, leaves
        // an active log. Mount must replay the new kind rather than reject it.
        let mut found_active_log = false;
        for fail_at in 1..200 {
            let (device, _fs, file) = mount_image(written.to_vec());
            device.arm(fail_at, 0);
            let _ = file.truncate(0);
            let crashed = device.durable_snapshot();
            drop(file);
            drop(_fs);
            drop(device);
            if journal_start(&crashed) != 0 {
                found_active_log = true;
                let (_device, fs, file) = mount_image(crashed);
                let replayed = _device.durable_snapshot();
                assert_eq!(journal_start(&replayed), 0);
                assert_truncate_consistent(&fs, &file, payload, &replayed);
                break;
            }
        }
        assert!(found_active_log, "no boundary left an active truncate log");
    }
}

#[cfg(test)]
mod hosted_journal_tests {
    #[test]
    fn rf_ci_mount_metadata_retry_is_bounded_and_fail_closed() {
        let mut transient_calls = 0;
        let mut buffer = [0u8; 8];
        let result = super::read_mount_metadata_with_retry(
            |target| {
                transient_calls += 1;
                if transient_calls == 1 {
                    Err(block::BlockError::Io)
                } else if transient_calls == 2 {
                    Err(block::BlockError::NoMem)
                } else {
                    target.fill(0xA5);
                    Ok(target.len())
                }
            },
            &mut buffer,
        );
        assert_eq!(result, Ok(()));
        assert_eq!(transient_calls, 3);
        assert!(buffer.iter().all(|&byte| byte == 0xA5));

        let mut persistent_calls = 0;
        assert_eq!(
            super::read_mount_metadata_with_retry(
                |_| {
                    persistent_calls += 1;
                    Err(block::BlockError::Busy)
                },
                &mut buffer,
            ),
            Err(super::FsError::Io)
        );
        assert_eq!(persistent_calls, 3);

        let mut permanent_calls = 0;
        assert_eq!(
            super::read_mount_metadata_with_retry(
                |_| {
                    permanent_calls += 1;
                    Err(block::BlockError::Invalid)
                },
                &mut buffer,
            ),
            Err(super::FsError::Io)
        );
        assert_eq!(permanent_calls, 1);

        let mut short_calls = 0;
        assert_eq!(
            super::read_mount_metadata_with_retry(
                |target| {
                    short_calls += 1;
                    Ok(target.len() - 1)
                },
                &mut buffer,
            ),
            Err(super::FsError::Io)
        );
        assert_eq!(short_calls, 1);
    }

    #[test]
    fn ordered_data_crash_boundaries() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        // Hosted filtering may run this test in isolation, before any sibling
        // publishes the kernel's whole-heap admission budgets.  Keep the crash
        // oracle independent of test order so allocation failure cannot mask a
        // journal invariant failure.
        mm::publish_heap_budgets();
        super::run_ext2_journal_transaction_self_test();
    }

    #[test]
    fn namespace_create_rename_and_orphan_crash_boundaries() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        super::run_ext2_create_self_test();
    }

    #[test]
    fn sparse_gap_plan_is_budget_bounded_without_cap_allocation() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut traversal =
            super::SparseGapTraversalScratch::try_new(4096).expect("RF180-35 traversal scratch");
        assert_eq!(
            traversal.branches.capacity(),
            0,
            "direct/single-indirect writes must not allocate the double-indirect cap"
        );
        traversal
            .prepare_branches(3)
            .expect("RF180-35 exact branch allocation");
        assert!(traversal.branches.capacity() >= 3);
        assert!(traversal.branches.capacity() < super::MAX_SPARSE_GAP_MAPPING_NODES);
        traversal
            .prepare_branches(0)
            .expect("RF180-35 branch backing release");
        assert_eq!(traversal.branches.capacity(), 0);
        drop(traversal);

        let maximum = super::SparseGapCounts {
            mapping_nodes: super::MAX_SPARSE_GAP_MAPPING_NODES,
            branch_nodes: super::MAX_SPARSE_GAP_MAPPING_NODES,
            data_targets: super::MAX_SPARSE_GAP_DATA_BLOCKS,
            boundary_targets: 2,
        };
        assert!(super::sparse_gap_plan_charge_bytes(maximum).is_ok());
        assert!(matches!(
            super::sparse_gap_plan_charge_bytes(super::SparseGapCounts {
                mapping_nodes: maximum.mapping_nodes,
                branch_nodes: maximum.branch_nodes,
                data_targets: maximum.data_targets + 1,
                boundary_targets: maximum.boundary_targets,
            }),
            Err(crate::types::FsError::NoMem)
        ));
        let maximum_live = super::sparse_gap_max_live_charge_bytes(65_536)
            .expect("maximum sparse-gap live charge");
        assert_eq!(
            mm::HeapClass::FilesystemIo.limit_bytes() - maximum_live,
            8_128
        );

        let target = super::SparseGapTarget {
            physical: 23,
            start: 0,
            end: 4096,
        };
        let mut first = super::SparseGapTranscript::new(4096, 0, 8192);
        first.mapping_node(17, Some(3));
        first.data_target(4, target);
        let expected = first.finish();
        let mut identical = super::SparseGapTranscript::new(4096, 0, 8192);
        identical.mapping_node(17, Some(3));
        identical.data_target(4, target);
        assert_eq!(identical.finish(), expected);
        let mut substituted = super::SparseGapTranscript::new(4096, 0, 8192);
        substituted.mapping_node(17, Some(3));
        substituted.data_target(
            4,
            super::SparseGapTarget {
                physical: 29,
                ..target
            },
        );
        assert_ne!(substituted.finish(), expected);
        let mut relocated = super::SparseGapTranscript::new(4096, 0, 8192);
        relocated.mapping_node(17, Some(3));
        relocated.data_target(5, target);
        assert_ne!(relocated.finish(), expected);

        let boundaries = [
            Some(super::SparseGapTarget {
                physical: 7,
                start: 123,
                end: 4096,
            }),
            Some(super::SparseGapTarget {
                physical: 11,
                start: 0,
                end: 65_535,
            }),
        ];
        assert_eq!(
            super::sparse_gap_target_bounds(&boundaries, 7, 65_536),
            (123, 4096)
        );
        assert_eq!(
            super::sparse_gap_target_bounds(&boundaries, 11, 65_536),
            (0, 65_535)
        );
        assert_eq!(
            super::sparse_gap_target_bounds(&boundaries, 19, 65_536),
            (0, 65_536)
        );

        let mut boundary_counts = super::SparseGapCounts::default();
        boundary_counts
            .account_data_target(boundaries[0].expect("first boundary"), 65_536)
            .expect("first partial boundary");
        boundary_counts
            .account_data_target(boundaries[1].expect("second boundary"), 65_536)
            .expect("second partial boundary");
        assert_eq!(boundary_counts.boundary_targets, 2);
        assert_eq!(
            boundary_counts.account_data_target(
                super::SparseGapTarget {
                    physical: 13,
                    start: 1,
                    end: 2,
                },
                65_536,
            ),
            Err(crate::types::FsError::Invalid)
        );
    }
}

/// File type in mode field
pub const EXT2_S_IFMT: u16 = 0xF000;
pub const EXT2_S_IFREG: u16 = 0x8000;
pub const EXT2_S_IFDIR: u16 = 0x4000;
pub const EXT2_S_IFLNK: u16 = 0xA000;

/// Directory entry file types
pub const EXT2_FT_REG_FILE: u8 = 1;
pub const EXT2_FT_DIR: u8 = 2;
pub const EXT2_FT_CHRDEV: u8 = 3;
pub const EXT2_FT_BLKDEV: u8 = 4;
pub const EXT2_FT_FIFO: u8 = 5;
pub const EXT2_FT_SOCK: u8 = 6;
pub const EXT2_FT_SYMLINK: u8 = 7;

/// Inode flags
pub const EXT2_IMMUTABLE_FL: u32 = 0x00000010;
pub const EXT2_APPEND_FL: u32 = 0x00000020;
const EXT2_INDEX_FL: u32 = 0x0000_1000;
const EXT2_COMPR_FL: u32 = 0x0000_0004;
const EXT3_JOURNAL_DATA_FL: u32 = 0x0000_4000;
const EXT4_HUGE_FILE_FL: u32 = 0x0004_0000;
const EXT4_EXTENTS_FL: u32 = 0x0008_0000;
const EXT4_INLINE_DATA_FL: u32 = 0x1000_0000;
const EXT2_UNSUPPORTED_WRITE_LAYOUT_FL: u32 =
    EXT2_COMPR_FL | EXT3_JOURNAL_DATA_FL | EXT4_INLINE_DATA_FL;

// ============================================================================
// Safe On-Disk Data Access Helpers
// ============================================================================

/// Read a little-endian u32 from a byte buffer at the given index.
///
/// Ext2 on-disk structures store multi-byte integers in little-endian format.
/// This function avoids creating an unaligned `&[u32]` view over a `Vec<u8>`
/// buffer, which would be undefined behavior in Rust (Vec<u8> only guarantees
/// 1-byte alignment).
///
/// # Arguments
///
/// * `buf` - The byte buffer to read from
/// * `index` - The u32 index (not byte offset) within the buffer
///
/// # Returns
///
/// * `Ok(u32)` - The value at the given index
/// * `Err(FsError::Invalid)` - Index out of bounds or overflow
///
/// # R96-1 Fix
///
/// This replaces unsafe `slice::from_raw_parts(buf.as_ptr() as *const u32, ...)`
/// patterns that created UB from unaligned access.
#[inline]
fn read_u32_le(buf: &[u8], index: usize) -> Result<u32, FsError> {
    let offset = index
        .checked_mul(core::mem::size_of::<u32>())
        .ok_or(FsError::Invalid)?;
    let end = offset
        .checked_add(core::mem::size_of::<u32>())
        .ok_or(FsError::Invalid)?;
    let bytes = buf.get(offset..end).ok_or(FsError::Invalid)?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

#[inline]
fn read_be_u16(buf: &[u8], offset: usize) -> Result<u16, FsError> {
    let bytes = buf
        .get(offset..offset.checked_add(2).ok_or(FsError::Invalid)?)
        .ok_or(FsError::Invalid)?;
    Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
}

#[inline]
fn read_be_u32(buf: &[u8], offset: usize) -> Result<u32, FsError> {
    let bytes = buf
        .get(offset..offset.checked_add(4).ok_or(FsError::Invalid)?)
        .ok_or(FsError::Invalid)?;
    Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

#[inline]
fn write_be_u16(buf: &mut [u8], offset: usize, value: u16) -> Result<(), FsError> {
    let end = offset.checked_add(2).ok_or(FsError::Invalid)?;
    buf.get_mut(offset..end)
        .ok_or(FsError::Invalid)?
        .copy_from_slice(&value.to_be_bytes());
    Ok(())
}

#[inline]
fn write_be_u32(buf: &mut [u8], offset: usize, value: u32) -> Result<(), FsError> {
    let end = offset.checked_add(4).ok_or(FsError::Invalid)?;
    buf.get_mut(offset..end)
        .ok_or(FsError::Invalid)?
        .copy_from_slice(&value.to_be_bytes());
    Ok(())
}

/// Fallible lossy UTF-8 conversion for ext2 directory names.
/// Capacity is reserved before any push, so malformed ext2 names return
/// `NoSpace` on OOM instead of reaching an infallible String growth path.
fn fallible_lossy_name(bytes: &[u8]) -> Result<String, FsError> {
    if let Ok(valid) = core::str::from_utf8(bytes) {
        let mut out = String::new();
        out.try_reserve_exact(valid.len())
            .map_err(|_| FsError::NoMem)?;
        out.push_str(valid);
        return Ok(out);
    }

    let worst_case = bytes.len().checked_mul(3).ok_or(FsError::Invalid)?;
    let mut out = String::new();
    out.try_reserve_exact(worst_case)
        .map_err(|_| FsError::NoMem)?;
    let mut rest = bytes;
    while !rest.is_empty() {
        match core::str::from_utf8(rest) {
            Ok(valid) => {
                out.push_str(valid);
                break;
            }
            Err(err) => {
                let valid_len = err.valid_up_to();
                if valid_len != 0 {
                    // SAFETY: Utf8Error guarantees the prefix through valid_up_to
                    // is valid UTF-8.
                    out.push_str(unsafe { core::str::from_utf8_unchecked(&rest[..valid_len]) });
                }
                out.push('\u{FFFD}');
                let invalid_len = err
                    .error_len()
                    .unwrap_or_else(|| rest.len().saturating_sub(valid_len));
                rest = &rest[valid_len + invalid_len..];
            }
        }
    }
    Ok(out)
}

// ============================================================================
// On-disk structures
// ============================================================================

/// Ext2 superblock (on-disk format)
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Ext2Superblock {
    pub inodes_count: u32,
    pub blocks_count: u32,
    pub r_blocks_count: u32,
    pub free_blocks_count: u32,
    pub free_inodes_count: u32,
    pub first_data_block: u32,
    pub log_block_size: u32,
    pub log_frag_size: i32,
    pub blocks_per_group: u32,
    pub frags_per_group: u32,
    pub inodes_per_group: u32,
    pub mtime: u32,
    pub wtime: u32,
    pub mnt_count: u16,
    pub max_mnt_count: i16,
    pub magic: u16,
    pub state: u16,
    pub errors: u16,
    pub minor_rev_level: u16,
    pub lastcheck: u32,
    pub checkinterval: u32,
    pub creator_os: u32,
    pub rev_level: u32,
    pub def_resuid: u16,
    pub def_resgid: u16,
    // Rev 1 fields
    pub first_ino: u32,
    pub inode_size: u16,
    pub block_group_nr: u16,
    pub feature_compat: u32,
    pub feature_incompat: u32,
    pub feature_ro_compat: u32,
    pub uuid: [u8; 16],
    pub volume_name: [u8; 16],
    pub last_mounted: [u8; 64],
    pub algo_bitmap: u32,
    pub prealloc_blocks: u8,
    pub prealloc_dir_blocks: u8,
    pub reserved_gdt_blocks: u16,
    pub journal_uuid: [u8; 16],
    pub journal_inum: u32,
    pub journal_dev: u32,
    pub last_orphan: u32,
    // Padding to 1024 bytes
    _padding: [u8; 788],
}

const _: () = assert!(size_of::<Ext2Superblock>() == 1024);

impl Ext2Superblock {
    #[inline]
    pub fn has_extents(&self) -> bool {
        (self.feature_incompat & EXT4_FEATURE_INCOMPAT_EXTENTS) != 0
    }

    #[inline]
    pub fn has_64bit(&self) -> bool {
        (self.feature_incompat & EXT4_FEATURE_INCOMPAT_64BIT) != 0
    }

    #[inline]
    pub fn has_flex_bg(&self) -> bool {
        (self.feature_incompat & EXT4_FEATURE_INCOMPAT_FLEX_BG) != 0
    }

    /// `s_blocks_count_hi` at superblock byte offset 336 (`_padding[100..104]`).
    #[inline]
    pub fn blocks_count_hi(&self) -> u32 {
        u32::from_le_bytes([
            self._padding[100],
            self._padding[101],
            self._padding[102],
            self._padding[103],
        ])
    }

    /// `s_r_blocks_count_hi` at superblock byte offset 340 (`_padding[104..108]`).
    #[inline]
    pub fn r_blocks_count_hi(&self) -> u32 {
        u32::from_le_bytes([
            self._padding[104],
            self._padding[105],
            self._padding[106],
            self._padding[107],
        ])
    }

    /// `s_free_blocks_count_hi` at superblock byte offset 344 (`_padding[108..112]`).
    #[inline]
    pub fn free_blocks_count_hi(&self) -> u32 {
        u32::from_le_bytes([
            self._padding[108],
            self._padding[109],
            self._padding[110],
            self._padding[111],
        ])
    }

    /// `s_min_extra_isize` at superblock byte offset 348 (`_padding[112..114]`).
    #[inline]
    pub fn min_extra_isize(&self) -> u16 {
        u16::from_le_bytes([self._padding[112], self._padding[113]])
    }

    /// `s_want_extra_isize` at superblock byte offset 350 (`_padding[114..116]`).
    #[inline]
    pub fn want_extra_isize(&self) -> u16 {
        u16::from_le_bytes([self._padding[114], self._padding[115]])
    }

    /// On-disk block group descriptor stride (`s_desc_size` at byte offset 254,
    /// `_padding[18..20]`) when `EXT4_FEATURE_INCOMPAT_64BIT` is enabled, or
    /// 32 bytes for classic ext2/ext3.
    #[inline]
    pub fn desc_size(&self) -> Result<usize, FsError> {
        if !self.has_64bit() {
            return Ok(size_of::<Ext2GroupDesc>());
        }
        let raw = u16::from_le_bytes([self._padding[18], self._padding[19]]);
        match raw {
            0 | 32 => Ok(32),
            64 => Ok(64),
            _ => Err(FsError::NotSupported),
        }
    }
}

/// Block group descriptor (on-disk format)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ext2GroupDesc {
    pub block_bitmap: u32,
    pub inode_bitmap: u32,
    pub inode_table: u32,
    pub free_blocks_count: u16,
    pub free_inodes_count: u16,
    pub used_dirs_count: u16,
    pub pad: u16,
    pub reserved: [u8; 12],
}

/// Ext2 inode (on-disk format)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ext2InodeRaw {
    pub mode: u16,
    pub uid: u16,
    pub size_lo: u32,
    pub atime: u32,
    pub ctime: u32,
    pub mtime: u32,
    pub dtime: u32,
    pub gid: u16,
    pub links_count: u16,
    pub blocks_lo: u32,
    pub flags: u32,
    pub osd1: u32,
    pub block: [u32; 15],
    pub generation: u32,
    pub file_acl: u32,
    pub size_high_or_dir_acl: u32,
    pub faddr: u32,
    pub osd2: [u8; 12],
}

impl Ext2InodeRaw {
    /// Non-Linux legacy images have only their common low 16-bit ownership
    /// decoded. Their OS-specific tail is never reinterpreted as Linux metadata.
    fn owner_ids(&self, creator_os: u32) -> (u32, u32) {
        let (mut uid, mut gid) = (u32::from(self.uid), u32::from(self.gid));
        if creator_os == EXT2_OS_LINUX {
            uid |= u32::from(u16::from_le_bytes([self.osd2[4], self.osd2[5]])) << 16;
            gid |= u32::from(u16::from_le_bytes([self.osd2[6], self.osd2[7]])) << 16;
        }
        (uid, gid)
    }

    fn set_owner_ids(&mut self, creator_os: u32, uid: u32, gid: u32) -> Result<(), FsError> {
        if creator_os != EXT2_OS_LINUX {
            return Err(FsError::NotSupported);
        }
        self.uid = uid as u16;
        self.gid = gid as u16;
        self.osd2[4..6].copy_from_slice(&((uid >> 16) as u16).to_le_bytes());
        self.osd2[6..8].copy_from_slice(&((gid >> 16) as u16).to_le_bytes());
        Ok(())
    }
}

/// Directory entry header (on-disk format)
#[repr(C, packed)]
#[derive(Clone, Copy, Debug)]
pub struct Ext2DirEntryHead {
    pub inode: u32,
    pub rec_len: u16,
    pub name_len: u8,
    pub file_type: u8,
}

#[derive(Clone, Copy)]
struct GroupDescWriteTarget {
    block: u32,
    offset: usize,
}

/// 4 KiB page backing used by the post-mount write-through metadata cache and
/// bounded buffered-writeback cache. On bare-metal it draws directly from the
/// physical frame buddy allocator (zero 1 MiB kernel-heap pressure); under
/// hosted unit tests it uses a fallibly reserved 4 KiB buffer.
struct Ext2PageFrame {
    #[cfg(not(any(test, feature = "host_harness")))]
    frame: mm::PhysFrame,
    #[cfg(any(test, feature = "host_harness"))]
    buf: Vec<u8>,
}

impl Ext2PageFrame {
    fn try_new() -> Result<Self, FsError> {
        #[cfg(not(any(test, feature = "host_harness")))]
        {
            let frame = buddy_allocator::alloc_physical_pages(1).ok_or(FsError::NoMem)?;
            let ptr = (frame.start_address().as_u64() + PHYSICAL_MEMORY_OFFSET) as *mut u8;
            // SAFETY: freshly allocated exclusive 4 KiB physical frame mapped
            // in the kernel direct-map window.
            unsafe {
                core::ptr::write_bytes(ptr, 0, PAGE_SIZE);
            }
            Ok(Self { frame })
        }
        #[cfg(any(test, feature = "host_harness"))]
        {
            let mut buf = Vec::new();
            buf.try_reserve_exact(PAGE_SIZE)
                .map_err(|_| FsError::NoMem)?;
            // lint-fallible: PREALLOCATED(exact try_reserve_exact on previous line)
            buf.resize(PAGE_SIZE, 0u8);
            Ok(Self { buf })
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        #[cfg(not(any(test, feature = "host_harness")))]
        {
            let ptr = (self.frame.start_address().as_u64() + PHYSICAL_MEMORY_OFFSET) as *const u8;
            // SAFETY: exclusive ownership of this 4 KiB physical frame.
            unsafe { core::slice::from_raw_parts(ptr, PAGE_SIZE) }
        }
        #[cfg(any(test, feature = "host_harness"))]
        {
            &self.buf
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        #[cfg(not(any(test, feature = "host_harness")))]
        {
            let ptr = (self.frame.start_address().as_u64() + PHYSICAL_MEMORY_OFFSET) as *mut u8;
            // SAFETY: exclusive mutable ownership of this 4 KiB physical frame.
            unsafe { core::slice::from_raw_parts_mut(ptr, PAGE_SIZE) }
        }
        #[cfg(any(test, feature = "host_harness"))]
        {
            &mut self.buf
        }
    }
}

#[cfg(not(any(test, feature = "host_harness")))]
impl Drop for Ext2PageFrame {
    fn drop(&mut self) {
        buddy_allocator::free_physical_pages(self.frame, 1);
    }
}

const META_CACHE_SETS: usize = 16;
const META_CACHE_WAYS: usize = 2;
const META_CACHE_SLOTS: usize = META_CACHE_SETS * META_CACHE_WAYS;

struct MetaCacheSlot {
    valid: bool,
    block_no: u32,
    frame: Option<Ext2PageFrame>,
}

impl MetaCacheSlot {
    const fn empty() -> Self {
        Self {
            valid: false,
            block_no: 0,
            frame: None,
        }
    }
}

/// Bounded 32-slot (16-set x 2-way) write-through metadata read cache.
///
/// Activated strictly after `Ext2Fs::mount()` completes on 4 KiB devices that
/// advertise `supports_coalesced_write()`. Every physical write updates cached
/// slots in place (never evicting hot metadata for data/journal traffic) and
/// any I/O error invalidates the entire cache fail-closed.
struct MetadataBlockCache {
    slots: [MetaCacheSlot; META_CACHE_SLOTS],
    next_way: [u8; META_CACHE_SETS],
}

impl MetadataBlockCache {
    const fn new() -> Self {
        Self {
            slots: [const { MetaCacheSlot::empty() }; META_CACHE_SLOTS],
            next_way: [0; META_CACHE_SETS],
        }
    }

    fn lookup(&self, block_no: u32, out: &mut [u8]) -> bool {
        if out.len() < PAGE_SIZE {
            return false;
        }
        let set = (block_no as usize) & (META_CACHE_SETS - 1);
        let base = set * META_CACHE_WAYS;
        for way in 0..META_CACHE_WAYS {
            let slot = &self.slots[base + way];
            if slot.valid && slot.block_no == block_no {
                if let Some(frame) = slot.frame.as_ref() {
                    out[..PAGE_SIZE].copy_from_slice(frame.as_slice());
                    return true;
                }
            }
        }
        false
    }

    fn store(&mut self, block_no: u32, data: &[u8]) {
        if data.len() < PAGE_SIZE {
            return;
        }
        let set = (block_no as usize) & (META_CACHE_SETS - 1);
        let base = set * META_CACHE_WAYS;
        let mut target_way = None;
        for way in 0..META_CACHE_WAYS {
            let slot = &self.slots[base + way];
            if slot.valid && slot.block_no == block_no {
                target_way = Some(way);
                break;
            }
            if !slot.valid && target_way.is_none() {
                target_way = Some(way);
            }
        }
        let way = match target_way {
            Some(way) => way,
            None => {
                let w = (self.next_way[set] as usize) & (META_CACHE_WAYS - 1);
                self.next_way[set] = self.next_way[set].wrapping_add(1);
                w
            }
        };
        let slot = &mut self.slots[base + way];
        if slot.frame.is_none() {
            match Ext2PageFrame::try_new() {
                Ok(frame) => slot.frame = Some(frame),
                Err(_) => return,
            }
        }
        if let Some(frame) = slot.frame.as_mut() {
            frame.as_mut_slice().copy_from_slice(&data[..PAGE_SIZE]);
            slot.block_no = block_no;
            slot.valid = true;
        }
    }

    fn update_if_present(&mut self, block_no: u32, data: &[u8]) {
        if data.len() < PAGE_SIZE {
            return;
        }
        let set = (block_no as usize) & (META_CACHE_SETS - 1);
        let base = set * META_CACHE_WAYS;
        for way in 0..META_CACHE_WAYS {
            let slot = &mut self.slots[base + way];
            if slot.valid && slot.block_no == block_no {
                if let Some(frame) = slot.frame.as_mut() {
                    frame.as_mut_slice().copy_from_slice(&data[..PAGE_SIZE]);
                } else {
                    slot.valid = false;
                }
                return;
            }
        }
    }

    fn invalidate_all(&mut self) {
        for slot in &mut self.slots {
            slot.valid = false;
        }
    }
}

/// Minimum cap on buffered dirty 4 KiB pages across a mounted `Ext2Fs` (512 KiB,
/// active on <=256 MiB machines). On larger RAM machines N3.1c scales the live
/// cap proportionally with `runtime_page_cache_max_pages() / 4` up to
/// `MAX_DIRTY_PAGES_PER_FS_MAX` (4 MiB) so dirty writeback pressure tracks RAM.
const MAX_DIRTY_PAGES_PER_FS: usize = 128;
/// Upper ceiling on buffered dirty 4 KiB pages across a mounted `Ext2Fs` (4 MiB).
const MAX_DIRTY_PAGES_PER_FS_MAX: usize = 1024;
/// Hard cap on simultaneously pinned dirty inodes per `Ext2Fs`.
const MAX_DIRTY_INODES_PER_FS: usize = 32;

struct Ext2DirtyPage {
    block_index: u32,
    frame: Ext2PageFrame,
    /// `true` while this buffered page is accounted in `mm::page_cache`'s
    /// external dirty counter (because it is not currently marked dirty in
    /// `PAGE_CACHE`). Cleared automatically if promoted into `PAGE_CACHE` or on drop.
    counted_external: bool,
}

impl Drop for Ext2DirtyPage {
    fn drop(&mut self) {
        if self.counted_external {
            mm::page_cache::sub_external_dirty_pages(1);
        }
    }
}

/// Per-inode POSIX buffered-write state flushed via ordered-data JBD2 on
/// `fsync()`/`sync()`, dirty-pressure writeback, or direct synchronous writes.
struct Ext2DirtyState {
    /// Sorted by `block_index` ascending. Each entry holds the complete
    /// authoritative 4 KiB block contents for `block_index`.
    pages: Vec<Ext2DirtyPage>,
    /// Logical file size covering buffered writes when `size_dirty` is true.
    logical_size: u64,
    size_dirty: bool,
    /// Pending POSIX `mtime`/`ctime` (always equal per JBD2 recovery grammar)
    /// when `ts_dirty` is true.
    ts: u32,
    ts_dirty: bool,
}

impl Ext2DirtyState {
    const fn new() -> Self {
        Self {
            pages: Vec::new(),
            logical_size: 0,
            size_dirty: false,
            ts: 0,
            ts_dirty: false,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.pages.is_empty() && !self.size_dirty && !self.ts_dirty
    }

    #[inline]
    fn find_page(&self, block_index: u32) -> Option<&Ext2DirtyPage> {
        self.pages
            .binary_search_by_key(&block_index, |p| p.block_index)
            .ok()
            .map(|idx| &self.pages[idx])
    }
}

/// Contiguous physical-page-backed staging buffer for JBD2 journal metadata.
/// Uses zero bytes of the 1 MiB kernel heap on bare-metal (keeping boot
/// unledgered heap footprint well below the D1-RES budget) and falls back to a
/// fallibly reserved `Vec<u8>` under hosted unit tests.
struct Ext2BlockBuf {
    #[cfg(not(any(test, feature = "host_harness")))]
    frame: Option<mm::PhysFrame>,
    #[cfg(not(any(test, feature = "host_harness")))]
    pages: usize,
    #[cfg(not(any(test, feature = "host_harness")))]
    len: usize,
    #[cfg(any(test, feature = "host_harness"))]
    buf: Vec<u8>,
}

impl Ext2BlockBuf {
    const fn empty() -> Self {
        Self {
            #[cfg(not(any(test, feature = "host_harness")))]
            frame: None,
            #[cfg(not(any(test, feature = "host_harness")))]
            pages: 0,
            #[cfg(not(any(test, feature = "host_harness")))]
            len: 0,
            #[cfg(any(test, feature = "host_harness"))]
            buf: Vec::new(),
        }
    }

    fn try_new_zeroed(len: usize) -> Result<Self, FsError> {
        if len == 0 {
            return Ok(Self::empty());
        }
        #[cfg(not(any(test, feature = "host_harness")))]
        {
            let pages = len.div_ceil(PAGE_SIZE);
            let frame = buddy_allocator::alloc_physical_pages(pages).ok_or(FsError::NoMem)?;
            let ptr = (frame.start_address().as_u64() + PHYSICAL_MEMORY_OFFSET) as *mut u8;
            // SAFETY: freshly allocated exclusive contiguous `pages * PAGE_SIZE`
            // physical buffer mapped in the kernel direct-map window (`len <= pages * PAGE_SIZE`).
            unsafe {
                core::ptr::write_bytes(ptr, 0, len);
            }
            Ok(Self {
                frame: Some(frame),
                pages,
                len,
            })
        }
        #[cfg(any(test, feature = "host_harness"))]
        {
            let mut buf = Vec::new();
            buf.try_reserve_exact(len).map_err(|_| FsError::NoMem)?;
            // lint-fallible: PREALLOCATED(exact try_reserve_exact on previous line)
            buf.resize(len, 0u8);
            Ok(Self { buf })
        }
    }

    #[inline]
    fn len(&self) -> usize {
        #[cfg(not(any(test, feature = "host_harness")))]
        {
            self.len
        }
        #[cfg(any(test, feature = "host_harness"))]
        {
            self.buf.len()
        }
    }
}

impl core::ops::Deref for Ext2BlockBuf {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        #[cfg(not(any(test, feature = "host_harness")))]
        {
            match self.frame {
                Some(frame) if self.len > 0 => {
                    let ptr =
                        (frame.start_address().as_u64() + PHYSICAL_MEMORY_OFFSET) as *const u8;
                    // SAFETY: exclusive ownership of `self.len` bytes in `frame..frame+pages`.
                    unsafe { core::slice::from_raw_parts(ptr, self.len) }
                }
                _ => &[],
            }
        }
        #[cfg(any(test, feature = "host_harness"))]
        {
            &self.buf
        }
    }
}

impl core::ops::DerefMut for Ext2BlockBuf {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        #[cfg(not(any(test, feature = "host_harness")))]
        {
            match self.frame {
                Some(frame) if self.len > 0 => {
                    let ptr = (frame.start_address().as_u64() + PHYSICAL_MEMORY_OFFSET) as *mut u8;
                    // SAFETY: exclusive mutable ownership of `self.len` bytes in `frame..frame+pages`.
                    unsafe { core::slice::from_raw_parts_mut(ptr, self.len) }
                }
                _ => &mut [],
            }
        }
        #[cfg(any(test, feature = "host_harness"))]
        {
            &mut self.buf
        }
    }
}

#[cfg(not(any(test, feature = "host_harness")))]
impl Drop for Ext2BlockBuf {
    fn drop(&mut self) {
        if let Some(frame) = self.frame.take() {
            buddy_allocator::free_physical_pages(frame, self.pages);
        }
    }
}

/// Maximum unique dirty metadata home blocks buffered across an uncheckpointed
/// delayed-checkpoint JBD2 epoch before forcing a batch checkpoint.
const PENDING_CHECKPOINT_MAX_BLOCKS: usize = 48;
/// Maximum sequential committed transactions held in a single uncheckpointed
/// JBD2 epoch before forcing a batch checkpoint.
const PENDING_CHECKPOINT_MAX_TXS: usize = 64;

struct DirtyInodeEntry {
    inode: Arc<Ext2Inode>,
    /// Set atomically under `dirty_inodes` while `unlink_namespace` is
    /// committing `UNLINK_FREE`, preventing `flush_all_dirty_inodes()` from
    /// cloning a concurrent snapshot of the about-to-be-freed inode.
    claiming_unlink: bool,
}

struct PendingCheckpointEntry {
    home: u32,
    frame: Option<Ext2PageFrame>,
}

impl PendingCheckpointEntry {
    const fn empty() -> Self {
        Self {
            home: 0,
            frame: None,
        }
    }
}

/// Leaf-locked buffer of committed-but-uncheckpointed metadata post-images for
/// the active JBD2 epoch on 4 KiB coalescing devices.
///
/// Entries are backed by physical frames (`Ext2PageFrame`, 0 bytes of kernel
/// heap on bare-metal) and NEVER evicted until `checkpoint_pending_journal()`
/// writes all dirty homes to disk and completes `flush_device()`.
struct PendingCheckpointBuffer {
    entries: [PendingCheckpointEntry; PENDING_CHECKPOINT_MAX_BLOCKS],
    len: usize,
}

impl PendingCheckpointBuffer {
    const fn new() -> Self {
        Self {
            entries: [const { PendingCheckpointEntry::empty() }; PENDING_CHECKPOINT_MAX_BLOCKS],
            len: 0,
        }
    }

    fn lookup(&self, block_no: u32, out: &mut [u8]) -> bool {
        if out.len() < PAGE_SIZE {
            return false;
        }
        for entry in &self.entries[..self.len] {
            if entry.home == block_no {
                if let Some(frame) = entry.frame.as_ref() {
                    out[..PAGE_SIZE].copy_from_slice(frame.as_slice());
                    return true;
                }
            }
        }
        false
    }

    fn can_accept(&self, homes: &[u32]) -> bool {
        let mut new_count = 0usize;
        for &home in homes {
            let exists = self.entries[..self.len].iter().any(|e| e.home == home);
            if !exists {
                new_count += 1;
            }
        }
        self.len + new_count <= PENDING_CHECKPOINT_MAX_BLOCKS
    }

    /// Pre-allocate any physical frames required to absorb `homes` so recording
    /// post-images after commit Flush #2 is infallible.
    fn prepare_slots(&mut self, homes: &[u32]) -> Result<(), FsError> {
        let mut next_slot = self.len;
        for &home in homes {
            if self.entries[..self.len].iter().any(|e| e.home == home) {
                continue;
            }
            if next_slot >= PENDING_CHECKPOINT_MAX_BLOCKS {
                return Err(FsError::Busy);
            }
            if self.entries[next_slot].frame.is_none() {
                self.entries[next_slot].frame = Some(Ext2PageFrame::try_new()?);
            }
            next_slot += 1;
        }
        Ok(())
    }

    /// Record a committed post-image into a previously prepared slot (infallible).
    fn record_committed(&mut self, home: u32, data: &[u8]) {
        debug_assert!(data.len() >= PAGE_SIZE);
        for entry in &mut self.entries[..self.len] {
            if entry.home == home {
                if let Some(frame) = entry.frame.as_mut() {
                    frame.as_mut_slice().copy_from_slice(&data[..PAGE_SIZE]);
                }
                return;
            }
        }
        debug_assert!(self.len < PENDING_CHECKPOINT_MAX_BLOCKS);
        let entry = &mut self.entries[self.len];
        entry.home = home;
        if let Some(frame) = entry.frame.as_mut() {
            frame.as_mut_slice().copy_from_slice(&data[..PAGE_SIZE]);
        }
        self.len += 1;
    }

    fn clear(&mut self) {
        self.len = 0;
    }
}

struct Ext2Journal {
    /// Logical journal block -> physical filesystem block.
    blocks: Vec<u32>,
    /// Indirect blocks that make the journal inode's logical mapping possible.
    /// They are journal-owned metadata too and must never be allocated as file
    /// data or accepted as replay homes, even if a corrupt bitmap marks them
    /// free.
    mapping_blocks: Vec<u32>,
    /// Sorted union of data and mapping blocks for bounded binary membership
    /// checks and group-local reserved-bit validation.
    owned_blocks: Vec<u32>,
    max_len: u32,
    first: u32,
    next_sequence: u32,
    start: u32,
    /// Next free logical block in the current uncheckpointed epoch
    /// (`first` when idle, advances sequentially up to `max_len`).
    tail_logical: u32,
    /// Number of committed-but-uncheckpointed transactions in the current epoch.
    pending_txs: usize,
    uuid: [u8; 16],
    feature_incompat: u32,
    /// Cached logical block 0 (JBD2 superblock) so `write_journal_state`
    /// updates `sequence`/`start` in memory instead of re-reading block 0
    /// twice per transaction.
    superblock_image: Ext2BlockBuf,
    /// Pre-allocated staging buffer for `[s_start | descriptor | metadata_0..k]`
    /// (`JOURNAL_MAX_METADATA_BLOCKS + 2` blocks) so Pass 1 builds each metadata
    /// image once and coalesced pre-commit writes submit J[0..2+k] in one I/O.
    tx_images: Ext2BlockBuf,
    /// Pre-allocated staging buffer for coalescing contiguous home-block
    /// checkpoint runs on devices with `supports_coalesced_write()`.
    checkpoint_buf: Ext2BlockBuf,
}

impl Ext2Journal {
    /// Empty ownership context for a plain, explicitly read-only ext2 image.
    /// Virtual reads fall through to physical blocks and no blocks are reserved
    /// as journal-owned, while the same complete ownership graph is still built.
    fn plain_image() -> Self {
        Self {
            blocks: Vec::new(),
            mapping_blocks: Vec::new(),
            owned_blocks: Vec::new(),
            max_len: 0,
            first: 0,
            next_sequence: 0,
            start: 0,
            tail_logical: 0,
            pending_txs: 0,
            uuid: [0; 16],
            feature_incompat: 0,
            superblock_image: Ext2BlockBuf::empty(),
            tx_images: Ext2BlockBuf::empty(),
            checkpoint_buf: Ext2BlockBuf::empty(),
        }
    }

    #[inline]
    fn physical(&self, logical: u32) -> Result<u32, FsError> {
        if logical >= self.max_len {
            return Err(FsError::Invalid);
        }
        self.blocks
            .get(logical as usize)
            .copied()
            .ok_or(FsError::Invalid)
    }

    #[inline]
    fn advance(&self, logical: u32, count: u32) -> Result<u32, FsError> {
        if logical < self.first || logical >= self.max_len || self.first >= self.max_len {
            return Err(FsError::Invalid);
        }
        let span = self.max_len - self.first;
        let relative = logical - self.first;
        let advanced = relative.checked_add(count % span).ok_or(FsError::Invalid)? % span;
        self.first.checked_add(advanced).ok_or(FsError::Invalid)
    }

    #[inline]
    fn contains_physical(&self, block: u32) -> bool {
        self.owned_blocks.binary_search(&block).is_ok()
    }
}

struct JournalRecoveryScratch {
    control: Ext2MutationScratch,
    data: Ext2MutationScratch,
}

impl JournalRecoveryScratch {
    fn try_new(block_size: u32) -> Result<Self, FsError> {
        Ok(Self {
            control: Ext2MutationScratch::try_new(block_size)?,
            data: Ext2MutationScratch::try_new(block_size)?,
        })
    }
}

#[derive(Clone, Copy)]
struct JournalOverlayEntry {
    home: u32,
    log: u32,
    flags: u16,
    order: u32,
    image_offset: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecoveryHomeKind {
    Superblock,
    GroupDescriptors,
    BlockBitmap(usize),
    /// Inode-allocation bitmap.  Distinct from `BlockBitmap` (which `recovery_home_kind`
    /// already recognizes): the FileCreate grammar journals the inode bitmap (inode
    /// allocation), not the block bitmap.
    InodeBitmap(usize),
    InodeTable(usize),
}

struct JournalRecoveryPlan {
    next_sequence: u32,
    overlay: mm::AdmittedVec<JournalOverlayEntry>,
    /// Immutable, block-sized post-images indexed by `image_offset`.
    /// Backed by physical frames on bare-metal so multi-transaction recovery
    /// imposes zero heap pressure on the kernel heap admission budget.
    post_images: Ext2BlockBuf,
    intent: Option<JournalCommitIntent>,
}

#[derive(Clone, Copy)]
struct JournalCommitIntent {
    kind: u8,
    metadata_count: u8,
    inode_number: u32,
    file_block: u32,
    physical: u32,
    preimage_hashes: [[u8; 32]; JOURNAL_MAX_METADATA_BLOCKS],
    old_inode: Ext2InodeRaw,
    /// FileCreate only: the newly allocated inode number and the parent
    /// directory inode number.  Zero for INODE_UPDATE / DIRECT_ALLOCATION, whose
    /// trailing payload region stays zero so their on-disk format is unchanged.
    new_ino: u32,
    parent_ino: u32,
    /// FileRename only: the dirent offset, rec_len, and old name needed to
    /// reverse the in-place name rewrite.  `rename_old_name_len` is 0 for the
    /// other kinds; the trailing payload region for those kinds stays zero.
    rename_dir_off: u32,
    rename_rec_len: u16,
    rename_old_name_len: u8,
    rename_old_name: [u8; 255],
    namespace: NamespaceExtra,
    tree_level: u8,
}

struct OwnershipWork {
    owners: Vec<u32>,
    mapping_bytes: usize,
    inode_count: u32,
    bitmap_bytes: usize,
    inode_table_bytes: usize,
}

impl OwnershipWork {
    fn try_new() -> Result<Self, FsError> {
        let mut owners = Vec::new();
        owners.try_reserve_exact(1024).map_err(|_| FsError::NoMem)?;
        Ok(Self {
            owners,
            mapping_bytes: 0,
            inode_count: 0,
            bitmap_bytes: 0,
            inode_table_bytes: 0,
        })
    }

    fn push_owner(&mut self, physical: u32) -> Result<(), FsError> {
        if self.owners.len() >= MAX_OWNERSHIP_REFERENCES {
            return Err(FsError::NotSupported);
        }
        if self.owners.len() == self.owners.capacity() {
            self.owners.try_reserve(1).map_err(|_| FsError::NoMem)?;
        }
        self.owners.push(physical);
        Ok(())
    }

    fn account_mapping_block(&mut self, block_size: usize) -> Result<(), FsError> {
        self.mapping_bytes = self
            .mapping_bytes
            .checked_add(block_size)
            .filter(|bytes| *bytes <= MAX_OWNERSHIP_MAPPING_BYTES)
            .ok_or(FsError::NotSupported)?;
        Ok(())
    }

    fn account_bitmap(&mut self, bytes: usize) -> Result<(), FsError> {
        self.bitmap_bytes = self
            .bitmap_bytes
            .checked_add(bytes)
            .filter(|total| *total <= MAX_OWNERSHIP_BITMAP_BYTES)
            .ok_or(FsError::NotSupported)?;
        Ok(())
    }

    fn account_inode_table(&mut self, bytes: usize) -> Result<(), FsError> {
        self.inode_table_bytes = self
            .inode_table_bytes
            .checked_add(bytes)
            .filter(|total| *total <= MAX_OWNERSHIP_INODE_TABLE_BYTES)
            .ok_or(FsError::NotSupported)?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SparseGapTarget {
    physical: u32,
    start: u32,
    end: u32,
}

const _: () = assert!(size_of::<SparseGapTarget>() == 12);

#[derive(Clone, Copy, Default, Eq, PartialEq)]
struct SparseGapCounts {
    mapping_nodes: usize,
    branch_nodes: usize,
    data_targets: usize,
    boundary_targets: usize,
}

impl SparseGapCounts {
    #[inline]
    fn account_mapping_node(&mut self, branch: Option<u16>) -> Result<(), FsError> {
        if self.mapping_nodes >= MAX_SPARSE_GAP_MAPPING_NODES {
            return Err(FsError::NoMem);
        }
        self.mapping_nodes += 1;
        if branch.is_some() {
            self.branch_nodes = self.branch_nodes.checked_add(1).ok_or(FsError::NoMem)?;
        }
        Ok(())
    }

    #[inline]
    fn account_data_target(
        &mut self,
        target: SparseGapTarget,
        block_size: u32,
    ) -> Result<(), FsError> {
        if self.data_targets >= MAX_SPARSE_GAP_DATA_BLOCKS {
            return Err(FsError::NoMem);
        }
        self.data_targets += 1;
        if target.start != 0 || target.end != block_size {
            if self.boundary_targets >= 2 {
                return Err(FsError::Invalid);
            }
            self.boundary_targets += 1;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct SparseGapBranch {
    index: u32,
    physical: u32,
}

const _: () = assert!(size_of::<SparseGapBranch>() == 8);

fn checked_heap_charge_sum(left: usize, right: usize) -> Result<usize, FsError> {
    left.checked_add(right).ok_or(FsError::NoMem)
}

fn sparse_gap_backing_charge_bytes(
    mapping_capacity: usize,
    target_capacity: usize,
    branch_capacity: usize,
) -> Result<usize, FsError> {
    let nodes = mm::vec_charge_bytes::<u32>(mapping_capacity).map_err(|_| FsError::NoMem)?;
    let targets = mm::vec_charge_bytes::<u32>(target_capacity).map_err(|_| FsError::NoMem)?;
    let branches = mm::vec_charge_bytes::<u16>(branch_capacity).map_err(|_| FsError::NoMem)?;
    checked_heap_charge_sum(checked_heap_charge_sum(nodes, targets)?, branches)
}

fn sparse_gap_plan_charge_bytes(counts: SparseGapCounts) -> Result<usize, FsError> {
    if counts.branch_nodes > counts.mapping_nodes || counts.boundary_targets > 2 {
        return Err(FsError::Invalid);
    }
    if counts.mapping_nodes > MAX_SPARSE_GAP_MAPPING_NODES
        || counts.data_targets > MAX_SPARSE_GAP_DATA_BLOCKS
    {
        return Err(FsError::NoMem);
    }
    sparse_gap_backing_charge_bytes(
        counts.mapping_nodes,
        counts.data_targets,
        counts.branch_nodes,
    )
}

fn sparse_gap_max_live_charge_bytes(block_size: u32) -> Result<usize, FsError> {
    let block_size = Ext2MutationScratch::validated_block_size(block_size)?;
    let block = mm::vec_charge_bytes::<u8>(block_size).map_err(|_| FsError::NoMem)?;
    let validation_branches = mm::vec_charge_bytes::<SparseGapBranch>(MAX_SPARSE_GAP_MAPPING_NODES)
        .map_err(|_| FsError::NoMem)?;
    let validation = checked_heap_charge_sum(
        block.checked_mul(2).ok_or(FsError::NoMem)?,
        validation_branches,
    )?;
    let collection = checked_heap_charge_sum(
        block,
        sparse_gap_plan_charge_bytes(SparseGapCounts {
            mapping_nodes: MAX_SPARSE_GAP_MAPPING_NODES,
            branch_nodes: MAX_SPARSE_GAP_MAPPING_NODES,
            data_targets: MAX_SPARSE_GAP_DATA_BLOCKS,
            boundary_targets: 2,
        })?,
    )?;
    Ok(validation.max(collection))
}

/// Traversal-only storage.  The bitmap backing is admitted at construction;
/// double-indirect branch backing is admitted and allocated only after the
/// validated root block reveals the exact number of present branches.  The
/// backing fields are dropped before the reservation.
struct SparseGapTraversalScratch {
    bitmap: Ext2MutationScratch,
    branches: Vec<SparseGapBranch>,
    reservation: HeapReservation,
}

impl SparseGapTraversalScratch {
    fn try_new(block_size: u32) -> Result<Self, FsError> {
        let block_size_usize = Ext2MutationScratch::validated_block_size(block_size)?;
        let block_charge =
            mm::vec_charge_bytes::<u8>(block_size_usize).map_err(|_| FsError::NoMem)?;
        // Declare the reservation first so every subsequently allocated local
        // is destroyed before rollback on an error return.
        let mut reservation = mm::try_reserve_heap(HeapClass::FilesystemIo, block_charge)
            .map_err(|_| FsError::NoMem)?;
        let bitmap = Ext2MutationScratch::try_new(block_size).map_err(|_| FsError::NoMem)?;
        let actual_blocks =
            mm::vec_charge_bytes::<u8>(bitmap.capacity()).map_err(|_| FsError::NoMem)?;
        reservation
            .resize(actual_blocks)
            .map_err(|_| FsError::NoMem)?;
        Ok(Self {
            bitmap,
            branches: Vec::new(),
            reservation,
        })
    }

    /// Reserve the worst allocator footprint before requesting
    /// backing, but request only the exact number of live double-indirect
    /// branches.  Eagerly allocating all 4,096 entries made a direct-block
    /// write request a contiguous 32 KiB allocation and panicked late in the
    /// runtime suite despite correct aggregate admission.
    fn prepare_branches(&mut self, count: usize) -> Result<(), FsError> {
        if count > MAX_SPARSE_GAP_MAPPING_NODES {
            return Err(FsError::NoMem);
        }

        self.branches.clear();
        let bitmap_charge =
            mm::vec_charge_bytes::<u8>(self.bitmap.capacity()).map_err(|_| FsError::NoMem)?;
        if count == 0 {
            // A scratch object is currently single-use, but make reuse exact:
            // release any old branch backing before releasing its admission.
            self.branches = Vec::new();
            self.reservation
                .resize(bitmap_charge)
                .map_err(|_| FsError::NoMem)?;
            return Ok(());
        }

        let maximum_branch_charge =
            mm::vec_charge_bytes::<SparseGapBranch>(MAX_SPARSE_GAP_MAPPING_NODES)
                .map_err(|_| FsError::NoMem)?;
        let maximum_charge = checked_heap_charge_sum(bitmap_charge, maximum_branch_charge)?;
        self.reservation
            .resize(maximum_charge)
            .map_err(|_| FsError::NoMem)?;

        self.branches
            .try_reserve_exact(count)
            .map_err(|_| FsError::NoMem)?;
        if self.branches.capacity() > MAX_SPARSE_GAP_MAPPING_NODES {
            return Err(FsError::NoMem);
        }
        let actual_branch_charge =
            mm::vec_charge_bytes::<SparseGapBranch>(self.branches.capacity())
                .map_err(|_| FsError::NoMem)?;
        let actual_charge = checked_heap_charge_sum(bitmap_charge, actual_branch_charge)?;
        if actual_charge > maximum_charge {
            return Err(FsError::NoMem);
        }
        self.reservation
            .resize(actual_charge)
            .map_err(|_| FsError::NoMem)
    }
}

struct SparseGapPlan {
    targets: Vec<u32>,
    boundaries: [Option<SparseGapTarget>; 2],
    _reservation: HeapReservation,
}

#[inline]
fn sparse_gap_target_bounds(
    boundaries: &[Option<SparseGapTarget>; 2],
    physical: u32,
    block_size: u32,
) -> (usize, usize) {
    boundaries
        .iter()
        .flatten()
        .find(|boundary| boundary.physical == physical)
        .map_or((0, block_size as usize), |boundary| {
            (boundary.start as usize, boundary.end as usize)
        })
}

trait SparseGapVisitor {
    fn mapping_node(&mut self, physical: u32, branch: Option<u16>) -> Result<(), FsError>;
    fn data_target(&mut self, file_block: u32, target: SparseGapTarget) -> Result<(), FsError>;
}

/// Allocation-free, domain-separated commitment to one ordered sparse-gap
/// traversal.  The transcript binds physical IDs, logical file positions,
/// partial-block bounds, and double-indirect branch identity.  Comparing the
/// two pass digests prevents a mutable or faulty block device from replacing a
/// validated pointer tree with a same-shape tree before persistence begins.
struct SparseGapTranscript {
    hasher: Sha256,
}

impl SparseGapTranscript {
    fn new(block_size: u32, gap_start: u64, gap_end: u64) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(SPARSE_GAP_TRANSCRIPT_DOMAIN);
        hasher.update(&block_size.to_le_bytes());
        hasher.update(&gap_start.to_le_bytes());
        hasher.update(&gap_end.to_le_bytes());
        Self { hasher }
    }

    fn mapping_node(&mut self, physical: u32, branch: Option<u16>) {
        self.hasher.update(&[b'M']);
        self.hasher.update(&physical.to_le_bytes());
        match branch {
            Some(branch) => {
                self.hasher.update(&[1]);
                self.hasher.update(&branch.to_le_bytes());
            }
            None => {
                self.hasher.update(&[0]);
                self.hasher.update(&0u16.to_le_bytes());
            }
        }
    }

    fn data_target(&mut self, file_block: u32, target: SparseGapTarget) {
        self.hasher.update(&[b'D']);
        self.hasher.update(&file_block.to_le_bytes());
        self.hasher.update(&target.physical.to_le_bytes());
        self.hasher.update(&target.start.to_le_bytes());
        self.hasher.update(&target.end.to_le_bytes());
    }

    fn finish(self) -> [u8; 32] {
        self.hasher.finalize()
    }
}

struct SparseGapCountVisitor {
    counts: SparseGapCounts,
    block_size: u32,
    transcript: SparseGapTranscript,
}

impl SparseGapVisitor for SparseGapCountVisitor {
    fn mapping_node(&mut self, physical: u32, branch: Option<u16>) -> Result<(), FsError> {
        self.counts.account_mapping_node(branch)?;
        self.transcript.mapping_node(physical, branch);
        Ok(())
    }

    fn data_target(&mut self, file_block: u32, target: SparseGapTarget) -> Result<(), FsError> {
        self.counts.account_data_target(target, self.block_size)?;
        self.transcript.data_target(file_block, target);
        Ok(())
    }
}

struct SparseGapCollectVisitor<'a> {
    mapping_nodes: &'a mut Vec<u32>,
    branch_indices: &'a mut Vec<u16>,
    targets: &'a mut Vec<u32>,
    boundaries: &'a mut [Option<SparseGapTarget>; 2],
    block_size: u32,
    expected: SparseGapCounts,
    transcript: SparseGapTranscript,
}

impl SparseGapVisitor for SparseGapCollectVisitor<'_> {
    // lint-fallible-fn: PREALLOCATED(mapping_nodes/branch_indices reserved to self.expected.* in the plan phase; len bound-checked before each push)
    fn mapping_node(&mut self, physical: u32, branch: Option<u16>) -> Result<(), FsError> {
        if self.mapping_nodes.len() >= self.expected.mapping_nodes {
            return Err(FsError::Invalid);
        }
        self.mapping_nodes.push(physical);
        if let Some(branch) = branch {
            if self.branch_indices.len() >= self.expected.branch_nodes {
                return Err(FsError::Invalid);
            }
            self.branch_indices.push(branch);
        }
        self.transcript.mapping_node(physical, branch);
        Ok(())
    }

    // lint-fallible-fn: PREALLOCATED(targets reserved to self.expected.data_targets in the plan phase; len bound-checked before push)
    fn data_target(&mut self, file_block: u32, target: SparseGapTarget) -> Result<(), FsError> {
        if self.targets.len() >= self.expected.data_targets {
            return Err(FsError::Invalid);
        }
        self.targets.push(target.physical);
        if target.start != 0 || target.end != self.block_size {
            let slot = self
                .boundaries
                .iter_mut()
                .find(|boundary| boundary.is_none())
                .ok_or(FsError::Invalid)?;
            *slot = Some(target);
        }
        self.transcript.data_target(file_block, target);
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct DirectAllocationPlan {
    inode_number: u32,
    file_block: u32,
    phys_block: u32,
    bitmap_block: u32,
    bitmap_byte: usize,
    bitmap_mask: u8,
    group: usize,
    group_desc_target: GroupDescWriteTarget,
    old_group_desc: Ext2GroupDesc,
    new_group_desc: Ext2GroupDesc,
    old_super_free_blocks: u32,
    new_super_free_blocks: u32,
    inode_target: InodeWriteTarget,
    old_inode: Ext2InodeRaw,
    new_inode: Ext2InodeRaw,
}
// Runtime plans cross several nested calls on a 32 KiB task stack. Keep
// counter edits compact; a full superblock copy here consumes that budget.
const _: () = assert!(size_of::<DirectAllocationPlan>() <= 512);

/// Role of one metadata home within a FileCreate transaction.  The fixed
/// commit-time ordering is: bitmap, group descriptor, superblock, then the
/// inode-table home(s), then the parent directory data block.  When the new
/// and parent inodes share one inode-table block the two inode edits coalesce
/// into a single home, dropping the count from 6 to 5.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FileCreateHomeRole {
    Bitmap,
    GroupDesc,
    Superblock,
    NewInode,
    ParentInode,
    /// New-inode and parent-inode edits applied to the same inode-table block.
    CoalescedInode,
    DirData,
}

/// Transactional file-creation plan.  All metadata homes — inode bitmap, group
/// descriptor, superblock, the new inode's table block, the parent inode's
/// table block (or one coalesced block), and the parent directory data block —
/// commit in a single JBD2 transaction or none do.  See `Ext2Fs::create` for
/// the pre-flight gates (all-zero new-inode slot, clean dir tail, distinct
/// homes, journal capacity) that make the recovery preimage reversal exact.
#[derive(Clone, Copy)]
struct FileCreatePlan {
    new_ino: u32,
    parent_ino: u32,
    group: usize,
    // inode bitmap home
    bitmap_block: u32,
    bitmap_byte: usize,
    bitmap_mask: u8,
    // group descriptor home
    group_desc_target: GroupDescWriteTarget,
    old_group_desc: Ext2GroupDesc,
    new_group_desc: Ext2GroupDesc,
    // superblock home
    old_superblock: Ext2Superblock,
    new_superblock: Ext2Superblock,
    // new-inode table home (also carries the parent edit when `coalesced`)
    new_inode_target: InodeWriteTarget,
    new_inode_raw: Ext2InodeRaw,
    // parent-inode table home (unused when `coalesced`)
    parent_inode_target: InodeWriteTarget,
    old_parent_inode: Ext2InodeRaw,
    new_parent_inode: Ext2InodeRaw,
    coalesced: bool,
    // parent directory data-block home: carve the new dirent from the last
    // entry's rec_len tail.
    dir_block: u32,
    /// Offset of the former-last dirent whose rec_len is shrunk; its rec_len
    /// field lives at `dir_last_off + offset_of!(Ext2DirEntryHead, rec_len)`.
    dir_last_off: usize,
    dir_old_rec_len: u16,
    dir_minimal_rec_len: u16,
    dir_new_off: usize,
    dir_new_rec_len: u16,
    dir_name_len: u8,
    /// New dirent name bytes (exactly `dir_name_len` are meaningful).
    dir_name: [u8; 255],
}

/// Map a FileCreate home index to its role, independent of the plan struct so
/// recovery (which has only the intent, not the plan) shares the exact same
/// ordering as commit-time.  Coalescing collapses the new/parent inode homes
/// into one (count 5); otherwise they are distinct (count 6).
fn file_create_role(coalesced: bool, index: usize) -> Option<FileCreateHomeRole> {
    match (coalesced, index) {
        (false, 0) | (true, 0) => Some(FileCreateHomeRole::Bitmap),
        (false, 1) | (true, 1) => Some(FileCreateHomeRole::GroupDesc),
        (false, 2) | (true, 2) => Some(FileCreateHomeRole::Superblock),
        (false, 3) => Some(FileCreateHomeRole::NewInode),
        (true, 3) => Some(FileCreateHomeRole::CoalescedInode),
        (false, 4) => Some(FileCreateHomeRole::ParentInode),
        (false, 5) | (true, 4) => Some(FileCreateHomeRole::DirData),
        _ => None,
    }
}

impl FileCreatePlan {
    #[inline]
    fn home_count(&self) -> usize {
        if self.coalesced {
            5
        } else {
            6
        }
    }

    /// Map a commit-time home index to its role.  The ordering is fixed so the
    /// descriptor tags, preimage hashes, and recovery overlay all agree.
    #[inline]
    fn home_role_at(&self, index: usize) -> Result<FileCreateHomeRole, FsError> {
        file_create_role(self.coalesced, index).ok_or(FsError::Invalid)
    }
}

/// Transactional same-directory rename plan for a regular file (renameat2
/// RENAME_NOREPLACE).  The source dirent's name is rewritten in place (the
/// dest name must fit in the source entry's rec_len), and the parent
/// directory's mtime/ctime is bumped.  The inode itself is unchanged (nlink
/// stays 1, no inode-table write for the moved file).  Two metadata homes:
/// the parent directory data block and the parent inode's table block.
#[derive(Clone, Copy)]
struct RenamePlan {
    logical: Option<u32>,
    parent_ino: u32,
    parent_target: InodeWriteTarget,
    old_parent_inode: Ext2InodeRaw,
    new_parent_inode: Ext2InodeRaw,
    dir_block: u32,
    /// Offset of the dirent being renamed within `dir_block`.
    dir_off: usize,
    /// The entry's rec_len (unchanged by the in-place rewrite).
    rec_len: u16,
    old_name_len: u8,
    old_name: [u8; 255],
    new_name_len: u8,
    new_name: [u8; 255],
}

/// EXT2-MUT: one data block entering or leaving the single-indirect mapping block.
/// `block` carries the same bitmap, count and inode edits as a direct allocation.
#[derive(Clone, Copy)]
struct IndirectDataPlan<'a> {
    block: &'a DirectAllocationPlan,
    mapping_block: u32,
    pointer_offset: usize,
}

/// Atomic ext4 extent-tree JBD2 metadata commit plan (1..=6 distinct homes,
/// with the inode table block always placed at `index == metadata_count - 1`).
#[derive(Clone, Copy)]
pub(super) struct ExtentJournalPlan<'a> {
    pub(super) inode_number: u32,
    pub(super) old_inode: Ext2InodeRaw,
    pub(super) metadata_count: usize,
    pub(super) homes: [u32; JOURNAL_MAX_METADATA_BLOCKS],
    pub(super) post_images: &'a [u8],
    pub(super) pre_images: &'a [u8],
    pub(super) alloc_or_free_phys: u32,
    pub(super) is_free: bool,
    pub(super) mapping_delta: i8,
}

#[derive(Clone, Copy)]
enum JournalMetadataPlan<'a> {
    Tree(&'a TreePlan<'a>),
    Namespace(&'a NamespacePlan),
    Extent(&'a ExtentJournalPlan<'a>),
    DirectAllocation(&'a DirectAllocationPlan),
    InodeUpdate {
        inode_number: u32,
        inode_target: InodeWriteTarget,
        old_inode: Ext2InodeRaw,
        new_inode: Ext2InodeRaw,
    },
    FileCreate(&'a FileCreatePlan),
    Rename(&'a RenamePlan),
    /// EXT2-MUT: the exact inverse of `DirectAllocation`. `phys_block` is the
    /// block being freed and `new_inode` no longer references it.
    DirectFree(&'a DirectAllocationPlan),
    /// EXT2-MUT: one inode home, lowering the size with no block change.
    InodeShrink {
        inode_number: u32,
        inode_target: InodeWriteTarget,
        old_inode: Ext2InodeRaw,
        new_inode: Ext2InodeRaw,
    },
    /// N4: one inode home, mutating mode perm bits / uid / gid / timestamps
    /// without altering file type, size, link count, flags, or block mappings.
    InodeSetAttr {
        inode_number: u32,
        inode_target: InodeWriteTarget,
        old_inode: Ext2InodeRaw,
        new_inode: Ext2InodeRaw,
    },
    /// EXT2-MUT: same homes and edits as `DirectAllocation`, on pointer 12.
    IndirectRootAllocation(&'a DirectAllocationPlan),
    /// EXT2-MUT: same homes and edits as `DirectFree`, on pointer 12.
    IndirectRootFree(&'a DirectAllocationPlan),
    IndirectData {
        plan: &'a IndirectDataPlan<'a>,
        freeing: bool,
    },
}

impl JournalMetadataPlan<'_> {
    #[inline]
    fn metadata_blocks(self) -> usize {
        match self {
            Self::Tree(plan) => plan.metadata_blocks(),
            Self::Namespace(plan) => usize::from(plan.intent.metadata_count),
            Self::Extent(plan) => plan.metadata_count,
            Self::DirectAllocation(_)
            | Self::DirectFree(_)
            | Self::IndirectRootAllocation(_)
            | Self::IndirectRootFree(_) => DIRECT_ALLOCATION_METADATA_BLOCKS,
            Self::IndirectData { .. } => INDIRECT_DATA_METADATA_BLOCKS,
            Self::InodeUpdate { .. } | Self::InodeShrink { .. } | Self::InodeSetAttr { .. } => 1,
            Self::FileCreate(plan) => plan.home_count(),
            Self::Rename(_) => 2,
        }
    }
}

/// Ordered data may become durable before its inode transaction. Until the
/// corresponding cache/size publication completes, every early return must
/// stop I/O rather than serve cache bytes that disagree with the device.
struct Ext2DataPublication<'a> {
    faulted: &'a AtomicBool,
    pending: bool,
}

impl Drop for Ext2DataPublication<'_> {
    fn drop(&mut self) {
        if self.pending {
            self.faulted.store(true, Ordering::Release);
        }
    }
}

#[derive(Clone, Copy)]
struct JournalTxFailure {
    error: FsError,
    committed: bool,
    poison: bool,
}

// ============================================================================
// Ext2 Filesystem
// ============================================================================

/// Centralized sector-size validation.
///
/// Returns the device sector size as `u64` after verifying:
/// - Non-zero (prevents division-by-zero in `read_super`, `read_block`, etc.)
/// - Power-of-two (hardware sector sizes are always powers of two)
///
/// This replaces ad-hoc inline checks that were present only in `read_bgdt`
/// while `read_super`, `read_block`, `write_block`, and `write_superblock`
/// divided by sector_size without any validation.
#[inline]
fn validated_sector_size(dev: &dyn BlockDevice) -> Result<u64, FsError> {
    let sector_size = dev.sector_size() as u64;
    if sector_size == 0 || sector_size > 65536 || !sector_size.is_power_of_two() {
        return Err(FsError::Invalid);
    }
    Ok(sector_size)
}

/// per-filesystem canonical object cache.
///
/// The cache holds only `Weak` references, so inode lifetimes remain driven by
/// VFS users. A separate miss mutex serializes load/construct/publish without
/// holding the cache lock across disk I/O. Growth is allocation-fallible and
/// stale entries are compacted in place before publication.
struct WeakArcCache<T> {
    entries: RwLock<mm::fallible_map::FallibleOrderedMap<u32, Weak<T>>>,
    miss: Mutex<()>,
}

impl<T> WeakArcCache<T> {
    fn new() -> Self {
        Self {
            entries: RwLock::new(mm::fallible_map::FallibleOrderedMap::new()),
            miss: Mutex::new(()),
        }
    }

    #[inline]
    fn get(&self, key: u32) -> Option<Arc<T>> {
        self.entries
            .read()
            .get(&key)
            .and_then(|weak| weak.upgrade())
    }

    fn get_or_try_insert_with<F>(&self, key: u32, loader: F) -> Result<Arc<T>, FsError>
    where
        F: FnOnce() -> Result<Arc<T>, FsError>,
    {
        if let Some(existing) = self.get(key) {
            return Ok(existing);
        }

        let _miss = self.miss.lock();
        if let Some(existing) = self.get(key) {
            return Ok(existing);
        }

        {
            let mut entries = self.entries.write();
            entries.retain(|_, weak| weak.strong_count() != 0);
        }

        // No cache guard spans the loader: ext2 inode reads acquire filesystem
        // metadata/device locks below the serialized miss lane.
        let candidate = loader()?;

        let mut entries = self.entries.write();
        if let Some(existing) = entries.get(&key).and_then(|weak| weak.upgrade()) {
            return Ok(existing);
        }
        entries.retain(|_, weak| weak.strong_count() != 0);
        entries.try_reserve_exact(1).map_err(|_| FsError::NoMem)?;
        entries
            .try_insert(key, Arc::downgrade(&candidate))
            .map_err(|_| FsError::NoMem)?;
        Ok(candidate)
    }
}

/// Cache lifecycle probes plus a deterministic production `Ext2Inode::open`
/// identity check. The latter uses the exact constructor helper and cache owned
/// by `Ext2Fs`; it does not depend on an ext2 image being mounted at boot.
#[doc(hidden)]
pub fn run_ext2_inode_cache_self_test() {
    struct CacheNode {
        value: AtomicU64,
    }

    let cache: WeakArcCache<CacheNode> = WeakArcCache::new();
    let mut loads = 0usize;
    let first = cache
        .get_or_try_insert_with(7, || {
            loads += 1;
            assert!(
                cache.miss.try_lock().is_none(),
                "inode cache misses must be serialized"
            );
            assert!(
                cache.entries.try_read().is_some(),
                "cache guard must not span inode loader I/O"
            );
            Arc::try_new(CacheNode {
                value: AtomicU64::new(11),
            })
            .map_err(|_| FsError::NoMem)
        })
        .expect("first canonical cache load");
    let second = cache
        .get_or_try_insert_with(7, || panic!("cache hit must not invoke loader"))
        .expect("second canonical cache lookup");
    assert!(Arc::ptr_eq(&first, &second));
    assert_eq!(
        loads, 1,
        "canonical inode loader must run once per live key"
    );
    first.value.store(29, Ordering::Release);
    assert_eq!(second.value.load(Ordering::Acquire), 29);

    let other = cache
        .get_or_try_insert_with(8, || {
            Arc::try_new(CacheNode {
                value: AtomicU64::new(8),
            })
            .map_err(|_| FsError::NoMem)
        })
        .expect("distinct inode cache load");
    assert!(!Arc::ptr_eq(&first, &other));

    let stale = Arc::downgrade(&other);
    drop(other);
    assert!(stale.upgrade().is_none());
    let replacement = cache
        .get_or_try_insert_with(8, || {
            Arc::try_new(CacheNode {
                value: AtomicU64::new(80),
            })
            .map_err(|_| FsError::NoMem)
        })
        .expect("stale cache replacement");
    assert_eq!(replacement.value.load(Ordering::Acquire), 80);

    let retry_cache: WeakArcCache<CacheNode> = WeakArcCache::new();
    assert!(matches!(
        retry_cache.get_or_try_insert_with(9, || Err(FsError::Io)),
        Err(FsError::Io)
    ));
    assert!(
        retry_cache.get(9).is_none(),
        "loader error must publish nothing"
    );
    assert!(retry_cache
        .get_or_try_insert_with(9, || {
            Arc::try_new(CacheNode {
                value: AtomicU64::new(9),
            })
            .map_err(|_| FsError::NoMem)
        })
        .is_ok());

    struct CacheTestDevice;

    impl BlockDevice for CacheTestDevice {
        fn name(&self) -> &str {
            "ext2-cache-self-test"
        }

        fn capacity_sectors(&self) -> u64 {
            1
        }

        fn submit_bio(&self, _bio: block::Bio) -> Result<(), block::BlockError> {
            Err(block::BlockError::NotSupported)
        }
    }

    let concrete_dev = Arc::try_new(CacheTestDevice).expect("cache test block device");
    let dev: Arc<dyn BlockDevice> = concrete_dev;
    // SAFETY: Ext2Superblock contains only integer fields and byte arrays, for
    // which the all-zero bit pattern is valid. The synthetic filesystem never
    // performs disk I/O or consults this placeholder superblock.
    let superblock: Ext2Superblock = unsafe { core::mem::zeroed() };
    let fs = Arc::try_new(Ext2Fs {
        fs_id: crate::identity::allocate_fs_id().expect("self-test filesystem ID"),
        dev,
        superblock: RwLock::new(superblock),
        group_descs: RwLock::new(Vec::new()),
        block_size: 4096,
        sector_size: 512,
        blocks_count: 1,
        blocks_per_group: 1,
        inodes_per_group: 1,
        inode_size: size_of::<Ext2InodeRaw>() as u16,
        root: RwLock::new(None),
        inode_cache: WeakArcCache::new(),
        orphan_lock: Mutex::new(()),
        meta_lock: Mutex::new(()),
        journal: Mutex::new(None),
        resize_reserved_blocks: RwLock::new(Vec::new()),
        io_faulted: AtomicBool::new(false),
        mapping_bytes: AtomicUsize::new(0),
        self_ref: Mutex::new(None),
        meta_cache: Mutex::new(MetadataBlockCache::new()),
        meta_cache_enabled: AtomicBool::new(false),
        pending_checkpoint: Mutex::new(PendingCheckpointBuffer::new()),
        pending_checkpoint_count: AtomicUsize::new(0),
        last_sync_ms: AtomicU64::new(0),
        dirty_pages_total: AtomicUsize::new(0),
        dirty_inodes: Mutex::new(Vec::new()),
        group_desc_size: size_of::<Ext2GroupDesc>(),
        _mount_lease: None,
    })
    .expect("synthetic ext2 filesystem");

    let mut raw = Ext2InodeRaw::default();
    raw.mode = EXT2_S_IFREG | 0o644;
    raw.links_count = 1;
    let canonical = fs
        .inode_cache
        .get_or_try_insert_with(42, || fs.new_inode_from_raw(42, raw))
        .expect("publish canonical production inode");
    let same = fs
        .inode_cache
        .get_or_try_insert_with(42, || panic!("live production cache hit must not reload"))
        .expect("retrieve canonical production inode");
    assert!(Arc::ptr_eq(&canonical, &same));

    let first_open = canonical
        .clone()
        .open(
            OpenFlags::new(OpenFlags::O_RDONLY),
            PreparedFileHandle::try_new()
                .expect("first ext2 open preparation")
                .bind_filesystem(fs.clone()),
        )
        .expect("first canonical production open");
    let second_open = same
        .open(
            OpenFlags::new(OpenFlags::O_RDONLY),
            PreparedFileHandle::try_new()
                .expect("second ext2 open preparation")
                .bind_filesystem(fs.clone()),
        )
        .expect("second canonical production open");
    let first_handle = first_open
        .as_any()
        .downcast_ref::<FileHandle>()
        .expect("first ext2 open must return FileHandle");
    let second_handle = second_open
        .as_any()
        .downcast_ref::<FileHandle>()
        .expect("second ext2 open must return FileHandle");
    let canonical_inode: Arc<dyn Inode> = canonical.clone();
    assert!(Arc::ptr_eq(&first_handle.inode, &canonical_inode));
    assert!(Arc::ptr_eq(&second_handle.inode, &canonical_inode));
    assert!(Arc::ptr_eq(&first_handle.inode, &second_handle.inode));

    let rogue = fs
        .new_inode_from_raw(42, raw)
        .expect("construct duplicate wrapper for rejection probe");
    assert!(matches!(
        rogue.open(
            OpenFlags::new(OpenFlags::O_RDONLY),
            PreparedFileHandle::try_new()
                .expect("rogue ext2 open preparation")
                .bind_filesystem(fs.clone()),
        ),
        Err(FsError::Invalid)
    ));
}

/// End-to-end self-test for transactional ext3 file creation (`Ext2Fs::create`).
///
/// Mounts a synthetic single-group ext3 image whose journal is large enough for
/// a 6-home FileCreate transaction, creates a regular file, and verifies the
/// on-disk state.  Then exercises the two crash boundaries: a crash before the
/// commit block is durable leaves no visible change (all-or-nothing), and a
/// crash after the commit but before checkpoint is replayed in full by recovery.
/// This is the integrity test for the 6-block FileCreate journal grammar.
pub fn run_ext2_create_self_test() {
    const BLOCK_SIZE: usize = 1024;
    const BLOCKS: usize = 32;
    const JOURNAL_INO: u32 = 8;
    const JOURNAL_FIRST_PHYS: u32 = 8;
    const JOURNAL_MAXLEN: u32 = 12;
    const FIRST_FREE_BLOCK: u32 = 20;
    const NEW_INO: u32 = 11;

    fn put<T>(image: &mut [u8], offset: usize, value: &T) {
        let bytes = unsafe {
            core::slice::from_raw_parts(value as *const T as *const u8, core::mem::size_of::<T>())
        };
        image[offset..offset + bytes.len()].copy_from_slice(bytes);
    }

    fn build_image() -> Vec<u8> {
        build_owned_image(EXT2_OS_LINUX, 0, 0, false)
    }

    fn build_owned_image(
        creator_os: u32,
        parent_uid: u32,
        parent_gid: u32,
        setgid: bool,
    ) -> Vec<u8> {
        let mut image = Vec::new();
        image
            .try_reserve_exact(BLOCKS * BLOCK_SIZE)
            .expect("FileCreate synthetic image");
        image.resize(BLOCKS * BLOCK_SIZE, 0u8);
        let uuid = [0x5Au8; 16];
        let mut sb: Ext2Superblock = unsafe { core::mem::zeroed() };
        sb.inodes_count = 16;
        sb.blocks_count = BLOCKS as u32;
        sb.free_blocks_count = 12;
        sb.free_inodes_count = 6;
        sb.first_data_block = 1;
        sb.blocks_per_group = BLOCKS as u32;
        sb.frags_per_group = BLOCKS as u32;
        sb.inodes_per_group = 16;
        sb.magic = EXT2_SUPER_MAGIC;
        sb.state = 1;
        sb.rev_level = 1;
        sb.creator_os = creator_os;
        sb.first_ino = 11;
        sb.inode_size = size_of::<Ext2InodeRaw>() as u16;
        sb.feature_compat = EXT3_FEATURE_COMPAT_HAS_JOURNAL;
        sb.feature_incompat = EXT2_FEATURE_INCOMPAT_FILETYPE;
        sb.feature_ro_compat = EXT2_FEATURE_RO_COMPAT_SPARSE_SUPER;
        sb.uuid = [0xA5; 16];
        sb.journal_uuid = uuid;
        sb.journal_inum = JOURNAL_INO;
        put(&mut image, SUPERBLOCK_OFFSET as usize, &sb);

        let desc = Ext2GroupDesc {
            block_bitmap: 3,
            inode_bitmap: 4,
            inode_table: 5,
            free_blocks_count: 12,
            free_inodes_count: 6,
            used_dirs_count: 1,
            ..Ext2GroupDesc::default()
        };
        put(&mut image, 2 * BLOCK_SIZE, &desc);

        // Block bitmap (block 3): blocks 1..FIRST_FREE_BLOCK allocated.
        for b in 1..FIRST_FREE_BLOCK {
            let bit = (b - 1) as usize;
            image[3 * BLOCK_SIZE + bit / 8] |= 1u8 << (bit % 8);
        }
        // Inode bitmap (block 4): inodes 1..=10 allocated (root=2, journal=8).
        for ino in 1..=10u32 {
            let bit = (ino - 1) as usize;
            image[4 * BLOCK_SIZE + bit / 8] |= 1u8 << (bit % 8);
        }

        // Root inode (ino 2) at inode-table block 5, index 1.
        let mut root = Ext2InodeRaw::default();
        root.mode = EXT2_S_IFDIR | 0o755 | if setgid { 0o2000 } else { 0 };
        // For non-Linux read fixtures these bytes are an opaque OS tail whose
        // Linux-looking high halves must not affect the common low-ID view.
        root.set_owner_ids(EXT2_OS_LINUX, parent_uid, parent_gid)
            .unwrap();
        root.size_lo = BLOCK_SIZE as u32;
        root.links_count = 2;
        root.blocks_lo = 2;
        root.block[0] = 7;
        put(
            &mut image,
            5 * BLOCK_SIZE + size_of::<Ext2InodeRaw>(),
            &root,
        );

        // Journal inode (ino 8) at index 7: 12 direct journal blocks.
        let mut jin = Ext2InodeRaw::default();
        jin.mode = EXT2_S_IFREG | 0o600;
        jin.size_lo = (JOURNAL_MAXLEN as usize * BLOCK_SIZE) as u32;
        jin.blocks_lo = (JOURNAL_MAXLEN as usize * 2) as u32;
        for i in 0..JOURNAL_MAXLEN as usize {
            jin.block[i] = JOURNAL_FIRST_PHYS + i as u32;
        }
        put(
            &mut image,
            5 * BLOCK_SIZE + 7 * size_of::<Ext2InodeRaw>(),
            &jin,
        );

        // Root directory data block (block 7): "." and "..".
        let dir = &mut image[7 * BLOCK_SIZE..8 * BLOCK_SIZE];
        dir[0..4].copy_from_slice(&2u32.to_le_bytes());
        dir[4..6].copy_from_slice(&12u16.to_le_bytes());
        dir[6] = 1;
        dir[7] = EXT2_FT_DIR;
        dir[8] = b'.';
        let rec2 = (BLOCK_SIZE - 12) as u16;
        dir[12..16].copy_from_slice(&2u32.to_le_bytes());
        dir[16..18].copy_from_slice(&rec2.to_le_bytes());
        dir[18] = 2;
        dir[19] = EXT2_FT_DIR;
        dir[20] = b'.';
        dir[21] = b'.';

        // Journal superblock (physical block 8 = logical 0).
        let jsuper = &mut image[JOURNAL_FIRST_PHYS as usize * BLOCK_SIZE
            ..(JOURNAL_FIRST_PHYS as usize + 1) * BLOCK_SIZE];
        write_be_u32(jsuper, 0, JBD2_MAGIC).expect("journal magic");
        write_be_u32(jsuper, 4, JBD2_SUPERBLOCK_V2).expect("journal type");
        write_be_u32(jsuper, JBD2_SUPER_BLOCKSIZE_OFFSET, BLOCK_SIZE as u32).expect("blocksize");
        write_be_u32(jsuper, JBD2_SUPER_MAXLEN_OFFSET, JOURNAL_MAXLEN).expect("maxlen");
        write_be_u32(jsuper, JBD2_SUPER_FIRST_OFFSET, 1).expect("first");
        write_be_u32(jsuper, JBD2_SUPER_SEQUENCE_OFFSET, 1).expect("sequence");
        write_be_u32(jsuper, JBD2_SUPER_START_OFFSET, 0).expect("start");
        write_be_u32(
            jsuper,
            JBD2_SUPER_FEATURE_INCOMPAT_OFFSET,
            JBD2_FEATURE_INCOMPAT_ZERO_INTENT,
        )
        .expect("features");
        jsuper[JBD2_SUPER_UUID_OFFSET..JBD2_SUPER_UUID_OFFSET + 16].copy_from_slice(&uuid);
        write_be_u32(jsuper, JBD2_SUPER_NR_USERS_OFFSET, 1).expect("nr_users");
        image
    }

    struct CreateCrashDevice {
        live: Mutex<Vec<u8>>,
        durable: Mutex<Vec<u8>>,
        operation: AtomicU64,
        fail_at: AtomicU64,
        failed: AtomicBool,
        persist_before: AtomicBool,
        read_only: bool,
    }

    impl CreateCrashDevice {
        fn new(image: Vec<u8>, fail_at: u64) -> Self {
            Self::with_read_only(image, fail_at, false)
        }
        fn with_read_only(image: Vec<u8>, fail_at: u64, read_only: bool) -> Self {
            Self {
                live: Mutex::new(image.clone()),
                durable: Mutex::new(image),
                operation: AtomicU64::new(0),
                fail_at: AtomicU64::new(fail_at),
                failed: AtomicBool::new(false),
                persist_before: AtomicBool::new(false),
                read_only,
            }
        }
        fn durable_image(&self) -> Vec<u8> {
            self.durable.lock().clone()
        }
        fn begin(&self) -> Result<u64, block::BlockError> {
            if self.failed.load(Ordering::Acquire) {
                return Err(block::BlockError::Io);
            }
            let op = self
                .operation
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| v.checked_add(1))
                .map_err(|_| block::BlockError::Io)?
                + 1;
            if self.fail_at.load(Ordering::Acquire) == op {
                if self.persist_before.load(Ordering::Acquire) {
                    self.durable.lock().copy_from_slice(&self.live.lock());
                }
                self.failed.store(true, Ordering::Release);
                return Err(block::BlockError::Io);
            }
            Ok(op)
        }
    }

    impl BlockDevice for CreateCrashDevice {
        fn name(&self) -> &str {
            "ext2-create-crash"
        }
        fn sector_size(&self) -> u32 {
            512
        }
        fn capacity_sectors(&self) -> u64 {
            (self.live.lock().len() / 512) as u64
        }
        fn is_read_only(&self) -> bool {
            self.read_only
        }
        fn submit_bio(&self, _bio: block::Bio) -> Result<(), block::BlockError> {
            Err(block::BlockError::NotSupported)
        }
        fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, block::BlockError> {
            let start = usize::try_from(sector)
                .ok()
                .and_then(|s| s.checked_mul(512))
                .ok_or(block::BlockError::Invalid)?;
            let end = start
                .checked_add(buf.len())
                .ok_or(block::BlockError::Invalid)?;
            buf.copy_from_slice(
                self.live
                    .lock()
                    .get(start..end)
                    .ok_or(block::BlockError::Invalid)?,
            );
            Ok(buf.len())
        }
        fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, block::BlockError> {
            if self.read_only {
                return Err(block::BlockError::ReadOnly);
            }
            let start = usize::try_from(sector)
                .ok()
                .and_then(|s| s.checked_mul(512))
                .ok_or(block::BlockError::Invalid)?;
            let end = start
                .checked_add(buf.len())
                .ok_or(block::BlockError::Invalid)?;
            let _op = self.begin()?;
            self.live
                .lock()
                .get_mut(start..end)
                .ok_or(block::BlockError::Invalid)?
                .copy_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&self) -> Result<(), block::BlockError> {
            if self.read_only {
                return Err(block::BlockError::ReadOnly);
            }
            let _op = self.begin()?;
            let mut live = self.live.lock();
            let mut durable = self.durable.lock();
            durable.copy_from_slice(&live);
            Ok(())
        }
    }

    fn assert_state(fs: &Arc<Ext2Fs>, created: bool) {
        let expected_free = if created { 5u32 } else { 6 };
        assert_eq!(
            fs.superblock.read().free_inodes_count,
            expected_free,
            "superblock free_inodes_count"
        );
        assert_eq!(
            fs.group_descs.read()[0].free_inodes_count as u32,
            expected_free,
            "group desc free_inodes_count"
        );
        assert_eq!(
            fs.inode_is_allocated(NEW_INO).expect("bitmap check"),
            created,
            "inode {} allocation bit",
            NEW_INO
        );
        let root = fs.root_inode();
        match fs.lookup(&root, "newfile") {
            Ok(inode) => {
                assert!(created, "lookup must fail when create was rolled back");
                let stat = inode.stat().expect("stat created inode");
                assert!(stat.mode.is_file(), "created inode is a regular file");
                assert_eq!(stat.mode.to_raw() & 0o7777, 0o600, "created inode perms");
                assert_eq!(stat.size, 0, "created inode size");
                assert_eq!(stat.nlink, 1, "created inode nlink");
            }
            Err(FsError::NotFound) => {
                assert!(!created, "lookup must succeed when create was replayed");
            }
            Err(e) => panic!("unexpected lookup error: {:?}", e),
        }
    }

    // Scenario A: happy path — create commits and is immediately visible.
    {
        let device =
            Arc::try_new(CreateCrashDevice::new(build_image(), 0)).expect("happy-path device");
        let dev: Arc<dyn BlockDevice> = device.clone();
        let fs = Ext2Fs::mount(dev).expect("mount happy-path image");
        let root = fs.root_inode();
        // Exercise owner routing with a RAMFS root and an Ext2 mount.
        // Independent per-type ID sequences used to route this parent into RAMFS.
        let vfs = crate::manager::Vfs::new();
        let ram = crate::ramfs::RamFs::try_new().expect("mixed filesystem root");
        assert_ne!(ram.fs_id(), fs.fs_id());
        ram.create(
            &ram.root_inode(),
            "mnt",
            FileMode::directory(0o755),
            &crate::topology::write().setup(0, 0),
        )
        .expect("mount point");
        vfs.mount_in_namespace(&kernel_core::ROOT_MNT_NAMESPACE, "/", ram.clone())
            .unwrap();
        vfs.mount_in_namespace(&kernel_core::ROOT_MNT_NAMESPACE, "/mnt", fs.clone())
            .unwrap();
        let opened = vfs
            .open_trusted(
                "/mnt/newfile",
                OpenFlags::new(
                    OpenFlags::O_WRONLY
                        | OpenFlags::O_CREAT
                        | OpenFlags::O_EXCL
                        | OpenFlags::O_NOFOLLOW,
                ),
                0o600,
            )
            .expect("create through mixed-filesystem VFS");
        let new_inode = opened
            .as_any()
            .downcast_ref::<FileHandle>()
            .unwrap()
            .inode
            .clone();
        assert_eq!(new_inode.fs_id(), fs.fs_id());
        assert!(matches!(
            ram.lookup(&ram.root_inode(), "newfile"),
            Err(FsError::NotFound)
        ));
        assert!(Arc::ptr_eq(
            &new_inode,
            &fs.lookup(&root, "newfile").expect("lookup")
        ));
        assert_state(&fs, true);
        let before = device.durable_image();
        let operations = device.operation.load(Ordering::Acquire);
        assert!(matches!(
            fs.create(
                &root,
                "newfile",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            ),
            Err(FsError::Exists)
        ));
        assert_eq!(device.operation.load(Ordering::Acquire), operations);
        assert_eq!(device.durable_image(), before);
        for name in [".", ".."] {
            assert!(matches!(
                fs.create(
                    &root,
                    name,
                    FileMode::regular(0o600),
                    &crate::topology::write().setup(0, 0),
                ),
                Err(FsError::Invalid)
            ));
        }
        assert_eq!(device.operation.load(Ordering::Acquire), operations);
        klog_always!("    Ext2Fs::create happy-path + 6-block commit passed");
    }

    // A free inode left by another Ext2 writer need not be zero. Its stale
    // pointers are not owners. Creating a regular file must use the reversible
    // namespace path, and every interrupted step must remain remountable.
    for persist in [false, true] {
        let mut reached_success = false;
        for boundary in (1..=100).step_by(if cfg!(test) { 1 } else { 7 }) {
            let mut image = build_image();
            let mut deleted = Ext2InodeRaw::default();
            deleted.mode = EXT2_S_IFREG | 0o640;
            deleted.size_lo = 17;
            deleted.blocks_lo = 2;
            deleted.block[0] = FIRST_FREE_BLOCK;
            deleted.dtime = 42;
            put(
                &mut image,
                5 * BLOCK_SIZE + (NEW_INO as usize - 1) * size_of::<Ext2InodeRaw>(),
                &deleted,
            );
            let device = Arc::try_new(CreateCrashDevice::new(image, 0)).unwrap();
            let fs = Ext2Fs::mount(device.clone()).unwrap();
            device.persist_before.store(persist, Ordering::Release);
            device.fail_at.store(
                device.operation.load(Ordering::Acquire) + boundary,
                Ordering::Release,
            );
            let result = fs.create(
                &fs.root_inode(),
                "newfile",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            );
            let failed = device.failed.load(Ordering::Acquire);
            if !failed {
                assert!(result.is_ok(), "reused inode create: {:?}", result.err());
            }
            let recovered_device =
                Arc::try_new(CreateCrashDevice::new(device.durable_image(), 0)).unwrap();
            let recovered = Ext2Fs::mount(recovered_device.clone()).unwrap();
            let visible = recovered.lookup(&recovered.root_inode(), "newfile").is_ok();
            assert_state(&recovered, visible);
            assert_eq!(recovered.superblock.read().last_orphan, 0);
            assert_eq!(recovered.superblock.read().free_blocks_count, 12);
            Ext2Fs::mount(
                Arc::try_new(CreateCrashDevice::new(recovered_device.durable_image(), 0)).unwrap(),
            )
            .expect("idempotent reused-inode recovery");
            if !failed {
                assert!(visible);
                reached_success = true;
                break;
            }
        }
        assert!(
            reached_success,
            "reused inode crash range missed completion"
        );
    }

    fn resign_namespace_log(image: &mut [u8], count: usize) {
        let journal = JOURNAL_FIRST_PHYS as usize * BLOCK_SIZE;
        let sequence = read_be_u32(image, journal + JBD2_SUPER_SEQUENCE_OFFSET).unwrap();
        let mut hasher = Sha256::new();
        hasher.update(ZERO_INTENT_HASH_DOMAIN);
        hasher.update(
            &image[journal + JBD2_SUPER_UUID_OFFSET..journal + JBD2_SUPER_UUID_OFFSET + 16],
        );
        hasher.update(&sequence.to_be_bytes());
        for logical in 1..=count + 1 {
            let start = journal + logical * BLOCK_SIZE;
            hasher.update(&image[start..start + BLOCK_SIZE]);
        }
        let commit = journal + (count + 2) * BLOCK_SIZE;
        let digest =
            Ext2Fs::finish_transaction_digest(hasher, &image[commit..commit + BLOCK_SIZE]).unwrap();
        image[commit + ZERO_INTENT_DIGEST_OFFSET..commit + ZERO_INTENT_END]
            .copy_from_slice(&digest);
    }

    // lint-fallible-fn: INFALLIBLE-OK(boot/hosted forgery oracle, disposable images)
    fn check_legacy_parent_log(image: &[u8]) {
        if !cfg!(test) {
            return;
        }
        let journal = JOURNAL_FIRST_PHYS as usize * BLOCK_SIZE;
        if read_be_u32(image, journal + JBD2_SUPER_START_OFFSET).unwrap() == 0 {
            return;
        }
        let sequence = read_be_u32(image, journal + JBD2_SUPER_SEQUENCE_OFFSET).unwrap();
        for count in [2, 5, 6] {
            let commit = journal + (count + 2) * BLOCK_SIZE;
            if !matches!(
                image[commit + ZERO_INTENT_KIND_OFFSET],
                ZERO_INTENT_KIND_FILE_CREATE | ZERO_INTENT_KIND_FILE_RENAME | tree::RENAME
            ) || image[commit + ZERO_INTENT_COUNT_OFFSET] != count as u8
                || read_be_u32(image, commit + 4).ok() != Some(JBD2_COMMIT_BLOCK)
                || read_be_u32(image, commit + 8).ok() != Some(sequence)
            {
                continue;
            }
            let mut verified = image.to_vec();
            resign_namespace_log(&mut verified, count);
            if verified != image {
                continue;
            }
            let ino = read_be_u32(image, commit + ZERO_INTENT_INODE_OFFSET).unwrap();
            let offset = (ino as usize - 1) * size_of::<Ext2InodeRaw>();
            let home = 5 + offset / BLOCK_SIZE;
            let mut tag = journal + BLOCK_SIZE + JBD2_HEADER_BYTES;
            for order in 0..count {
                if read_be_u32(image, tag).unwrap() as usize == home {
                    for field in [
                        core::mem::offset_of!(Ext2InodeRaw, uid),
                        core::mem::offset_of!(Ext2InodeRaw, mode),
                    ] {
                        let mut forged = image.to_vec();
                        forged[journal + (order + 2) * BLOCK_SIZE + offset % BLOCK_SIZE + field] ^=
                            1;
                        resign_namespace_log(&mut forged, count);
                        let device =
                            Arc::try_new(CreateCrashDevice::new(forged.clone(), 0)).unwrap();
                        assert!(
                            Ext2Fs::mount(device.clone()).is_err(),
                            "legacy parent permission forgery accepted"
                        );
                        assert_eq!(device.operation.load(Ordering::Acquire), 0);
                        assert_eq!(device.durable_image(), forged);
                    }
                }
                tag += JBD2_TAG_BYTES + if order == 0 { 16 } else { 0 };
            }
        }
    }

    // lint-fallible-fn: INFALLIBLE-OK(boot self-test; OOM here is boot-fatal by policy)
    fn check_namespace_log(image: &[u8], seen: &mut [bool; 4]) {
        let journal = JOURNAL_FIRST_PHYS as usize * BLOCK_SIZE;
        if read_be_u32(image, journal + JBD2_SUPER_START_OFFSET).unwrap() == 0 {
            return;
        }
        let sequence = read_be_u32(image, journal + JBD2_SUPER_SEQUENCE_OFFSET).unwrap();
        for count in 3..=6 {
            let commit = journal + (count + 2) * BLOCK_SIZE;
            let kind = image[commit + ZERO_INTENT_KIND_OFFSET];
            if !(11..=14).contains(&kind)
                || seen[(kind - 11) as usize]
                || read_be_u32(image, commit).ok() != Some(JBD2_MAGIC)
                || read_be_u32(image, commit + 4).ok() != Some(JBD2_COMMIT_BLOCK)
                || read_be_u32(image, commit + 8).ok() != Some(sequence)
                || image[commit + ZERO_INTENT_COUNT_OFFSET] as usize != count
            {
                continue;
            }
            let mut verified = image.to_vec();
            resign_namespace_log(&mut verified, count);
            if verified != image {
                continue;
            }
            seen[(kind - 11) as usize] = true;
            for field in [ZERO_INTENT_INODE_OFFSET, ZERO_INTENT_PHYSICAL_OFFSET] {
                let mut forged = image.to_vec();
                write_be_u32(&mut forged, commit + field, JOURNAL_FIRST_PHYS).unwrap();
                resign_namespace_log(&mut forged, count);
                let device = Arc::try_new(CreateCrashDevice::new(forged.clone(), 0)).unwrap();
                assert!(
                    Ext2Fs::mount(device.clone()).is_err(),
                    "resigned namespace kind {kind} accepted"
                );
                assert_eq!(device.operation.load(Ordering::Acquire), 0);
                assert_eq!(device.durable_image(), forged);
            }
            let intent = Ext2Fs::decode_commit_intent(&image[commit..commit + BLOCK_SIZE]).unwrap();
            if kind == namespace::PUBLISH
                && intent.namespace.old_child.mode & EXT2_S_IFMT == EXT2_S_IFDIR
            {
                let mut forged = image.to_vec();
                let block = intent.namespace.old_child.block[0] as usize * BLOCK_SIZE;
                forged[block..block + 4].copy_from_slice(&EXT2_ROOT_INO.to_le_bytes());
                let device = Arc::try_new(CreateCrashDevice::new(forged.clone(), 0)).unwrap();
                assert!(
                    Ext2Fs::mount(device.clone()).is_err(),
                    "published directory with invalid dot entry"
                );
                assert_eq!(device.operation.load(Ordering::Acquire), 0);
                assert_eq!(device.durable_image(), forged);
            }
            // Interrupt recovery itself, including orphan completion; a second
            // mount must finish without leaking allocations or a dangling chain.
            for persist in [false, true] {
                for boundary in (1..=100).step_by(if cfg!(test) { 1 } else { 7 }) {
                    let device =
                        Arc::try_new(CreateCrashDevice::new(image.to_vec(), boundary)).unwrap();
                    device.persist_before.store(persist, Ordering::Release);
                    let result = Ext2Fs::mount(device.clone());
                    let failed = device.failed.load(Ordering::Acquire);
                    drop(result);
                    let retry =
                        Arc::try_new(CreateCrashDevice::new(device.durable_image(), 0)).unwrap();
                    let fs = Ext2Fs::mount(retry).unwrap_or_else(|err| panic!("recovery restart kind={kind} boundary={boundary} persist={persist}: {err:?}"));
                    assert_eq!(fs.superblock.read().last_orphan, 0);
                    if !failed {
                        break;
                    }
                }
            }
        }
    }

    let mut sealed_namespace_kinds = [false; 4];

    // A dangling/out-of-range name must not alias a reused inode or panic.
    for dangling in [11u32, 17, u32::MAX] {
        let mut image = build_image();
        let directory = &mut image[7 * BLOCK_SIZE..8 * BLOCK_SIZE];
        directory[16..18].copy_from_slice(&12u16.to_le_bytes());
        directory[24..28].copy_from_slice(&dangling.to_le_bytes());
        directory[28..30].copy_from_slice(&((BLOCK_SIZE - 24) as u16).to_le_bytes());
        directory[30] = 5;
        directory[31] = EXT2_FT_REG_FILE;
        directory[32..37].copy_from_slice(b"stale");
        let device = Arc::try_new(CreateCrashDevice::new(image.clone(), 0)).unwrap();
        assert!(matches!(
            Ext2Fs::mount(device.clone()),
            Err(FsError::Invalid)
        ));
        assert_eq!(device.operation.load(Ordering::Acquire), 0);
        assert_eq!(device.durable_image(), image);
    }

    // A falsely low nlink must not release storage still reachable by another
    // name. A correctly counted hard link remains usable until its last unlink.
    for links in [1u16, 2] {
        let device = Arc::try_new(CreateCrashDevice::new(build_image(), 0)).unwrap();
        let fs = Ext2Fs::mount(device.clone()).unwrap();
        let root = fs.root_inode();
        let file = fs
            .create(
                &root,
                "first",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
        file.write_at(0, b"hard link payload").unwrap();
        let ino = file.ino() as u32;
        let target = fs.inode_write_target(ino).unwrap();
        drop(file);
        drop(root);
        drop(fs);
        let mut image = device.durable_image();
        let directory = &mut image[7 * BLOCK_SIZE..8 * BLOCK_SIZE];
        let offset = 24; // dot and dotdot occupy the first two 12-byte records.
        assert_eq!(
            u32::from_le_bytes(directory[offset..offset + 4].try_into().unwrap()),
            ino
        );
        let length = u16::from_le_bytes(directory[offset + 4..offset + 6].try_into().unwrap());
        directory[offset + 4..offset + 6].copy_from_slice(&16u16.to_le_bytes());
        let alias = offset + 16;
        directory[alias..alias + 4].copy_from_slice(&ino.to_le_bytes());
        directory[alias + 4..alias + 6].copy_from_slice(&(length - 16).to_le_bytes());
        directory[alias + 6] = 5;
        directory[alias + 7] = EXT2_FT_REG_FILE;
        directory[alias + 8..alias + 13].copy_from_slice(b"alias");
        let count = target.block as usize * BLOCK_SIZE
            + target.start
            + core::mem::offset_of!(Ext2InodeRaw, links_count);
        image[count..count + 2].copy_from_slice(&links.to_le_bytes());
        let device = Arc::try_new(CreateCrashDevice::new(image, 0)).unwrap();
        let fs = Ext2Fs::mount(device.clone()).unwrap();
        let root = fs.root_inode();
        let before = device.operation.load(Ordering::Acquire);
        let result = fs.unlink(
            &root,
            "first",
            ino as u64,
            Some(false),
            &crate::topology::write().setup(0, 0),
        );
        if links == 1 {
            assert_eq!(result, Err(FsError::Invalid));
            assert_eq!(device.operation.load(Ordering::Acquire), before);
            assert!(fs.lookup(&root, "first").is_ok());
        } else {
            result.unwrap();
            let alias = fs.lookup(&root, "alias").unwrap();
            assert_eq!(alias.stat().unwrap().nlink, 1);
            let mut bytes = [0; BLOCK_SIZE];
            let raw = fs.read_inode_raw(ino).unwrap();
            fs.read_block(raw.block[0], &mut bytes).unwrap();
            assert_eq!(&bytes[..17], b"hard link payload");
            alias.write_at(0, b"still usable").unwrap();
            fs.read_block(raw.block[0], &mut bytes).unwrap();
            assert_eq!(&bytes[..12], b"still usable");
            fs.unlink(
                &root,
                "alias",
                ino as u64,
                Some(false),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
            assert!(fs.inode_is_allocated(ino).unwrap());
            drop(alias);
            assert!(!fs.inode_is_allocated(ino).unwrap());
        }
    }

    // The legacy directory layout has a 16-bit name length instead of a type.
    {
        let mut image = build_image();
        let flags = 1024 + core::mem::offset_of!(Ext2Superblock, feature_incompat);
        image[flags..flags + 4].fill(0);
        image[7 * BLOCK_SIZE + 7] = 0;
        image[7 * BLOCK_SIZE + 19] = 0;
        let device = Arc::try_new(CreateCrashDevice::new(image, 0)).unwrap();
        let fs = Ext2Fs::mount(device.clone()).unwrap();
        let root = fs.root_inode();
        let dir = fs
            .create(
                &root,
                "legacy",
                FileMode::directory(0o700),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
        let file = fs
            .create(
                &dir,
                "file",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
        let link = fs
            .symlink(&dir, "link", "file", &crate::topology::write().setup(0, 0))
            .unwrap();
        let raw = fs.read_inode_raw(dir.ino() as u32).unwrap();
        let image = device.durable_image();
        let bytes =
            &image[raw.block[0] as usize * BLOCK_SIZE..(raw.block[0] as usize + 1) * BLOCK_SIZE];
        let mut off = 0;
        while off < bytes.len() {
            assert_eq!(bytes[off + 7], 0);
            off += usize::from(u16::from_le_bytes(
                bytes[off + 4..off + 6].try_into().unwrap(),
            ));
        }
        assert!(fs.lookup(&dir, "file").is_ok());
        for (name, inode) in [("link", link), ("file", file)] {
            fs.unlink(
                &dir,
                name,
                inode.ino(),
                Some(false),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
            drop(inode);
        }
        fs.unlink(
            &root,
            "legacy",
            dir.ino(),
            Some(true),
            &crate::topology::write().setup(0, 0),
        )
        .unwrap();
        drop(dir);
        drop(root);
        drop(fs);
        Ext2Fs::mount(Arc::try_new(CreateCrashDevice::new(device.durable_image(), 0)).unwrap())
            .unwrap();
    }

    // EXT2-MUT namespace lifetime: an unlinked open file retains its allocation;
    // the final reference reclaims it, including non-head orphan removal.
    {
        let device = Arc::try_new(CreateCrashDevice::new(build_image(), 0)).unwrap();
        let fs = Ext2Fs::mount(device.clone()).unwrap();
        let root = fs.root_inode();
        let free = fs.superblock.read().free_inodes_count;
        let blocks = fs.superblock.read().free_blocks_count;
        for _ in 0..16 {
            let a = fs
                .create(
                    &root,
                    "first",
                    FileMode::regular(0o600),
                    &crate::topology::write().setup(0, 0),
                )
                .unwrap();
            let b = fs
                .create(
                    &root,
                    "second",
                    FileMode::regular(0o600),
                    &crate::topology::write().setup(0, 0),
                )
                .unwrap();
            let ino = a.ino() as u32;
            a.write_at(0, b"still open").unwrap();
            fs.unlink(
                &root,
                "first",
                a.ino(),
                Some(false),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
            fs.unlink(
                &root,
                "second",
                b.ino(),
                Some(false),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
            assert!(matches!(fs.lookup(&root, "first"), Err(FsError::NotFound)));
            assert!(fs.inode_is_allocated(ino).unwrap());
            assert_eq!(a.stat().unwrap().nlink, 0);
            a.write_at(0, b"after unlink").unwrap();
            let raw = fs.read_inode_raw(ino).unwrap();
            let mut bytes = [0u8; BLOCK_SIZE];
            fs.read_block(raw.block[0], &mut bytes).unwrap();
            assert_eq!(&bytes[..12], b"after unlink");
            drop(a);
            assert!(
                !fs.inode_is_allocated(ino).unwrap(),
                "non-head orphan not reaped"
            );
            assert_eq!(b.stat().unwrap().nlink, 0);
            drop(b);
            assert_eq!(fs.superblock.read().last_orphan, 0);
            assert_eq!(fs.superblock.read().free_inodes_count, free);
            assert_eq!(fs.superblock.read().free_blocks_count, blocks);
        }
        let directory = fs
            .create(
                &root,
                "folder",
                FileMode::directory(0o750),
                &crate::topology::write().setup(123, 456),
            )
            .unwrap();
        assert_eq!(root.stat().unwrap().nlink, 3);
        assert_eq!(directory.stat().unwrap().nlink, 2);
        assert_eq!(fs.lookup(&directory, ".").unwrap().ino(), directory.ino());
        assert_eq!(fs.lookup(&directory, "..").unwrap().ino(), root.ino());
        let link = fs
            .symlink(
                &directory,
                "short",
                "../target",
                &crate::topology::write().setup(123, 456),
            )
            .unwrap();
        let mut buf = [0; 64];
        assert_eq!(link.read_at(2, &mut buf).unwrap(), 7);
        assert_eq!(&buf[..7], b"/target");
        assert_eq!(
            fs.unlink(
                &root,
                "folder",
                directory.ino(),
                Some(true),
                &crate::topology::write().setup(0, 0)
            ),
            Err(FsError::NotEmpty)
        );
        assert_eq!(
            fs.unlink(
                &root,
                "folder",
                directory.ino(),
                Some(false),
                &crate::topology::write().setup(0, 0)
            ),
            Err(FsError::IsDir)
        );
        fs.unlink(
            &directory,
            "short",
            link.ino(),
            Some(false),
            &crate::topology::write().setup(0, 0),
        )
        .unwrap();
        drop(link);
        for length in [59, 60, 61, BLOCK_SIZE - 1] {
            let target = "z".repeat(length);
            let link = fs
                .symlink(
                    &directory,
                    "bound",
                    &target,
                    &crate::topology::write().setup(0, 0),
                )
                .unwrap();
            assert_eq!(link.stat().unwrap().blocks, if length < 60 { 0 } else { 2 });
            fs.unlink(
                &directory,
                "bound",
                link.ino(),
                Some(false),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
            drop(link);
        }
        let before = device.operation.load(Ordering::Acquire);
        assert!(matches!(
            fs.symlink(
                &directory,
                "too-long",
                &"x".repeat(BLOCK_SIZE),
                &crate::topology::write().setup(0, 0)
            ),
            Err(FsError::NameTooLong)
        ));
        assert_eq!(device.operation.load(Ordering::Acquire), before);
        let target = "a".repeat(700);
        let link = fs
            .symlink(
                &directory,
                "long",
                &target,
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
        assert_eq!(link.stat().unwrap().size, 700);
        assert_eq!(link.stat().unwrap().blocks, 2);
        fs.unlink(
            &directory,
            "long",
            link.ino(),
            Some(false),
            &crate::topology::write().setup(0, 0),
        )
        .unwrap();
        drop(link);
        fs.unlink(
            &root,
            "folder",
            directory.ino(),
            Some(true),
            &crate::topology::write().setup(0, 0),
        )
        .unwrap();
        assert_eq!(root.stat().unwrap().nlink, 2);
        drop(directory);
        assert_eq!(fs.superblock.read().free_inodes_count, free);
        assert_eq!(fs.superblock.read().free_blocks_count, blocks);
        assert_eq!(fs.group_descs.read()[0].used_dirs_count, 1);
        let image = device.durable_image();
        drop(root);
        drop(fs);
        Ext2Fs::mount(Arc::try_new(CreateCrashDevice::new(image, 0)).unwrap())
            .expect("clean namespace remount");
    }
    klog_always!("    EXT2-MUT unlink/orphan reuse, mkdir/rmdir and fast/long symlink passed");

    // Fail every persistent step, retaining or losing previously unflushed
    // writes. Recovery must expose the complete name or reclaim its private
    // inode, and may itself restart at every persistence boundary.
    for operation in 0..6 {
        for persist in [false, true] {
            let mut reached_success = false;
            for boundary in (1..=160).step_by(if cfg!(test) { 1 } else { 7 }) {
                let device = Arc::try_new(CreateCrashDevice::new(build_image(), 0)).unwrap();
                let fs = Ext2Fs::mount(device.clone()).unwrap();
                let root = fs.root_inode();
                let nested = if operation >= 4 {
                    Some(
                        fs.create(
                            &root,
                            "sub",
                            FileMode::directory(0o750),
                            &crate::topology::write().setup(0, 0),
                        )
                        .unwrap(),
                    )
                } else {
                    None
                };
                let parent = nested.as_ref().unwrap_or(&root);
                let file = if operation == 3 || operation == 5 {
                    let file = fs
                        .create(
                            parent,
                            "entry",
                            FileMode::regular(0o600),
                            &crate::topology::write().setup(0, 0),
                        )
                        .unwrap();
                    file.write_at(0, &[0x65; 1300]).unwrap();
                    Some(file)
                } else {
                    None
                };
                device.persist_before.store(persist, Ordering::Release);
                device.fail_at.store(
                    device.operation.load(Ordering::Acquire) + boundary,
                    Ordering::Release,
                );
                match operation {
                    0 | 4 => {
                        let _ = fs.create(
                            parent,
                            "entry",
                            FileMode::directory(0o750),
                            &crate::topology::write().setup(0, 0),
                        );
                    }
                    1 => {
                        let _ = fs.symlink(
                            parent,
                            "entry",
                            "target",
                            &crate::topology::write().setup(0, 0),
                        );
                    }
                    2 => {
                        let _ = fs.symlink(
                            parent,
                            "entry",
                            &"x".repeat(700),
                            &crate::topology::write().setup(0, 0),
                        );
                    }
                    _ => {
                        let file = file.unwrap();
                        let _ = fs.unlink(
                            parent,
                            "entry",
                            file.ino(),
                            Some(false),
                            &crate::topology::write().setup(0, 0),
                        );
                        drop(file);
                    }
                }
                let failed = device.failed.load(Ordering::Acquire);
                let image = device.durable_image();
                check_namespace_log(&image, &mut sealed_namespace_kinds);
                drop(nested);
                drop(root);
                drop(fs);
                let recovered_device = Arc::try_new(CreateCrashDevice::new(image, 0)).unwrap();
                let recovered = Ext2Fs::mount(recovered_device.clone()).unwrap_or_else(|err| panic!("namespace recovery op={operation} boundary={boundary} persist={persist}: {err:?}"));
                assert_eq!(recovered.superblock.read().last_orphan, 0);
                let parent = if operation >= 4 {
                    recovered.lookup(&recovered.root_inode(), "sub").unwrap()
                } else {
                    recovered.root_inode()
                };
                let visible = recovered.lookup(&parent, "entry");
                let (used_inodes, used_blocks, used_dirs) = match visible {
                    Ok(inode) => {
                        let stat = inode.stat().unwrap();
                        match operation {
                            0 | 4 => {
                                assert!(stat.mode.is_dir());
                                assert_eq!(stat.nlink, 2);
                                (1, 1, 1)
                            }
                            1 => {
                                assert!(stat.mode.is_symlink());
                                assert_eq!(stat.size, 6);
                                (1, 0, 0)
                            }
                            2 => {
                                assert!(stat.mode.is_symlink());
                                assert_eq!(stat.size, 700);
                                (1, 1, 0)
                            }
                            _ => {
                                assert!(stat.mode.is_file());
                                assert_eq!(stat.size, 1300);
                                (1, 2, 0)
                            }
                        }
                    }
                    Err(FsError::NotFound) => (0, 0, 0),
                    Err(err) => panic!("namespace lookup: {err:?}"),
                };
                assert_eq!(
                    recovered.superblock.read().free_inodes_count,
                    6 - used_inodes - u32::from(operation >= 4)
                );
                assert_eq!(
                    recovered.superblock.read().free_blocks_count,
                    12 - used_blocks - u32::from(operation >= 4)
                );
                assert_eq!(
                    recovered.group_descs.read()[0].used_dirs_count,
                    1 + used_dirs + u16::from(operation >= 4)
                );
                assert_eq!(parent.stat().unwrap().nlink, 2 + u32::from(used_dirs));
                let image = recovered_device.durable_image();
                drop(recovered);
                Ext2Fs::mount(Arc::try_new(CreateCrashDevice::new(image, 0)).unwrap())
                    .expect("idempotent namespace recovery");
                if !failed {
                    reached_success = true;
                    break;
                }
            }
            assert!(reached_success, "namespace crash range missed completion");
        }
    }
    klog_always!("    EXT2-MUT namespace persistence-boundary recovery passed");

    if cfg!(test) {
        assert!(
            sealed_namespace_kinds.iter().all(|seen| *seen),
            "missing sealed namespace intent coverage"
        );
    }

    // Scenario B: crash before the commit block is durable → all-or-nothing.
    // The commit-block write is op 12 (the CrashBlockDevice counter shifts by
    // one); failing there leaves the journal with descriptor + images but no
    // commit, so recovery finds no authoritative transaction and leaves the fs
    // unchanged.
    {
        let device = Arc::try_new(CreateCrashDevice::new(build_image(), 12))
            .expect("crash-before-commit device");
        let dev: Arc<dyn BlockDevice> = device.clone();
        let fs = Ext2Fs::mount(dev).expect("mount crash-before-commit image");
        let root = fs.root_inode();
        assert!(
            fs.create(
                &root,
                "newfile",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0)
            )
            .is_err(),
            "create must fail when the commit write crashes"
        );
        drop(root);
        drop(fs);
        check_legacy_parent_log(&device.durable_image());
        let dev2 = Arc::try_new(CreateCrashDevice::new(device.durable_image(), 0))
            .expect("remount device");
        let dev2_dyn: Arc<dyn BlockDevice> = dev2;
        let fs2 = Ext2Fs::mount(dev2_dyn).expect("remount after crash-before-commit");
        assert_state(&fs2, false);
        klog_always!("    Ext2Fs::create crash-before-commit rollback passed");
    }

    // Scenario C: crash after the commit is durable but before checkpoint →
    // recovery replays the full create.  The CrashBlockDevice counter shifts by
    // one (fetch_update returns the new value), so the commit-block write is op
    // 12, its flush op 13, and the first checkpoint home-block write op 14.
    // Failing at op 14 (used here as 15 to clear the +1 shift and land on the
    // first checkpoint write) leaves the commit durable, so recovery validates
    // and replays the 6-block transaction.
    {
        let device = Arc::try_new(CreateCrashDevice::new(build_image(), 15))
            .expect("crash-after-commit device");
        let dev: Arc<dyn BlockDevice> = device.clone();
        let fs = Ext2Fs::mount(dev).expect("mount crash-after-commit image");
        let root = fs.root_inode();
        assert!(
            fs.create(
                &root,
                "newfile",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0)
            )
            .is_err(),
            "create must fail when the checkpoint write crashes (committed + poison)"
        );
        drop(root);
        drop(fs);
        check_legacy_parent_log(&device.durable_image());
        let dev2 = Arc::try_new(CreateCrashDevice::new(device.durable_image(), 0))
            .expect("remount device");
        let dev2_dyn: Arc<dyn BlockDevice> = dev2;
        let fs2 = Ext2Fs::mount(dev2_dyn).expect("remount after crash-after-commit");
        assert_state(&fs2, true);
        klog_always!("    Ext2Fs::create crash-after-commit replay passed");
    }

    // Scenario D: coalesced 5-home path.  A subdirectory "sub" at ino 12
    // (inode-table block 6) is the parent; the first free inode is 11 (also
    // block 6), so new+parent share one inode-table block and the FileCreate
    // plan coalesces their edits into a single CoalescedInode home (count 5,
    // not 6).  This exercises the arm of build_metadata_image /
    // metadata_preimage_hash / validate_recovery_file_create that applies and
    // reverses BOTH the new-inode zero+init and the parent mtime/ctime update
    // on one block — the path Scenarios A-C (6-home) do not touch.
    fn build_coalesced_image() -> Vec<u8> {
        let mut image = Vec::new();
        image
            .try_reserve_exact(BLOCKS * BLOCK_SIZE)
            .expect("FileCreate coalesced synthetic image");
        image.resize(BLOCKS * BLOCK_SIZE, 0u8);
        let uuid = [0x5Au8; 16];
        let mut sb: Ext2Superblock = unsafe { core::mem::zeroed() };
        sb.inodes_count = 16;
        sb.blocks_count = BLOCKS as u32;
        sb.free_blocks_count = 11; // 12 minus the sub-dir data block (21)
        sb.free_inodes_count = 5; // 11, 13-16 (ino 12 is the sub dir)
        sb.first_data_block = 1;
        sb.blocks_per_group = BLOCKS as u32;
        sb.frags_per_group = BLOCKS as u32;
        sb.inodes_per_group = 16;
        sb.magic = EXT2_SUPER_MAGIC;
        sb.state = 1;
        sb.rev_level = 1;
        sb.first_ino = 11;
        sb.inode_size = size_of::<Ext2InodeRaw>() as u16;
        sb.feature_compat = EXT3_FEATURE_COMPAT_HAS_JOURNAL;
        sb.feature_incompat = EXT2_FEATURE_INCOMPAT_FILETYPE;
        sb.feature_ro_compat = EXT2_FEATURE_RO_COMPAT_SPARSE_SUPER;
        sb.uuid = [0xA5; 16];
        sb.journal_uuid = uuid;
        sb.journal_inum = JOURNAL_INO;
        put(&mut image, SUPERBLOCK_OFFSET as usize, &sb);

        let desc = Ext2GroupDesc {
            block_bitmap: 3,
            inode_bitmap: 4,
            inode_table: 5,
            free_blocks_count: 11,
            free_inodes_count: 5,
            used_dirs_count: 2, // root + sub
            ..Ext2GroupDesc::default()
        };
        put(&mut image, 2 * BLOCK_SIZE, &desc);

        // Block bitmap (block 3): blocks 1..FIRST_FREE_BLOCK + block 21.
        // Bitmap bit for block N is (N - first_data_block); first_data_block=1.
        for b in 1..FIRST_FREE_BLOCK {
            let bit = (b - 1) as usize;
            image[3 * BLOCK_SIZE + bit / 8] |= 1u8 << (bit % 8);
        }
        let sub_block_bit = (21 - 1) as usize;
        image[3 * BLOCK_SIZE + sub_block_bit / 8] |= 1u8 << (sub_block_bit % 8);
        // Inode bitmap (block 4): inodes 1..=10 + ino 12 allocated.
        for ino in 1..=10u32 {
            let bit = (ino - 1) as usize;
            image[4 * BLOCK_SIZE + bit / 8] |= 1u8 << (bit % 8);
        }
        image[4 * BLOCK_SIZE + (11 / 8) as usize] |= 1u8 << (11 % 8); // ino 12 = bit 11

        // Root inode (ino 2) at block 5, index 1.
        let mut root = Ext2InodeRaw::default();
        root.mode = EXT2_S_IFDIR | 0o755;
        root.size_lo = BLOCK_SIZE as u32;
        root.links_count = 3; // ".", "..", "sub"
        root.blocks_lo = 2;
        root.block[0] = 7;
        put(
            &mut image,
            5 * BLOCK_SIZE + size_of::<Ext2InodeRaw>(),
            &root,
        );

        // Sub-directory inode (ino 12) at block 6, index 11 (offset 384).
        let mut sub = Ext2InodeRaw::default();
        sub.mode = EXT2_S_IFDIR | 0o755;
        sub.size_lo = BLOCK_SIZE as u32;
        sub.links_count = 2;
        sub.blocks_lo = 2;
        sub.block[0] = 21;
        put(
            &mut image,
            6 * BLOCK_SIZE + 3 * size_of::<Ext2InodeRaw>(),
            &sub,
        );

        // Root directory data block (block 7): ".", "..", "sub".
        let dir = &mut image[7 * BLOCK_SIZE..8 * BLOCK_SIZE];
        dir[0..4].copy_from_slice(&2u32.to_le_bytes()); // "." -> root
        dir[4..6].copy_from_slice(&12u16.to_le_bytes());
        dir[6] = 1;
        dir[7] = EXT2_FT_DIR;
        dir[8] = b'.';
        dir[12..16].copy_from_slice(&2u32.to_le_bytes()); // ".." -> root
        dir[16..18].copy_from_slice(&12u16.to_le_bytes());
        dir[18] = 2;
        dir[19] = EXT2_FT_DIR;
        dir[20] = b'.';
        dir[21] = b'.';
        dir[24..28].copy_from_slice(&12u32.to_le_bytes()); // "sub" -> ino 12
        dir[28..30].copy_from_slice(&((BLOCK_SIZE - 24) as u16).to_le_bytes());
        dir[30] = 3;
        dir[31] = EXT2_FT_DIR;
        dir[32] = b's';
        dir[33] = b'u';
        dir[34] = b'b';

        // Sub-directory data block (block 21): ".", "..".
        let subdir = &mut image[21 * BLOCK_SIZE..22 * BLOCK_SIZE];
        subdir[0..4].copy_from_slice(&12u32.to_le_bytes()); // "." -> sub
        subdir[4..6].copy_from_slice(&12u16.to_le_bytes());
        subdir[6] = 1;
        subdir[7] = EXT2_FT_DIR;
        subdir[8] = b'.';
        subdir[12..16].copy_from_slice(&2u32.to_le_bytes()); // ".." -> root
        subdir[16..18].copy_from_slice(&((BLOCK_SIZE - 12) as u16).to_le_bytes());
        subdir[18] = 2;
        subdir[19] = EXT2_FT_DIR;
        subdir[20] = b'.';
        subdir[21] = b'.';

        // Journal inode + superblock (same as build_image).
        let mut jin = Ext2InodeRaw::default();
        jin.mode = EXT2_S_IFREG | 0o600;
        jin.size_lo = (JOURNAL_MAXLEN as usize * BLOCK_SIZE) as u32;
        jin.blocks_lo = (JOURNAL_MAXLEN as usize * 2) as u32;
        for i in 0..JOURNAL_MAXLEN as usize {
            jin.block[i] = JOURNAL_FIRST_PHYS + i as u32;
        }
        put(
            &mut image,
            5 * BLOCK_SIZE + 7 * size_of::<Ext2InodeRaw>(),
            &jin,
        );
        let jsuper = &mut image[JOURNAL_FIRST_PHYS as usize * BLOCK_SIZE
            ..(JOURNAL_FIRST_PHYS as usize + 1) * BLOCK_SIZE];
        write_be_u32(jsuper, 0, JBD2_MAGIC).expect("journal magic");
        write_be_u32(jsuper, 4, JBD2_SUPERBLOCK_V2).expect("journal type");
        write_be_u32(jsuper, JBD2_SUPER_BLOCKSIZE_OFFSET, BLOCK_SIZE as u32).expect("blocksize");
        write_be_u32(jsuper, JBD2_SUPER_MAXLEN_OFFSET, JOURNAL_MAXLEN).expect("maxlen");
        write_be_u32(jsuper, JBD2_SUPER_FIRST_OFFSET, 1).expect("first");
        write_be_u32(jsuper, JBD2_SUPER_SEQUENCE_OFFSET, 1).expect("sequence");
        write_be_u32(jsuper, JBD2_SUPER_START_OFFSET, 0).expect("start");
        write_be_u32(
            jsuper,
            JBD2_SUPER_FEATURE_INCOMPAT_OFFSET,
            JBD2_FEATURE_INCOMPAT_ZERO_INTENT,
        )
        .expect("features");
        jsuper[JBD2_SUPER_UUID_OFFSET..JBD2_SUPER_UUID_OFFSET + 16].copy_from_slice(&uuid);
        write_be_u32(jsuper, JBD2_SUPER_NR_USERS_OFFSET, 1).expect("nr_users");
        image
    }

    // D.1: coalesced happy path — create under "sub", new inode 11 shares
    // block 6 with the parent (ino 12), so the plan is 5-home coalesced.
    {
        let device = Arc::try_new(CreateCrashDevice::new(build_coalesced_image(), 0))
            .expect("coalesced happy-path device");
        let dev: Arc<dyn BlockDevice> = device.clone();
        let fs = Ext2Fs::mount(dev).expect("mount coalesced image");
        let root = fs.root_inode();
        let sub = fs.lookup(&root, "sub").expect("lookup sub");
        assert!(sub.is_dir(), "sub is a directory");
        let new_inode = fs
            .create(
                &sub,
                "newfile",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .expect("coalesced create");
        assert_eq!(new_inode.ino(), NEW_INO as u64, "new inode is 11");
        // New inode (11) and parent (12) both resolve to block 6 → coalesced.
        assert_eq!(
            fs.inode_write_target(NEW_INO).expect("new target").block,
            fs.inode_write_target(12).expect("parent target").block,
            "coalesced: new+parent share one inode-table block"
        );
        assert_eq!(fs.superblock.read().free_inodes_count, 4, "free count 5->4");
        assert_eq!(
            fs.group_descs.read()[0].free_inodes_count as u32,
            4,
            "group free count 5->4"
        );
        assert!(
            fs.inode_is_allocated(NEW_INO).expect("alloc check"),
            "bit set"
        );
        let resolved = fs
            .lookup(&sub, "newfile")
            .expect("lookup newfile under sub");
        assert!(Arc::ptr_eq(&resolved, &new_inode), "cache-canonical Arc");
        let stat = resolved.stat().expect("stat");
        assert!(stat.mode.is_file(), "regular file");
        assert_eq!(stat.mode.to_raw() & 0o7777, 0o600);
        assert_eq!(stat.size, 0);
        assert_eq!(stat.nlink, 1);
        klog_always!("    Ext2Fs::create coalesced 5-home happy path passed");
    }

    // D.2: coalesced crash-after-commit replay — the CoalescedInode recovery
    // arm must reverse both the new-inode zero+init and the parent restore.
    {
        let device = Arc::try_new(CreateCrashDevice::new(build_coalesced_image(), 15))
            .expect("coalesced crash-after-commit device");
        let dev: Arc<dyn BlockDevice> = device.clone();
        let fs = Ext2Fs::mount(dev).expect("mount coalesced crash image");
        let root = fs.root_inode();
        let sub = fs.lookup(&root, "sub").expect("lookup sub");
        assert!(
            fs.create(
                &sub,
                "newfile",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0)
            )
            .is_err(),
            "coalesced create must fail when the checkpoint write crashes"
        );
        drop(sub);
        drop(root);
        drop(fs);
        check_legacy_parent_log(&device.durable_image());
        let dev2 = Arc::try_new(CreateCrashDevice::new(device.durable_image(), 0))
            .expect("remount device");
        let dev2_dyn: Arc<dyn BlockDevice> = dev2;
        let fs2 = Ext2Fs::mount(dev2_dyn).expect("remount after coalesced crash");
        let root2 = fs2.root_inode();
        let sub2 = fs2.lookup(&root2, "sub").expect("lookup sub after replay");
        let nf = fs2
            .lookup(&sub2, "newfile")
            .expect("lookup newfile after replay");
        assert_eq!(nf.ino(), NEW_INO as u64);
        assert_eq!(fs2.superblock.read().free_inodes_count, 4);
        assert!(fs2.inode_is_allocated(NEW_INO).expect("alloc check"));
        let stat = nf.stat().expect("stat");
        assert!(stat.mode.is_file());
        assert_eq!(stat.nlink, 1);
        klog_always!("    Ext2Fs::create coalesced 5-home crash replay passed");
    }

    // ---- Ext2Fs::rename (same-directory, regular-file, NOREPLACE) ----
    // Build an image with a pre-existing regular file "oldfile" at ino 11,
    // allocated and linked as the last dirent in the root dir block (so the
    // dir-data home is the parent's last direct block, matching recovery's
    // re-derivation).
    fn build_rename_image() -> Vec<u8> {
        let mut image = Vec::new();
        image
            .try_reserve_exact(BLOCKS * BLOCK_SIZE)
            .expect("FileRename synthetic image");
        image.resize(BLOCKS * BLOCK_SIZE, 0u8);
        let uuid = [0x5Au8; 16];
        let mut sb: Ext2Superblock = unsafe { core::mem::zeroed() };
        sb.inodes_count = 16;
        sb.blocks_count = BLOCKS as u32;
        sb.free_blocks_count = 12;
        sb.free_inodes_count = 5; // 1..=11 allocated
        sb.first_data_block = 1;
        sb.blocks_per_group = BLOCKS as u32;
        sb.frags_per_group = BLOCKS as u32;
        sb.inodes_per_group = 16;
        sb.magic = EXT2_SUPER_MAGIC;
        sb.state = 1;
        sb.rev_level = 1;
        sb.first_ino = 11;
        sb.inode_size = size_of::<Ext2InodeRaw>() as u16;
        sb.feature_compat = EXT3_FEATURE_COMPAT_HAS_JOURNAL;
        sb.feature_incompat = EXT2_FEATURE_INCOMPAT_FILETYPE;
        sb.feature_ro_compat = EXT2_FEATURE_RO_COMPAT_SPARSE_SUPER;
        sb.uuid = [0xA5; 16];
        sb.journal_uuid = uuid;
        sb.journal_inum = JOURNAL_INO;
        put(&mut image, SUPERBLOCK_OFFSET as usize, &sb);

        let desc = Ext2GroupDesc {
            block_bitmap: 3,
            inode_bitmap: 4,
            inode_table: 5,
            free_blocks_count: 12,
            free_inodes_count: 5,
            used_dirs_count: 1,
            ..Ext2GroupDesc::default()
        };
        put(&mut image, 2 * BLOCK_SIZE, &desc);

        for b in 1..FIRST_FREE_BLOCK {
            let bit = (b - 1) as usize;
            image[3 * BLOCK_SIZE + bit / 8] |= 1u8 << (bit % 8);
        }
        // Inode bitmap: inodes 1..=11 allocated (add bit 10 for ino 11).
        for ino in 1..=10u32 {
            let bit = (ino - 1) as usize;
            image[4 * BLOCK_SIZE + bit / 8] |= 1u8 << (bit % 8);
        }
        image[4 * BLOCK_SIZE + (10 / 8) as usize] |= 1u8 << (10 % 8);

        // Root inode (ino 2) at block 5, index 1.
        let mut root = Ext2InodeRaw::default();
        root.mode = EXT2_S_IFDIR | 0o755;
        root.size_lo = BLOCK_SIZE as u32;
        root.links_count = 2;
        root.blocks_lo = 2;
        root.block[0] = 7;
        put(
            &mut image,
            5 * BLOCK_SIZE + size_of::<Ext2InodeRaw>(),
            &root,
        );

        // "oldfile" inode (ino 11): table-relative offset (11-1)*128 from the
        // inode table start (block 5) → lands in block 6 at offset 256.
        let mut oldfile = Ext2InodeRaw::default();
        oldfile.mode = EXT2_S_IFREG | 0o600;
        oldfile.links_count = 1;
        put(
            &mut image,
            5 * BLOCK_SIZE + 10 * size_of::<Ext2InodeRaw>(),
            &oldfile,
        );

        // Root dir block (block 7): "." (rec_len 12), ".." (rec_len 12),
        // "oldfile" (rec_len = block_size - 24, extends to block end).
        let dir = &mut image[7 * BLOCK_SIZE..8 * BLOCK_SIZE];
        dir[0..4].copy_from_slice(&2u32.to_le_bytes());
        dir[4..6].copy_from_slice(&12u16.to_le_bytes());
        dir[6] = 1;
        dir[7] = EXT2_FT_DIR;
        dir[8] = b'.';
        dir[12..16].copy_from_slice(&2u32.to_le_bytes());
        dir[16..18].copy_from_slice(&12u16.to_le_bytes());
        dir[18] = 2;
        dir[19] = EXT2_FT_DIR;
        dir[20] = b'.';
        dir[21] = b'.';
        let old_rec_len = (BLOCK_SIZE - 24) as u16;
        dir[24..28].copy_from_slice(&11u32.to_le_bytes()); // oldfile -> ino 11
        dir[28..30].copy_from_slice(&old_rec_len.to_le_bytes());
        dir[30] = 7; // "oldfile" length
        dir[31] = EXT2_FT_REG_FILE;
        dir[32] = b'o';
        dir[33] = b'l';
        dir[34] = b'd';
        dir[35] = b'f';
        dir[36] = b'i';
        dir[37] = b'l';
        dir[38] = b'e';

        // Journal inode + superblock (same as build_image).
        let mut jin = Ext2InodeRaw::default();
        jin.mode = EXT2_S_IFREG | 0o600;
        jin.size_lo = (JOURNAL_MAXLEN as usize * BLOCK_SIZE) as u32;
        jin.blocks_lo = (JOURNAL_MAXLEN as usize * 2) as u32;
        for i in 0..JOURNAL_MAXLEN as usize {
            jin.block[i] = JOURNAL_FIRST_PHYS + i as u32;
        }
        put(
            &mut image,
            5 * BLOCK_SIZE + 7 * size_of::<Ext2InodeRaw>(),
            &jin,
        );
        let jsuper = &mut image[JOURNAL_FIRST_PHYS as usize * BLOCK_SIZE
            ..(JOURNAL_FIRST_PHYS as usize + 1) * BLOCK_SIZE];
        write_be_u32(jsuper, 0, JBD2_MAGIC).expect("journal magic");
        write_be_u32(jsuper, 4, JBD2_SUPERBLOCK_V2).expect("journal type");
        write_be_u32(jsuper, JBD2_SUPER_BLOCKSIZE_OFFSET, BLOCK_SIZE as u32).expect("blocksize");
        write_be_u32(jsuper, JBD2_SUPER_MAXLEN_OFFSET, JOURNAL_MAXLEN).expect("maxlen");
        write_be_u32(jsuper, JBD2_SUPER_FIRST_OFFSET, 1).expect("first");
        write_be_u32(jsuper, JBD2_SUPER_SEQUENCE_OFFSET, 1).expect("sequence");
        write_be_u32(jsuper, JBD2_SUPER_START_OFFSET, 0).expect("start");
        write_be_u32(
            jsuper,
            JBD2_SUPER_FEATURE_INCOMPAT_OFFSET,
            JBD2_FEATURE_INCOMPAT_ZERO_INTENT,
        )
        .expect("features");
        jsuper[JBD2_SUPER_UUID_OFFSET..JBD2_SUPER_UUID_OFFSET + 16].copy_from_slice(&uuid);
        write_be_u32(jsuper, JBD2_SUPER_NR_USERS_OFFSET, 1).expect("nr_users");
        image
    }

    fn assert_rename_state(fs: &Arc<Ext2Fs>, renamed: bool) {
        let root = fs.root_inode();
        match fs.lookup(&root, "newfile") {
            Ok(inode) => {
                assert!(renamed, "newfile must be absent when rename rolled back");
                assert_eq!(inode.ino(), NEW_INO as u64, "newfile resolves to ino 11");
            }
            Err(FsError::NotFound) => {
                assert!(!renamed, "newfile must be present when rename replayed");
            }
            Err(e) => panic!("unexpected newfile lookup: {:?}", e),
        }
        match fs.lookup(&root, "oldfile") {
            Ok(_) => assert!(!renamed, "oldfile must be gone after rename"),
            Err(FsError::NotFound) => assert!(renamed, "oldfile must remain when rolled back"),
            Err(e) => panic!("unexpected oldfile lookup: {:?}", e),
        }
        // The inode (11) remains allocated either way (rename doesn't free it).
        assert!(
            fs.inode_is_allocated(NEW_INO).expect("alloc check"),
            "ino 11 stays allocated across rename/rollback"
        );
    }

    // A mountable malformed parent must never produce a committed intent that
    // recovery rejects. Exercise both the legacy and namespace writer paths.
    for misaligned in [false, true] {
        let mut image = build_rename_image();
        let inode = 5 * BLOCK_SIZE + size_of::<Ext2InodeRaw>();
        if misaligned {
            image[inode + 4..inode + 8].copy_from_slice(&((BLOCK_SIZE - 1) as u32).to_le_bytes());
        } else {
            image[inode + 26..inode + 28].copy_from_slice(&1u16.to_le_bytes());
        }
        let device = Arc::try_new(CreateCrashDevice::new(image.clone(), 0)).unwrap();
        let fs = Ext2Fs::mount(device.clone()).expect("malformed parent read admission");
        // Clean mount may enroll the private journal feature. The attempted
        // mutations themselves must perform no write or flush after admission.
        let before = device.operation.load(Ordering::Acquire);
        let image = device.durable_image();
        let root = fs.root_inode();
        for mode in [FileMode::regular(0o600), FileMode::directory(0o700)] {
            assert!(fs
                .create(&root, "new", mode, &crate::topology::write().setup(0, 0))
                .is_err());
        }
        assert!(fs
            .symlink(
                &root,
                "link",
                "target",
                &crate::topology::write().setup(0, 0)
            )
            .is_err());
        assert!(fs
            .rename(
                &root,
                "oldfile",
                &root,
                "newfile",
                true,
                NEW_INO as u64,
                None,
                &crate::topology::write().setup(0, 0)
            )
            .is_err());
        assert!(fs
            .unlink(
                &root,
                "oldfile",
                NEW_INO as u64,
                Some(false),
                &crate::topology::write().setup(0, 0)
            )
            .is_err());
        let parent = root.as_any().downcast_ref::<Ext2Inode>().unwrap();
        let _write = parent.write_lock.lock();
        let mut raw = parent.raw.write();
        let _meta = fs.meta_lock.lock();
        let mut journal = fs.journal.lock();
        let mut scratch = Ext2MutationScratch::try_new(BLOCK_SIZE as u32).unwrap();
        assert!(fs
            .grow_directory(parent, &mut raw, journal.as_mut().unwrap(), &mut scratch)
            .is_err());
        assert_eq!(device.operation.load(Ordering::Acquire), before);
        assert_eq!(device.durable_image(), image);
    }

    // Scenario E: rename happy path — "oldfile" → "newfile" in place.
    {
        let device =
            Arc::try_new(CreateCrashDevice::new(build_rename_image(), 0)).expect("rename device");
        let dev: Arc<dyn BlockDevice> = device.clone();
        let fs = Ext2Fs::mount(dev).expect("mount rename image");
        let root = fs.root_inode();
        let old = fs.lookup(&root, "oldfile").expect("oldfile exists");
        assert_eq!(old.ino(), NEW_INO as u64);
        fs.rename(
            &root,
            "oldfile",
            &root,
            "newfile",
            true,
            NEW_INO as u64,
            None,
            &crate::topology::write().setup(0, 0),
        )
        .expect("rename happy path");
        let new = fs
            .lookup(&root, "newfile")
            .expect("newfile exists after rename");
        assert_eq!(new.ino(), NEW_INO as u64, "newfile is the same inode");
        assert!(matches!(
            fs.lookup(&root, "oldfile"),
            Err(FsError::NotFound)
        ));
        assert!(Arc::ptr_eq(&old, &new), "cache-canonical Arc unchanged");
        // NOREPLACE: renaming onto an existing name must fail.
        assert!(fs
            .rename(
                &root,
                "newfile",
                &root,
                "newfile",
                true,
                NEW_INO as u64,
                None,
                &crate::topology::write().setup(0, 0),
            )
            .is_err());
        klog_always!("    Ext2Fs::rename happy path passed");
    }

    // Scenario F: crash after the rename commit is durable but before
    // checkpoint → recovery replays the rename.  The CrashBlockDevice op
    // counter (fetch_update returns the new value) makes the commit write +
    // its flush land at op 10 for the 2-home rename tx; the first checkpoint
    // home write is op 11.  Failing at op 11 leaves the commit durable.
    for dirty in [false, true] {
        for boundary in [0, 11] {
            let mut image = build_rename_image();
            if dirty {
                image[7 * BLOCK_SIZE + 40..8 * BLOCK_SIZE].fill(0xA5);
            }
            let device =
                Arc::try_new(CreateCrashDevice::new(image, boundary)).expect("rename crash device");
            let dev: Arc<dyn BlockDevice> = device.clone();
            let fs = Ext2Fs::mount(dev).expect("mount rename crash image");
            let root = fs.root_inode();
            assert!(
                fs.rename(
                    &root,
                    "oldfile",
                    &root,
                    "newfile",
                    true,
                    NEW_INO as u64,
                    None,
                    &crate::topology::write().setup(0, 0),
                )
                .is_err()
                    == (boundary != 0),
                "rename result must match the injected checkpoint fault"
            );
            drop(root);
            drop(fs);
            check_legacy_parent_log(&device.durable_image());
            let dev2 = Arc::try_new(CreateCrashDevice::new(device.durable_image(), 0))
                .expect("remount device");
            let dev2_dyn: Arc<dyn BlockDevice> = dev2.clone();
            let fs2 = Ext2Fs::mount(dev2_dyn).expect("remount after rename crash");
            assert_rename_state(&fs2, true);
            if dirty {
                assert!(dev2.durable_image()[7 * BLOCK_SIZE + 40..8 * BLOCK_SIZE]
                    .iter()
                    .all(|b| *b == 0xA5));
            }
            klog_always!("    Ext2Fs::rename crash-after-commit replay passed");
        }
    }

    // Real create, descriptor stat, remount and committed-journal replay
    // must preserve all 32 owner bits, including parent-setgid inheritance.
    const CREATOR_UID: u32 = 0x0001_fffe;
    const CREATOR_GID: u32 = 0xffff_0001;
    const PARENT_UID: u32 = 0x1234_5678;
    const PARENT_GID: u32 = 0x8765_4321;
    for inherit_group in [false, true] {
        for fail_at in [0, 15] {
            let expected_gid = if inherit_group {
                PARENT_GID
            } else {
                CREATOR_GID
            };
            let device = Arc::try_new(CreateCrashDevice::new(
                build_owned_image(EXT2_OS_LINUX, PARENT_UID, PARENT_GID, inherit_group),
                fail_at,
            ))
            .expect("owner-ID fixture device");
            let fs = Ext2Fs::mount(device.clone()).expect("mount owner-ID fixture");
            let parent = fs.root_inode();
            let parent_stat = parent.stat().expect("parent owner IDs");
            assert_eq!((parent_stat.uid, parent_stat.gid), (PARENT_UID, PARENT_GID));
            let created = fs.create(
                &parent,
                "owned",
                FileMode::regular(0o600),
                &crate::topology::write().setup(CREATOR_UID, CREATOR_GID),
            );
            if fail_at == 0 {
                let stat = created
                    .as_ref()
                    .expect("create with full host IDs")
                    .stat()
                    .unwrap();
                assert_eq!((stat.uid, stat.gid), (CREATOR_UID, expected_gid));
                assert_eq!(stat.mode.perm, 0o600);
            } else {
                assert!(created.is_err(), "checkpoint fault must be reported");
            }
            drop(created);
            drop(parent);
            drop(fs);
            let recovered_device = Arc::try_new(CreateCrashDevice::new(device.durable_image(), 0))
                .expect("owner-ID remount device");
            let recovered = Ext2Fs::mount(recovered_device).expect("remount/replay full owner IDs");
            let inode = recovered
                .lookup(&recovered.root_inode(), "owned")
                .expect("recovered owned file");
            let stat = inode.stat().expect("recovered inode stat");
            assert_eq!((stat.uid, stat.gid), (CREATOR_UID, expected_gid));
            let descriptor = inode
                .open(
                    OpenFlags::new(OpenFlags::O_RDONLY),
                    PreparedFileHandle::try_new()
                        .unwrap()
                        .bind_filesystem(recovered.clone()),
                )
                .unwrap();
            let stat = descriptor.stat().expect("descriptor stat retains host IDs");
            assert_eq!((stat.uid, stat.gid), (CREATOR_UID, expected_gid));
            let raw = recovered
                .read_inode_raw(NEW_INO)
                .expect("owner-ID disk encoding");
            assert_eq!(
                (raw.uid, raw.gid),
                (CREATOR_UID as u16, expected_gid as u16)
            );
            assert_eq!(&raw.osd2[4..6], &((CREATOR_UID >> 16) as u16).to_le_bytes());
            assert_eq!(
                &raw.osd2[6..8],
                &((expected_gid >> 16) as u16).to_le_bytes()
            );
        }
    }
    klog_always!("    KSA-014 Ext2 full owner IDs/setgid/remount/replay passed");

    // No non-Linux OS tail may be written or upgraded as a Linux inode layout.
    // Read-only legacy inspection deliberately exposes only the common low IDs.
    for creator_os in [1, 2, 3, 4, u32::MAX] {
        let image = build_owned_image(creator_os, PARENT_UID, PARENT_GID, false);
        let device = Arc::try_new(CreateCrashDevice::new(image.clone(), 0)).unwrap();
        let dev: Arc<dyn BlockDevice> = device.clone();
        assert!(matches!(Ext2Fs::mount(dev), Err(FsError::NotSupported)));
        assert_eq!(device.operation.load(Ordering::Acquire), 0);
        assert_eq!(device.durable_image(), image);
        if creator_os <= 2 {
            let readonly = Arc::try_new(CreateCrashDevice::with_read_only(image, 0, true)).unwrap();
            let fs = Ext2Fs::mount(readonly.clone()).expect("read-only legacy OS inspection");
            let parent = fs.root_inode();
            let stat = parent.stat().unwrap();
            assert_eq!(
                (stat.uid, stat.gid),
                (PARENT_UID & 0xffff, PARENT_GID & 0xffff)
            );
            assert!(matches!(
                fs.create(
                    &parent,
                    "denied",
                    FileMode::regular(0o600),
                    &crate::topology::write().setup(CREATOR_UID, CREATOR_GID)
                ),
                Err(FsError::ReadOnly)
            ));
            assert_eq!(readonly.operation.load(Ordering::Acquire), 0);
        }
    }
    klog_always!("    KSA-014 Ext2 unsupported OS writes rejected before mutation");
}

/// Exclusive mount lease preventing concurrent live block-backed filesystem mounts
/// (`Ext2Fs`, `Fat32Fs`) from sharing the same underlying `BlockDevice` OR mounting
/// both a whole disk and one of its partitions simultaneously (split-brain /
/// live-metadata corruption protection). Released automatically on drop.
pub(crate) struct BlockMountLease {
    key: usize,
    parent_key: usize,
    /// Optional mounted `BlockDevice` handle whose DM mount-holder lease is
    /// released automatically when this `BlockMountLease` drops.
    dm_holder: Option<Arc<dyn BlockDevice>>,
}

static ACTIVE_BLOCK_MOUNTS: Mutex<[(usize, usize); 64]> = Mutex::new([(0usize, 0usize); 64]);

impl BlockMountLease {
    pub(crate) fn acquire(key: usize) -> Result<Self, FsError> {
        Self::acquire_with_parent(key, 0)
    }

    pub(crate) fn acquire_with_parent(key: usize, parent_key: usize) -> Result<Self, FsError> {
        Self::acquire_inner(key, parent_key, None)
    }

    /// Acquire a mount lease for `dev`, additionally claiming a `DmDevice`
    /// mount-holder lease (preventing removal or logical sector-size changes
    /// while mounted) when `dev` (or its parent whole disk) is a DM device.
    pub(crate) fn acquire_for_device(
        dev: &Arc<dyn BlockDevice>,
        key: usize,
        parent_key: usize,
    ) -> Result<Self, FsError> {
        let dm_holder = if let Some(dm) = dev.as_dm_device() {
            dm.try_acquire_mount_holder().map_err(|_| FsError::Busy)?;
            Some(Arc::clone(dev))
        } else if let Some(parent_dev) = dev.parent_name().and_then(block::get_device) {
            if let Some(dm) = parent_dev.as_dm_device() {
                dm.try_acquire_mount_holder().map_err(|_| FsError::Busy)?;
                Some(parent_dev)
            } else {
                None
            }
        } else {
            None
        };
        match Self::acquire_inner(key, parent_key, dm_holder) {
            Ok(lease) => Ok(lease),
            Err(e) => Err(e),
        }
    }

    fn acquire_inner(
        key: usize,
        parent_key: usize,
        dm_holder: Option<Arc<dyn BlockDevice>>,
    ) -> Result<Self, FsError> {
        if key == 0 {
            if let Some(ref d) = dm_holder {
                if let Some(dm) = d.as_dm_device() {
                    dm.release_mount_holder();
                }
            }
            return Err(FsError::Invalid);
        }
        let mut slots = ACTIVE_BLOCK_MOUNTS.lock();
        if slots.iter().any(|&(ek, ep)| {
            ek != 0
                && (ek == key || (parent_key != 0 && ek == parent_key) || (ep != 0 && ep == key))
        }) {
            drop(slots);
            if let Some(ref d) = dm_holder {
                if let Some(dm) = d.as_dm_device() {
                    dm.release_mount_holder();
                }
            }
            return Err(FsError::Busy);
        }
        let Some(empty) = slots.iter_mut().find(|slot| slot.0 == 0) else {
            drop(slots);
            if let Some(ref d) = dm_holder {
                if let Some(dm) = d.as_dm_device() {
                    dm.release_mount_holder();
                }
            }
            return Err(FsError::NoMem);
        };
        *empty = (key, parent_key);
        Ok(Self {
            key,
            parent_key,
            dm_holder,
        })
    }

    pub(crate) fn is_tree_mounted(key: usize) -> bool {
        if key == 0 {
            return false;
        }
        let slots = ACTIVE_BLOCK_MOUNTS.lock();
        Self::slots_contain_tree(&slots, key)
    }

    #[inline]
    pub(crate) fn slots_contain_tree(slots: &[(usize, usize); 64], key: usize) -> bool {
        key != 0 && slots.iter().any(|&(ek, ep)| ek == key || ep == key)
    }

    /// Execute `f` while holding `ACTIVE_BLOCK_MOUNTS` so loop-device state
    /// transitions cannot race with concurrent `BlockMountLease::acquire_with_parent`.
    pub(crate) fn with_table_lock<R>(f: impl FnOnce(&[(usize, usize); 64]) -> R) -> R {
        let slots = ACTIVE_BLOCK_MOUNTS.lock();
        f(&slots)
    }
}

impl Drop for BlockMountLease {
    fn drop(&mut self) {
        {
            let mut slots = ACTIVE_BLOCK_MOUNTS.lock();
            for slot in slots.iter_mut() {
                if slot.0 == self.key {
                    *slot = (0, 0);
                    break;
                }
            }
        }
        crate::loopdev::on_block_mount_released(self.key, self.parent_key);
        if let Some(ref dev) = self.dm_holder {
            if let Some(dm) = dev.as_dm_device() {
                dm.release_mount_holder();
            }
        }
    }
}

/// Ext2 filesystem instance
pub struct Ext2Fs {
    fs_id: u64,
    dev: Arc<dyn BlockDevice>,
    /// Superblock (protected for write updates)
    superblock: RwLock<Ext2Superblock>,
    /// Block group descriptor table
    group_descs: RwLock<Vec<Ext2GroupDesc>>,
    block_size: u32,
    /// Cached validated sector size.  Validated once at mount time
    /// to be non-zero and power-of-two.  Instance methods use this instead of
    /// calling `dev.sector_size()` directly, eliminating division-by-zero risk.
    sector_size: u64,
    /// Cached immutable copy of `blocks_count` for lock-free block
    /// validation.  In ext2 the total block count is fixed at mkfs time.
    blocks_count: u32,
    blocks_per_group: u32,
    inodes_per_group: u32,
    inode_size: u16,
    root: RwLock<Option<Arc<Ext2Inode>>>,
    /// Canonical `(filesystem, inode-number) -> Arc<Ext2Inode>` identity.
    inode_cache: WeakArcCache<Ext2Inode>,
    orphan_lock: Mutex<()>,
    /// Serialize metadata updates requiring read-modify-write
    meta_lock: Mutex<()>,
    /// Validated internal JBD2 journal. `None` is rigorously read-only: no
    /// data write may begin without a redo-log transaction for its inode home.
    journal: Mutex<Option<Ext2Journal>>,
    /// Validated block set owned by the resize inode (including its indirect
    /// mapping nodes). These remain reserved even if a corrupt block bitmap
    /// advertises them as free.
    resize_reserved_blocks: RwLock<Vec<u32>>,
    /// Sticky same-boot fail-stop after an ambiguous in-place write result.
    /// Fallible metadata and data operations are rejected until remount instead
    /// of trusting stale inode/page-cache state.
    io_faulted: AtomicBool,
    /// Ordinary inode mapping bytes admitted by the complete ownership proof.
    /// meta_lock serializes checks and committed updates; replay initializes it
    /// from the proved post-image rather than applying a second delta.
    mapping_bytes: AtomicUsize,
    self_ref: Mutex<Option<Weak<Ext2Fs>>>,
    /// Post-mount write-through metadata block cache (4 KiB coalescing devices).
    meta_cache: Mutex<MetadataBlockCache>,
    meta_cache_enabled: AtomicBool,
    /// Committed-but-uncheckpointed metadata post-images for the active JBD2
    /// epoch (checked before `meta_cache` and disk on reads).
    pending_checkpoint: Mutex<PendingCheckpointBuffer>,
    pending_checkpoint_count: AtomicUsize,
    /// Monotonic timestamp (ms) of the last `sync()` call for burst-aware
    /// delayed checkpointing (isolated syncs checkpoint cleanly to `s_start=0`;
    /// sustained bursts within `SYNC_BURST_WINDOW_MS` amortize checkpoints
    /// across the JBD2 ring while remaining 100% durable after commit Flush #2).
    last_sync_ms: AtomicU64,
    /// Total buffered dirty 4 KiB pages currently held across all inodes.
    dirty_pages_total: AtomicUsize,
    /// Leaf-locked strong pins for linked inodes carrying buffered dirty writes,
    /// preserving close()+open() read coherence until sync/writeback/unlink.
    dirty_inodes: Mutex<Vec<DirtyInodeEntry>>,
    /// On-disk block group descriptor stride (32 bytes for ext2/ext3, 64 bytes for ext4 64bit).
    group_desc_size: usize,
    /// Exclusive mount lease on the backing block device (prevents double-mount
    /// split-brain corruption; released on Drop).
    _mount_lease: Option<BlockMountLease>,
}

impl Ext2Fs {
    #[inline]
    fn ensure_io_healthy(&self) -> Result<(), FsError> {
        if self.io_faulted.load(Ordering::Acquire) {
            Err(FsError::Io)
        } else {
            Ok(())
        }
    }

    /// Build the default extra inode tail bytes (bytes `[128..inode_size]`) for
    /// a freshly allocated inode, setting `i_extra_isize` when
    /// `EXT4_FEATURE_RO_COMPAT_EXTRA_ISIZE` is enabled.
    pub(super) fn new_inode_tail(&self) -> Result<[u8; 128], FsError> {
        let mut tail = [0u8; 128];
        let tail_len = usize::from(self.inode_size)
            .checked_sub(size_of::<Ext2InodeRaw>())
            .filter(|len| *len <= 128)
            .ok_or(FsError::NotSupported)?;
        let sb = self.superblock.read();
        if tail_len >= 2 && (sb.feature_ro_compat & EXT4_FEATURE_RO_COMPAT_EXTRA_ISIZE) != 0 {
            let want = sb.want_extra_isize().max(sb.min_extra_isize());
            if usize::from(want) > tail_len {
                return Err(FsError::Invalid);
            }
            if want != 0 {
                tail[0..2].copy_from_slice(&want.to_le_bytes());
            }
        }
        Ok(tail)
    }

    /// Mount an ext2/ext4 filesystem from a block device, acquiring an exclusive
    /// mount lease keyed by the device's `Arc` identity.
    pub fn mount(dev: Arc<dyn BlockDevice>) -> Result<Arc<Self>, FsError> {
        let lease_key = Arc::as_ptr(&dev) as *const () as usize;
        Self::mount_with_lease_key(dev, lease_key)
    }

    /// Mount an ext2/ext4 filesystem using an explicit underlying-device lease
    /// key (used by `MS_RDONLY` wrapper mounts so they share exclusivity with
    /// the wrapped `BlockDevice`).
    pub fn mount_with_lease_key(
        dev: Arc<dyn BlockDevice>,
        lease_key: usize,
    ) -> Result<Arc<Self>, FsError> {
        Self::mount_with_lease_keys(dev, lease_key, 0)
    }

    pub fn mount_with_lease_keys(
        dev: Arc<dyn BlockDevice>,
        lease_key: usize,
        parent_lease_key: usize,
    ) -> Result<Arc<Self>, FsError> {
        let mount_lease = BlockMountLease::acquire_for_device(&dev, lease_key, parent_lease_key)?;
        // Read superblock
        let (superblock, block_size) = Self::read_super(&dev)?;

        // Validate sector size early and cache it.
        // This ensures all subsequent I/O methods can divide by sector_size safely.
        let sector_size = validated_sector_size(&*dev)?;
        if (block_size as u64) % sector_size != 0 {
            return Err(FsError::Invalid);
        }
        let device_bytes = dev
            .capacity_sectors()
            .checked_mul(sector_size)
            .ok_or(FsError::Invalid)?;
        let filesystem_bytes = (superblock.blocks_count as u64)
            .checked_mul(block_size as u64)
            .ok_or(FsError::Invalid)?;
        if device_bytes < filesystem_bytes {
            return Err(FsError::Invalid);
        }

        // Load block group descriptors. When an internal journal is present and
        // EXT3_FEATURE_INCOMPAT_RECOVER is set, defer mutable group counter
        // upper-bound checks until after journal recovery so a torn checkpoint
        // of a 16-bit counter does not prevent mount-time journal replay.
        let allow_torn_counters = (superblock.feature_compat & EXT3_FEATURE_COMPAT_HAS_JOURNAL)
            != 0
            && (superblock.feature_incompat & EXT3_FEATURE_INCOMPAT_RECOVER) != 0;
        let group_descs =
            Self::load_group_descs_inner(&dev, &superblock, block_size, allow_torn_counters)?;

        let inode_size = if superblock.rev_level >= 1 {
            let raw = superblock.inode_size;
            let raw32 = raw as u32;

            // Validate on-disk inode_size from untrusted superblock.
            //  - Must be at least the base on-disk inode structure (128 bytes)
            //  - Must not exceed block_size (inodes cannot span blocks)
            //  - block_size must be evenly divisible by inode_size (no partial
            //    inodes at end of inode-table block)
            if raw32 < size_of::<Ext2InodeRaw>() as u32
                || raw32 > block_size
                || block_size % raw32 != 0
            {
                return Err(FsError::Invalid);
            }

            raw
        } else {
            128 // Rev 0 uses fixed 128-byte inodes
        };

        let group_desc_size = superblock.desc_size()?;
        // overflow-safe ID allocation (standardized per R105-5 pattern)
        let fs_id = crate::identity::allocate_fs_id()?;

        let fs = Arc::try_new(Self {
            fs_id,
            dev,
            superblock: RwLock::new(superblock),
            group_descs: RwLock::new(group_descs),
            block_size,
            sector_size,
            blocks_count: superblock.blocks_count,
            blocks_per_group: superblock.blocks_per_group,
            inodes_per_group: superblock.inodes_per_group,
            inode_size,
            root: RwLock::new(None),
            inode_cache: WeakArcCache::new(),
            orphan_lock: Mutex::new(()),
            meta_lock: Mutex::new(()),
            journal: Mutex::new(None),
            resize_reserved_blocks: RwLock::new(Vec::new()),
            io_faulted: AtomicBool::new(false),
            mapping_bytes: AtomicUsize::new(0),
            self_ref: Mutex::new(None),
            meta_cache: Mutex::new(MetadataBlockCache::new()),
            meta_cache_enabled: AtomicBool::new(false),
            pending_checkpoint: Mutex::new(PendingCheckpointBuffer::new()),
            pending_checkpoint_count: AtomicUsize::new(0),
            last_sync_ms: AtomicU64::new(0),
            dirty_pages_total: AtomicUsize::new(0),
            dirty_inodes: Mutex::new(Vec::new()),
            group_desc_size,
            _mount_lease: Some(mount_lease),
        })
        .map_err(|_| FsError::NoMem)?;

        // Store self reference
        *fs.self_ref.lock() = Some(Arc::downgrade(&fs));

        fs.initialize_resize_inode_reservations()?;

        // Recover an active internal journal before the root inode
        // or filesystem object can be published to VFS callers.
        fs.initialize_journal()?;
        fs.reap_orphans()?;

        // Load root inode
        let root = fs.load_inode(EXT2_ROOT_INO)?;
        *fs.root.write() = Some(root);

        // Enable post-mount write-through metadata caching only after recovery
        // and mount validation have completed cleanly.
        if fs.block_size as usize == PAGE_SIZE && fs.dev.supports_coalesced_write() {
            fs.meta_cache_enabled.store(true, Ordering::Release);
        }

        Ok(fs)
    }

    /// Read and validate superblock
    fn read_super(dev: &Arc<dyn BlockDevice>) -> Result<(Ext2Superblock, u32), FsError> {
        // Use validated_sector_size() instead of raw cast.
        let sector_size = validated_sector_size(&**dev)?;
        let start_sector = SUPERBLOCK_OFFSET / sector_size;
        let offset_in_sector =
            usize::try_from(SUPERBLOCK_OFFSET % sector_size).map_err(|_| FsError::Invalid)?;
        let bytes_needed = offset_in_sector
            .checked_add(size_of::<Ext2Superblock>())
            .ok_or(FsError::Invalid)?;
        let sector_size_usize = usize::try_from(sector_size).map_err(|_| FsError::Invalid)?;
        let sectors_needed = bytes_needed
            .checked_add(sector_size_usize - 1)
            .ok_or(FsError::Invalid)?
            / sector_size_usize;
        let read_len = sectors_needed
            .checked_mul(sector_size_usize)
            .ok_or(FsError::Invalid)?;

        // Fallible superblock buffer allocation (1024 bytes).
        // Mount is a recoverable path — OOM here returns FsError::NoSpace instead of aborting.
        let mut buf = Vec::new();
        buf.try_reserve_exact(read_len)
            .map_err(|_| FsError::NoMem)?;
        buf.resize(read_len, 0u8);
        // A newly published virtio device can report a transient queue-full or
        // DMA-allocation condition for the first metadata request immediately
        // after its probe. Retry only those explicitly transient block errors;
        // short reads and all media/device errors remain a mount failure. This
        // keeps an unavailable or corrupt filesystem fail-closed while avoiding
        // a one-shot probe race that leaves /mnt on the ramfs fallback.
        read_mount_metadata_with_retry(|target| dev.read_sync(start_sector, target), &mut buf)?;

        // Parse superblock
        // Use read_unaligned to avoid UB on unaligned access.
        // Vec<u8> only guarantees 1-byte alignment, not the 4-byte alignment
        // that Ext2Superblock requires.
        let super_bytes = buf
            .get(offset_in_sector..bytes_needed)
            .ok_or(FsError::Invalid)?;
        let sb: Ext2Superblock =
            unsafe { core::ptr::read_unaligned(super_bytes.as_ptr() as *const _) };

        // Validate magic
        if sb.magic != EXT2_SUPER_MAGIC {
            return Err(FsError::Invalid);
        }
        // Reject unsupported inode OS tails before any recovery or
        // mount-time journal write. Read-only legacy inspection uses low IDs.
        if !dev.is_read_only() && sb.creator_os != EXT2_OS_LINUX {
            return Err(FsError::NotSupported);
        }
        if sb.feature_incompat & !EXT2_SUPPORTED_INCOMPAT != 0 {
            return Err(FsError::NotSupported);
        }
        if sb.has_64bit() {
            if sb.blocks_count_hi() != 0
                || sb.r_blocks_count_hi() != 0
                || sb.free_blocks_count_hi() != 0
            {
                return Err(FsError::NotSupported);
            }
            let _ = sb.desc_size()?;
        }
        if (sb.feature_ro_compat & EXT4_FEATURE_RO_COMPAT_EXTRA_ISIZE) != 0 {
            let eff_inode_size = if sb.rev_level >= 1 {
                sb.inode_size
            } else {
                128
            };
            let tail_space = usize::from(eff_inode_size).saturating_sub(size_of::<Ext2InodeRaw>());
            if usize::from(sb.min_extra_isize()) > tail_space {
                return Err(FsError::Invalid);
            }
        }
        let has_journal = (sb.feature_compat & EXT3_FEATURE_COMPAT_HAS_JOURNAL) != 0;
        if (sb.feature_incompat & EXT3_FEATURE_INCOMPAT_RECOVER) != 0 && !has_journal {
            return Err(FsError::Invalid);
        }
        if !dev.is_read_only() && !has_journal {
            // Plain Ext2 has no redo log with which to make the
            // ordered data write and the following inode-table update one
            // crash-consistent operation.  Same-boot poisoning cannot repair
            // an already durable data mutation after power loss, so writable
            // devices fail closed at mount.  A block device explicitly
            // exported read-only remains fully usable for inspection.
            return Err(FsError::NotSupported);
        }
        if !dev.is_read_only() && sb.feature_ro_compat & !EXT3_SUPPORTED_RO_COMPAT != 0 {
            // RO_COMPAT means an implementation that does not understand the
            // bit may inspect the image read-only, but must never update it.
            // This applies equally to plain Ext2 and journaled Ext3 images.
            return Err(FsError::NotSupported);
        }
        if sb.last_orphan != 0
            && (!has_journal || sb.last_orphan > sb.inodes_count || dev.is_read_only())
        {
            return Err(FsError::NotSupported);
        }
        if has_journal && (sb.rev_level < 1 || sb.journal_inum == 0 || sb.journal_dev != 0) {
            // Only the standard internal journal inode is supported. External
            // journals require a second independently ordered block device.
            return Err(FsError::NotSupported);
        }

        // Use checked_shl to prevent overflow on crafted log_block_size.
        // A malicious superblock with log_block_size >= 22 would cause panic.
        let block_size = 1024u32
            .checked_shl(sb.log_block_size)
            .ok_or(FsError::Invalid)?;

        // Validate block size (1K-64K)
        if block_size < 1024 || block_size > 65536 {
            return Err(FsError::Invalid);
        }

        // Validate first_data_block consistency with block_size.
        //
        // Per ext2 specification:
        // - For 1KiB block size: first_data_block MUST be 1 (boot block + superblock occupy block 0-1)
        // - For larger block sizes: first_data_block MUST be 0 (superblock fits in block 0)
        //
        // Mismatched values indicate either corruption or a malicious image attempting
        // to exploit block-group geometry calculations.
        let expected_first_data_block = if block_size == 1024 { 1 } else { 0 };
        if sb.first_data_block != expected_first_data_block {
            return Err(FsError::Invalid);
        }

        // Validate critical superblock fields to prevent DoS.
        //
        // A malicious superblock can cause:
        // - Division by zero if blocks_per_group or inodes_per_group is 0
        // - Massive allocation if groups_count is unbounded
        // - Out-of-bounds access via crafted group descriptors
        //
        // Minimum reasonable values:
        // - blocks_per_group: at least 8 blocks (8 * 1024 = 8KB minimum)
        // - inodes_per_group: at least 1 inode
        // - blocks_count: at least 1 block
        if sb.blocks_per_group == 0 || sb.blocks_per_group < 8 {
            return Err(FsError::Invalid);
        }
        if sb.inodes_per_group == 0 || sb.inodes_count < EXT2_ROOT_INO {
            return Err(FsError::Invalid);
        }
        if sb.blocks_count == 0 {
            return Err(FsError::Invalid);
        }

        // Validate blocks_per_group/inodes_per_group against bitmap capacity.
        //
        // Each block bitmap and inode bitmap is exactly one block in size.
        // A block can only describe block_size * 8 entries (1 bit per entry).
        // Values beyond this limit describe on-disk bitmaps inconsistently and
        // can drive later metadata readers beyond their validated buffers.
        let max_bitmap_entries = block_size.saturating_mul(8);
        if sb.blocks_per_group > max_bitmap_entries || sb.inodes_per_group > max_bitmap_entries {
            return Err(FsError::Invalid);
        }

        // Bound groups_count to prevent memory exhaustion.
        //
        // Maximum practical limit: 64K groups (each group desc is 32 bytes = 2MB total).
        // This allows filesystems up to 64K * 128MB = 8TB (with 128MB per group).
        //
        // Use checked arithmetic to prevent overflow on crafted blocks_count.
        // A malicious superblock with blocks_count near u32::MAX could overflow.
        let groups_count = sb
            .blocks_count
            .checked_sub(sb.first_data_block)
            .ok_or(FsError::Invalid)?
            .checked_add(sb.blocks_per_group - 1)
            .ok_or(FsError::Invalid)?
            / sb.blocks_per_group;
        let inode_groups = sb
            .inodes_count
            .checked_add(sb.inodes_per_group - 1)
            .ok_or(FsError::Invalid)?
            / sb.inodes_per_group;
        if groups_count == 0 || groups_count > MAX_EXT2_GROUPS || inode_groups > groups_count {
            return Err(FsError::Invalid);
        }

        Ok((sb, block_size))
    }

    fn initialize_journal(self: &Arc<Self>) -> Result<(), FsError> {
        let sb = *self.superblock.read();
        if (sb.feature_compat & EXT3_FEATURE_COMPAT_HAS_JOURNAL) == 0 {
            // An explicitly read-only plain ext2 image still needs the
            // same complete ownership proof. Otherwise two allocated inodes may
            // alias data/metadata blocks and disclose another object's contents.
            let plain = Ext2Journal::plain_image();
            let mapping_bytes = self.validate_block_ownership(&plain, &[], &[])?;
            self.mapping_bytes.store(mapping_bytes, Ordering::Release);
            return Ok(());
        }

        let journal_inode = self.read_inode_raw(sb.journal_inum)?;
        let mut journal = self.load_internal_journal(&sb, &journal_inode)?;
        let active_recovery = journal.start != 0;
        if active_recovery {
            if journal.feature_incompat & JBD2_FEATURE_INCOMPAT_ZERO_INTENT == 0 {
                return Err(FsError::NotSupported);
            }
            if sb.feature_incompat & EXT3_FEATURE_INCOMPAT_RECOVER == 0 {
                return Err(FsError::Invalid);
            }
        } else if !self.dev.is_read_only()
            && journal.feature_incompat & JBD2_FEATURE_INCOMPAT_ZERO_INTENT == 0
        {
            let mut scratch = Ext2MutationScratch::try_new(self.block_size)?;
            self.ensure_journal_intent_feature(&mut journal, &mut scratch)?;
        }
        let recovery_chain = self.plan_internal_journal_recovery_chain(&journal)?;
        let mut verification = JournalRecoveryScratch::try_new(self.block_size)?;
        if let Some(txs) = recovery_chain {
            if txs.len() >= 2 {
                let mapping_bytes = self.recover_multi_tx_journal(
                    &mut journal,
                    &sb,
                    txs,
                    active_recovery,
                    &mut verification,
                )?;
                self.mapping_bytes.store(mapping_bytes, Ordering::Release);
                *self.journal.lock() = Some(journal);
                return Ok(());
            }
            let plan = if txs.is_empty() {
                JournalRecoveryPlan {
                    next_sequence: journal.next_sequence,
                    overlay: mm::AdmittedVec::new(HeapClass::FilesystemIo),
                    post_images: Ext2BlockBuf::empty(),
                    intent: None,
                }
            } else {
                let mut txs = txs;
                txs.pop().ok_or(FsError::Invalid)?
            };
            if plan.overlay.is_empty() {
                // Empty/uncommitted tail: validate baseline group counters too.
                self.validate_group_desc_counters(&sb)?;
            }
            let overlay = plan.overlay.as_slice();
            let post_images: &[u8] = &plan.post_images;
            let intent = plan.intent.as_ref();

            let pre_images = self.validate_recovery_grammar(overlay, post_images, intent)?;
            if !pre_images.is_empty() {
                self.validate_checkpoint_homes(
                    overlay,
                    &pre_images,
                    post_images,
                    &mut verification,
                )?;
            }
            self.validate_recovery_overlay(
                &journal,
                overlay,
                post_images,
                intent,
                &mut verification,
            )?;
            if !pre_images.is_empty() {
                self.validate_block_ownership(&journal, overlay, &pre_images)?;
            }
            let mapping_bytes = self.validate_block_ownership(&journal, overlay, post_images)?;
            if let Some(intent) = intent.filter(|intent| namespace::is_kind(intent.kind)) {
                self.validate_namespace_contents(
                    &journal,
                    overlay,
                    &pre_images,
                    post_images,
                    intent,
                    &mut verification.control,
                )?;
            }
            if !active_recovery {
                self.ensure_recovery_feature()?;
            }
            self.apply_internal_journal_recovery(&plan)?;
            self.reload_recovered_metadata(&sb)?;
            let recovered_super = *self.superblock.read();
            let recovered_inode = self.read_inode_raw(recovered_super.journal_inum)?;
            let mut recovered_journal =
                self.load_internal_journal(&recovered_super, &recovered_inode)?;
            if recovered_journal.start != journal.start
                || recovered_journal.next_sequence != journal.next_sequence
                || recovered_journal.blocks != journal.blocks
                || recovered_journal.mapping_blocks != journal.mapping_blocks
                || recovered_journal.owned_blocks != journal.owned_blocks
                || recovered_journal.max_len != journal.max_len
                || recovered_journal.first != journal.first
                || recovered_journal.uuid != journal.uuid
                || recovered_journal.feature_incompat != journal.feature_incompat
            {
                return Err(FsError::NotSupported);
            }
            self.revalidate_overlay_homes(
                plan.overlay.as_slice(),
                &plan.post_images,
                &mut verification,
            )?;
            self.validate_recovery_overlay(
                &recovered_journal,
                plan.overlay.as_slice(),
                &plan.post_images,
                plan.intent.as_ref(),
                &mut verification,
            )?;
            self.clear_recovered_journal(&mut recovered_journal, &plan)?;
            journal = recovered_journal;
            self.mapping_bytes.store(mapping_bytes, Ordering::Release);
            *self.journal.lock() = Some(journal);
            return Ok(());
        }

        // Clean journal (s_start == 0): validate baseline group descriptor
        // counter bounds, ownership, and ensure EXT3_FEATURE_INCOMPAT_RECOVER
        // is set before publishing writable mounts.
        self.validate_group_desc_counters(&sb)?;
        let pre_images = self.validate_recovery_grammar(&[], &[], None)?;
        self.validate_checkpoint_homes(&[], &pre_images, &[], &mut verification)?;
        self.validate_recovery_overlay(&journal, &[], &[], None, &mut verification)?;
        let mapping_bytes = self.validate_block_ownership(&journal, &[], &[])?;
        if !active_recovery {
            self.ensure_recovery_feature()?;
        }
        self.mapping_bytes.store(mapping_bytes, Ordering::Release);
        *self.journal.lock() = Some(journal);
        Ok(())
    }

    fn validate_group_desc_counters(&self, sb: &Ext2Superblock) -> Result<(), FsError> {
        let descs = self.group_descs.read();
        for (group_idx, desc) in descs.iter().copied().enumerate() {
            let group = u32::try_from(group_idx).map_err(|_| FsError::Invalid)?;
            let group_start = sb
                .first_data_block
                .checked_add(
                    group
                        .checked_mul(sb.blocks_per_group)
                        .ok_or(FsError::Invalid)?,
                )
                .ok_or(FsError::Invalid)?;
            let group_blocks = cmp::min(
                sb.blocks_per_group,
                sb.blocks_count
                    .checked_sub(group_start)
                    .ok_or(FsError::Invalid)?,
            );
            let first_inode = group
                .checked_mul(sb.inodes_per_group)
                .ok_or(FsError::Invalid)?;
            let group_inodes = cmp::min(
                sb.inodes_per_group,
                sb.inodes_count.saturating_sub(first_inode),
            );
            if desc.free_blocks_count as u32 > group_blocks
                || desc.free_inodes_count as u32 > group_inodes
                || desc.used_dirs_count as u32 > group_inodes
            {
                return Err(FsError::Invalid);
            }
        }
        Ok(())
    }

    /// Four-pass fail-closed recovery for a multi-transaction delayed-checkpoint
    /// JBD2 epoch `T_1..T_m` (`m >= 2`).
    ///
    /// Pass 1: Pure local grammar reversal for every `T_k`, verifying every
    ///         SHA-256 preimage hash and byte-for-byte chaining `pre_k[H] == post_{k-1}[H]`,
    ///         building deduplicated `D_0` (`first_pre`) and `D_m` (`final_post`).
    /// Pass 2: Verify every physical home `H` on disk matches a single-prefix
    ///         checkpoint tear between `D_0[H]` and `D_m[H]`.
    /// Pass 3: Prove `D_0` full ownership, step `D_0 -> D_1 -> ... -> D_m` with
    ///         per-tx overlay + cross-block content validation, and prove `D_m`
    ///         full ownership.
    /// Pass 4: Replay deduplicated `D_m` homes, reload metadata, revalidate
    ///         homes and on-disk ownership, and clear `s_start = 0`.
    fn recover_multi_tx_journal(
        &self,
        journal: &mut Ext2Journal,
        sb: &Ext2Superblock,
        txs: mm::AdmittedVec<JournalRecoveryPlan>,
        active_recovery: bool,
        verification: &mut JournalRecoveryScratch,
    ) -> Result<usize, FsError> {
        let block_len = self.block_size as usize;
        let final_next_sequence = txs.as_slice().last().ok_or(FsError::Invalid)?.next_sequence;

        // Pass 1: pure preimage reconstruction & cryptographic chaining.
        let mut unique_homes = [0u32; PENDING_CHECKPOINT_MAX_BLOCKS];
        let mut unique_count = 0usize;
        for plan in txs.as_slice() {
            let intent = plan.intent.as_ref().ok_or(FsError::Invalid)?;
            let multi_tx_allowed = matches!(
                intent.kind,
                ZERO_INTENT_KIND_INODE_UPDATE
                    | ZERO_INTENT_KIND_INODE_SHRINK
                    | ZERO_INTENT_KIND_INODE_SETATTR
                    | ZERO_INTENT_KIND_DIRECT_ALLOCATION
                    | ZERO_INTENT_KIND_FILE_CREATE
                    | ZERO_INTENT_KIND_FILE_RENAME
            ) || namespace::is_kind(intent.kind);
            if !multi_tx_allowed {
                return Err(FsError::NotSupported);
            }
            for entry in plan.overlay.iter() {
                if !unique_homes[..unique_count].contains(&entry.home) {
                    if unique_count >= PENDING_CHECKPOINT_MAX_BLOCKS {
                        return Err(FsError::NotSupported);
                    }
                    unique_homes[unique_count] = entry.home;
                    unique_count += 1;
                }
            }
        }
        unique_homes[..unique_count].sort_unstable();

        let merged_bytes = unique_count
            .checked_mul(block_len)
            .ok_or(FsError::Invalid)?;
        let mut first_pre_images = Ext2BlockBuf::try_new_zeroed(merged_bytes)?;
        let mut final_post_images = Ext2BlockBuf::try_new_zeroed(merged_bytes)?;
        let mut seen = [false; PENDING_CHECKPOINT_MAX_BLOCKS];

        let mut merged_overlay = mm::AdmittedVec::new(HeapClass::FilesystemIo);
        merged_overlay
            .try_reserve_exact(unique_count)
            .map_err(|_| FsError::NoMem)?;
        for (idx, &home) in unique_homes[..unique_count].iter().enumerate() {
            merged_overlay
                .try_push(JournalOverlayEntry {
                    home,
                    log: journal.first,
                    flags: 0,
                    order: idx as u32,
                    image_offset: idx * block_len,
                })
                .map_err(|_| FsError::NoMem)?;
        }

        for plan in txs.as_slice() {
            let pre_images = self.validate_recovery_grammar_core(
                plan.overlay.as_slice(),
                &plan.post_images,
                plan.intent.as_ref(),
                false,
            )?;
            for entry in plan.overlay.iter() {
                let merged_idx = unique_homes[..unique_count]
                    .binary_search(&entry.home)
                    .map_err(|_| FsError::Invalid)?;
                let dst_start = merged_idx * block_len;
                let dst_end = dst_start + block_len;
                let tx_pre = self.frozen_overlay_image(&pre_images, *entry)?;
                let tx_post = self.frozen_overlay_image(&plan.post_images, *entry)?;
                if !seen[merged_idx] {
                    first_pre_images[dst_start..dst_end].copy_from_slice(tx_pre);
                    final_post_images[dst_start..dst_end].copy_from_slice(tx_post);
                    seen[merged_idx] = true;
                } else {
                    // Cryptographic chain invariant: this tx's reconstructed
                    // pre-image MUST match the previous tx's post-image byte-for-byte.
                    if &final_post_images[dst_start..dst_end] != tx_pre {
                        return Err(FsError::Invalid);
                    }
                    final_post_images[dst_start..dst_end].copy_from_slice(tx_post);
                }
            }
        }

        // Pass 2: verify every physical home on disk matches D_0 or a single-prefix
        // torn write of the batch checkpoint D_0 -> D_m.
        self.validate_checkpoint_homes(
            &merged_overlay,
            &first_pre_images,
            &final_post_images,
            verification,
        )?;

        // Pass 3: full ownership proof on D_0, step-by-step semantic validation
        // across D_0 -> D_1 -> ... -> D_m, and full ownership proof on D_m.
        self.validate_block_ownership(journal, &merged_overlay, &first_pre_images)?;

        let mut d_prev = Ext2BlockBuf::try_new_zeroed(merged_bytes)?;
        let mut d_next = Ext2BlockBuf::try_new_zeroed(merged_bytes)?;
        d_prev.copy_from_slice(&first_pre_images);
        d_next.copy_from_slice(&first_pre_images);

        for plan in txs.as_slice() {
            let intent = plan.intent.as_ref().ok_or(FsError::Invalid)?;
            for entry in plan.overlay.iter() {
                let merged_idx = unique_homes[..unique_count]
                    .binary_search(&entry.home)
                    .map_err(|_| FsError::Invalid)?;
                let dst_start = merged_idx * block_len;
                let tx_post = self.frozen_overlay_image(&plan.post_images, *entry)?;
                d_next[dst_start..dst_start + block_len].copy_from_slice(tx_post);
            }

            self.validate_recovery_overlay_step(
                journal,
                plan.overlay.as_slice(),
                merged_overlay.as_slice(),
                Some(&d_prev),
                &d_next,
                Some(intent),
                verification,
            )?;

            if intent.kind == ZERO_INTENT_KIND_FILE_CREATE {
                let mut dir_block = 0u32;
                for idx in 0..EXT2_NDIR_BLOCKS {
                    if intent.old_inode.block[idx] != 0 {
                        dir_block = intent.old_inode.block[idx];
                    }
                }
                if dir_block == 0 {
                    return Err(FsError::NotSupported);
                }
                self.validate_legacy_create_contents(
                    intent,
                    merged_overlay.as_slice(),
                    &d_prev,
                    &d_next,
                    dir_block,
                )?;
            } else if intent.kind == ZERO_INTENT_KIND_FILE_RENAME {
                let mut dir_block = 0u32;
                for idx in 0..EXT2_NDIR_BLOCKS {
                    if intent.old_inode.block[idx] != 0 {
                        dir_block = intent.old_inode.block[idx];
                    }
                }
                if dir_block == 0 {
                    return Err(FsError::NotSupported);
                }
                self.validate_rename_contents(
                    intent,
                    merged_overlay.as_slice(),
                    &d_prev,
                    &d_next,
                    dir_block,
                )?;
            } else if namespace::is_kind(intent.kind) {
                self.validate_namespace_contents(
                    journal,
                    merged_overlay.as_slice(),
                    &d_prev,
                    &d_next,
                    intent,
                    &mut verification.control,
                )?;
            }

            for entry in plan.overlay.iter() {
                let merged_idx = unique_homes[..unique_count]
                    .binary_search(&entry.home)
                    .map_err(|_| FsError::Invalid)?;
                let dst_start = merged_idx * block_len;
                let tx_post = self.frozen_overlay_image(&plan.post_images, *entry)?;
                d_prev[dst_start..dst_start + block_len].copy_from_slice(tx_post);
            }
        }
        drop(d_prev);
        drop(d_next);
        drop(first_pre_images);
        drop(txs);

        let mapping_bytes =
            self.validate_block_ownership(journal, merged_overlay.as_slice(), &final_post_images)?;

        // Pass 4: replay deduplicated D_m homes, verify on-disk state, clear journal.
        if !active_recovery {
            self.ensure_recovery_feature()?;
        }
        let merged_plan = JournalRecoveryPlan {
            next_sequence: final_next_sequence,
            overlay: merged_overlay,
            post_images: final_post_images,
            intent: None,
        };
        self.apply_internal_journal_recovery(&merged_plan)?;
        self.reload_recovered_metadata(sb)?;
        let recovered_super = *self.superblock.read();
        let recovered_inode = self.read_inode_raw(recovered_super.journal_inum)?;
        let mut recovered_journal =
            self.load_internal_journal(&recovered_super, &recovered_inode)?;
        if recovered_journal.start != journal.start
            || recovered_journal.next_sequence != journal.next_sequence
            || recovered_journal.blocks != journal.blocks
            || recovered_journal.mapping_blocks != journal.mapping_blocks
            || recovered_journal.owned_blocks != journal.owned_blocks
            || recovered_journal.max_len != journal.max_len
            || recovered_journal.first != journal.first
            || recovered_journal.uuid != journal.uuid
            || recovered_journal.feature_incompat != journal.feature_incompat
        {
            return Err(FsError::NotSupported);
        }
        self.revalidate_overlay_homes(
            merged_plan.overlay.as_slice(),
            &merged_plan.post_images,
            verification,
        )?;
        self.validate_block_ownership(&recovered_journal, &[], &[])?;
        self.clear_recovered_journal(&mut recovered_journal, &merged_plan)?;
        *journal = recovered_journal;
        Ok(mapping_bytes)
    }

    fn ensure_recovery_feature(&self) -> Result<(), FsError> {
        if self.dev.is_read_only() {
            return Ok(());
        }
        let current = *self.superblock.read();
        if current.feature_incompat & EXT3_FEATURE_INCOMPAT_RECOVER != 0 {
            return Ok(());
        }

        let mut marked = current;
        marked.feature_incompat |= EXT3_FEATURE_INCOMPAT_RECOVER;
        let mut scratch = Ext2MutationScratch::try_new(self.block_size)?;
        self.write_primary_superblock(&marked, &mut scratch)?;
        self.flush_device()?;
        *self.superblock.write() = marked;
        Ok(())
    }

    fn reload_recovered_metadata(&self, original: &Ext2Superblock) -> Result<(), FsError> {
        let (recovered, block_size) = Self::read_super(&self.dev)?;
        let recovered_inode_size = if recovered.rev_level >= 1 {
            recovered.inode_size
        } else {
            size_of::<Ext2InodeRaw>() as u16
        };
        let unsupported_geometry_change = block_size != self.block_size
            || recovered_inode_size != self.inode_size
            || recovered.inodes_count != original.inodes_count
            || recovered.blocks_count != original.blocks_count
            || recovered.first_data_block != original.first_data_block
            || recovered.blocks_per_group != self.blocks_per_group
            || recovered.frags_per_group != original.frags_per_group
            || recovered.inodes_per_group != original.inodes_per_group
            || recovered.rev_level != original.rev_level
            || recovered.creator_os != original.creator_os
            || recovered.first_ino != original.first_ino
            || recovered.feature_compat != original.feature_compat
            || recovered.feature_ro_compat != original.feature_ro_compat
            || (recovered.feature_incompat ^ original.feature_incompat)
                & !EXT3_FEATURE_INCOMPAT_RECOVER
                != 0
            || recovered.uuid != original.uuid
            || recovered.journal_uuid != original.journal_uuid
            || recovered.journal_inum != original.journal_inum
            || recovered.journal_dev != original.journal_dev;
        if unsupported_geometry_change {
            return Err(FsError::NotSupported);
        }

        let recovered_descs = Self::load_group_descs(&self.dev, &recovered, block_size)?;
        {
            let current_descs = self.group_descs.read();
            if current_descs.len() != recovered_descs.len()
                || current_descs
                    .iter()
                    .zip(recovered_descs.iter())
                    .any(|(current, recovered)| {
                        current.block_bitmap != recovered.block_bitmap
                            || current.inode_bitmap != recovered.inode_bitmap
                            || current.inode_table != recovered.inode_table
                    })
            {
                return Err(FsError::NotSupported);
            }
        }

        *self.superblock.write() = recovered;
        *self.group_descs.write() = recovered_descs;
        Ok(())
    }

    fn initialize_resize_inode_reservations(&self) -> Result<(), FsError> {
        let sb = *self.superblock.read();
        if sb.feature_compat & EXT2_FEATURE_COMPAT_RESIZE_INODE == 0 {
            return Ok(());
        }

        const EXT2_RESIZE_INO: u32 = 7;
        let raw = self.read_inode_raw(EXT2_RESIZE_INO)?;
        if raw.mode & EXT2_S_IFMT != EXT2_S_IFREG || raw.block[EXT2_TIND_BLOCK] != 0 {
            return Err(FsError::NotSupported);
        }
        let sectors_per_block = self.block_size / 512;
        if sectors_per_block == 0 || raw.blocks_lo % sectors_per_block != 0 {
            return Err(FsError::Invalid);
        }
        let claimed_blocks =
            usize::try_from(raw.blocks_lo / sectors_per_block).map_err(|_| FsError::Invalid)?;
        if claimed_blocks > MAX_RESIZE_RESERVED_BLOCKS {
            return Err(FsError::NotSupported);
        }
        let mut first = Ext2MutationScratch::try_new(self.block_size)?;
        let mut second = Ext2MutationScratch::try_new(self.block_size)?;
        let mut reserved = Vec::new();
        reserved
            .try_reserve_exact(claimed_blocks)
            .map_err(|_| FsError::NoMem)?;
        let mut record = |physical: u32| -> Result<(), FsError> {
            let physical = self.validate_block(physical)?.ok_or(FsError::Invalid)?;
            if reserved.len() >= claimed_blocks || reserved.len() >= MAX_RESIZE_RESERVED_BLOCKS {
                return Err(FsError::Invalid);
            }
            reserved.push(physical);
            Ok(())
        };
        let ptrs_per_block = self.block_size as usize / 4;
        let mut pointer_words = EXT2_NDIR_BLOCKS;
        if pointer_words > MAX_RESIZE_POINTER_WORDS {
            return Err(FsError::NotSupported);
        }

        for &physical in &raw.block[..EXT2_NDIR_BLOCKS] {
            if physical != 0 {
                record(physical)?;
            }
        }
        if raw.block[EXT2_IND_BLOCK] != 0 {
            let indirect = raw.block[EXT2_IND_BLOCK];
            record(indirect)?;
            self.read_block(indirect, first.block_mut())?;
            pointer_words = pointer_words
                .checked_add(ptrs_per_block)
                .filter(|words| *words <= MAX_RESIZE_POINTER_WORDS)
                .ok_or(FsError::NotSupported)?;
            for index in 0..ptrs_per_block {
                let physical = read_u32_le(first.block(), index)?;
                if physical != 0 {
                    record(physical)?;
                }
            }
        }
        if raw.block[EXT2_DIND_BLOCK] != 0 {
            let double = raw.block[EXT2_DIND_BLOCK];
            record(double)?;
            self.read_block(double, first.block_mut())?;
            pointer_words = pointer_words
                .checked_add(ptrs_per_block)
                .filter(|words| *words <= MAX_RESIZE_POINTER_WORDS)
                .ok_or(FsError::NotSupported)?;
            for branch in 0..ptrs_per_block {
                let indirect = read_u32_le(first.block(), branch)?;
                if indirect == 0 {
                    continue;
                }
                record(indirect)?;
                self.read_block(indirect, second.block_mut())?;
                pointer_words = pointer_words
                    .checked_add(ptrs_per_block)
                    .filter(|words| *words <= MAX_RESIZE_POINTER_WORDS)
                    .ok_or(FsError::NotSupported)?;
                for index in 0..ptrs_per_block {
                    let physical = read_u32_le(second.block(), index)?;
                    if physical != 0 {
                        record(physical)?;
                    }
                }
            }
        }
        drop(record);
        reserved.sort_unstable();
        if reserved.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(FsError::Invalid);
        }
        if reserved.len() != claimed_blocks {
            return Err(FsError::Invalid);
        }
        self.validate_sorted_allocated_blocks(&reserved, &mut first)?;
        *self.resize_reserved_blocks.write() = reserved;
        Ok(())
    }

    fn record_journal_mapping_block(
        &self,
        block: u32,
        mapping_blocks: &mut Vec<u32>,
    ) -> Result<(), FsError> {
        let block = self.validate_block(block)?.ok_or(FsError::Invalid)?;
        if self.is_structural_metadata_block(block)? {
            return Err(FsError::Invalid);
        }
        if !mapping_blocks.contains(&block) {
            if mapping_blocks.len() == mapping_blocks.capacity() {
                mapping_blocks.try_reserve(1).map_err(|_| FsError::NoMem)?;
            }
            mapping_blocks.push(block);
        }
        Ok(())
    }

    fn map_journal_file_block(
        &self,
        raw: &Ext2InodeRaw,
        file_block: u32,
        scratch: &mut Ext2MutationScratch,
        mapping_blocks: &mut Vec<u32>,
    ) -> Result<u32, FsError> {
        if (raw.flags & EXT4_EXTENTS_FL) != 0 {
            return self.map_journal_extent_block(raw, file_block, scratch, mapping_blocks);
        }
        if file_block < EXT2_NDIR_BLOCKS as u32 {
            return self
                .validate_block(raw.block[file_block as usize])?
                .ok_or(FsError::Invalid);
        }

        let ptrs_per_block = self.block_size / 4;
        let file_block = file_block - EXT2_NDIR_BLOCKS as u32;
        if file_block < ptrs_per_block {
            let indirect = self
                .validate_block(raw.block[EXT2_IND_BLOCK])?
                .ok_or(FsError::Invalid)?;
            self.record_journal_mapping_block(indirect, mapping_blocks)?;
            self.read_physical_block(indirect, scratch.block_mut())?;
            return self
                .validate_block(read_u32_le(scratch.block(), file_block as usize)?)?
                .ok_or(FsError::Invalid);
        }

        let file_block = file_block - ptrs_per_block;
        let double_limit = ptrs_per_block
            .checked_mul(ptrs_per_block)
            .ok_or(FsError::Invalid)?;
        if file_block >= double_limit {
            // MAX_JOURNAL_BLOCKS is deliberately below the triple-indirect
            // threshold even for the minimum 1 KiB filesystem block.
            return Err(FsError::NotSupported);
        }

        let double = self
            .validate_block(raw.block[EXT2_DIND_BLOCK])?
            .ok_or(FsError::Invalid)?;
        self.record_journal_mapping_block(double, mapping_blocks)?;
        self.read_physical_block(double, scratch.block_mut())?;
        let indirect = self
            .validate_block(read_u32_le(
                scratch.block(),
                (file_block / ptrs_per_block) as usize,
            )?)?
            .ok_or(FsError::Invalid)?;
        self.record_journal_mapping_block(indirect, mapping_blocks)?;
        self.read_physical_block(indirect, scratch.block_mut())?;
        self.validate_block(read_u32_le(
            scratch.block(),
            (file_block % ptrs_per_block) as usize,
        )?)?
        .ok_or(FsError::Invalid)
    }

    /// Validate an already sorted, duplicate-free ownership set with at most
    /// one bitmap read per touched group.  This replaces the former one-read
    /// per journal/resize block behavior and gives journal-map validation
    /// O(owned blocks + touched groups) work.
    fn validate_sorted_allocated_blocks(
        &self,
        blocks: &[u32],
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        if blocks.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(FsError::Invalid);
        }
        let sb = *self.superblock.read();
        let descs = self.group_descs.read();
        let mut loaded_group = None;
        for &block in blocks {
            let relative = block
                .checked_sub(sb.first_data_block)
                .ok_or(FsError::Invalid)?;
            let group = relative / sb.blocks_per_group;
            let bit = relative % sb.blocks_per_group;
            if loaded_group != Some(group) {
                let desc = descs.get(group as usize).copied().ok_or(FsError::Invalid)?;
                self.read_physical_block(desc.block_bitmap, scratch.block_mut())?;
                loaded_group = Some(group);
            }
            let byte = scratch
                .block()
                .get((bit / 8) as usize)
                .copied()
                .ok_or(FsError::Invalid)?;
            if byte & (1u8 << (bit % 8)) == 0 {
                return Err(FsError::Invalid);
            }
        }
        Ok(())
    }

    fn load_internal_journal(
        &self,
        ext_super: &Ext2Superblock,
        raw: &Ext2InodeRaw,
    ) -> Result<Ext2Journal, FsError> {
        if raw.mode & EXT2_S_IFMT != EXT2_S_IFREG {
            return Err(FsError::Invalid);
        }
        let file_size = ((raw.size_high_or_dir_acl as u64) << 32) | raw.size_lo as u64;
        if file_size == 0 || file_size % self.block_size as u64 != 0 {
            return Err(FsError::Invalid);
        }
        let inode_blocks = file_size / self.block_size as u64;
        if inode_blocks < 2 || inode_blocks > MAX_JOURNAL_BLOCKS as u64 {
            return Err(FsError::NotSupported);
        }

        let mut scratch = Ext2MutationScratch::try_new(self.block_size)?;
        let journal_super_phys = self
            .map_file_block_with_scratch(raw, 0, &mut scratch)?
            .ok_or(FsError::Invalid)?;
        self.read_physical_block(journal_super_phys, scratch.block_mut())?;
        let super_bytes = scratch.block();

        if read_be_u32(super_bytes, 0)? != JBD2_MAGIC
            || read_be_u32(super_bytes, 4)? != JBD2_SUPERBLOCK_V2
        {
            return Err(FsError::NotSupported);
        }
        if read_be_u32(super_bytes, JBD2_SUPER_BLOCKSIZE_OFFSET)? != self.block_size {
            return Err(FsError::Invalid);
        }

        let max_len = read_be_u32(super_bytes, JBD2_SUPER_MAXLEN_OFFSET)?;
        let first = read_be_u32(super_bytes, JBD2_SUPER_FIRST_OFFSET)?;
        let next_sequence = read_be_u32(super_bytes, JBD2_SUPER_SEQUENCE_OFFSET)?;
        let start = read_be_u32(super_bytes, JBD2_SUPER_START_OFFSET)?;
        let errno = read_be_u32(super_bytes, JBD2_SUPER_ERRNO_OFFSET)?;
        let feature_compat = read_be_u32(super_bytes, JBD2_SUPER_FEATURE_COMPAT_OFFSET)?;
        let feature_incompat = read_be_u32(super_bytes, JBD2_SUPER_FEATURE_INCOMPAT_OFFSET)?;
        let feature_ro_compat = read_be_u32(super_bytes, JBD2_SUPER_FEATURE_RO_COMPAT_OFFSET)?;
        let nr_users = read_be_u32(super_bytes, JBD2_SUPER_NR_USERS_OFFSET)?;

        if errno != 0
            || feature_compat != 0
            || feature_ro_compat != 0
            || feature_incompat & !JBD2_SUPPORTED_INCOMPAT != 0
        {
            return Err(FsError::NotSupported);
        }
        // The private writer rewrites `s_start` in-place.  Only `s_first == 1`
        // has a tear-safe big-endian representation: every strict prefix of a
        // clear from 1 to 0 still decodes as either 1 or 0.  Multi-byte values
        // can tear into a third, unrecoverable start.  Reject them before this
        // implementation can recover or emit private transactions.
        if feature_incompat & JBD2_FEATURE_INCOMPAT_ZERO_INTENT != 0 && first != 1 {
            return Err(FsError::NotSupported);
        }
        if nr_users != 1
            || max_len
                < first
                    .checked_add(JOURNAL_TRANSACTION_BLOCKS)
                    .ok_or(FsError::Invalid)?
            || max_len as u64 != inode_blocks
            || max_len as usize > MAX_JOURNAL_BLOCKS
            || first == 0
            || (start != 0 && start != first)
        {
            return Err(FsError::Invalid);
        }

        let mut uuid = [0u8; 16];
        uuid.copy_from_slice(
            super_bytes
                .get(JBD2_SUPER_UUID_OFFSET..JBD2_SUPER_UUID_OFFSET + 16)
                .ok_or(FsError::Invalid)?,
        );
        // e2fsprogs leaves s_journal_uuid clear for a standard
        // internal journal and binds the JBD2 superblock to the filesystem
        // UUID.  A nonzero s_journal_uuid is an explicit override used by
        // existing supported images.  In either form, reject an unbound or
        // mismatched journal before any recovery or feature-upgrade write.
        let expected_uuid = if ext_super.journal_uuid == [0; 16] {
            ext_super.uuid
        } else {
            ext_super.journal_uuid
        };
        if expected_uuid == [0; 16] || uuid == [0; 16] || uuid != expected_uuid {
            return Err(FsError::Invalid);
        }

        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(max_len as usize)
            .map_err(|_| FsError::NoMem)?;
        let mut mapping_blocks = Vec::new();
        mapping_blocks
            .try_reserve_exact(128)
            .map_err(|_| FsError::NoMem)?;
        for logical in 0..max_len {
            let physical =
                self.map_journal_file_block(raw, logical, &mut scratch, &mut mapping_blocks)?;
            if self.is_structural_metadata_block(physical)? {
                return Err(FsError::Invalid);
            }
            blocks.push(physical);
        }
        if blocks.first().copied() != Some(journal_super_phys) {
            return Err(FsError::Invalid);
        }

        // A duplicate physical mapping lets one log write overwrite another.
        // Validate uniqueness with a bounded mount-time copy, then retain only
        // the logical-order map used by the transaction path.
        let mut unique = Vec::new();
        unique
            .try_reserve_exact(
                blocks
                    .len()
                    .checked_add(mapping_blocks.len())
                    .ok_or(FsError::Invalid)?,
            )
            .map_err(|_| FsError::NoMem)?;
        unique.extend_from_slice(&blocks);
        unique.extend_from_slice(&mapping_blocks);
        unique.sort_unstable();
        if unique.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(FsError::Invalid);
        }
        self.validate_sorted_allocated_blocks(&unique, &mut scratch)?;

        let block_len = self.block_size as usize;
        // Allocate `JOURNAL_MAX_METADATA_BLOCKS + 4` blocks:
        //   [0]: J[0] superblock
        //   [1]: descriptor
        //   [2..2+k]: metadata post-images
        //   [2+k]: zeroed pre-commit slot (for coalescing commit+sentinel zeroes)
        //   [3+k]: zeroed tail sentinel (`commit_logical + 1`), stabilized by Flush #1
        let tx_images_bytes = block_len
            .checked_mul(JOURNAL_MAX_METADATA_BLOCKS + 4)
            .ok_or(FsError::Invalid)?;
        let tx_images = Ext2BlockBuf::try_new_zeroed(tx_images_bytes)?;

        let checkpoint_buf = if self.dev.supports_coalesced_write() {
            let ckpt_bytes = block_len
                .checked_mul(JOURNAL_MAX_METADATA_BLOCKS * 2)
                .ok_or(FsError::Invalid)?;
            Ext2BlockBuf::try_new_zeroed(ckpt_bytes)?
        } else {
            Ext2BlockBuf::empty()
        };

        let superblock_image = Ext2BlockBuf::try_new_zeroed(block_len)?;

        Ok(Ext2Journal {
            blocks,
            mapping_blocks,
            owned_blocks: unique,
            max_len,
            first,
            next_sequence,
            start,
            tail_logical: first,
            pending_txs: 0,
            uuid,
            feature_incompat,
            superblock_image,
            tx_images,
            checkpoint_buf,
        })
    }

    #[inline]
    fn group_has_superblock(group: u32, sparse_super: bool) -> bool {
        if !sparse_super || group == 0 || group == 1 {
            return true;
        }

        fn is_power(mut value: u32, base: u32) -> bool {
            while value > 1 && value % base == 0 {
                value /= base;
            }
            value == 1
        }

        is_power(group, 3) || is_power(group, 5) || is_power(group, 7)
    }

    fn is_structural_metadata_block(&self, block: u32) -> Result<bool, FsError> {
        let sb = *self.superblock.read();
        let group_descs = self.group_descs.read();
        if block >= self.blocks_count {
            return Err(FsError::Invalid);
        }
        if block < sb.first_data_block {
            return Ok(true);
        }
        let desc_bytes = group_descs
            .len()
            .checked_mul(self.group_desc_size)
            .ok_or(FsError::Invalid)?;
        let desc_blocks = desc_bytes
            .checked_add(self.block_size as usize - 1)
            .ok_or(FsError::Invalid)?
            / self.block_size as usize;
        let desc_blocks = u32::try_from(desc_blocks).map_err(|_| FsError::Invalid)?;
        let sparse_super = sb.feature_ro_compat & EXT2_FEATURE_RO_COMPAT_SPARSE_SUPER != 0;
        let reserved_gdt = if sb.feature_compat & EXT2_FEATURE_COMPAT_RESIZE_INODE != 0 {
            sb.reserved_gdt_blocks as u32
        } else {
            0
        };

        let relative = block - sb.first_data_block;
        let group = relative / sb.blocks_per_group;
        let group_index = usize::try_from(group).map_err(|_| FsError::Invalid)?;
        let desc = group_descs
            .get(group_index)
            .copied()
            .ok_or(FsError::Invalid)?;
        let group_start = sb
            .first_data_block
            .checked_add(
                group
                    .checked_mul(sb.blocks_per_group)
                    .ok_or(FsError::Invalid)?,
            )
            .ok_or(FsError::Invalid)?;
        if Self::group_has_superblock(group, sparse_super) {
            let metadata_end = group_start
                .checked_add(1)
                .and_then(|value| value.checked_add(desc_blocks))
                .and_then(|value| value.checked_add(reserved_gdt))
                .ok_or(FsError::Invalid)?
                .min(self.blocks_count);
            if block < metadata_end {
                return Ok(true);
            }
        }

        let inode_table_bytes = (self.inodes_per_group as u64)
            .checked_mul(self.inode_size as u64)
            .ok_or(FsError::Invalid)?;
        let inode_table_blocks = inode_table_bytes
            .checked_add(self.block_size as u64 - 1)
            .ok_or(FsError::Invalid)?
            / self.block_size as u64;
        if sb.has_flex_bg() {
            for gd in group_descs.iter() {
                if block == gd.block_bitmap || block == gd.inode_bitmap {
                    return Ok(true);
                }
                let inode_end = (gd.inode_table as u64)
                    .checked_add(inode_table_blocks)
                    .ok_or(FsError::Invalid)?;
                if block as u64 >= gd.inode_table as u64 && (block as u64) < inode_end {
                    return Ok(true);
                }
            }
        } else {
            if block == desc.block_bitmap || block == desc.inode_bitmap {
                return Ok(true);
            }
            let inode_end = (desc.inode_table as u64)
                .checked_add(inode_table_blocks)
                .ok_or(FsError::Invalid)?;
            if block as u64 >= desc.inode_table as u64 && (block as u64) < inode_end {
                return Ok(true);
            }
        }
        Ok(self
            .resize_reserved_blocks
            .read()
            .binary_search(&block)
            .is_ok())
    }

    fn read_journal_block(
        &self,
        journal: &Ext2Journal,
        logical: u32,
        buf: &mut [u8],
    ) -> Result<(), FsError> {
        self.read_physical_block(journal.physical(logical)?, buf)
    }

    fn write_journal_block(
        &self,
        journal: &Ext2Journal,
        logical: u32,
        buf: &[u8],
    ) -> Result<(), FsError> {
        self.write_physical_block(journal.physical(logical)?, buf)
    }

    fn write_journal_state(
        &self,
        journal: &mut Ext2Journal,
        sequence: u32,
        start: u32,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        if journal.first != 1 || (start != 0 && start != journal.first) {
            return Err(FsError::NotSupported);
        }
        let block_len = self.block_size as usize;
        let cached_valid = journal.superblock_image.len() == block_len
            && read_be_u32(&journal.superblock_image, 0).ok() == Some(JBD2_MAGIC)
            && read_be_u32(&journal.superblock_image, 4).ok() == Some(JBD2_SUPERBLOCK_V2);
        if cached_valid {
            scratch.block_mut()[..block_len].copy_from_slice(&journal.superblock_image);
        } else {
            self.read_journal_block(journal, 0, scratch.block_mut())?;
        }
        let block = scratch.block_mut();
        if read_be_u32(block, 0)? != JBD2_MAGIC || read_be_u32(block, 4)? != JBD2_SUPERBLOCK_V2 {
            return Err(FsError::Invalid);
        }
        write_be_u32(block, JBD2_SUPER_SEQUENCE_OFFSET, sequence)?;
        write_be_u32(block, JBD2_SUPER_START_OFFSET, start)?;
        self.write_journal_block(journal, 0, block)?;
        if journal.superblock_image.len() == block_len {
            journal
                .superblock_image
                .copy_from_slice(&block[..block_len]);
        }
        Ok(())
    }

    fn ensure_journal_intent_feature(
        &self,
        journal: &mut Ext2Journal,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        if journal.first != 1 {
            return Err(FsError::NotSupported);
        }
        if journal.feature_incompat & JBD2_FEATURE_INCOMPAT_ZERO_INTENT != 0 {
            return Ok(());
        }
        if journal.start != 0 || self.dev.is_read_only() {
            return Err(FsError::NotSupported);
        }
        self.read_journal_block(journal, 0, scratch.block_mut())?;
        let block = scratch.block_mut();
        if read_be_u32(block, 0)? != JBD2_MAGIC
            || read_be_u32(block, 4)? != JBD2_SUPERBLOCK_V2
            || read_be_u32(block, JBD2_SUPER_START_OFFSET)? != 0
        {
            return Err(FsError::Invalid);
        }
        let current = read_be_u32(block, JBD2_SUPER_FEATURE_INCOMPAT_OFFSET)?;
        if current != journal.feature_incompat || current & !JBD2_SUPPORTED_INCOMPAT != 0 {
            return Err(FsError::NotSupported);
        }
        let upgraded = current | JBD2_FEATURE_INCOMPAT_ZERO_INTENT;
        write_be_u32(block, JBD2_SUPER_FEATURE_INCOMPAT_OFFSET, upgraded)?;
        self.write_journal_block(journal, 0, block)?;
        self.flush_device()?;
        self.read_journal_block(journal, 0, scratch.block_mut())?;
        if read_be_u32(scratch.block(), JBD2_SUPER_FEATURE_INCOMPAT_OFFSET)? != upgraded
            || read_be_u32(scratch.block(), JBD2_SUPER_START_OFFSET)? != 0
        {
            return Err(FsError::Io);
        }
        journal.feature_incompat = upgraded;
        Ok(())
    }

    fn frozen_overlay_image<'a>(
        &self,
        post_images: &'a [u8],
        entry: JournalOverlayEntry,
    ) -> Result<&'a [u8], FsError> {
        let end = entry
            .image_offset
            .checked_add(self.block_size as usize)
            .ok_or(FsError::Invalid)?;
        post_images
            .get(entry.image_offset..end)
            .ok_or(FsError::Invalid)
    }

    fn read_overlay_image(
        &self,
        post_images: &[u8],
        entry: JournalOverlayEntry,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        let image = self.frozen_overlay_image(post_images, entry)?;
        scratch.block_mut().copy_from_slice(image);
        Ok(())
    }

    fn freeze_recovery_post_images(
        &self,
        journal: &Ext2Journal,
        overlay: &mut [JournalOverlayEntry],
    ) -> Result<Vec<u8>, FsError> {
        if !overlay.is_empty()
            && overlay.len() != 1
            && overlay.len() != 2
            && overlay.len() != DIRECT_ALLOCATION_METADATA_BLOCKS
            && overlay.len() != 5
            && overlay.len() != 6
        {
            return Err(FsError::NotSupported);
        }
        let image_bytes = overlay
            .len()
            .checked_mul(self.block_size as usize)
            .ok_or(FsError::Invalid)?;
        let mut post_images = Vec::new();
        post_images
            .try_reserve_exact(image_bytes)
            .map_err(|_| FsError::NoMem)?;
        post_images.resize(image_bytes, 0);

        for (index, entry) in overlay.iter_mut().enumerate() {
            let offset = index
                .checked_mul(self.block_size as usize)
                .ok_or(FsError::Invalid)?;
            let end = offset
                .checked_add(self.block_size as usize)
                .ok_or(FsError::Invalid)?;
            entry.image_offset = offset;
            self.read_journal_block(
                journal,
                entry.log,
                post_images.get_mut(offset..end).ok_or(FsError::Invalid)?,
            )?;
            if entry.flags & JBD2_FLAG_ESCAPE != 0 {
                post_images[offset..offset + 4].copy_from_slice(&JBD2_MAGIC.to_be_bytes());
            }
        }
        Ok(post_images)
    }

    fn read_virtual_block(
        &self,
        _journal: &Ext2Journal,
        overlay: &[JournalOverlayEntry],
        post_images: &[u8],
        home: u32,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        match overlay.binary_search_by_key(&home, |entry| entry.home) {
            Ok(index) => self.read_overlay_image(post_images, overlay[index], scratch),
            Err(_) => self.read_physical_block(home, scratch.block_mut()),
        }
    }

    fn read_virtual_superblock(
        &self,
        journal: &Ext2Journal,
        overlay: &[JournalOverlayEntry],
        post_images: &[u8],
        scratch: &mut Ext2MutationScratch,
    ) -> Result<Ext2Superblock, FsError> {
        let (home, offset) = self.superblock_home_target();
        self.read_virtual_block(journal, overlay, post_images, home, scratch)?;
        let end = offset
            .checked_add(size_of::<Ext2Superblock>())
            .ok_or(FsError::Invalid)?;
        let bytes = scratch.block().get(offset..end).ok_or(FsError::Invalid)?;
        Ok(unsafe { core::ptr::read_unaligned(bytes.as_ptr() as *const _) })
    }

    fn read_virtual_group_desc(
        &self,
        journal: &Ext2Journal,
        overlay: &[JournalOverlayEntry],
        post_images: &[u8],
        group: usize,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<Ext2GroupDesc, FsError> {
        let target = self.group_desc_write_target(group)?;
        if overlay
            .binary_search_by_key(&target.block, |entry| entry.home)
            .is_err()
        {
            return self
                .group_descs
                .read()
                .get(group)
                .copied()
                .ok_or(FsError::Invalid);
        }
        self.read_virtual_block(journal, overlay, post_images, target.block, scratch)?;
        let end = target
            .offset
            .checked_add(size_of::<Ext2GroupDesc>())
            .ok_or(FsError::Invalid)?;
        let bytes = scratch
            .block()
            .get(target.offset..end)
            .ok_or(FsError::Invalid)?;
        Ok(unsafe { core::ptr::read_unaligned(bytes.as_ptr() as *const _) })
    }

    fn push_ordinary_owner(
        &self,
        journal: &Ext2Journal,
        work: &mut OwnershipWork,
        physical: u32,
    ) -> Result<u32, FsError> {
        let physical = self.validate_block(physical)?.ok_or(FsError::Invalid)?;
        if journal.contains_physical(physical) || self.is_structural_metadata_block(physical)? {
            return Err(FsError::Invalid);
        }
        work.push_owner(physical)?;
        Ok(physical)
    }

    fn collect_owned_mapping_tree(
        &self,
        journal: &Ext2Journal,
        overlay: &[JournalOverlayEntry],
        post_images: &[u8],
        root: u32,
        level: u8,
        logical_base: u64,
        logical_blocks: u64,
        work: &mut OwnershipWork,
        inode_blocks: &mut u64,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        // EXT2-MUT: growth attaches an empty single-indirect block before the size
        // reaches it, and a shrink empties it before freeing it, so a crash can leave
        // one past the end of the file. It owns nothing else: the child check below
        // still refuses any pointer past the end.
        if !(1..=3).contains(&level) {
            return Err(FsError::Invalid);
        }
        let root = self.push_ordinary_owner(journal, work, root)?;
        *inode_blocks = inode_blocks.checked_add(1).ok_or(FsError::Invalid)?;
        work.account_mapping_block(self.block_size as usize)?;
        self.read_virtual_block(journal, overlay, post_images, root, scratch)?;

        let pointers = self.block_size as usize / 4;
        let mut children = Vec::new();
        children
            .try_reserve_exact(pointers)
            .map_err(|_| FsError::NoMem)?;
        for index in 0..pointers {
            children.push(read_u32_le(scratch.block(), index)?);
        }
        let child_span = (self.block_size as u64 / 4)
            .checked_pow((level - 1) as u32)
            .ok_or(FsError::Invalid)?;
        for (index, child) in children.into_iter().enumerate() {
            if child == 0 {
                continue;
            }
            let child_base = logical_base
                .checked_add(
                    (index as u64)
                        .checked_mul(child_span)
                        .ok_or(FsError::Invalid)?,
                )
                .ok_or(FsError::Invalid)?;
            if level == 1 {
                if child_base >= logical_blocks {
                    return Err(FsError::Invalid);
                }
                self.push_ordinary_owner(journal, work, child)?;
                *inode_blocks = inode_blocks.checked_add(1).ok_or(FsError::Invalid)?;
            } else {
                self.collect_owned_mapping_tree(
                    journal,
                    overlay,
                    post_images,
                    child,
                    level - 1,
                    child_base,
                    logical_blocks,
                    work,
                    inode_blocks,
                    scratch,
                )?;
            }
        }
        Ok(())
    }

    fn collect_inode_owners(
        &self,
        journal: &Ext2Journal,
        overlay: &[JournalOverlayEntry],
        post_images: &[u8],
        raw: &Ext2InodeRaw,
        orphan: bool,
        work: &mut OwnershipWork,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        if raw.mode == 0
            || raw.faddr != 0
            || (orphan && raw.links_count != 0)
            || (!orphan && (raw.dtime != 0 || raw.links_count == 0))
        {
            return Err(FsError::Invalid);
        }
        if raw.flags & EXT2_UNSUPPORTED_WRITE_LAYOUT_FL != 0 {
            return Err(FsError::NotSupported);
        }

        let inode_type = raw.mode & EXT2_S_IFMT;
        if inode_type == EXT2_S_IFLNK
            && (raw.size_lo >= self.block_size || (!orphan && raw.size_lo == 0))
        {
            return Err(FsError::Invalid);
        }
        let inline_symlink = inode_type == EXT2_S_IFLNK
            && raw.blocks_lo == 0
            && (raw.size_lo as usize) < core::mem::size_of_val(&raw.block);
        let mapped =
            matches!(inode_type, EXT2_S_IFREG | EXT2_S_IFDIR | EXT2_S_IFLNK) && !inline_symlink;
        let size = if inode_type == EXT2_S_IFREG {
            ((raw.size_high_or_dir_acl as u64) << 32) | raw.size_lo as u64
        } else {
            if raw.size_high_or_dir_acl != 0 {
                return Err(FsError::NotSupported);
            }
            raw.size_lo as u64
        };
        let logical_blocks = if size == 0 {
            0
        } else {
            size.checked_add(self.block_size as u64 - 1)
                .ok_or(FsError::Invalid)?
                / self.block_size as u64
        };
        let ptrs = self.block_size as u64 / 4;
        let single_base = EXT2_NDIR_BLOCKS as u64;
        let double_base = single_base.checked_add(ptrs).ok_or(FsError::Invalid)?;
        let triple_base = double_base
            .checked_add(ptrs.checked_mul(ptrs).ok_or(FsError::Invalid)?)
            .ok_or(FsError::Invalid)?;
        let capacity = triple_base
            .checked_add(
                ptrs.checked_mul(ptrs)
                    .and_then(|value| value.checked_mul(ptrs))
                    .ok_or(FsError::Invalid)?,
            )
            .ok_or(FsError::Invalid)?;
        if mapped && logical_blocks > capacity {
            return Err(FsError::Invalid);
        }

        let mut inode_blocks = 0u64;
        if raw.file_acl != 0 {
            self.push_ordinary_owner(journal, work, raw.file_acl)?;
            inode_blocks = inode_blocks.checked_add(1).ok_or(FsError::Invalid)?;
        }
        if mapped {
            if (raw.flags & EXT4_EXTENTS_FL) != 0 {
                self.collect_extent_inode_owners(
                    journal,
                    overlay,
                    post_images,
                    raw,
                    work,
                    &mut inode_blocks,
                    scratch,
                )?;
            } else {
                for index in 0..EXT2_NDIR_BLOCKS {
                    let physical = raw.block[index];
                    if physical == 0 {
                        continue;
                    }
                    if index as u64 >= logical_blocks {
                        return Err(FsError::Invalid);
                    }
                    self.push_ordinary_owner(journal, work, physical)?;
                    inode_blocks = inode_blocks.checked_add(1).ok_or(FsError::Invalid)?;
                }
                for (index, level, base) in [
                    (EXT2_IND_BLOCK, 1u8, single_base),
                    (EXT2_DIND_BLOCK, 2u8, double_base),
                    (EXT2_TIND_BLOCK, 3u8, triple_base),
                ] {
                    let root = raw.block[index];
                    if root == 0 {
                        continue;
                    }
                    self.collect_owned_mapping_tree(
                        journal,
                        overlay,
                        post_images,
                        root,
                        level,
                        base,
                        logical_blocks,
                        work,
                        &mut inode_blocks,
                        scratch,
                    )?;
                }
            }
        }
        let expected_blocks_lo = if (raw.flags & EXT4_HUGE_FILE_FL) != 0 {
            inode_blocks
        } else {
            inode_blocks
                .checked_mul((self.block_size / 512) as u64)
                .ok_or(FsError::Invalid)?
        };
        if expected_blocks_lo != raw.blocks_lo as u64 {
            return Err(FsError::Invalid);
        }
        Ok(())
    }

    /// Establish one complete block-ownership graph before the
    /// filesystem is admitted.  Every allocated bitmap bit must have
    /// exactly one structural, journal, resize, inode-data, mapping-node, or
    /// ACL owner, and every owner must be allocated.  The scan operates on the
    /// virtual post-replay image so a recovery plan is proven before any home
    /// block or RECOVER feature write occurs.
    ///
    /// Renamed from `validate_writable_ownership`. The old name encoded
    /// the bug — it was only ever called for writable mounts, leaving read-only
    /// mounts with no ownership proof at all. This scan performs no writes and is
    /// now a precondition of ADMITTING the image, in either mode.
    ///
    /// Note that skipping bitmap-clear inode slots (below) is sound only because
    /// `read_inode_raw` refuses to load an inode whose bitmap bit is clear; the
    /// two checks compose into "a reachable inode is allocated and owns every
    /// block it exposes" (INV-VFS-01). Neither half is sufficient alone.
    fn validate_block_ownership(
        &self,
        journal: &Ext2Journal,
        overlay: &[JournalOverlayEntry],
        post_images: &[u8],
    ) -> Result<usize, FsError> {
        let mut scratch = JournalRecoveryScratch::try_new(self.block_size)?;
        let proposed =
            self.read_virtual_superblock(journal, overlay, post_images, &mut scratch.control)?;
        if proposed.creator_os != self.superblock.read().creator_os {
            return Err(FsError::NotSupported);
        }
        if proposed.inodes_count > MAX_OWNERSHIP_INODES {
            return Err(FsError::NotSupported);
        }
        let orphans =
            self.read_orphan_chain(journal, overlay, post_images, &mut scratch.control)?;
        let groups = self.group_descs.read().len();
        let inode_table_blocks = (self.inodes_per_group as u64)
            .checked_mul(self.inode_size as u64)
            .and_then(|bytes| bytes.checked_add(self.block_size as u64 - 1))
            .ok_or(FsError::Invalid)?
            / self.block_size as u64;
        let desc_bytes = groups
            .checked_mul(self.group_desc_size)
            .ok_or(FsError::Invalid)?;
        let desc_blocks = u32::try_from(
            desc_bytes
                .checked_add(self.block_size as usize - 1)
                .ok_or(FsError::Invalid)?
                / self.block_size as usize,
        )
        .map_err(|_| FsError::Invalid)?;
        let sparse_super = proposed.feature_ro_compat & EXT2_FEATURE_RO_COMPAT_SPARSE_SUPER != 0;
        let mut work = OwnershipWork::try_new()?;

        for group in 0..groups {
            let desc = self.read_virtual_group_desc(
                journal,
                overlay,
                post_images,
                group,
                &mut scratch.control,
            )?;
            let current = self
                .group_descs
                .read()
                .get(group)
                .copied()
                .ok_or(FsError::Invalid)?;
            if desc.block_bitmap != current.block_bitmap
                || desc.inode_bitmap != current.inode_bitmap
                || desc.inode_table != current.inode_table
            {
                return Err(FsError::Invalid);
            }
            let group_u32 = u32::try_from(group).map_err(|_| FsError::Invalid)?;
            let group_start = proposed
                .first_data_block
                .checked_add(
                    group_u32
                        .checked_mul(proposed.blocks_per_group)
                        .ok_or(FsError::Invalid)?,
                )
                .ok_or(FsError::Invalid)?;
            let group_end = group_start
                .checked_add(cmp::min(
                    proposed.blocks_per_group,
                    proposed
                        .blocks_count
                        .checked_sub(group_start)
                        .ok_or(FsError::Invalid)?,
                ))
                .ok_or(FsError::Invalid)?;
            if Self::group_has_superblock(group_u32, sparse_super) {
                let fixed_end = group_start
                    .checked_add(1)
                    .and_then(|value| value.checked_add(desc_blocks))
                    .ok_or(FsError::Invalid)?;
                if fixed_end > group_end {
                    return Err(FsError::Invalid);
                }
                for physical in group_start..fixed_end {
                    work.push_owner(physical)?;
                }
            }
            work.push_owner(desc.block_bitmap)?;
            work.push_owner(desc.inode_bitmap)?;
            for offset in 0..inode_table_blocks {
                let physical = (desc.inode_table as u64)
                    .checked_add(offset)
                    .and_then(|value| u32::try_from(value).ok())
                    .ok_or(FsError::Invalid)?;
                work.push_owner(physical)?;
            }
        }
        for &physical in &journal.owned_blocks {
            work.push_owner(physical)?;
        }
        for &physical in self.resize_reserved_blocks.read().iter() {
            work.push_owner(physical)?;
        }

        let mut inode_bitmap = Ext2MutationScratch::try_new(self.block_size)?;
        let mut inode_block = Ext2MutationScratch::try_new(self.block_size)?;
        let inodes_per_block = self.block_size as usize / self.inode_size as usize;
        let sectors_per_block = self.block_size / 512;
        let mut free_inodes_total = 0u64;
        let mut saw_root = false;
        let has_journal = proposed.feature_compat & EXT3_FEATURE_COMPAT_HAS_JOURNAL != 0;
        let mut saw_journal = !has_journal;
        let mut saw_resize = proposed.feature_compat & EXT2_FEATURE_COMPAT_RESIZE_INODE == 0;

        for group in 0..groups {
            let desc = self.read_virtual_group_desc(
                journal,
                overlay,
                post_images,
                group,
                &mut scratch.control,
            )?;
            self.read_virtual_block(
                journal,
                overlay,
                post_images,
                desc.inode_bitmap,
                &mut inode_bitmap,
            )?;
            work.account_bitmap(self.block_size as usize)?;
            let first_inode = u32::try_from(group)
                .map_err(|_| FsError::Invalid)?
                .checked_mul(proposed.inodes_per_group)
                .ok_or(FsError::Invalid)?;
            let group_inodes = cmp::min(
                proposed.inodes_per_group,
                proposed.inodes_count.saturating_sub(first_inode),
            );
            let free_inodes = Self::bitmap_free_count(inode_bitmap.block(), group_inodes)?;
            if free_inodes != desc.free_inodes_count as u32 {
                return Err(FsError::Invalid);
            }
            free_inodes_total = free_inodes_total
                .checked_add(free_inodes as u64)
                .ok_or(FsError::Invalid)?;
            let mut used_dirs = 0u32;
            for table_offset in 0..inode_table_blocks {
                work.account_inode_table(self.block_size as usize)?;
                let physical = (desc.inode_table as u64)
                    .checked_add(table_offset)
                    .and_then(|value| u32::try_from(value).ok())
                    .ok_or(FsError::Invalid)?;
                self.read_virtual_block(journal, overlay, post_images, physical, &mut inode_block)?;
                for slot in 0..inodes_per_block {
                    let local = usize::try_from(table_offset)
                        .ok()
                        .and_then(|block| block.checked_mul(inodes_per_block))
                        .and_then(|value| value.checked_add(slot))
                        .ok_or(FsError::Invalid)?;
                    if local >= group_inodes as usize {
                        break;
                    }
                    let allocated = inode_bitmap
                        .block()
                        .get(local / 8)
                        .copied()
                        .ok_or(FsError::Invalid)?
                        & (1u8 << (local % 8))
                        != 0;
                    if !allocated {
                        continue;
                    }
                    work.inode_count = work
                        .inode_count
                        .checked_add(1)
                        .filter(|count| *count <= MAX_OWNERSHIP_INODES)
                        .ok_or(FsError::NotSupported)?;
                    let ino = first_inode
                        .checked_add(u32::try_from(local).map_err(|_| FsError::Invalid)?)
                        .and_then(|value| value.checked_add(1))
                        .ok_or(FsError::Invalid)?;
                    let start = slot
                        .checked_mul(self.inode_size as usize)
                        .ok_or(FsError::Invalid)?;
                    let end = start
                        .checked_add(size_of::<Ext2InodeRaw>())
                        .ok_or(FsError::Invalid)?;
                    let bytes = inode_block
                        .block()
                        .get(start..end)
                        .ok_or(FsError::Invalid)?;
                    let raw: Ext2InodeRaw =
                        unsafe { core::ptr::read_unaligned(bytes.as_ptr() as *const _) };
                    if ino == EXT2_ROOT_INO {
                        if raw.mode & EXT2_S_IFMT != EXT2_S_IFDIR {
                            return Err(FsError::Invalid);
                        }
                        saw_root = true;
                    }
                    if ino == proposed.journal_inum {
                        let expected_jblocks = if (raw.flags & EXT4_HUGE_FILE_FL) != 0 {
                            journal.owned_blocks.len()
                        } else {
                            journal
                                .owned_blocks
                                .len()
                                .checked_mul(sectors_per_block as usize)
                                .ok_or(FsError::Invalid)?
                        };
                        if raw.mode & EXT2_S_IFMT != EXT2_S_IFREG
                            || raw.file_acl != 0
                            || raw.blocks_lo as usize != expected_jblocks
                        {
                            return Err(FsError::Invalid);
                        }
                        saw_journal = true;
                        continue;
                    }
                    if proposed.feature_compat & EXT2_FEATURE_COMPAT_RESIZE_INODE != 0 && ino == 7 {
                        if raw.mode & EXT2_S_IFMT != EXT2_S_IFREG
                            || raw.file_acl != 0
                            || raw.blocks_lo as usize
                                != self
                                    .resize_reserved_blocks
                                    .read()
                                    .len()
                                    .checked_mul(sectors_per_block as usize)
                                    .ok_or(FsError::Invalid)?
                        {
                            return Err(FsError::Invalid);
                        }
                        saw_resize = true;
                        continue;
                    }
                    if raw.mode == 0 {
                        if ino >= proposed.first_ino {
                            return Err(FsError::Invalid);
                        }
                        continue;
                    }
                    if raw.mode & EXT2_S_IFMT == EXT2_S_IFDIR {
                        used_dirs = used_dirs.checked_add(1).ok_or(FsError::Invalid)?;
                    }
                    self.validate_orphan_directory_references(
                        journal,
                        overlay,
                        post_images,
                        ino,
                        &raw,
                        orphans.as_slice(),
                        &mut scratch.control,
                    )?;
                    self.collect_inode_owners(
                        journal,
                        overlay,
                        post_images,
                        &raw,
                        orphans.as_slice().binary_search(&ino).is_ok(),
                        &mut work,
                        &mut scratch.data,
                    )?;
                }
            }
            if used_dirs != desc.used_dirs_count as u32 {
                return Err(FsError::Invalid);
            }
        }
        if !saw_root
            || !saw_journal
            || !saw_resize
            || free_inodes_total != proposed.free_inodes_count as u64
        {
            return Err(FsError::Invalid);
        }

        work.owners.sort_unstable();
        if work.owners.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(FsError::Invalid);
        }
        if work
            .owners
            .iter()
            .any(|physical| *physical < proposed.first_data_block || *physical >= self.blocks_count)
        {
            return Err(FsError::Invalid);
        }

        let mut owner_index = 0usize;
        let mut free_blocks_total = 0u64;
        for group in 0..groups {
            let desc = self.read_virtual_group_desc(
                journal,
                overlay,
                post_images,
                group,
                &mut scratch.control,
            )?;
            self.read_virtual_block(
                journal,
                overlay,
                post_images,
                desc.block_bitmap,
                &mut inode_bitmap,
            )?;
            work.account_bitmap(self.block_size as usize)?;
            let group_start = proposed
                .first_data_block
                .checked_add(
                    u32::try_from(group)
                        .map_err(|_| FsError::Invalid)?
                        .checked_mul(proposed.blocks_per_group)
                        .ok_or(FsError::Invalid)?,
                )
                .ok_or(FsError::Invalid)?;
            let group_blocks = cmp::min(
                proposed.blocks_per_group,
                proposed
                    .blocks_count
                    .checked_sub(group_start)
                    .ok_or(FsError::Invalid)?,
            );
            let free = Self::bitmap_free_count(inode_bitmap.block(), group_blocks)?;
            if free != desc.free_blocks_count as u32 {
                return Err(FsError::Invalid);
            }
            free_blocks_total = free_blocks_total
                .checked_add(free as u64)
                .ok_or(FsError::Invalid)?;
            for bit in 0..group_blocks {
                let physical = group_start.checked_add(bit).ok_or(FsError::Invalid)?;
                let bitmap_owned = inode_bitmap
                    .block()
                    .get((bit / 8) as usize)
                    .copied()
                    .ok_or(FsError::Invalid)?
                    & (1u8 << (bit % 8))
                    != 0;
                let graph_owned = work.owners.get(owner_index).copied() == Some(physical);
                if bitmap_owned != graph_owned {
                    return Err(FsError::Invalid);
                }
                if graph_owned {
                    owner_index += 1;
                }
            }
        }
        if owner_index != work.owners.len()
            || free_blocks_total != proposed.free_blocks_count as u64
        {
            return Err(FsError::Invalid);
        }
        Ok(work.mapping_bytes)
    }

    fn validate_intent_inode_transition(
        &self,
        intent: &JournalCommitIntent,
        new: &Ext2InodeRaw,
    ) -> Result<(), FsError> {
        if tree::is_kind(intent.kind) {
            return self.validate_tree_transition(intent, new);
        }
        let old = &intent.old_inode;
        let orphan = old.links_count == 0 && new.links_count == 0;
        let kind = old.mode & EXT2_S_IFMT;
        if intent.kind == ZERO_INTENT_KIND_EXTENT_MUTATION {
            if (!orphan && !matches!(kind, EXT2_S_IFREG | EXT2_S_IFDIR))
                || (orphan && !matches!(kind, EXT2_S_IFREG | EXT2_S_IFDIR | EXT2_S_IFLNK))
                || (new.mode & EXT2_S_IFMT) != kind
                || old.mode != new.mode
                || old.uid != new.uid
                || old.gid != new.gid
                || old.links_count != new.links_count
                || (!orphan && old.dtime != 0)
                || old.dtime != new.dtime
                || old.flags != new.flags
                || (old.flags & EXT4_EXTENTS_FL) == 0
                || (old.flags & EXT2_IMMUTABLE_FL) != 0
                || old.file_acl != new.file_acl
            {
                return Err(FsError::NotSupported);
            }
            // Validate the new inode's inline 60-byte extent root structure.
            let root_bytes = unsafe {
                core::slice::from_raw_parts(
                    new.block.as_ptr().cast::<u8>(),
                    size_of_val(&new.block),
                )
            };
            extents::validate_extent_root_bytes(root_bytes)?;
            return Ok(());
        }
        if intent.kind == ZERO_INTENT_KIND_INODE_SETATTR {
            let creator_os = self.superblock.read().creator_os;
            let owner_ok = if creator_os == EXT2_OS_LINUX {
                old.osd2[0..4] == new.osd2[0..4] && old.osd2[8..12] == new.osd2[8..12]
            } else {
                old.uid == new.uid && old.gid == new.gid && old.osd2 == new.osd2
            };
            if !ext2_setattr_kind_supported(kind)
                || (new.mode & EXT2_S_IFMT) != kind
                || (!orphan && old.dtime != 0)
                || old.dtime != new.dtime
                || old.links_count != new.links_count
                || old.flags != new.flags
                || old.flags & (EXT2_IMMUTABLE_FL | EXT2_APPEND_FL) != 0
                || old.size_lo != new.size_lo
                || old.size_high_or_dir_acl != new.size_high_or_dir_acl
                || old.blocks_lo != new.blocks_lo
                || old.block != new.block
                || old.osd1 != new.osd1
                || old.generation != new.generation
                || old.file_acl != new.file_acl
                || old.faddr != new.faddr
                || !owner_ok
            {
                return Err(FsError::NotSupported);
            }
            return Ok(());
        }
        if (!orphan && kind != EXT2_S_IFREG)
            || (orphan && !matches!(kind, EXT2_S_IFREG | EXT2_S_IFDIR | EXT2_S_IFLNK))
            || new.mode & EXT2_S_IFMT != kind
            || old.mode != new.mode
            || old.uid != new.uid
            || old.atime != new.atime
            || (!orphan && old.dtime != 0)
            || old.dtime != new.dtime
            || old.gid != new.gid
            || old.links_count != new.links_count
            || old.flags != new.flags
            || old.flags & (EXT2_IMMUTABLE_FL | EXT2_UNSUPPORTED_WRITE_LAYOUT_FL) != 0
            || old.osd1 != new.osd1
            || old.generation != new.generation
            || old.file_acl != new.file_acl
            || old.faddr != new.faddr
            || old.osd2 != new.osd2
            || new.ctime != new.mtime
        {
            return Err(FsError::NotSupported);
        }
        let old_size = ((old.size_high_or_dir_acl as u64) << 32) | old.size_lo as u64;
        let new_size = ((new.size_high_or_dir_acl as u64) << 32) | new.size_lo as u64;
        self.check_tree_size(new, new_size)?;
        let shrinking = matches!(
            intent.kind,
            ZERO_INTENT_KIND_DIRECT_FREE
                | ZERO_INTENT_KIND_INODE_SHRINK
                | ZERO_INTENT_KIND_INDIRECT_ROOT_FREE
                | ZERO_INTENT_KIND_INDIRECT_DATA_FREE
        );
        if (new_size < old_size && !shrinking) || (shrinking && old.flags & EXT2_APPEND_FL != 0) {
            return Err(FsError::NotSupported);
        }
        let sectors = self.block_size / 512;
        let others_unchanged = |skip: Option<usize>| {
            (0..old.block.len())
                .all(|pointer| Some(pointer) == skip || old.block[pointer] == new.block[pointer])
        };
        match intent.kind {
            ZERO_INTENT_KIND_INDIRECT_ROOT_ALLOCATION => {
                // The root holds no data yet, so the size must not move.
                if intent.physical == 0
                    || old.block[EXT2_IND_BLOCK] != 0
                    || new.block[EXT2_IND_BLOCK] != intent.physical
                    || new.blocks_lo
                        != old.blocks_lo.checked_add(sectors).ok_or(FsError::Invalid)?
                    || new_size != old_size
                    || !others_unchanged(Some(EXT2_IND_BLOCK))
                {
                    return Err(FsError::NotSupported);
                }
            }
            ZERO_INTENT_KIND_INDIRECT_ROOT_FREE => {
                let direct_limit = (EXT2_NDIR_BLOCKS as u64)
                    .checked_mul(self.block_size as u64)
                    .ok_or(FsError::Invalid)?;
                if intent.physical == 0
                    || old.block[EXT2_IND_BLOCK] != intent.physical
                    || new.block[EXT2_IND_BLOCK] != 0
                    || old.blocks_lo
                        != new.blocks_lo.checked_add(sectors).ok_or(FsError::Invalid)?
                    || new_size > old_size
                    || new_size > direct_limit
                    || !others_unchanged(Some(EXT2_IND_BLOCK))
                {
                    return Err(FsError::NotSupported);
                }
            }
            ZERO_INTENT_KIND_INDIRECT_DATA_ALLOCATION | ZERO_INTENT_KIND_INDIRECT_DATA_FREE => {
                let start = (intent.file_block as u64)
                    .checked_mul(self.block_size as u64)
                    .ok_or(FsError::Invalid)?;
                let pointer = intent
                    .file_block
                    .checked_sub(EXT2_NDIR_BLOCKS as u32)
                    .ok_or(FsError::Invalid)?;
                let transition_valid = if intent.kind == ZERO_INTENT_KIND_INDIRECT_DATA_ALLOCATION {
                    new.blocks_lo == old.blocks_lo.checked_add(sectors).ok_or(FsError::Invalid)?
                        && new_size > start
                } else {
                    old.blocks_lo == new.blocks_lo.checked_add(sectors).ok_or(FsError::Invalid)?
                        && new_size <= old_size
                        && new_size <= start
                };
                if pointer >= self.block_size / 4
                    || intent.physical == 0
                    || old.block[EXT2_IND_BLOCK] == 0
                    || !others_unchanged(None)
                    || !transition_valid
                {
                    return Err(FsError::NotSupported);
                }
            }
            ZERO_INTENT_KIND_INODE_SHRINK => {
                if old.block != new.block || old.blocks_lo != new.blocks_lo || new_size >= old_size
                {
                    return Err(FsError::NotSupported);
                }
            }
            ZERO_INTENT_KIND_DIRECT_FREE => {
                let index = usize::try_from(intent.file_block).map_err(|_| FsError::Invalid)?;
                if index >= EXT2_NDIR_BLOCKS
                    || intent.physical == 0
                    || old.block[index] != intent.physical
                    || new.block[index] != 0
                    || old.blocks_lo
                        != new
                            .blocks_lo
                            .checked_add(self.block_size / 512)
                            .ok_or(FsError::Invalid)?
                    || new_size > old_size
                    || new_size
                        > (index as u64)
                            .checked_mul(self.block_size as u64)
                            .ok_or(FsError::Invalid)?
                {
                    return Err(FsError::NotSupported);
                }
                for pointer in 0..old.block.len() {
                    if pointer != index && old.block[pointer] != new.block[pointer] {
                        return Err(FsError::NotSupported);
                    }
                }
            }
            ZERO_INTENT_KIND_INODE_UPDATE => {
                if old.block != new.block || old.blocks_lo != new.blocks_lo {
                    return Err(FsError::NotSupported);
                }
            }
            ZERO_INTENT_KIND_DIRECT_ALLOCATION => {
                let index = usize::try_from(intent.file_block).map_err(|_| FsError::Invalid)?;
                if index >= EXT2_NDIR_BLOCKS
                    || old.block[index] != 0
                    || new.block[index] != intent.physical
                    || intent.physical == 0
                    || new.blocks_lo
                        != old
                            .blocks_lo
                            .checked_add(self.block_size / 512)
                            .ok_or(FsError::Invalid)?
                    || new_size
                        <= (index as u64)
                            .checked_mul(self.block_size as u64)
                            .ok_or(FsError::Invalid)?
                {
                    return Err(FsError::NotSupported);
                }
                for pointer in 0..old.block.len() {
                    if pointer != index && old.block[pointer] != new.block[pointer] {
                        return Err(FsError::NotSupported);
                    }
                }
            }
            _ => return Err(FsError::Invalid),
        }
        Ok(())
    }

    fn validate_recovery_grammar(
        &self,
        overlay: &[JournalOverlayEntry],
        post_images: &[u8],
        intent: Option<&JournalCommitIntent>,
    ) -> Result<Vec<u8>, FsError> {
        self.validate_recovery_grammar_core(overlay, post_images, intent, true)
    }

    fn validate_recovery_grammar_core(
        &self,
        overlay: &[JournalOverlayEntry],
        post_images: &[u8],
        intent: Option<&JournalCommitIntent>,
        validate_contents: bool,
    ) -> Result<Vec<u8>, FsError> {
        if overlay.is_empty() {
            if intent.is_some() || !post_images.is_empty() {
                return Err(FsError::Invalid);
            }
            return Ok(Vec::new());
        }
        let intent = intent.ok_or(FsError::Invalid)?;
        if overlay.len() != usize::from(intent.metadata_count)
            || !matches!(
                overlay.len(),
                1 | DIRECT_ALLOCATION_METADATA_BLOCKS | 2 | 3 | 5 | 6
            )
            || post_images.len()
                != overlay
                    .len()
                    .checked_mul(self.block_size as usize)
                    .ok_or(FsError::Invalid)?
        {
            return Err(FsError::NotSupported);
        }
        for entry in overlay {
            let order = usize::try_from(entry.order).map_err(|_| FsError::Invalid)?;
            if order >= overlay.len() {
                return Err(FsError::NotSupported);
            }
            let expected = if order == 0 { 0 } else { JBD2_FLAG_SAME_UUID }
                | if order + 1 == overlay.len() {
                    JBD2_FLAG_LAST_TAG
                } else {
                    0
                };
            if entry.flags & !JBD2_FLAG_ESCAPE != expected {
                return Err(FsError::NotSupported);
            }
        }

        if namespace::is_kind(intent.kind) {
            return self.validate_namespace_grammar(intent, overlay, post_images);
        }
        if intent.kind == ZERO_INTENT_KIND_FILE_CREATE {
            return self.validate_recovery_file_create(
                intent,
                overlay,
                post_images,
                validate_contents,
            );
        }
        if matches!(intent.kind, ZERO_INTENT_KIND_FILE_RENAME | tree::RENAME) {
            return self.validate_recovery_rename(intent, overlay, post_images, validate_contents);
        }

        let inode_target = self.inode_write_target(intent.inode_number)?;
        let inode_entry = overlay
            .iter()
            .copied()
            .find(|entry| entry.order as usize + 1 == overlay.len())
            .ok_or(FsError::Invalid)?;
        if inode_entry.home != inode_target.block {
            return Err(FsError::NotSupported);
        }
        let inode_image = self.frozen_overlay_image(post_images, inode_entry)?;
        let inode_end = inode_target
            .start
            .checked_add(size_of::<Ext2InodeRaw>())
            .ok_or(FsError::Invalid)?;
        let new_inode: Ext2InodeRaw = unsafe {
            core::ptr::read_unaligned(
                inode_image
                    .get(inode_target.start..inode_end)
                    .ok_or(FsError::Invalid)?
                    .as_ptr() as *const Ext2InodeRaw,
            )
        };
        self.validate_intent_inode_transition(intent, &new_inode)?;

        let mut pre_images = Vec::new();
        pre_images
            .try_reserve_exact(post_images.len())
            .map_err(|_| FsError::NoMem)?;
        pre_images.extend_from_slice(post_images);

        let tree_edge = if tree::is_kind(intent.kind) {
            let mut scratch = Ext2MutationScratch::try_new(self.block_size)?;
            Some(self.tree_edge(
                &intent.old_inode,
                intent.file_block,
                intent.tree_level,
                overlay,
                post_images,
                &mut scratch,
            )?)
        } else {
            None
        };
        let freeing = matches!(
            intent.kind,
            tree::DETACH
                | ZERO_INTENT_KIND_DIRECT_FREE
                | ZERO_INTENT_KIND_INDIRECT_ROOT_FREE
                | ZERO_INTENT_KIND_INDIRECT_DATA_FREE
        );
        let with_mapping = tree_edge.is_some_and(|edge| edge.parent.is_some())
            || matches!(
                intent.kind,
                ZERO_INTENT_KIND_INDIRECT_DATA_ALLOCATION | ZERO_INTENT_KIND_INDIRECT_DATA_FREE
            );
        match intent.kind {
            ZERO_INTENT_KIND_EXTENT_MUTATION => {
                // Inode table home is always the last overlay entry; reverse its
                // inode slot and verify pre-image SHA-256.
                let inode_pre = pre_images
                    .get_mut(
                        inode_entry.image_offset
                            ..inode_entry
                                .image_offset
                                .checked_add(self.block_size as usize)
                                .ok_or(FsError::Invalid)?,
                    )
                    .ok_or(FsError::Invalid)?;
                Self::replace_inode_in_block(inode_pre, inode_target, &intent.old_inode)?;
                if Sha256::digest(inode_pre) != intent.preimage_hashes[inode_entry.order as usize] {
                    return Err(FsError::Invalid);
                }
                let mut disk_buf = Ext2BlockBuf::try_new_zeroed(self.block_size as usize)?;
                let mut exact_mask: u8 = 1u8 << (inode_entry.order as usize);
                let mut all_pre_exact = true;
                for entry in overlay {
                    let order = usize::try_from(entry.order).map_err(|_| FsError::Invalid)?;
                    if order == inode_entry.order as usize {
                        continue;
                    }
                    let image_end = entry
                        .image_offset
                        .checked_add(self.block_size as usize)
                        .ok_or(FsError::Invalid)?;
                    let pre_slot = pre_images
                        .get_mut(entry.image_offset..image_end)
                        .ok_or(FsError::Invalid)?;
                    // For block-alloc/free bitmap/GD/SB homes (orders 0, 1, 2 when
                    // `intent.physical != 0`), reverse the exact 1-bit / +-1 edit so
                    // even mid-sector torn checkpoint writes recover cleanly.
                    if intent.physical != 0 && order <= 2 {
                        let freeing = intent.file_block != 0;
                        let sb = *self.superblock.read();
                        let relative = intent
                            .physical
                            .checked_sub(sb.first_data_block)
                            .ok_or(FsError::Invalid)?;
                        let group = usize::try_from(relative / sb.blocks_per_group)
                            .map_err(|_| FsError::Invalid)?;
                        let bit = relative % sb.blocks_per_group;
                        let desc = self
                            .group_descs
                            .read()
                            .get(group)
                            .copied()
                            .ok_or(FsError::Invalid)?;
                        let desc_target = self.group_desc_write_target(group)?;
                        if order == 0 && entry.home == desc.block_bitmap {
                            let byte_idx =
                                usize::try_from(bit / 8).map_err(|_| FsError::Invalid)?;
                            let mask = 1u8 << (bit % 8);
                            let byte = pre_slot.get_mut(byte_idx).ok_or(FsError::Invalid)?;
                            if freeing {
                                *byte |= mask;
                            } else {
                                *byte &= !mask;
                            }
                            if Sha256::digest(pre_slot) == intent.preimage_hashes[order] {
                                exact_mask |= 1u8 << order;
                                continue;
                            }
                            return Err(FsError::Invalid);
                        } else if order == 1 && entry.home == desc_target.block {
                            let off = desc_target
                                .offset
                                .checked_add(core::mem::offset_of!(
                                    Ext2GroupDesc,
                                    free_blocks_count
                                ))
                                .ok_or(FsError::Invalid)?;
                            let after = u16::from_le_bytes(
                                pre_slot
                                    .get(off..off + 2)
                                    .ok_or(FsError::Invalid)?
                                    .try_into()
                                    .map_err(|_| FsError::Invalid)?,
                            );
                            let before = if freeing {
                                after.checked_sub(1)
                            } else {
                                after.checked_add(1)
                            }
                            .ok_or(FsError::Invalid)?;
                            pre_slot[off..off + 2].copy_from_slice(&before.to_le_bytes());
                            if Sha256::digest(pre_slot) == intent.preimage_hashes[order] {
                                exact_mask |= 1u8 << order;
                                continue;
                            }
                            return Err(FsError::Invalid);
                        } else if order == 2 && entry.home == self.superblock_home_target().0 {
                            let off = self
                                .superblock_home_target()
                                .1
                                .checked_add(core::mem::offset_of!(
                                    Ext2Superblock,
                                    free_blocks_count
                                ))
                                .ok_or(FsError::Invalid)?;
                            let after = u32::from_le_bytes(
                                pre_slot
                                    .get(off..off + 4)
                                    .ok_or(FsError::Invalid)?
                                    .try_into()
                                    .map_err(|_| FsError::Invalid)?,
                            );
                            let before = if freeing {
                                after.checked_sub(1)
                            } else {
                                after.checked_add(1)
                            }
                            .ok_or(FsError::Invalid)?;
                            pre_slot[off..off + 4].copy_from_slice(&before.to_le_bytes());
                            if Sha256::digest(pre_slot) == intent.preimage_hashes[order] {
                                exact_mask |= 1u8 << order;
                                continue;
                            }
                            return Err(FsError::Invalid);
                        }
                    }
                    // External extent tree node blocks: if still at authentic
                    // pre-image on disk, preserve exact pre-image; if already
                    // checkpointed (or mid-sector torn during checkpoint of this
                    // already-committed SHA-256-authenticated transaction), avoid
                    // synthesizing a hybrid pre/post state.
                    self.read_physical_block(entry.home, &mut disk_buf)?;
                    if Sha256::digest(&disk_buf) == intent.preimage_hashes[order] {
                        pre_slot.copy_from_slice(&disk_buf);
                        exact_mask |= 1u8 << order;
                    } else {
                        all_pre_exact = false;
                    }
                }
                if !all_pre_exact {
                    // Verify torn-sector integrity on every structurally-reversed
                    // home (bitmap, GD, SB, inode) before skipping pre-tx ownership
                    // check; post-tx `validate_block_ownership(post_images)` still
                    // validates the entire recovered filesystem unconditionally.
                    let sector_size = self.sector_size as usize;
                    for entry in overlay {
                        let order = usize::try_from(entry.order).map_err(|_| FsError::Invalid)?;
                        if (exact_mask & (1u8 << order)) == 0 {
                            continue;
                        }
                        let pre_image = self.frozen_overlay_image(&pre_images, *entry)?;
                        let post_image = self.frozen_overlay_image(post_images, *entry)?;
                        self.read_physical_block(entry.home, &mut disk_buf)?;
                        if !Self::checkpoint_matches_torn_sectors(
                            &disk_buf,
                            pre_image,
                            post_image,
                            sector_size,
                        ) {
                            return Err(FsError::NotSupported);
                        }
                    }
                    return Ok(Vec::new());
                }
                return Ok(pre_images);
            }
            ZERO_INTENT_KIND_INODE_UPDATE
            | ZERO_INTENT_KIND_INODE_SHRINK
            | ZERO_INTENT_KIND_INODE_SETATTR => {
                if overlay.len() != 1 || inode_entry.order != 0 {
                    return Err(FsError::NotSupported);
                }
                let pre = pre_images
                    .get_mut(
                        inode_entry.image_offset
                            ..inode_entry
                                .image_offset
                                .checked_add(self.block_size as usize)
                                .ok_or(FsError::Invalid)?,
                    )
                    .ok_or(FsError::Invalid)?;
                Self::replace_inode_in_block(pre, inode_target, &intent.old_inode)?;
            }
            tree::ATTACH
            | tree::DETACH
            | tree::DIR_GROW
            | ZERO_INTENT_KIND_DIRECT_ALLOCATION
            | ZERO_INTENT_KIND_DIRECT_FREE
            | ZERO_INTENT_KIND_INDIRECT_ROOT_ALLOCATION
            | ZERO_INTENT_KIND_INDIRECT_ROOT_FREE
            | ZERO_INTENT_KIND_INDIRECT_DATA_ALLOCATION
            | ZERO_INTENT_KIND_INDIRECT_DATA_FREE => {
                let home_count = if with_mapping {
                    INDIRECT_DATA_METADATA_BLOCKS
                } else {
                    DIRECT_ALLOCATION_METADATA_BLOCKS
                };
                if overlay.len() != home_count {
                    return Err(FsError::NotSupported);
                }
                let sb = *self.superblock.read();
                let relative = intent
                    .physical
                    .checked_sub(sb.first_data_block)
                    .ok_or(FsError::Invalid)?;
                let group = usize::try_from(relative / sb.blocks_per_group)
                    .map_err(|_| FsError::Invalid)?;
                let bit = relative % sb.blocks_per_group;
                let desc = self
                    .group_descs
                    .read()
                    .get(group)
                    .copied()
                    .ok_or(FsError::Invalid)?;
                let desc_target = self.group_desc_write_target(group)?;
                let mut expected_homes = [
                    desc.block_bitmap,
                    desc_target.block,
                    self.superblock_home_target().0,
                    inode_target.block,
                    0,
                ];
                if with_mapping {
                    expected_homes[3] = tree_edge
                        .and_then(|edge| edge.parent)
                        .map_or(intent.old_inode.block[EXT2_IND_BLOCK], |parent| parent.0);
                    expected_homes[4] = inode_target.block;
                }
                for order in 0..home_count {
                    let entry = overlay
                        .iter()
                        .find(|entry| entry.order as usize == order)
                        .ok_or(FsError::Invalid)?;
                    if entry.home != expected_homes[order] {
                        return Err(FsError::NotSupported);
                    }
                }
                if with_mapping {
                    // The pointer must hold exactly this intent's block after the
                    // edit, and exactly nothing (or this block) before it.
                    let pointer = if let Some((_, pointer)) = tree_edge.and_then(|edge| edge.parent)
                    {
                        pointer
                    } else {
                        usize::try_from(
                            intent
                                .file_block
                                .checked_sub(EXT2_NDIR_BLOCKS as u32)
                                .ok_or(FsError::Invalid)?,
                        )
                        .map_err(|_| FsError::Invalid)?
                    };
                    let mapping_entry = overlay
                        .iter()
                        .find(|entry| entry.order == 3)
                        .ok_or(FsError::Invalid)?;
                    let mapping = pre_images
                        .get_mut(
                            mapping_entry.image_offset
                                ..mapping_entry
                                    .image_offset
                                    .checked_add(self.block_size as usize)
                                    .ok_or(FsError::Invalid)?,
                        )
                        .ok_or(FsError::Invalid)?;
                    let (after, before) = if freeing {
                        (0, intent.physical)
                    } else {
                        (intent.physical, 0)
                    };
                    if read_u32_le(mapping, pointer)? != after {
                        return Err(FsError::NotSupported);
                    }
                    let start = pointer.checked_mul(4).ok_or(FsError::Invalid)?;
                    mapping
                        .get_mut(start..start.checked_add(4).ok_or(FsError::Invalid)?)
                        .ok_or(FsError::Invalid)?
                        .copy_from_slice(&before.to_le_bytes());
                }

                let bitmap_entry = overlay
                    .iter()
                    .find(|entry| entry.order == 0)
                    .ok_or(FsError::Invalid)?;
                let bitmap = pre_images
                    .get_mut(
                        bitmap_entry.image_offset
                            ..bitmap_entry
                                .image_offset
                                .checked_add(self.block_size as usize)
                                .ok_or(FsError::Invalid)?,
                    )
                    .ok_or(FsError::Invalid)?;
                let byte = bitmap.get_mut((bit / 8) as usize).ok_or(FsError::Invalid)?;
                let mask = 1u8 << (bit % 8);
                if (*byte & mask != 0) != !freeing {
                    return Err(FsError::NotSupported);
                }
                *byte ^= mask;

                let desc_entry = overlay
                    .iter()
                    .find(|entry| entry.order == 1)
                    .ok_or(FsError::Invalid)?;
                let desc_image = pre_images
                    .get_mut(
                        desc_entry.image_offset
                            ..desc_entry
                                .image_offset
                                .checked_add(self.block_size as usize)
                                .ok_or(FsError::Invalid)?,
                    )
                    .ok_or(FsError::Invalid)?;
                let desc_offset = desc_target
                    .offset
                    .checked_add(core::mem::offset_of!(Ext2GroupDesc, free_blocks_count))
                    .ok_or(FsError::Invalid)?;
                let after = u16::from_le_bytes(
                    desc_image
                        .get(desc_offset..desc_offset + 2)
                        .ok_or(FsError::Invalid)?
                        .try_into()
                        .map_err(|_| FsError::Invalid)?,
                );
                desc_image[desc_offset..desc_offset + 2].copy_from_slice(
                    &(if freeing {
                        after.checked_sub(1)
                    } else {
                        after.checked_add(1)
                    })
                    .ok_or(FsError::Invalid)?
                    .to_le_bytes(),
                );

                let super_entry = overlay
                    .iter()
                    .find(|entry| entry.order == 2)
                    .ok_or(FsError::Invalid)?;
                let super_image = pre_images
                    .get_mut(
                        super_entry.image_offset
                            ..super_entry
                                .image_offset
                                .checked_add(self.block_size as usize)
                                .ok_or(FsError::Invalid)?,
                    )
                    .ok_or(FsError::Invalid)?;
                let super_offset = self
                    .superblock_home_target()
                    .1
                    .checked_add(core::mem::offset_of!(Ext2Superblock, free_blocks_count))
                    .ok_or(FsError::Invalid)?;
                let after = u32::from_le_bytes(
                    super_image
                        .get(super_offset..super_offset + 4)
                        .ok_or(FsError::Invalid)?
                        .try_into()
                        .map_err(|_| FsError::Invalid)?,
                );
                super_image[super_offset..super_offset + 4].copy_from_slice(
                    &(if freeing {
                        after.checked_sub(1)
                    } else {
                        after.checked_add(1)
                    })
                    .ok_or(FsError::Invalid)?
                    .to_le_bytes(),
                );

                let inode_pre = pre_images
                    .get_mut(
                        inode_entry.image_offset
                            ..inode_entry
                                .image_offset
                                .checked_add(self.block_size as usize)
                                .ok_or(FsError::Invalid)?,
                    )
                    .ok_or(FsError::Invalid)?;
                Self::replace_inode_in_block(inode_pre, inode_target, &intent.old_inode)?;
            }
            _ => return Err(FsError::Invalid),
        }

        for entry in overlay {
            let order = usize::try_from(entry.order).map_err(|_| FsError::Invalid)?;
            let image = pre_images
                .get(
                    entry.image_offset
                        ..entry
                            .image_offset
                            .checked_add(self.block_size as usize)
                            .ok_or(FsError::Invalid)?,
                )
                .ok_or(FsError::Invalid)?;
            if Sha256::digest(image) != intent.preimage_hashes[order] {
                return Err(FsError::Invalid);
            }
        }
        Ok(pre_images)
    }

    /// Recovery-side validation + preimage reconstruction for a FileCreate
    /// transaction.  Re-derives the home set from `intent` (new_ino, parent_ino,
    /// old parent inode) + filesystem geometry, validates the overlay matches
    /// the expected ordered homes, reverses each edit on a copy of the
    /// post-images, and verifies every preimage hash.  This is the exact inverse
    /// of `build_metadata_image`'s FileCreate arm and must match
    /// `metadata_preimage_hash`'s FileCreate arm byte-for-byte (verified by the
    /// 5/6-block FileCreate round-trip self-test).
    fn validate_recovery_file_create(
        &self,
        intent: &JournalCommitIntent,
        overlay: &[JournalOverlayEntry],
        post_images: &[u8],
        validate_contents: bool,
    ) -> Result<Vec<u8>, FsError> {
        let new_ino = intent.new_ino;
        let parent_ino = intent.parent_ino;
        if new_ino == 0 || parent_ino == 0 {
            return Err(FsError::NotSupported);
        }
        let new_target = self.inode_write_target(new_ino)?;
        let parent_target = self.inode_write_target(parent_ino)?;
        let coalesced = new_target.block == parent_target.block;
        let expected_count = if coalesced { 5 } else { 6 };
        if overlay.len() != expected_count {
            return Err(FsError::NotSupported);
        }
        let (new_group, new_index) = self.inode_group_index(new_ino).ok_or(FsError::Invalid)?;
        let (bitmap_block, group_desc_target) = {
            let descs = self.group_descs.read();
            let desc = descs.get(new_group).copied().ok_or(FsError::Invalid)?;
            (desc.inode_bitmap, self.group_desc_write_target(new_group)?)
        };
        if bitmap_block == 0 || bitmap_block >= self.blocks_count {
            return Err(FsError::NotSupported);
        }
        let bitmap_byte = new_index / 8;
        let bitmap_mask = 1u8 << (new_index % 8);
        let super_home = self.superblock_home_target();
        // Parent directory's last data block: the highest non-zero direct block
        // pointer of the parent inode (block array unchanged in Case A, so the
        // old and new parent inodes agree).
        let mut dir_block = 0u32;
        for index in 0..EXT2_NDIR_BLOCKS {
            if intent.old_inode.block[index] != 0 {
                dir_block = intent.old_inode.block[index];
            }
        }
        if dir_block == 0 {
            return Err(FsError::NotSupported);
        }
        let expected_home = |role: FileCreateHomeRole| -> u32 {
            match role {
                FileCreateHomeRole::Bitmap => bitmap_block,
                FileCreateHomeRole::GroupDesc => group_desc_target.block,
                FileCreateHomeRole::Superblock => super_home.0,
                FileCreateHomeRole::NewInode | FileCreateHomeRole::CoalescedInode => {
                    new_target.block
                }
                FileCreateHomeRole::ParentInode => parent_target.block,
                FileCreateHomeRole::DirData => dir_block,
            }
        };
        // Validate each overlay entry's home matches its role (ordered by the
        // commit-time index `entry.order`).
        for entry in overlay {
            let order = usize::try_from(entry.order).map_err(|_| FsError::Invalid)?;
            let role = file_create_role(coalesced, order).ok_or(FsError::Invalid)?;
            if entry.home != expected_home(role) {
                return Err(FsError::NotSupported);
            }
        }
        // Distinct-home invariant (defense-in-depth): no two roles share a block.
        for a in 0..expected_count {
            for b in (a + 1)..expected_count {
                let ra = file_create_role(coalesced, a).ok_or(FsError::Invalid)?;
                let rb = file_create_role(coalesced, b).ok_or(FsError::Invalid)?;
                if expected_home(ra) == expected_home(rb) {
                    return Err(FsError::NotSupported);
                }
            }
        }

        let mut pre_images = Vec::new();
        pre_images
            .try_reserve_exact(post_images.len())
            .map_err(|_| FsError::NoMem)?;
        pre_images.extend_from_slice(post_images);

        for entry in overlay {
            let order = usize::try_from(entry.order).map_err(|_| FsError::Invalid)?;
            let role = file_create_role(coalesced, order).ok_or(FsError::Invalid)?;
            let image_end = entry
                .image_offset
                .checked_add(self.block_size as usize)
                .ok_or(FsError::Invalid)?;
            let image = pre_images
                .get_mut(entry.image_offset..image_end)
                .ok_or(FsError::Invalid)?;
            match role {
                FileCreateHomeRole::Bitmap => {
                    let byte = image.get_mut(bitmap_byte).ok_or(FsError::Invalid)?;
                    *byte &= !bitmap_mask;
                }
                FileCreateHomeRole::GroupDesc => {
                    let off = group_desc_target
                        .offset
                        .checked_add(core::mem::offset_of!(Ext2GroupDesc, free_inodes_count))
                        .ok_or(FsError::Invalid)?;
                    let after = u16::from_le_bytes(
                        image
                            .get(off..off.checked_add(2).ok_or(FsError::Invalid)?)
                            .ok_or(FsError::Invalid)?
                            .try_into()
                            .map_err(|_| FsError::Invalid)?,
                    );
                    let before = after.checked_add(1).ok_or(FsError::Invalid)?;
                    image[off..off + 2].copy_from_slice(&before.to_le_bytes());
                }
                FileCreateHomeRole::Superblock => {
                    let off = super_home
                        .1
                        .checked_add(core::mem::offset_of!(Ext2Superblock, free_inodes_count))
                        .ok_or(FsError::Invalid)?;
                    let after = u32::from_le_bytes(
                        image
                            .get(off..off.checked_add(4).ok_or(FsError::Invalid)?)
                            .ok_or(FsError::Invalid)?
                            .try_into()
                            .map_err(|_| FsError::Invalid)?,
                    );
                    let before = after.checked_add(1).ok_or(FsError::Invalid)?;
                    image[off..off + 4].copy_from_slice(&before.to_le_bytes());
                }
                FileCreateHomeRole::NewInode | FileCreateHomeRole::CoalescedInode => {
                    // Pre-image slot was all zero (all-zero-slot gate at create).
                    let start = new_target.start;
                    let slot_end = start
                        .checked_add(self.inode_size as usize)
                        .ok_or(FsError::Invalid)?;
                    image
                        .get_mut(start..slot_end)
                        .ok_or(FsError::Invalid)?
                        .fill(0);
                    if role == FileCreateHomeRole::CoalescedInode {
                        Self::replace_inode_in_block(image, parent_target, &intent.old_inode)?;
                    }
                }
                FileCreateHomeRole::ParentInode => {
                    Self::replace_inode_in_block(image, parent_target, &intent.old_inode)?;
                }
                FileCreateHomeRole::DirData => {
                    Self::reverse_file_create_dir_data(image, new_ino, self.block_size as usize)?;
                }
            }
        }

        // Verify every preimage hash, indexed by commit-time order.
        for entry in overlay {
            let order = usize::try_from(entry.order).map_err(|_| FsError::Invalid)?;
            let image_end = entry
                .image_offset
                .checked_add(self.block_size as usize)
                .ok_or(FsError::Invalid)?;
            let image = pre_images
                .get(entry.image_offset..image_end)
                .ok_or(FsError::Invalid)?;
            if Sha256::digest(image) != intent.preimage_hashes[order] {
                return Err(FsError::Invalid);
            }
        }
        if validate_contents {
            self.validate_legacy_create_contents(
                intent,
                overlay,
                &pre_images,
                post_images,
                dir_block,
            )?;
        }
        Ok(pre_images)
    }

    /// Reverse a FileCreate directory-data edit: the new dirent (the entry whose
    /// inode == `new_ino`) was carved from the former-last entry's `rec_len`
    /// tail.  Restore the former-last entry's original `rec_len` (= its shrunk
    /// `rec_len` + the new entry's `rec_len`) and zero the new entry's slot.
    fn reverse_file_create_dir_data(
        image: &mut [u8],
        new_ino: u32,
        block_size: usize,
    ) -> Result<(), FsError> {
        let head_size = size_of::<Ext2DirEntryHead>();
        let mut off = 0usize;
        let mut prev_off: Option<usize> = None;
        while off < block_size
            && off
                .checked_add(head_size)
                .map_or(false, |end| end <= block_size)
        {
            let head: Ext2DirEntryHead =
                unsafe { core::ptr::read_unaligned(image[off..].as_ptr() as *const _) };
            let rec_len = usize::from(head.rec_len);
            if rec_len < head_size
                || off
                    .checked_add(rec_len)
                    .map_or(true, |end| end > block_size)
            {
                return Err(FsError::Invalid);
            }
            if head.inode == new_ino {
                let last_off = prev_off.ok_or(FsError::Invalid)?;
                let rl_start = last_off.checked_add(4).ok_or(FsError::Invalid)?;
                let rl_end = last_off.checked_add(6).ok_or(FsError::Invalid)?;
                let minimal_rec_len = u16::from_le_bytes(
                    image
                        .get(rl_start..rl_end)
                        .ok_or(FsError::Invalid)?
                        .try_into()
                        .map_err(|_| FsError::Invalid)?,
                );
                let old_rec_len = minimal_rec_len
                    .checked_add(head.rec_len)
                    .ok_or(FsError::Invalid)?;
                image
                    .get_mut(rl_start..rl_end)
                    .ok_or(FsError::Invalid)?
                    .copy_from_slice(&old_rec_len.to_le_bytes());
                let new_end = off.checked_add(rec_len).ok_or(FsError::Invalid)?;
                image.get_mut(off..new_end).ok_or(FsError::Invalid)?.fill(0);
                return Ok(());
            }
            prev_off = Some(off);
            off = off.checked_add(rec_len).ok_or(FsError::Invalid)?;
        }
        Err(FsError::Invalid)
    }

    /// Recovery-side validation + preimage reconstruction for a FileRename
    /// transaction (2 homes: dir data at order 0, parent inode at order 1).
    /// Re-derives the homes from `intent` (parent inode target + the parent's
    /// last non-zero direct block), validates the overlay matches, reverses
    /// each edit, and verifies the preimage hashes.  Exact inverse of
    /// `metadata_preimage_hash`'s Rename arm (verified by the rename round-trip
    /// self-test).
    fn validate_recovery_rename(
        &self,
        intent: &JournalCommitIntent,
        overlay: &[JournalOverlayEntry],
        post_images: &[u8],
        validate_contents: bool,
    ) -> Result<Vec<u8>, FsError> {
        let parent_ino = intent.inode_number;
        if parent_ino == 0 {
            return Err(FsError::NotSupported);
        }
        let parent_target = self.inode_write_target(parent_ino)?;
        let mut dir_block = 0u32;
        if intent.kind == tree::RENAME {
            let parent = &intent.old_inode;
            if parent.mode & EXT2_S_IFMT != EXT2_S_IFDIR
                || parent.size_lo % self.block_size != 0
                || parent.size_high_or_dir_acl != 0
                || parent.flags & EXT2_INDEX_FL != 0
                || intent.file_block >= parent.size_lo / self.block_size
            {
                return Err(FsError::Invalid);
            }
            let mut scratch = Ext2MutationScratch::try_new(self.block_size)?;
            dir_block = self
                .map_tree_block(
                    parent,
                    intent.file_block,
                    overlay,
                    post_images,
                    &mut scratch,
                )?
                .ok_or(FsError::Invalid)?;
            if dir_block != intent.physical {
                return Err(FsError::Invalid);
            }
        } else {
            for i in 0..EXT2_NDIR_BLOCKS {
                if intent.old_inode.block[i] != 0 {
                    dir_block = intent.old_inode.block[i];
                }
            }
        }
        if dir_block == 0 {
            return Err(FsError::NotSupported);
        }
        if overlay.len() != 2 {
            return Err(FsError::NotSupported);
        }
        let expected_homes = [dir_block, parent_target.block];
        for entry in overlay {
            let order = usize::try_from(entry.order).map_err(|_| FsError::Invalid)?;
            if order >= 2 {
                return Err(FsError::Invalid);
            }
            if entry.home != expected_homes[order] {
                return Err(FsError::NotSupported);
            }
        }
        // Distinct-home invariant: dir data block != parent inode table block.
        if expected_homes[0] == expected_homes[1] {
            return Err(FsError::NotSupported);
        }

        let dir_off = usize::try_from(intent.rename_dir_off).map_err(|_| FsError::Invalid)?;
        let rec_len = usize::from(intent.rename_rec_len);
        let head_size = size_of::<Ext2DirEntryHead>();
        if dir_off >= self.block_size as usize
            || rec_len < head_size
            || dir_off
                .checked_add(rec_len)
                .map_or(true, |e| e > self.block_size as usize)
        {
            return Err(FsError::Invalid);
        }

        let mut pre_images = Vec::new();
        pre_images
            .try_reserve_exact(post_images.len())
            .map_err(|_| FsError::NoMem)?;
        pre_images.extend_from_slice(post_images);

        for entry in overlay {
            let order = usize::try_from(entry.order).map_err(|_| FsError::Invalid)?;
            let image_end = entry
                .image_offset
                .checked_add(self.block_size as usize)
                .ok_or(FsError::Invalid)?;
            let image = pre_images
                .get_mut(entry.image_offset..image_end)
                .ok_or(FsError::Invalid)?;
            match order {
                0 => {
                    // Dir data: restore the old name at dir_off + zero the tail.
                    // `slot` is image[dir_off..dir_off+rec_len]; index within it
                    // is 0..rec_len, so the zero-tail end is `rec_len`, not the
                    // absolute dir_off+rec_len.
                    let slot_end = dir_off.checked_add(rec_len).ok_or(FsError::Invalid)?;
                    let slot = image.get_mut(dir_off..slot_end).ok_or(FsError::Invalid)?;
                    let new_len = usize::from(slot[6]);
                    slot[6] = intent.rename_old_name_len;
                    let old_len = usize::from(intent.rename_old_name_len);
                    let name_end = 8usize.checked_add(old_len).ok_or(FsError::Invalid)?;
                    slot.get_mut(8..name_end)
                        .ok_or(FsError::Invalid)?
                        .copy_from_slice(&intent.rename_old_name[..old_len]);
                    let clear_end = if intent.kind == tree::RENAME {
                        name_end.max(8 + new_len)
                    } else {
                        rec_len
                    };
                    slot.get_mut(name_end..clear_end)
                        .ok_or(FsError::Invalid)?
                        .fill(0);
                }
                1 => {
                    let end = parent_target
                        .start
                        .checked_add(size_of::<Ext2InodeRaw>())
                        .ok_or(FsError::Invalid)?;
                    let bytes = image
                        .get(parent_target.start..end)
                        .ok_or(FsError::Invalid)?;
                    // SAFETY: checked 128-byte integer-only on-disk inode.
                    let new: Ext2InodeRaw =
                        unsafe { core::ptr::read_unaligned(bytes.as_ptr().cast()) };
                    let mut expected = intent.old_inode;
                    expected.mtime = new.mtime;
                    expected.ctime = new.mtime;
                    if Self::inode_bytes(&expected) != bytes {
                        return Err(FsError::Invalid);
                    }
                    Self::replace_inode_in_block(image, parent_target, &intent.old_inode)?;
                }
                _ => return Err(FsError::Invalid),
            }
        }

        for entry in overlay {
            let order = usize::try_from(entry.order).map_err(|_| FsError::Invalid)?;
            let image_end = entry
                .image_offset
                .checked_add(self.block_size as usize)
                .ok_or(FsError::Invalid)?;
            let image = pre_images
                .get(entry.image_offset..image_end)
                .ok_or(FsError::Invalid)?;
            if Sha256::digest(image) != intent.preimage_hashes[order] {
                return Err(FsError::Invalid);
            }
        }
        if validate_contents {
            self.validate_rename_contents(intent, overlay, &pre_images, post_images, dir_block)?;
        }
        Ok(pre_images)
    }

    fn recovery_home_kind(
        &self,
        home: u32,
        inode_table_blocks: u64,
    ) -> Result<Option<RecoveryHomeKind>, FsError> {
        if home >= self.blocks_count {
            return Err(FsError::Invalid);
        }
        if home == self.superblock_home_target().0 {
            return Ok(Some(RecoveryHomeKind::Superblock));
        }

        let sb = *self.superblock.read();
        let descs = self.group_descs.read();
        let desc_bytes = descs
            .len()
            .checked_mul(self.group_desc_size)
            .ok_or(FsError::Invalid)?;
        let desc_blocks = u32::try_from(
            desc_bytes
                .checked_add(self.block_size as usize - 1)
                .ok_or(FsError::Invalid)?
                / self.block_size as usize,
        )
        .map_err(|_| FsError::Invalid)?;
        let first_desc: u32 = if self.block_size == 1024 { 2 } else { 1 };
        let desc_end = first_desc
            .checked_add(desc_blocks)
            .ok_or(FsError::Invalid)?;
        if home >= first_desc && home < desc_end {
            return Ok(Some(RecoveryHomeKind::GroupDescriptors));
        }

        let relative = match home.checked_sub(sb.first_data_block) {
            Some(relative) => relative,
            None => return Ok(None),
        };
        if sb.has_flex_bg() {
            for (group, desc) in descs.iter().enumerate() {
                if home == desc.block_bitmap {
                    return Ok(Some(RecoveryHomeKind::BlockBitmap(group)));
                }
                if home == desc.inode_bitmap {
                    return Ok(Some(RecoveryHomeKind::InodeBitmap(group)));
                }
                let inode_end = (desc.inode_table as u64)
                    .checked_add(inode_table_blocks)
                    .ok_or(FsError::Invalid)?;
                if home as u64 >= desc.inode_table as u64 && (home as u64) < inode_end {
                    return Ok(Some(RecoveryHomeKind::InodeTable(group)));
                }
            }
            return Ok(None);
        }
        let group = relative / sb.blocks_per_group;
        let group = usize::try_from(group).map_err(|_| FsError::Invalid)?;
        let desc = descs.get(group).copied().ok_or(FsError::Invalid)?;
        if home == desc.block_bitmap {
            return Ok(Some(RecoveryHomeKind::BlockBitmap(group)));
        }
        if home == desc.inode_bitmap {
            return Ok(Some(RecoveryHomeKind::InodeBitmap(group)));
        }
        let inode_end = (desc.inode_table as u64)
            .checked_add(inode_table_blocks)
            .ok_or(FsError::Invalid)?;
        if home as u64 >= desc.inode_table as u64 && (home as u64) < inode_end {
            return Ok(Some(RecoveryHomeKind::InodeTable(group)));
        }
        Ok(None)
    }

    fn bitmap_free_count(bitmap: &[u8], valid_bits: u32) -> Result<u32, FsError> {
        let full_bytes = usize::try_from(valid_bits / 8).map_err(|_| FsError::Invalid)?;
        let remainder = valid_bits % 8;
        let required = full_bytes
            .checked_add(usize::from(remainder != 0))
            .ok_or(FsError::Invalid)?;
        if required > bitmap.len() {
            return Err(FsError::Invalid);
        }
        let mut allocated = 0u32;
        for &byte in &bitmap[..full_bytes] {
            allocated = allocated
                .checked_add(byte.count_ones())
                .ok_or(FsError::Invalid)?;
        }
        if remainder != 0 {
            let mask = (1u8 << remainder) - 1;
            allocated = allocated
                .checked_add((bitmap[full_bytes] & mask).count_ones())
                .ok_or(FsError::Invalid)?;
        }
        valid_bits.checked_sub(allocated).ok_or(FsError::Invalid)
    }

    fn push_recovery_reference(blocks: &mut Vec<u32>, block: u32) -> Result<(), FsError> {
        if blocks.len() >= MAX_RECOVERY_REFERENCED_BLOCKS {
            return Err(FsError::NotSupported);
        }
        if blocks.len() == blocks.capacity() {
            blocks.try_reserve(1).map_err(|_| FsError::NoMem)?;
        }
        blocks.push(block);
        Ok(())
    }

    fn collect_recovery_mapping_tree(
        &self,
        journal: &Ext2Journal,
        overlay: &[JournalOverlayEntry],
        post_images: &[u8],
        root: u32,
        level: u8,
        scanned_bytes: &mut usize,
        references: &mut Vec<u32>,
        mapping_blocks: &mut Vec<u32>,
        scratch: &mut JournalRecoveryScratch,
    ) -> Result<(), FsError> {
        if !(1..=3).contains(&level) {
            return Err(FsError::Invalid);
        }
        let root = self.validate_block(root)?.ok_or(FsError::Invalid)?;
        if journal.contains_physical(root) || self.is_structural_metadata_block(root)? {
            return Err(FsError::Invalid);
        }
        *scanned_bytes = scanned_bytes
            .checked_add(self.block_size as usize)
            .filter(|bytes| *bytes <= MAX_RECOVERY_MAPPING_SCAN_BYTES)
            .ok_or(FsError::NotSupported)?;
        Self::push_recovery_reference(references, root)?;
        Self::push_recovery_reference(mapping_blocks, root)?;
        self.read_virtual_block(journal, overlay, post_images, root, &mut scratch.control)?;

        let pointers = self.block_size as usize / 4;
        let mut children = Vec::new();
        children
            .try_reserve_exact(pointers)
            .map_err(|_| FsError::NoMem)?;
        for index in 0..pointers {
            children.push(read_u32_le(scratch.control.block(), index)?);
        }
        for child in children {
            if child == 0 {
                continue;
            }
            if level == 1 {
                let child = self.validate_block(child)?.ok_or(FsError::Invalid)?;
                Self::push_recovery_reference(references, child)?;
            } else {
                self.collect_recovery_mapping_tree(
                    journal,
                    overlay,
                    post_images,
                    child,
                    level - 1,
                    scanned_bytes,
                    references,
                    mapping_blocks,
                    scratch,
                )?;
            }
        }
        Ok(())
    }

    fn validate_recovery_references(
        &self,
        journal: &Ext2Journal,
        overlay: &[JournalOverlayEntry],
        post_images: &[u8],
        references: &mut Vec<u32>,
        mapping_blocks: &mut Vec<u32>,
        scratch: &mut JournalRecoveryScratch,
    ) -> Result<(), FsError> {
        mapping_blocks.sort_unstable();
        if mapping_blocks.windows(2).any(|pair| pair[0] == pair[1]) {
            // A mapping node reused at two levels/branches destroys provenance
            // and can turn a later pointer update into a cross-tree mutation.
            return Err(FsError::Invalid);
        }
        references.sort_unstable();
        if references.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(FsError::Invalid);
        }

        let sb = *self.superblock.read();
        let mut loaded_group = None;
        for &physical in references.iter() {
            if journal.contains_physical(physical) || self.is_structural_metadata_block(physical)? {
                return Err(FsError::Invalid);
            }
            let relative = physical
                .checked_sub(sb.first_data_block)
                .ok_or(FsError::Invalid)?;
            let group = relative / sb.blocks_per_group;
            let bit = relative % sb.blocks_per_group;
            if loaded_group != Some(group) {
                let desc = self
                    .group_descs
                    .read()
                    .get(group as usize)
                    .copied()
                    .ok_or(FsError::Invalid)?;
                self.read_virtual_block(
                    journal,
                    overlay,
                    post_images,
                    desc.block_bitmap,
                    &mut scratch.data,
                )?;
                loaded_group = Some(group);
            }
            let allocated = scratch
                .data
                .block()
                .get((bit / 8) as usize)
                .copied()
                .ok_or(FsError::Invalid)?
                & (1u8 << (bit % 8))
                != 0;
            if !allocated {
                return Err(FsError::Invalid);
            }
        }
        Ok(())
    }

    fn validate_recovery_overlay(
        &self,
        journal: &Ext2Journal,
        overlay: &[JournalOverlayEntry],
        post_images: &[u8],
        intent: Option<&JournalCommitIntent>,
        scratch: &mut JournalRecoveryScratch,
    ) -> Result<(), FsError> {
        self.validate_recovery_overlay_step(
            journal,
            overlay,
            overlay,
            None,
            post_images,
            intent,
            scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_recovery_overlay_step(
        &self,
        journal: &Ext2Journal,
        step_overlay: &[JournalOverlayEntry],
        state_overlay: &[JournalOverlayEntry],
        prev_images: Option<&[u8]>,
        post_images: &[u8],
        intent: Option<&JournalCommitIntent>,
        scratch: &mut JournalRecoveryScratch,
    ) -> Result<(), FsError> {
        for pair in state_overlay.windows(2) {
            if pair[0].home >= pair[1].home {
                return Err(FsError::Invalid);
            }
        }
        for pair in step_overlay.windows(2) {
            if pair[0].home >= pair[1].home {
                return Err(FsError::Invalid);
            }
        }

        let inode_table_blocks = (self.inodes_per_group as u64)
            .checked_mul(self.inode_size as u64)
            .and_then(|bytes| bytes.checked_add(self.block_size as u64 - 1))
            .ok_or(FsError::Invalid)?
            / self.block_size as u64;
        let mut changed_bitmap_groups = Vec::new();
        changed_bitmap_groups
            .try_reserve_exact(MAX_RECOVERY_CHANGED_BITMAPS)
            .map_err(|_| FsError::NoMem)?;
        for entry in step_overlay {
            match self.recovery_home_kind(entry.home, inode_table_blocks)? {
                Some(RecoveryHomeKind::BlockBitmap(group)) => {
                    if changed_bitmap_groups.len() >= MAX_RECOVERY_CHANGED_BITMAPS {
                        return Err(FsError::NotSupported);
                    }
                    changed_bitmap_groups.push(group);
                }
                Some(
                    RecoveryHomeKind::Superblock
                    | RecoveryHomeKind::GroupDescriptors
                    | RecoveryHomeKind::InodeTable(_)
                    | RecoveryHomeKind::InodeBitmap(_),
                ) => {}
                None => {
                    if let Some(intent) = intent {
                        if namespace::is_kind(intent.kind)
                            && ((intent.physical != 0 && entry.home == intent.physical)
                                || namespace::extra_dir_home(intent) == Some(entry.home))
                        {
                            continue;
                        }
                        if tree::is_kind(intent.kind) {
                            let edge = self.tree_edge(
                                &intent.old_inode,
                                intent.file_block,
                                intent.tree_level,
                                state_overlay,
                                post_images,
                                &mut scratch.control,
                            )?;
                            if edge.parent.is_some_and(|(parent, _)| parent == entry.home) {
                                continue;
                            }
                        }
                        if intent.kind == tree::RENAME && entry.home == intent.physical {
                            continue;
                        }
                        if matches!(
                            intent.kind,
                            ZERO_INTENT_KIND_INDIRECT_DATA_ALLOCATION
                                | ZERO_INTENT_KIND_INDIRECT_DATA_FREE
                        ) && entry.home != 0
                            && entry.home == intent.old_inode.block[EXT2_IND_BLOCK]
                        {
                            continue;
                        }
                        if intent.kind == ZERO_INTENT_KIND_EXTENT_MUTATION
                            && entry.home >= self.superblock.read().first_data_block
                            && entry.home < self.blocks_count
                            && !journal.contains_physical(entry.home)
                        {
                            continue;
                        }
                        if intent.kind == ZERO_INTENT_KIND_FILE_CREATE
                            || intent.kind == ZERO_INTENT_KIND_FILE_RENAME
                        {
                            let mut dir_block = 0u32;
                            for i in 0..EXT2_NDIR_BLOCKS {
                                if intent.old_inode.block[i] != 0 {
                                    dir_block = intent.old_inode.block[i];
                                }
                            }
                            if dir_block != 0 && entry.home == dir_block {
                                continue;
                            }
                        }
                    }
                    return Err(FsError::NotSupported);
                }
            }
        }
        changed_bitmap_groups.sort_unstable();
        changed_bitmap_groups.dedup();

        // EXT2-MUT: a root enters and leaves a file empty. Otherwise a commit could
        // publish stale pointers, or a free could orphan the blocks they name.
        if let Some(intent) = intent {
            if matches!(
                intent.kind,
                ZERO_INTENT_KIND_INDIRECT_ROOT_ALLOCATION | ZERO_INTENT_KIND_INDIRECT_ROOT_FREE
            ) || (tree::is_kind(intent.kind) && intent.tree_level != 0)
            {
                let root = self
                    .validate_block(intent.physical)?
                    .ok_or(FsError::Invalid)?;
                self.read_virtual_block(
                    journal,
                    state_overlay,
                    post_images,
                    root,
                    &mut scratch.control,
                )?;
                if scratch.control.block().iter().any(|byte| *byte != 0) {
                    return Err(FsError::NotSupported);
                }
            }
        }

        if let Some(intent) = intent.filter(|i| i.kind == tree::DIR_GROW) {
            self.read_virtual_block(
                journal,
                state_overlay,
                post_images,
                intent.physical,
                &mut scratch.control,
            )?;
            let bytes = scratch.control.block();
            if self.block_size > u16::MAX as u32
                || bytes[4..6] != (self.block_size as u16).to_le_bytes()
                || bytes[..4].iter().chain(bytes[6..].iter()).any(|b| *b != 0)
            {
                return Err(FsError::Invalid);
            }
        }
        let original = *self.superblock.read();
        let (super_home, super_offset) = self.superblock_home_target();
        self.read_virtual_block(
            journal,
            state_overlay,
            post_images,
            super_home,
            &mut scratch.control,
        )?;
        let end = super_offset
            .checked_add(size_of::<Ext2Superblock>())
            .ok_or(FsError::Invalid)?;
        let super_bytes = scratch
            .control
            .block()
            .get(super_offset..end)
            .ok_or(FsError::Invalid)?;
        let proposed: Ext2Superblock =
            unsafe { core::ptr::read_unaligned(super_bytes.as_ptr() as *const _) };
        let immutable_super_changed = proposed.magic != EXT2_SUPER_MAGIC
            || proposed.inodes_count != original.inodes_count
            || proposed.blocks_count != original.blocks_count
            || proposed.first_data_block != original.first_data_block
            || proposed.log_block_size != original.log_block_size
            || proposed.blocks_per_group != original.blocks_per_group
            || proposed.frags_per_group != original.frags_per_group
            || proposed.inodes_per_group != original.inodes_per_group
            || proposed.rev_level != original.rev_level
            || proposed.inode_size != original.inode_size
            || proposed.first_ino != original.first_ino
            || proposed.feature_compat != original.feature_compat
            || proposed.feature_ro_compat != original.feature_ro_compat
            || (proposed.feature_incompat ^ original.feature_incompat)
                & !EXT3_FEATURE_INCOMPAT_RECOVER
                != 0
            || proposed.uuid != original.uuid
            || proposed.journal_uuid != original.journal_uuid
            || proposed.journal_inum != original.journal_inum
            || proposed.journal_dev != original.journal_dev
            || proposed.last_orphan > proposed.inodes_count
            || proposed.free_blocks_count > proposed.blocks_count;
        if immutable_super_changed
            || (journal.start != 0
                && !self.dev.is_read_only()
                && proposed.feature_incompat & EXT3_FEATURE_INCOMPAT_RECOVER == 0)
        {
            return Err(FsError::Invalid);
        }

        let current_descs = self.group_descs.read();
        let resize_reserved = self.resize_reserved_blocks.read();
        let desc_bytes = current_descs
            .len()
            .checked_mul(self.group_desc_size)
            .ok_or(FsError::Invalid)?;
        let desc_blocks = u32::try_from(
            desc_bytes
                .checked_add(self.block_size as usize - 1)
                .ok_or(FsError::Invalid)?
                / self.block_size as usize,
        )
        .map_err(|_| FsError::Invalid)?;
        let sparse_super = proposed.feature_ro_compat & EXT2_FEATURE_RO_COMPAT_SPARSE_SUPER != 0;
        let reserved_gdt = if proposed.feature_compat & EXT2_FEATURE_COMPAT_RESIZE_INODE != 0 {
            proposed.reserved_gdt_blocks as u32
        } else {
            0
        };
        let mut descriptor_free_total = 0u64;
        let mut loaded_desc_block = None;

        for group in 0..current_descs.len() {
            let target = self.group_desc_write_target(group)?;
            let current_desc = current_descs[group];
            let state_desc_idx = state_overlay.binary_search_by_key(&target.block, |e| e.home);
            let prev_desc = match (prev_images, state_desc_idx) {
                (Some(prev_imgs), Ok(idx)) => {
                    let block = self.frozen_overlay_image(prev_imgs, state_overlay[idx])?;
                    let desc_end = target
                        .offset
                        .checked_add(size_of::<Ext2GroupDesc>())
                        .ok_or(FsError::Invalid)?;
                    let bytes = block.get(target.offset..desc_end).ok_or(FsError::Invalid)?;
                    unsafe { core::ptr::read_unaligned(bytes.as_ptr() as *const Ext2GroupDesc) }
                }
                _ => current_desc,
            };
            let desc = if state_desc_idx.is_ok() {
                if loaded_desc_block != Some(target.block) {
                    self.read_virtual_block(
                        journal,
                        state_overlay,
                        post_images,
                        target.block,
                        &mut scratch.control,
                    )?;
                    loaded_desc_block = Some(target.block);
                }
                let desc_end = target
                    .offset
                    .checked_add(size_of::<Ext2GroupDesc>())
                    .ok_or(FsError::Invalid)?;
                let desc_bytes = scratch
                    .control
                    .block()
                    .get(target.offset..desc_end)
                    .ok_or(FsError::Invalid)?;
                unsafe { core::ptr::read_unaligned(desc_bytes.as_ptr() as *const _) }
            } else {
                current_desc
            };
            if desc.block_bitmap != current_desc.block_bitmap
                || desc.inode_bitmap != current_desc.inode_bitmap
                || desc.inode_table != current_desc.inode_table
            {
                return Err(FsError::Invalid);
            }

            let group_u32 = u32::try_from(group).map_err(|_| FsError::Invalid)?;
            let group_start = proposed
                .first_data_block
                .checked_add(
                    group_u32
                        .checked_mul(proposed.blocks_per_group)
                        .ok_or(FsError::Invalid)?,
                )
                .ok_or(FsError::Invalid)?;
            let group_blocks = cmp::min(
                proposed.blocks_per_group,
                proposed
                    .blocks_count
                    .checked_sub(group_start)
                    .ok_or(FsError::Invalid)?,
            );
            let file_create = intent.is_some_and(|i| i.kind == ZERO_INTENT_KIND_FILE_CREATE);
            let namespace = intent.is_some_and(|i| namespace::is_kind(i.kind));
            if (desc.free_inodes_count != prev_desc.free_inodes_count && !file_create && !namespace)
                || (desc.used_dirs_count != prev_desc.used_dirs_count && !namespace)
            {
                return Err(FsError::NotSupported);
            }
            descriptor_free_total = descriptor_free_total
                .checked_add(desc.free_blocks_count as u64)
                .ok_or(FsError::Invalid)?;

            let bitmap_changed = changed_bitmap_groups.binary_search(&group).is_ok();
            if bitmap_changed || desc.free_blocks_count != prev_desc.free_blocks_count {
                if desc.free_blocks_count != prev_desc.free_blocks_count && !bitmap_changed {
                    return Err(FsError::Invalid);
                }
                self.read_virtual_block(
                    journal,
                    state_overlay,
                    post_images,
                    desc.block_bitmap,
                    &mut scratch.data,
                )?;
                let bitmap = scratch.data.block();
                let free = Self::bitmap_free_count(bitmap, group_blocks)?;
                if free != desc.free_blocks_count as u32 {
                    return Err(FsError::Invalid);
                }

                let group_end = group_start
                    .checked_add(group_blocks)
                    .ok_or(FsError::Invalid)?;
                let require_allocated = |physical: u32| -> Result<(), FsError> {
                    if physical < group_start || physical >= group_end {
                        return Ok(());
                    }
                    let bit = physical - group_start;
                    let allocated = bitmap
                        .get((bit / 8) as usize)
                        .copied()
                        .ok_or(FsError::Invalid)?
                        & (1u8 << (bit % 8))
                        != 0;
                    if allocated {
                        Ok(())
                    } else {
                        Err(FsError::Invalid)
                    }
                };
                if proposed.has_flex_bg() {
                    // With FLEX_BG, any group's bitmaps or inode table may reside
                    // inside `group`'s `[group_start, group_end)` range; require
                    // all of them to remain allocated in this group's bitmap.
                    let all_descs = self.group_descs.read();
                    for other in all_descs.iter() {
                        require_allocated(other.block_bitmap)?;
                        require_allocated(other.inode_bitmap)?;
                        for offset in 0..inode_table_blocks {
                            let physical = (other.inode_table as u64)
                                .checked_add(offset)
                                .and_then(|value| u32::try_from(value).ok())
                                .ok_or(FsError::Invalid)?;
                            require_allocated(physical)?;
                        }
                    }
                } else {
                    require_allocated(desc.block_bitmap)?;
                    require_allocated(desc.inode_bitmap)?;
                    for offset in 0..inode_table_blocks {
                        let physical = (desc.inode_table as u64)
                            .checked_add(offset)
                            .and_then(|value| u32::try_from(value).ok())
                            .ok_or(FsError::Invalid)?;
                        require_allocated(physical)?;
                    }
                }
                if Self::group_has_superblock(group_u32, sparse_super) {
                    let reserved_end = group_start
                        .checked_add(1)
                        .and_then(|value| value.checked_add(desc_blocks))
                        .and_then(|value| value.checked_add(reserved_gdt))
                        .ok_or(FsError::Invalid)?
                        .min(proposed.blocks_count);
                    for physical in group_start..reserved_end {
                        require_allocated(physical)?;
                    }
                }
                let owned_start = journal
                    .owned_blocks
                    .partition_point(|physical| *physical < group_start);
                for &physical in &journal.owned_blocks[owned_start..] {
                    if physical >= group_end {
                        break;
                    }
                    require_allocated(physical)?;
                }
                let resize_start =
                    resize_reserved.partition_point(|physical| *physical < group_start);
                for &physical in &resize_reserved[resize_start..] {
                    if physical >= group_end {
                        break;
                    }
                    require_allocated(physical)?;
                }
            }
        }
        drop(resize_reserved);
        drop(current_descs);
        if descriptor_free_total != proposed.free_blocks_count as u64 {
            return Err(FsError::Invalid);
        }

        if intent.is_some_and(|i| namespace::is_kind(i.kind)) {
            return Ok(());
        }

        // Validate every changed inode-table block before it can reach home.
        let mut recovery_mapping_scan_bytes = 0usize;
        for &step_entry in step_overlay {
            let group = match self.recovery_home_kind(step_entry.home, inode_table_blocks)? {
                Some(RecoveryHomeKind::InodeTable(group)) => group,
                _ => continue,
            };
            let state_idx = state_overlay
                .binary_search_by_key(&step_entry.home, |e| e.home)
                .map_err(|_| FsError::Invalid)?;
            let entry = state_overlay[state_idx];
            let desc = self
                .group_descs
                .read()
                .get(group)
                .copied()
                .ok_or(FsError::Invalid)?;
            self.read_overlay_image(post_images, entry, &mut scratch.data)?;
            let inodes_per_block = self.block_size as usize / self.inode_size as usize;
            let table_block = entry
                .home
                .checked_sub(desc.inode_table)
                .ok_or(FsError::Invalid)? as usize;
            let mut changes = Vec::new();
            changes
                .try_reserve_exact(inodes_per_block)
                .map_err(|_| FsError::NoMem)?;
            for slot in 0..inodes_per_block {
                let start = slot
                    .checked_mul(self.inode_size as usize)
                    .ok_or(FsError::Invalid)?;
                let end = start
                    .checked_add(size_of::<Ext2InodeRaw>())
                    .ok_or(FsError::Invalid)?;
                let new = scratch
                    .data
                    .block()
                    .get(start..end)
                    .ok_or(FsError::Invalid)?;
                let inode_number = group
                    .checked_mul(self.inodes_per_group as usize)
                    .and_then(|value| value.checked_add(table_block * inodes_per_block))
                    .and_then(|value| value.checked_add(slot + 1))
                    .and_then(|value| u32::try_from(value).ok())
                    .ok_or(FsError::Invalid)?;
                let new_raw: Ext2InodeRaw =
                    unsafe { core::ptr::read_unaligned(new.as_ptr() as *const _) };
                let changed = intent.is_some_and(|intent| intent.inode_number == inode_number);
                let old_raw = if changed {
                    intent.ok_or(FsError::Invalid)?.old_inode
                } else {
                    new_raw
                };
                if changed {
                    changes.push((inode_number, old_raw, new_raw, changed));
                }
            }

            for (inode_number, old_raw, raw, changed) in changes {
                if inode_number == proposed.journal_inum
                    || (proposed.feature_compat & EXT2_FEATURE_COMPAT_RESIZE_INODE != 0
                        && inode_number == 7)
                {
                    if changed {
                        return Err(FsError::NotSupported);
                    }
                    continue;
                }
                if raw.mode == 0 {
                    if changed {
                        return Err(FsError::NotSupported);
                    }
                    continue;
                }
                let inode_type = raw.mode & EXT2_S_IFMT;
                let inline_symlink = inode_type == EXT2_S_IFLNK
                    && raw.blocks_lo == 0
                    && (raw.size_lo as usize) < core::mem::size_of_val(&raw.block);
                if inline_symlink
                    || !matches!(inode_type, EXT2_S_IFREG | EXT2_S_IFDIR | EXT2_S_IFLNK)
                {
                    continue;
                }
                if changed && (old_raw.mode == 0 || old_raw.mode & EXT2_S_IFMT != inode_type) {
                    return Err(FsError::NotSupported);
                }

                let mut roots = 0u32;
                let mut references = Vec::new();
                references
                    .try_reserve_exact(EXT2_NDIR_BLOCKS + 3)
                    .map_err(|_| FsError::NoMem)?;
                let mut mapping_blocks = Vec::new();
                mapping_blocks
                    .try_reserve_exact(3)
                    .map_err(|_| FsError::NoMem)?;
                for index in 0..EXT2_NDIR_BLOCKS {
                    let physical = raw.block[index];
                    if physical != 0
                        && (journal.contains_physical(physical)
                            || self.is_structural_metadata_block(physical)?)
                    {
                        return Err(FsError::Invalid);
                    }
                    let freed_here = intent.is_some_and(|intent| {
                        (intent.kind == ZERO_INTENT_KIND_DIRECT_FREE || intent.kind == tree::DETACH)
                            && intent.file_block as usize == index
                            && physical == 0
                    });
                    if changed
                        && !freed_here
                        && old_raw.block[index] != physical
                        && (old_raw.block[index] != 0 || physical == 0)
                    {
                        return Err(FsError::NotSupported);
                    }
                    if physical == 0 {
                        continue;
                    }
                    roots = roots.checked_add(1).ok_or(FsError::Invalid)?;
                    let physical = self.validate_block(physical)?.ok_or(FsError::Invalid)?;
                    Self::push_recovery_reference(&mut references, physical)?;
                }

                for (index, level) in [
                    (EXT2_IND_BLOCK, 1u8),
                    (EXT2_DIND_BLOCK, 2u8),
                    (EXT2_TIND_BLOCK, 3u8),
                ] {
                    let physical = raw.block[index];
                    let old_physical = old_raw.block[index];
                    if physical != 0
                        && (journal.contains_physical(physical)
                            || self.is_structural_metadata_block(physical)?)
                    {
                        return Err(FsError::Invalid);
                    }
                    let root_freed = physical == 0
                        && intent.is_some_and(|intent| {
                            (index == EXT2_IND_BLOCK
                                && intent.kind == ZERO_INTENT_KIND_INDIRECT_ROOT_FREE)
                                || (intent.kind == tree::DETACH && intent.tree_level == level)
                        });
                    if changed
                        && !root_freed
                        && old_physical != physical
                        && (old_physical != 0 || physical == 0)
                    {
                        return Err(FsError::NotSupported);
                    }
                    if physical == 0 {
                        continue;
                    }
                    roots = roots.checked_add(1).ok_or(FsError::Invalid)?;
                    if changed && old_physical == physical {
                        let physical = self.validate_block(physical)?.ok_or(FsError::Invalid)?;
                        Self::push_recovery_reference(&mut references, physical)?;
                    } else {
                        self.collect_recovery_mapping_tree(
                            journal,
                            state_overlay,
                            post_images,
                            physical,
                            level,
                            &mut recovery_mapping_scan_bytes,
                            &mut references,
                            &mut mapping_blocks,
                            scratch,
                        )?;
                    }
                }
                self.validate_recovery_references(
                    journal,
                    state_overlay,
                    post_images,
                    &mut references,
                    &mut mapping_blocks,
                    scratch,
                )?;
                let validated_blocks =
                    u32::try_from(references.len()).map_err(|_| FsError::Invalid)?;
                let minimum_blocks = roots.max(validated_blocks);
                let minimum_sectors = minimum_blocks
                    .checked_mul(self.block_size / 512)
                    .ok_or(FsError::Invalid)?;
                if raw.blocks_lo < minimum_sectors {
                    return Err(FsError::Invalid);
                }
            }
        }
        Ok(())
    }

    fn revalidate_overlay_homes(
        &self,
        overlay: &[JournalOverlayEntry],
        post_images: &[u8],
        scratch: &mut JournalRecoveryScratch,
    ) -> Result<(), FsError> {
        for &entry in overlay {
            self.read_overlay_image(post_images, entry, &mut scratch.data)?;
            self.read_physical_block(entry.home, scratch.control.block_mut())?;
            if scratch.control.block() != scratch.data.block() {
                return Err(FsError::Io);
            }
        }
        Ok(())
    }

    /// Accept exactly the durable states produced by one prefix-torn block
    /// checkpoint: a prefix from the post-image followed by a suffix from the
    /// canonical pre-image.  This also requires every byte unchanged by the
    /// writer to match the actual home, preventing an attacker from re-signing
    /// unrelated neighbor metadata into a logged whole-block image.
    fn checkpoint_matches_single_prefix(
        current: &[u8],
        pre_image: &[u8],
        post_image: &[u8],
    ) -> bool {
        if current.len() != pre_image.len() || current.len() != post_image.len() {
            return false;
        }

        let mut suffix_mismatches = current
            .iter()
            .zip(pre_image)
            .filter(|(current, pre)| current != pre)
            .count();
        if suffix_mismatches == 0 {
            return true;
        }

        let mut prefix_matches = true;
        for index in 0..current.len() {
            prefix_matches &= current[index] == post_image[index];
            if current[index] != pre_image[index] {
                suffix_mismatches -= 1;
            }
            if prefix_matches && suffix_mismatches == 0 {
                return true;
            }
        }
        false
    }

    /// Accept durable states produced by a torn multi-sector block checkpoint
    /// where individual device sectors within a filesystem block may persist
    /// out of order, and each sector may itself be prefix-torn between
    /// `pre_image` and `post_image`. Every byte unchanged between `pre_image`
    /// and `post_image` must still match `current` byte-for-byte.
    fn checkpoint_matches_torn_sectors(
        current: &[u8],
        pre_image: &[u8],
        post_image: &[u8],
        sector_size: usize,
    ) -> bool {
        if current.len() != pre_image.len()
            || current.len() != post_image.len()
            || sector_size == 0
            || current.len() % sector_size != 0
        {
            return false;
        }
        let mut off = 0usize;
        while off < current.len() {
            let end = off + sector_size;
            if !Self::checkpoint_matches_single_prefix(
                &current[off..end],
                &pre_image[off..end],
                &post_image[off..end],
            ) {
                return false;
            }
            off = end;
        }
        true
    }

    fn validate_checkpoint_homes(
        &self,
        overlay: &[JournalOverlayEntry],
        pre_images: &[u8],
        post_images: &[u8],
        scratch: &mut JournalRecoveryScratch,
    ) -> Result<(), FsError> {
        let sector_size = self.sector_size as usize;
        for &entry in overlay {
            let pre_image = self.frozen_overlay_image(pre_images, entry)?;
            let post_image = self.frozen_overlay_image(post_images, entry)?;
            self.read_physical_block(entry.home, scratch.control.block_mut())?;
            if !Self::checkpoint_matches_torn_sectors(
                scratch.control.block(),
                pre_image,
                post_image,
                sector_size,
            ) {
                return Err(FsError::NotSupported);
            }
        }
        Ok(())
    }

    fn decode_commit_intent(block: &[u8]) -> Result<JournalCommitIntent, FsError> {
        if block.len() < ZERO_INTENT_END
            || block[ZERO_INTENT_MAGIC_OFFSET..ZERO_INTENT_MAGIC_OFFSET + 4] != ZERO_INTENT_MAGIC
            || read_be_u16(block, ZERO_INTENT_VERSION_OFFSET)? != ZERO_INTENT_VERSION
        {
            return Err(FsError::Invalid);
        }
        let kind = block[ZERO_INTENT_KIND_OFFSET];
        let metadata_count = block[ZERO_INTENT_COUNT_OFFSET];
        // Kind-aware trailing-zero check.  FILE_CREATE stores new_ino/parent_ino
        // in [ZERO_INTENT_END..ZERO_INTENT_FILE_CREATE_END); every other kind
        // keeps the whole [ZERO_INTENT_END..] region zero, so its on-disk format
        // is unchanged.
        let trailing_ok = if tree::is_kind(kind) {
            block.len() >= tree::INTENT_END && block[tree::INTENT_END..].iter().all(|b| *b == 0)
        } else if namespace::is_kind(kind) {
            block.len() >= namespace::INTENT_END
                && block[namespace::INTENT_END..].iter().all(|b| *b == 0)
        } else if kind == ZERO_INTENT_KIND_FILE_CREATE {
            block.len() >= ZERO_INTENT_FILE_CREATE_END
                && block[ZERO_INTENT_FILE_CREATE_END..].iter().all(|b| *b == 0)
        } else if matches!(kind, ZERO_INTENT_KIND_FILE_RENAME | tree::RENAME) {
            block.len() >= ZERO_INTENT_FILE_RENAME_END
                && block[ZERO_INTENT_FILE_RENAME_END..].iter().all(|b| *b == 0)
        } else {
            block[ZERO_INTENT_END..].iter().all(|b| *b == 0)
        };
        if !trailing_ok {
            return Err(FsError::Invalid);
        }
        let inode_number = read_be_u32(block, ZERO_INTENT_INODE_OFFSET)?;
        let file_block = read_be_u32(block, ZERO_INTENT_FILE_BLOCK_OFFSET)?;
        let physical = read_be_u32(block, ZERO_INTENT_PHYSICAL_OFFSET)?;
        let new_ino = if kind == ZERO_INTENT_KIND_FILE_CREATE || namespace::is_kind(kind) {
            read_be_u32(block, ZERO_INTENT_NEW_INO_OFFSET)?
        } else {
            0
        };
        let parent_ino = if kind == ZERO_INTENT_KIND_FILE_CREATE || namespace::is_kind(kind) {
            read_be_u32(block, ZERO_INTENT_PARENT_INO_OFFSET)?
        } else {
            0
        };
        let rename_dir_off = if matches!(kind, ZERO_INTENT_KIND_FILE_RENAME | tree::RENAME)
            || namespace::is_kind(kind)
        {
            read_be_u32(block, ZERO_INTENT_RENAME_DIR_OFF_OFFSET)?
        } else {
            0
        };
        let rename_rec_len = if matches!(kind, ZERO_INTENT_KIND_FILE_RENAME | tree::RENAME)
            || namespace::is_kind(kind)
        {
            u16::from_be_bytes([
                block[ZERO_INTENT_RENAME_REC_LEN_OFFSET],
                block[ZERO_INTENT_RENAME_REC_LEN_OFFSET + 1],
            ])
        } else {
            0
        };
        let rename_old_name_len = if matches!(kind, ZERO_INTENT_KIND_FILE_RENAME | tree::RENAME)
            || namespace::is_kind(kind)
        {
            block[ZERO_INTENT_RENAME_OLD_NAME_LEN_OFFSET]
        } else {
            0
        };
        let mut rename_old_name = [0u8; 255];
        if matches!(kind, ZERO_INTENT_KIND_FILE_RENAME | tree::RENAME) || namespace::is_kind(kind) {
            rename_old_name.copy_from_slice(
                &block
                    [ZERO_INTENT_RENAME_OLD_NAME_OFFSET..ZERO_INTENT_RENAME_OLD_NAME_OFFSET + 255],
            );
        }
        let tree_level = if tree::is_kind(kind) {
            block[ZERO_INTENT_END]
        } else {
            0
        };
        let valid_tree = tree::is_kind(kind)
            && matches!(metadata_count, 4 | 5)
            && physical != 0
            && tree_level <= 3
            && (kind != tree::DIR_GROW || tree_level == 0);
        let valid_update = (kind == ZERO_INTENT_KIND_INODE_UPDATE
            || kind == ZERO_INTENT_KIND_INODE_SHRINK
            || kind == ZERO_INTENT_KIND_INODE_SETATTR)
            && metadata_count == 1
            && file_block == u32::MAX
            && physical == 0;
        let valid_direct = (kind == ZERO_INTENT_KIND_DIRECT_ALLOCATION
            || kind == ZERO_INTENT_KIND_DIRECT_FREE)
            && metadata_count == DIRECT_ALLOCATION_METADATA_BLOCKS as u8
            && file_block < EXT2_NDIR_BLOCKS as u32
            && physical != 0;
        let valid_root = matches!(
            kind,
            ZERO_INTENT_KIND_INDIRECT_ROOT_ALLOCATION | ZERO_INTENT_KIND_INDIRECT_ROOT_FREE
        ) && metadata_count == DIRECT_ALLOCATION_METADATA_BLOCKS as u8
            && file_block == EXT2_IND_BLOCK as u32
            && physical != 0;
        let valid_indirect = matches!(
            kind,
            ZERO_INTENT_KIND_INDIRECT_DATA_ALLOCATION | ZERO_INTENT_KIND_INDIRECT_DATA_FREE
        ) && metadata_count == INDIRECT_DATA_METADATA_BLOCKS as u8
            && file_block >= EXT2_NDIR_BLOCKS as u32
            && physical != 0;
        let valid_file_create = kind == ZERO_INTENT_KIND_FILE_CREATE
            && (metadata_count == 5 || metadata_count == 6)
            && file_block == u32::MAX
            && physical == 0
            && new_ino != 0
            && parent_ino != 0
            && inode_number == parent_ino;
        let valid_file_rename = matches!(kind, ZERO_INTENT_KIND_FILE_RENAME | tree::RENAME)
            && metadata_count == 2
            && ((kind == ZERO_INTENT_KIND_FILE_RENAME && file_block == u32::MAX && physical == 0)
                || (kind == tree::RENAME && physical != 0))
            && inode_number != 0
            && rename_dir_off != u32::MAX
            && rename_rec_len >= size_of::<Ext2DirEntryHead>() as u16
            && rename_old_name_len > 0;
        let valid_extent = kind == ZERO_INTENT_KIND_EXTENT_MUTATION
            && (1..=JOURNAL_MAX_METADATA_BLOCKS as u8).contains(&metadata_count)
            && file_block <= 1;
        let valid_namespace = namespace::is_kind(kind)
            && (3..=6).contains(&metadata_count)
            && file_block == u32::MAX
            && new_ino != 0;
        let namespace = if namespace::is_kind(kind) {
            namespace::decode_extra(block)?
        } else {
            NamespaceExtra::default()
        };
        if inode_number == 0
            || (!valid_update
                && !valid_direct
                && !valid_root
                && !valid_indirect
                && !valid_file_create
                && !valid_file_rename
                && !valid_namespace
                && !valid_tree
                && !valid_extent)
        {
            return Err(FsError::Invalid);
        }
        let mut preimage_hashes = [[0u8; 32]; JOURNAL_MAX_METADATA_BLOCKS];
        for (index, digest) in preimage_hashes.iter_mut().enumerate() {
            let start = ZERO_INTENT_PREIMAGE_HASHES_OFFSET + index * 32;
            digest.copy_from_slice(&block[start..start + 32]);
        }
        // Preimage-hash slots beyond `metadata_count` must be zero.
        let count = usize::from(metadata_count);
        if count < JOURNAL_MAX_METADATA_BLOCKS
            && preimage_hashes[count..]
                .iter()
                .any(|digest| *digest != [0u8; 32])
        {
            return Err(FsError::Invalid);
        }
        let old_inode: Ext2InodeRaw = unsafe {
            core::ptr::read_unaligned(
                block[ZERO_INTENT_OLD_INODE_OFFSET..ZERO_INTENT_DIGEST_OFFSET].as_ptr()
                    as *const Ext2InodeRaw,
            )
        };
        Ok(JournalCommitIntent {
            kind,
            metadata_count,
            inode_number,
            file_block,
            physical,
            preimage_hashes,
            old_inode,
            new_ino,
            parent_ino,
            rename_dir_off,
            rename_rec_len,
            rename_old_name_len,
            rename_old_name,
            namespace,
            tree_level,
        })
    }

    fn plan_recovery_candidate(
        &self,
        journal: &Ext2Journal,
        start_logical: u32,
        sequence: u32,
        descriptor: &[u8],
        raw_images: &[u8],
        commit: &[u8],
        expected_count: u8,
    ) -> Result<Option<JournalRecoveryPlan>, FsError> {
        if !(1..=JOURNAL_MAX_METADATA_BLOCKS as u8).contains(&expected_count) {
            return Err(FsError::Invalid);
        }
        if read_be_u32(commit, 0).ok() != Some(JBD2_MAGIC)
            || read_be_u32(commit, 4).ok() != Some(JBD2_COMMIT_BLOCK)
            || read_be_u32(commit, 8).ok() != Some(sequence)
        {
            return Ok(None);
        }
        let expected_bytes = usize::from(expected_count)
            .checked_mul(self.block_size as usize)
            .ok_or(FsError::Invalid)?;
        if raw_images.len() != expected_bytes {
            return Err(FsError::Invalid);
        }

        let mut hasher = Self::transaction_hasher(journal, sequence, descriptor);
        for image in raw_images.chunks_exact(self.block_size as usize) {
            hasher.update(image);
        }
        let actual = Self::finish_transaction_digest(hasher, commit)?;
        if commit[ZERO_INTENT_DIGEST_OFFSET..ZERO_INTENT_END] != actual {
            return Ok(None);
        }

        let intent = Self::decode_commit_intent(commit)?;
        if intent.metadata_count != expected_count {
            return Err(FsError::Invalid);
        }

        let (overlay, post_images) = self.collect_linear_overlay(
            journal,
            start_logical,
            sequence,
            descriptor,
            raw_images,
            intent,
        )?;
        Ok(Some(JournalRecoveryPlan {
            next_sequence: sequence.wrapping_add(1),
            overlay,
            post_images,
            intent: Some(intent),
        }))
    }

    fn collect_linear_overlay(
        &self,
        journal: &Ext2Journal,
        start_logical: u32,
        sequence: u32,
        descriptor: &[u8],
        raw_images: &[u8],
        intent: JournalCommitIntent,
    ) -> Result<(mm::AdmittedVec<JournalOverlayEntry>, Ext2BlockBuf), FsError> {
        if descriptor.len() != self.block_size as usize
            || raw_images.len()
                != usize::from(intent.metadata_count)
                    .checked_mul(self.block_size as usize)
                    .ok_or(FsError::Invalid)?
            || read_be_u32(descriptor, 0)? != JBD2_MAGIC
            || read_be_u32(descriptor, 4)? != JBD2_DESCRIPTOR_BLOCK
            || read_be_u32(descriptor, 8)? != sequence
        {
            return Err(FsError::Invalid);
        }
        let count = usize::from(intent.metadata_count);
        let mut overlay = mm::AdmittedVec::new(HeapClass::FilesystemIo);
        overlay
            .try_reserve_exact(count)
            .map_err(|_| FsError::NoMem)?;
        let mut post_images = Ext2BlockBuf::try_new_zeroed(raw_images.len())?;
        post_images.copy_from_slice(raw_images);

        let mut offset = JBD2_HEADER_BYTES;
        for index in 0..count {
            let tag_end = offset.checked_add(JBD2_TAG_BYTES).ok_or(FsError::Invalid)?;
            if tag_end > descriptor.len() {
                return Err(FsError::Invalid);
            }
            let home = read_be_u32(descriptor, offset)?;
            if read_be_u16(descriptor, offset + 4)? != 0
                || home >= self.blocks_count
                || journal.contains_physical(home)
                || overlay
                    .iter()
                    .any(|entry: &JournalOverlayEntry| entry.home == home)
            {
                return Err(FsError::Invalid);
            }
            let flags = read_be_u16(descriptor, offset + 6)?;
            let expected = if index == 0 { 0 } else { JBD2_FLAG_SAME_UUID }
                | if index + 1 == count {
                    JBD2_FLAG_LAST_TAG
                } else {
                    0
                };
            if flags & !JBD2_FLAG_ESCAPE != expected {
                return Err(FsError::NotSupported);
            }
            offset = tag_end;
            if index == 0 {
                let uuid_end = offset.checked_add(16).ok_or(FsError::Invalid)?;
                if descriptor.get(offset..uuid_end) != Some(journal.uuid.as_slice()) {
                    return Err(FsError::Invalid);
                }
                offset = uuid_end;
            }
            let image_offset = index
                .checked_mul(self.block_size as usize)
                .ok_or(FsError::Invalid)?;
            let first_word = read_be_u32(&post_images, image_offset)?;
            if flags & JBD2_FLAG_ESCAPE != 0 {
                if first_word != 0 {
                    return Err(FsError::Invalid);
                }
                post_images[image_offset..image_offset + 4]
                    .copy_from_slice(&JBD2_MAGIC.to_be_bytes());
            } else if first_word == JBD2_MAGIC {
                return Err(FsError::Invalid);
            }
            overlay
                .try_push(JournalOverlayEntry {
                    home,
                    log: start_logical
                        .checked_add(1)
                        .and_then(|logical| logical.checked_add(index as u32))
                        .filter(|logical| *logical < journal.max_len)
                        .ok_or(FsError::Invalid)?,
                    flags,
                    order: index as u32,
                    image_offset,
                })
                .map_err(|_| FsError::NoMem)?;
        }
        if descriptor[offset..].iter().any(|byte| *byte != 0) {
            return Err(FsError::NotSupported);
        }
        overlay
            .as_mut_slice()
            .sort_unstable_by_key(|entry| entry.home);
        Ok((overlay, post_images))
    }

    /// Scan one committed transaction starting at `start_logical` with expected
    /// `sequence`, reading each logical journal block at most once.
    fn plan_single_tx_recovery(
        &self,
        journal: &Ext2Journal,
        start_logical: u32,
        sequence: u32,
    ) -> Result<(Option<JournalRecoveryPlan>, Option<FsError>), FsError> {
        let one_commit_logical = match start_logical.checked_add(2) {
            Some(v) if v < journal.max_len => v,
            _ => return Ok((None, None)),
        };
        let raw_block_bytes = self.block_size as usize;

        let mut descriptor = Ext2MutationScratch::try_new_admitted(self.block_size)?;
        let mut one_commit = Ext2MutationScratch::try_new_admitted(self.block_size)?;
        self.read_journal_block(journal, start_logical, descriptor.block_mut())?;

        // Use physical-frame-backed `Ext2BlockBuf` (zero heap pressure on bare-metal)
        // for up to 6 raw transaction images so recovery scanning never bypasses
        // `HeapClass::FilesystemIo` admission.
        let max_scan_bytes = 6usize
            .checked_mul(raw_block_bytes)
            .ok_or(FsError::Invalid)?;
        let mut raw_images = Ext2BlockBuf::try_new_zeroed(max_scan_bytes)?;
        let first_image_logical = start_logical
            .checked_add(1)
            .filter(|logical| *logical < journal.max_len)
            .ok_or(FsError::Invalid)?;
        self.read_journal_block(
            journal,
            first_image_logical,
            &mut raw_images[..raw_block_bytes],
        )?;
        self.read_journal_block(journal, one_commit_logical, one_commit.block_mut())?;

        let one_error = match self.plan_recovery_candidate(
            journal,
            start_logical,
            sequence,
            descriptor.block(),
            &raw_images[..raw_block_bytes],
            one_commit.block(),
            1,
        ) {
            Ok(Some(plan)) => return Ok((Some(plan), None)),
            Ok(None) => None,
            Err(error @ (FsError::Invalid | FsError::NotSupported)) => Some(error),
            Err(error) => return Err(error),
        };

        let start_plus_3 = start_logical.checked_add(3).ok_or(FsError::Invalid)?;
        let mut block_plus_3 = Ext2MutationScratch::try_new_admitted(self.block_size)?;
        if start_plus_3 < journal.max_len {
            self.read_journal_block(journal, start_plus_3, block_plus_3.block_mut())?;
            let second_image_end = raw_block_bytes.checked_mul(2).ok_or(FsError::Invalid)?;
            raw_images[raw_block_bytes..second_image_end].copy_from_slice(one_commit.block());
            match self.plan_recovery_candidate(
                journal,
                start_logical,
                sequence,
                descriptor.block(),
                &raw_images[..second_image_end],
                block_plus_3.block(),
                2,
            ) {
                Ok(Some(plan)) => return Ok((Some(plan), None)),
                Ok(None) => {}
                Err(error) => return Err(error),
            }
        } else {
            return Ok((None, one_error));
        }

        let start_plus_4 = match start_logical.checked_add(4) {
            Some(v) if v < journal.max_len => v,
            _ => return Ok((None, one_error)),
        };
        let raw_bytes = DIRECT_ALLOCATION_METADATA_BLOCKS
            .checked_mul(raw_block_bytes)
            .ok_or(FsError::Invalid)?;
        let img2_start = raw_block_bytes.checked_mul(2).ok_or(FsError::Invalid)?;
        let img2_end = img2_start
            .checked_add(raw_block_bytes)
            .ok_or(FsError::Invalid)?;
        raw_images
            .get_mut(img2_start..img2_end)
            .ok_or(FsError::Invalid)?
            .copy_from_slice(block_plus_3.block());
        let img3_start = raw_block_bytes.checked_mul(3).ok_or(FsError::Invalid)?;
        let img3_end = img3_start
            .checked_add(raw_block_bytes)
            .ok_or(FsError::Invalid)?;
        self.read_journal_block(
            journal,
            start_plus_4,
            raw_images
                .get_mut(img3_start..img3_end)
                .ok_or(FsError::Invalid)?,
        )?;
        match self.plan_recovery_candidate(
            journal,
            start_logical,
            sequence,
            descriptor.block(),
            &raw_images[..img3_start],
            &raw_images[img3_start..img3_end],
            3,
        )? {
            Some(plan) => return Ok((Some(plan), None)),
            None => {}
        }

        let four_commit_logical = match start_logical.checked_add(5) {
            Some(v) if v < journal.max_len => v,
            _ => return Ok((None, one_error)),
        };
        let mut four_commit = Ext2MutationScratch::try_new_admitted(self.block_size)?;
        self.read_journal_block(journal, four_commit_logical, four_commit.block_mut())?;
        match self.plan_recovery_candidate(
            journal,
            start_logical,
            sequence,
            descriptor.block(),
            &raw_images[..raw_bytes],
            four_commit.block(),
            DIRECT_ALLOCATION_METADATA_BLOCKS as u8,
        ) {
            Ok(Some(plan)) => return Ok((Some(plan), None)),
            Ok(None) => {}
            Err(error) => return Err(error),
        }

        let mut prev_commit = Ext2BlockBuf::try_new_zeroed(raw_block_bytes)?;
        prev_commit.copy_from_slice(four_commit.block());
        for count in [5u8, 6] {
            let count_usize = usize::from(count);
            let commit_logical = match start_logical
                .checked_add(1)
                .and_then(|value| value.checked_add(count_usize as u32))
                .filter(|value| *value < journal.max_len)
            {
                Some(value) => value,
                None => break,
            };
            let need = count_usize
                .checked_mul(raw_block_bytes)
                .ok_or(FsError::Invalid)?;
            let img_start = (count_usize - 1)
                .checked_mul(raw_block_bytes)
                .ok_or(FsError::Invalid)?;
            let img_end = img_start
                .checked_add(raw_block_bytes)
                .ok_or(FsError::Invalid)?;
            raw_images
                .get_mut(img_start..img_end)
                .ok_or(FsError::Invalid)?
                .copy_from_slice(&prev_commit);
            let mut commit_scratch = Ext2MutationScratch::try_new_admitted(self.block_size)?;
            self.read_journal_block(journal, commit_logical, commit_scratch.block_mut())?;
            match self.plan_recovery_candidate(
                journal,
                start_logical,
                sequence,
                descriptor.block(),
                &raw_images[..need],
                commit_scratch.block(),
                count,
            ) {
                Ok(Some(plan)) => return Ok((Some(plan), None)),
                Ok(None) => {}
                Err(error) => return Err(error),
            }
            prev_commit.copy_from_slice(commit_scratch.block());
        }

        Ok((None, one_error))
    }

    fn plan_internal_journal_recovery_chain(
        &self,
        journal: &Ext2Journal,
    ) -> Result<Option<mm::AdmittedVec<JournalRecoveryPlan>>, FsError> {
        if journal.start == 0 {
            return Ok(None);
        }
        if journal.first != 1
            || journal.start != journal.first
            || journal.feature_incompat & JBD2_FEATURE_INCOMPAT_ZERO_INTENT == 0
        {
            return Err(FsError::NotSupported);
        }
        let four_commit_logical = journal.first.checked_add(5).ok_or(FsError::Invalid)?;
        if four_commit_logical >= journal.max_len {
            return Err(FsError::Invalid);
        }

        let mut txs = mm::AdmittedVec::new(HeapClass::FilesystemIo);
        let mut cursor = journal.first;
        let mut seq = journal.next_sequence;
        // Delayed multi-transaction epochs are emitted only on 4 KiB (`PAGE_SIZE`)
        // filesystems; 1 KiB legacy/test images remain strictly single-transaction,
        // preserving their exact one-read-per-used-slot invariant.
        let max_txs = if self.block_size as usize == PAGE_SIZE {
            PENDING_CHECKPOINT_MAX_TXS
        } else {
            1
        };
        let mut hit_limit = true;
        for _ in 0..max_txs {
            let (found, one_error) = self.plan_single_tx_recovery(journal, cursor, seq)?;
            if let Some(plan) = found {
                let tx_blocks = u32::try_from(plan.overlay.len())
                    .ok()
                    .and_then(|c| c.checked_add(2))
                    .ok_or(FsError::Invalid)?;
                txs.try_push(plan).map_err(|_| FsError::NoMem)?;
                cursor = cursor.checked_add(tx_blocks).ok_or(FsError::Invalid)?;
                seq = seq.wrapping_add(1);
            } else {
                // Propagate hard errors from any digest-authenticated candidate
                // at every position in the chain (never silently discard a
                // sealed malformed transaction after a valid prefix).
                if let Some(error) = one_error {
                    return Err(error);
                }
                hit_limit = false;
                break;
            }
        }
        if hit_limit && max_txs > 1 && cursor < journal.max_len {
            // Reached `PENDING_CHECKPOINT_MAX_TXS`: verify clean termination
            // rather than silently truncating an oversized epoch or skipping a
            // digest-sealed malformed suffix immediately after tx #64.
            let (extra, one_error) = self.plan_single_tx_recovery(journal, cursor, seq)?;
            if let Some(error) = one_error {
                return Err(error);
            }
            if extra.is_some() {
                return Err(FsError::Invalid);
            }
        }
        Ok(Some(txs))
    }

    fn apply_internal_journal_recovery(&self, plan: &JournalRecoveryPlan) -> Result<(), FsError> {
        let mut scratch = JournalRecoveryScratch::try_new(self.block_size)?;
        let overlay = plan.overlay.as_slice();
        for order in 0..overlay.len() {
            let entry = overlay
                .iter()
                .copied()
                .find(|entry| entry.order as usize == order)
                .ok_or(FsError::Invalid)?;
            let image = self.frozen_overlay_image(&plan.post_images, entry)?;
            self.write_physical_block(entry.home, image)?;
        }
        if !overlay.is_empty() {
            self.flush_device()?;
        }
        self.revalidate_overlay_homes(overlay, &plan.post_images, &mut scratch)?;
        Ok(())
    }

    fn clear_recovered_journal(
        &self,
        journal: &mut Ext2Journal,
        plan: &JournalRecoveryPlan,
    ) -> Result<(), FsError> {
        let mut scratch = Ext2MutationScratch::try_new(self.block_size)?;
        self.write_journal_state(journal, plan.next_sequence, 0, &mut scratch)?;
        self.flush_device()?;
        self.read_journal_block(journal, 0, scratch.block_mut())?;
        let superblock = scratch.block();
        if read_be_u32(superblock, 0)? != JBD2_MAGIC
            || read_be_u32(superblock, 4)? != JBD2_SUPERBLOCK_V2
            || read_be_u32(superblock, JBD2_SUPER_SEQUENCE_OFFSET)? != plan.next_sequence
            || read_be_u32(superblock, JBD2_SUPER_START_OFFSET)? != 0
            || read_be_u32(superblock, JBD2_SUPER_BLOCKSIZE_OFFSET)? != self.block_size
            || read_be_u32(superblock, JBD2_SUPER_MAXLEN_OFFSET)? != journal.max_len
            || read_be_u32(superblock, JBD2_SUPER_FIRST_OFFSET)? != journal.first
            || read_be_u32(superblock, JBD2_SUPER_FEATURE_INCOMPAT_OFFSET)?
                != journal.feature_incompat
            || superblock.get(JBD2_SUPER_UUID_OFFSET..JBD2_SUPER_UUID_OFFSET + 16)
                != Some(journal.uuid.as_slice())
        {
            return Err(FsError::Io);
        }
        journal.next_sequence = plan.next_sequence;
        journal.start = 0;
        journal.tail_logical = journal.first;
        journal.pending_txs = 0;
        Ok(())
    }

    /// Load block group descriptor table.
    ///
    /// # R99-2 FIX: Defense-in-depth checked arithmetic and BGDT bounds
    ///
    /// Although `read_super()` already validates `blocks_per_group >= 8` and
    /// `blocks_count > 0`, this function re-derives `groups_count` from the
    /// superblock.  Using checked arithmetic here guards against any future
    /// caller that bypasses `read_super()` validation, and validates that the
    /// BGDT itself fits within the filesystem.
    fn load_group_descs(
        dev: &Arc<dyn BlockDevice>,
        sb: &Ext2Superblock,
        block_size: u32,
    ) -> Result<Vec<Ext2GroupDesc>, FsError> {
        Self::load_group_descs_inner(dev, sb, block_size, false)
    }

    fn load_group_descs_inner(
        dev: &Arc<dyn BlockDevice>,
        sb: &Ext2Superblock,
        block_size: u32,
        allow_torn_counters: bool,
    ) -> Result<Vec<Ext2GroupDesc>, FsError> {
        // Calculate number of block groups using checked arithmetic.
        // ceil_div(blocks_count, blocks_per_group) without overflow.
        let bpg_minus_one = sb.blocks_per_group.checked_sub(1).ok_or(FsError::Invalid)?;
        let groups_count = sb
            .blocks_count
            .checked_sub(sb.first_data_block)
            .ok_or(FsError::Invalid)?
            .checked_add(bpg_minus_one)
            .ok_or(FsError::Invalid)?
            / sb.blocks_per_group;

        // BGDT starts at block 2 for 1K blocks, block 1 for larger blocks
        let bgdt_block: u32 = if block_size == 1024 { 2 } else { 1 };

        // Validate that the BGDT start block is within filesystem bounds.
        if bgdt_block >= sb.blocks_count {
            return Err(FsError::Invalid);
        }

        let bgdt_offset = bgdt_block as u64 * block_size as u64;

        // Read BGDT using dynamic group descriptor stride (32 bytes for ext2/ext3,
        // 64 bytes when EXT4_FEATURE_INCOMPAT_64BIT sets s_desc_size = 64).
        let desc_size = sb.desc_size()?;
        let bgdt_size = (groups_count as usize)
            .checked_mul(desc_size)
            .ok_or(FsError::Invalid)?;
        // Use validated_sector_size() — replaces ad-hoc inline zero check.
        let sector_size = validated_sector_size(&**dev)? as usize;
        let sectors_needed = bgdt_size
            .checked_add(sector_size - 1)
            .ok_or(FsError::Invalid)?
            / sector_size;
        let read_len = sectors_needed
            .checked_mul(sector_size)
            .ok_or(FsError::Invalid)?;

        // Ensure the BGDT does not extend beyond the filesystem.
        let fs_byte_size = (sb.blocks_count as u64)
            .checked_mul(block_size as u64)
            .ok_or(FsError::Invalid)?;
        let bgdt_end = bgdt_offset
            .checked_add(read_len as u64)
            .ok_or(FsError::Invalid)?;
        if bgdt_end > fs_byte_size {
            return Err(FsError::Invalid);
        }

        // MEDIUM-7 FIX: Use fallible allocation to prevent OOM panic during mount
        let mut buf = Vec::new();
        buf.try_reserve_exact(read_len)
            .map_err(|_| FsError::NoMem)?;
        buf.resize(read_len, 0);

        let start_sector = bgdt_offset / sector_size as u64;
        let read = dev
            .read_sync(start_sector, &mut buf)
            .map_err(|_| FsError::Io)?;
        if read != buf.len() {
            return Err(FsError::Io);
        }

        // Parse group descriptors
        // Use read_unaligned to avoid UB on unaligned access.
        // MEDIUM-7 FIX: Use fallible allocation to prevent OOM panic during mount
        let mut descs = Vec::new();
        descs
            .try_reserve_exact(groups_count as usize)
            .map_err(|_| FsError::NoMem)?;
        for i in 0..groups_count as usize {
            let offset = i * desc_size;
            let gd: Ext2GroupDesc =
                unsafe { core::ptr::read_unaligned(buf[offset..].as_ptr() as *const _) };
            if desc_size >= 64 {
                // Reject >32-bit block/counter addresses in 64-byte ext4 group descriptors.
                let hi = &buf[offset + 32..offset + 52];
                let block_bitmap_hi = u32::from_le_bytes([hi[0], hi[1], hi[2], hi[3]]);
                let inode_bitmap_hi = u32::from_le_bytes([hi[4], hi[5], hi[6], hi[7]]);
                let inode_table_hi = u32::from_le_bytes([hi[8], hi[9], hi[10], hi[11]]);
                let free_blocks_hi = u16::from_le_bytes([hi[12], hi[13]]);
                let free_inodes_hi = u16::from_le_bytes([hi[14], hi[15]]);
                let used_dirs_hi = u16::from_le_bytes([hi[16], hi[17]]);
                if block_bitmap_hi != 0
                    || inode_bitmap_hi != 0
                    || inode_table_hi != 0
                    || free_blocks_hi != 0
                    || free_inodes_hi != 0
                    || used_dirs_hi != 0
                {
                    return Err(FsError::NotSupported);
                }
            }
            descs.push(gd);
        }

        let flex_bg = sb.has_flex_bg();
        let inode_table_blocks = (sb.inodes_per_group as u64)
            .checked_mul(if sb.rev_level >= 1 {
                sb.inode_size as u64
            } else {
                size_of::<Ext2InodeRaw>() as u64
            })
            .and_then(|bytes| bytes.checked_add(block_size as u64 - 1))
            .ok_or(FsError::Invalid)?
            / block_size as u64;
        let desc_blocks = u32::try_from(
            bgdt_size
                .checked_add(block_size as usize - 1)
                .ok_or(FsError::Invalid)?
                / block_size as usize,
        )
        .map_err(|_| FsError::Invalid)?;
        let sparse_super = sb.feature_ro_compat & EXT2_FEATURE_RO_COMPAT_SPARSE_SUPER != 0;
        let reserved_gdt = if sb.feature_compat & EXT2_FEATURE_COMPAT_RESIZE_INODE != 0 {
            sb.reserved_gdt_blocks as u32
        } else {
            0
        };
        for (group, desc) in descs.iter().copied().enumerate() {
            let group = u32::try_from(group).map_err(|_| FsError::Invalid)?;
            let group_start = sb
                .first_data_block
                .checked_add(
                    group
                        .checked_mul(sb.blocks_per_group)
                        .ok_or(FsError::Invalid)?,
                )
                .ok_or(FsError::Invalid)?;
            let group_blocks = cmp::min(
                sb.blocks_per_group,
                sb.blocks_count
                    .checked_sub(group_start)
                    .ok_or(FsError::Invalid)?,
            );
            let group_end = group_start
                .checked_add(group_blocks)
                .ok_or(FsError::Invalid)?;
            let inode_table_end = (desc.inode_table as u64)
                .checked_add(inode_table_blocks)
                .ok_or(FsError::Invalid)?;
            let (meta_min, meta_max) = if flex_bg {
                (sb.first_data_block, sb.blocks_count)
            } else {
                (group_start, group_end)
            };
            if desc.block_bitmap < meta_min
                || desc.block_bitmap >= meta_max
                || desc.inode_bitmap < meta_min
                || desc.inode_bitmap >= meta_max
                || desc.block_bitmap == desc.inode_bitmap
                || desc.inode_table < meta_min
                || inode_table_end > meta_max as u64
                || (desc.block_bitmap as u64 >= desc.inode_table as u64
                    && (desc.block_bitmap as u64) < inode_table_end)
                || (desc.inode_bitmap as u64 >= desc.inode_table as u64
                    && (desc.inode_bitmap as u64) < inode_table_end)
                || (!allow_torn_counters && desc.free_blocks_count as u32 > group_blocks)
            {
                return Err(FsError::Invalid);
            }

            let first_inode = group
                .checked_mul(sb.inodes_per_group)
                .ok_or(FsError::Invalid)?;
            let group_inodes = cmp::min(
                sb.inodes_per_group,
                sb.inodes_count.saturating_sub(first_inode),
            );
            if !allow_torn_counters
                && (desc.free_inodes_count as u32 > group_inodes
                    || desc.used_dirs_count as u32 > group_inodes)
            {
                return Err(FsError::Invalid);
            }

            if Self::group_has_superblock(group, sparse_super) {
                let reserved_end = group_start
                    .checked_add(1)
                    .and_then(|value| value.checked_add(desc_blocks))
                    .and_then(|value| value.checked_add(reserved_gdt))
                    .ok_or(FsError::Invalid)?;
                if reserved_end > group_end
                    || (desc.block_bitmap >= group_start && desc.block_bitmap < reserved_end)
                    || (desc.inode_bitmap >= group_start && desc.inode_bitmap < reserved_end)
                    || (desc.inode_table < reserved_end && inode_table_end > group_start as u64)
                {
                    return Err(FsError::Invalid);
                }
            }
            // With FLEX_BG, a group's bitmaps or inode table may live in another
            // group (typically group 0); verify they never overlap their hosting
            // group's superblock / BGDT / reserved_gdt blocks either.
            if sb.has_flex_bg() {
                let check_not_in_host_sb = |blk_start: u32, blk_len: u64| -> Result<(), FsError> {
                    let rel = blk_start
                        .checked_sub(sb.first_data_block)
                        .ok_or(FsError::Invalid)?;
                    let host_g = rel / sb.blocks_per_group;
                    if Self::group_has_superblock(host_g, sparse_super) {
                        let host_start = sb
                            .first_data_block
                            .checked_add(
                                host_g
                                    .checked_mul(sb.blocks_per_group)
                                    .ok_or(FsError::Invalid)?,
                            )
                            .ok_or(FsError::Invalid)?;
                        let host_resv_end = host_start
                            .checked_add(1)
                            .and_then(|v| v.checked_add(desc_blocks))
                            .and_then(|v| v.checked_add(reserved_gdt))
                            .ok_or(FsError::Invalid)?;
                        let blk_end = u64::from(blk_start)
                            .checked_add(blk_len)
                            .ok_or(FsError::Invalid)?;
                        if blk_start < host_resv_end && blk_end > u64::from(host_start) {
                            return Err(FsError::Invalid);
                        }
                    }
                    Ok(())
                };
                check_not_in_host_sb(desc.block_bitmap, 1)?;
                check_not_in_host_sb(desc.inode_bitmap, 1)?;
                check_not_in_host_sb(desc.inode_table, inode_table_blocks)?;
            }
        }

        Ok(descs)
    }

    /// Read a block from the device.
    ///
    /// # R99-1 FIX: Defense-in-depth bounds validation
    ///
    /// Mirror `write_block()` by calling `validate_block()` before issuing I/O.
    /// Block 0 is treated as a sparse block (zero-filled) rather than performing
    /// a device read at offset 0.
    fn read_block(&self, block_no: u32, buf: &mut [u8]) -> Result<(), FsError> {
        if buf.len() < self.block_size as usize {
            return Err(FsError::Invalid);
        }

        // Validate block number against filesystem bounds.
        // validate_block returns None for block 0 (sparse), Some(n) for valid,
        // or Err for out-of-bounds.  Deadlock-safe (R99-4: uses cached blocks_count).
        let block_no = match self.validate_block(block_no)? {
            Some(b) => b,
            None => {
                // Sparse block: zero-fill the buffer instead of reading
                buf[..self.block_size as usize].fill(0);
                return Ok(());
            }
        };

        self.read_physical_block(block_no, buf)
    }

    /// Read an actual filesystem block, including physical block zero. This is
    /// reserved for filesystem metadata and JBD2 recovery; file block zero
    /// continues to mean a sparse mapping through [`read_block`].
    fn read_physical_block(&self, block_no: u32, buf: &mut [u8]) -> Result<(), FsError> {
        if buf.len() < self.block_size as usize || block_no >= self.blocks_count {
            return Err(FsError::Invalid);
        }

        if self.pending_checkpoint_count.load(Ordering::Acquire) != 0
            && self.pending_checkpoint.lock().lookup(block_no, buf)
        {
            return Ok(());
        }

        let cache_on = self.meta_cache_enabled.load(Ordering::Acquire);
        if cache_on && self.meta_cache.lock().lookup(block_no, buf) {
            return Ok(());
        }

        // Use cached, pre-validated sector_size.
        let sector_size = self.sector_size;
        let block_offset = block_no as u64 * self.block_size as u64;
        let start_sector = block_offset / sector_size;

        let read = self
            .dev
            .read_sync(start_sector, &mut buf[..self.block_size as usize])
            .map_err(Self::block_error_to_fs_error)?;
        if read != self.block_size as usize {
            return Err(FsError::Io);
        }
        if cache_on {
            self.meta_cache
                .lock()
                .store(block_no, &buf[..self.block_size as usize]);
        }
        Ok(())
    }

    /// Write a block to the device
    fn write_block(&self, block_no: u32, data: &[u8]) -> Result<(), FsError> {
        if data.len() < self.block_size as usize {
            return Err(FsError::Invalid);
        }
        if self.dev.is_read_only() {
            return Err(FsError::ReadOnly);
        }

        // Validate block number is within bounds
        let block_no = self.validate_block(block_no)?.ok_or(FsError::Invalid)?;

        self.write_physical_block(block_no, data)
    }

    /// Write an actual filesystem block, including physical block zero, after
    /// the caller has validated that it is metadata rather than a sparse file
    /// mapping.
    fn write_physical_block(&self, block_no: u32, data: &[u8]) -> Result<(), FsError> {
        if data.len() < self.block_size as usize || block_no >= self.blocks_count {
            return Err(FsError::Invalid);
        }
        if self.dev.is_read_only() {
            return Err(FsError::ReadOnly);
        }

        // Use cached, pre-validated sector_size.
        let sector_size = self.sector_size;
        let block_offset = block_no as u64 * self.block_size as u64;
        let start_sector = block_offset / sector_size;
        let block_len = self.block_size as usize;

        let written = match self.dev.write_sync(start_sector, &data[..block_len]) {
            Ok(written) => written,
            Err(error) => {
                if self.meta_cache_enabled.load(Ordering::Acquire) {
                    self.meta_cache.lock().invalidate_all();
                }
                return Err(Self::block_error_to_fs_error(error));
            }
        };
        if written != block_len {
            if self.meta_cache_enabled.load(Ordering::Acquire) {
                self.meta_cache.lock().invalidate_all();
            }
            return Err(FsError::Io);
        }
        if self.meta_cache_enabled.load(Ordering::Acquire) {
            self.meta_cache
                .lock()
                .update_if_present(block_no, &data[..block_len]);
        }
        Ok(())
    }

    #[inline]
    fn block_error_to_fs_error(error: block::BlockError) -> FsError {
        match error {
            block::BlockError::NoMem => FsError::NoMem,
            block::BlockError::ReadOnly => FsError::ReadOnly,
            block::BlockError::NotSupported => FsError::NotSupported,
            block::BlockError::Invalid | block::BlockError::TooLarge => FsError::Invalid,
            _ => FsError::Io,
        }
    }

    /// Write one or more contiguous physical blocks in a single `write_sync`
    /// request, maintaining write-through coherence with `meta_cache`.
    fn write_contiguous_physical_blocks(
        &self,
        start_block: u32,
        data: &[u8],
    ) -> Result<(), FsError> {
        let block_len = self.block_size as usize;
        if data.is_empty() || data.len() % block_len != 0 {
            return Err(FsError::Invalid);
        }
        let block_count = u32::try_from(data.len() / block_len).map_err(|_| FsError::Invalid)?;
        if start_block
            .checked_add(block_count)
            .is_none_or(|end| end > self.blocks_count)
        {
            return Err(FsError::Invalid);
        }
        if self.dev.is_read_only() {
            return Err(FsError::ReadOnly);
        }

        let sector_size = self.sector_size;
        let block_offset = start_block as u64 * self.block_size as u64;
        let start_sector = block_offset / sector_size;

        let written = match self.dev.write_sync(start_sector, data) {
            Ok(written) => written,
            Err(error) => {
                if self.meta_cache_enabled.load(Ordering::Acquire) {
                    self.meta_cache.lock().invalidate_all();
                }
                return Err(Self::block_error_to_fs_error(error));
            }
        };
        if written != data.len() {
            if self.meta_cache_enabled.load(Ordering::Acquire) {
                self.meta_cache.lock().invalidate_all();
            }
            return Err(FsError::Io);
        }
        if self.meta_cache_enabled.load(Ordering::Acquire) {
            let mut cache = self.meta_cache.lock();
            for i in 0..block_count {
                let off = i as usize * block_len;
                cache.update_if_present(start_block + i, &data[off..off + block_len]);
            }
        }
        Ok(())
    }

    /// Submit two independent contiguous physical block writes in a single
    /// pipelined `write_batch_sync` call, updating `meta_cache` on success and
    /// invalidating fail-closed on any error.
    fn write_physical_block_pair(
        &self,
        first: (u32, &[u8]),
        second: (u32, &[u8]),
    ) -> Result<(), FsError> {
        let block_len = self.block_size as usize;
        if self.dev.is_read_only() {
            return Err(FsError::ReadOnly);
        }
        let validate = |(start_block, data): (u32, &[u8])| -> Result<(u64, u32), FsError> {
            if data.is_empty() || data.len() % block_len != 0 {
                return Err(FsError::Invalid);
            }
            let block_count =
                u32::try_from(data.len() / block_len).map_err(|_| FsError::Invalid)?;
            if start_block
                .checked_add(block_count)
                .is_none_or(|end| end > self.blocks_count)
            {
                return Err(FsError::Invalid);
            }
            let start_sector = (start_block as u64 * self.block_size as u64) / self.sector_size;
            Ok((start_sector, block_count))
        };
        let (s0, c0) = validate(first)?;
        let (s1, c1) = validate(second)?;
        if let Err(error) = self.dev.write_batch_sync(&[(s0, first.1), (s1, second.1)]) {
            if self.meta_cache_enabled.load(Ordering::Acquire) {
                self.meta_cache.lock().invalidate_all();
            }
            return Err(Self::block_error_to_fs_error(error));
        }
        if self.meta_cache_enabled.load(Ordering::Acquire) {
            let mut cache = self.meta_cache.lock();
            for i in 0..c0 {
                let off = i as usize * block_len;
                cache.update_if_present(first.0 + i, &first.1[off..off + block_len]);
            }
            for i in 0..c1 {
                let off = i as usize * block_len;
                cache.update_if_present(second.0 + i, &second.1[off..off + block_len]);
            }
        }
        Ok(())
    }

    /// Order and stabilize each in-place data/inode commit.
    /// A flush failure is treated as an ambiguous durability result and
    /// poisons later file I/O until remount.
    fn flush_device(&self) -> Result<(), FsError> {
        self.dev.flush().map_err(|_| FsError::Io)
    }

    /// Device barrier for fsync. Transient resource exhaustion is retried
    /// a bounded number of times. No failure here poisons the mount: writes flush
    /// before they return, so a failed barrier cannot have lost pending data.
    fn flush_with_retry(&self) -> Result<(), FsError> {
        const FLUSH_ATTEMPTS: usize = 4;
        for attempt in 0..FLUSH_ATTEMPTS {
            match self.dev.flush() {
                Ok(()) => return Ok(()),
                Err(block::BlockError::Busy | block::BlockError::NoMem)
                    if attempt + 1 < FLUSH_ATTEMPTS =>
                {
                    for _ in 0..(1usize << (attempt * 4)) {
                        core::hint::spin_loop();
                    }
                }
                Err(_) => return Err(FsError::Io),
            }
        }
        Err(FsError::Io)
    }

    /// Is `ino`'s inode-bitmap bit set?
    ///
    /// This is the authority that binds an on-disk inode NUMBER to an actually
    /// ALLOCATED object. Callers that resolve an inode number originating from
    /// untrusted on-disk data (directory entries) must consult it before treating
    /// the inode-table slot as an object.
    ///
    /// `bitmap_block` and `blocks_count` are passed in so the caller's already-read
    /// group descriptor and superblock snapshot are reused rather than re-locked.
    fn inode_is_allocated_in(
        &self,
        ino: u32,
        bitmap_block: u32,
        blocks_count: u32,
    ) -> Result<bool, FsError> {
        // A bitmap outside the filesystem cannot be consulted; refusing is the
        // only fail-closed answer (never "assume allocated").
        if bitmap_block == 0 || bitmap_block >= blocks_count {
            return Err(FsError::Invalid);
        }

        let (_group, index) = self.inode_group_index(ino).ok_or(FsError::NotFound)?;

        let mut bitmap_buf = Vec::new();
        bitmap_buf
            .try_reserve_exact(self.block_size as usize)
            .map_err(|_| FsError::NoMem)?;
        bitmap_buf.resize(self.block_size as usize, 0u8);
        self.read_block(bitmap_block, &mut bitmap_buf)?;

        let byte = bitmap_buf.get(index / 8).copied().ok_or(FsError::Invalid)?;
        Ok(byte & (1u8 << (index % 8)) != 0)
    }

    /// Allocation check that resolves the bitmap block itself.
    ///
    /// Used by the cache-hit assertion, which has no descriptor snapshot in hand.
    fn inode_is_allocated(&self, ino: u32) -> Result<bool, FsError> {
        let sb = self.superblock.read();
        if ino == 0 || ino > sb.inodes_count {
            return Err(FsError::NotFound);
        }
        let blocks_count = sb.blocks_count;
        drop(sb);

        let (group, _index) = self.inode_group_index(ino).ok_or(FsError::NotFound)?;
        let bitmap_block = {
            let descs = self.group_descs.read();
            descs.get(group).ok_or(FsError::Invalid)?.inode_bitmap
        };
        self.inode_is_allocated_in(ino, bitmap_block, blocks_count)
    }

    /// Read raw inode from disk
    fn read_inode_raw(&self, ino: u32) -> Result<Ext2InodeRaw, FsError> {
        self.ensure_io_healthy()?;
        let sb = self.superblock.read();
        if ino == 0 || ino > sb.inodes_count {
            return Err(FsError::NotFound);
        }
        let blocks_count = sb.blocks_count;
        drop(sb);

        // Calculate group and index
        let (group, index) = self.inode_group_index(ino).ok_or(FsError::NotFound)?;

        // Get inode table block and bitmap block
        // Bounds check group descriptor access to prevent OOB read.
        let group_descs = self.group_descs.read();
        if group >= group_descs.len() {
            return Err(FsError::Invalid);
        }
        let inode_table_block = group_descs[group].inode_table;
        let inode_bitmap_block = group_descs[group].inode_bitmap;
        drop(group_descs);

        // Validate inode table block is within filesystem bounds
        if inode_table_block == 0 || inode_table_block >= blocks_count {
            return Err(FsError::Invalid);
        }

        // Check the inode bitmap allocation bit before loading.
        //
        // Directory lookup passes any nonzero inode number here, and the only
        // prior check was numeric range. A crafted image could therefore point a
        // directory entry at a FREE inode-table slot carrying permissive metadata
        // whose block pointers alias blocks owned by a different inode — a DAC and
        // block-ownership bypass. It also slipped past the mount ownership scan,
        // which deliberately skips bitmap-clear slots.
        //
        // Binding on-disk identity to allocation state closes both: a free slot is
        // not an object, so it cannot be loaded, and the ownership scan's skip
        // becomes correct rather than a hole.
        if !self.inode_is_allocated_in(ino, inode_bitmap_block, blocks_count)? {
            return Err(FsError::NotFound);
        }

        // Calculate offset within inode table
        let inode_offset = index as u64 * self.inode_size as u64;
        let block_offset = inode_offset / self.block_size as u64;
        let offset_in_block = inode_offset % self.block_size as u64;

        // Use checked arithmetic to prevent overflow and validate bounds.
        // A malicious inodes_per_group/inode_size could cause block_offset to overflow u32
        // or push the computed block past filesystem bounds.
        if block_offset > u32::MAX as u64 {
            return Err(FsError::Invalid);
        }
        let inode_block = inode_table_block
            .checked_add(block_offset as u32)
            .filter(|b| *b < blocks_count)
            .ok_or(FsError::Invalid)?;

        // Fallible inode block buffer allocation (up to 64 KiB).
        // Inode lookup is a recoverable path — OOM here returns FsError::NoSpace.
        let mut block_buf = Vec::new();
        block_buf
            .try_reserve_exact(self.block_size as usize)
            .map_err(|_| FsError::NoMem)?;
        block_buf.resize(self.block_size as usize, 0u8);
        self.read_block(inode_block, &mut block_buf)?;

        // Bounds check inode read to prevent OOB access.
        // A crafted inode_size or offset could cause reading past block boundary.
        let start = offset_in_block as usize;
        let end = start
            .checked_add(size_of::<Ext2InodeRaw>())
            .ok_or(FsError::Invalid)?;
        if end > block_buf.len() {
            return Err(FsError::Invalid);
        }

        // Parse inode
        // Use read_unaligned to avoid UB on unaligned access.
        let inode: Ext2InodeRaw =
            unsafe { core::ptr::read_unaligned(block_buf[start..].as_ptr() as *const _) };

        Ok(inode)
    }

    /// Resolve and validate the immutable inode-table target before mutation.
    fn inode_write_target(&self, ino: u32) -> Result<InodeWriteTarget, FsError> {
        let sb = self.superblock.read();
        if ino == 0 || ino > sb.inodes_count {
            return Err(FsError::NotFound);
        }
        let blocks_count = sb.blocks_count;
        drop(sb);

        let (group, index) = self.inode_group_index(ino).ok_or(FsError::NotFound)?;
        // Bounds check group descriptor access to prevent OOB read.
        let group_descs = self.group_descs.read();
        if group >= group_descs.len() {
            return Err(FsError::Invalid);
        }
        let inode_table_block = group_descs[group].inode_table;
        drop(group_descs);

        // Validate inode table block is within filesystem bounds
        if inode_table_block == 0 || inode_table_block >= blocks_count {
            return Err(FsError::Invalid);
        }

        let inode_offset = index as u64 * self.inode_size as u64;
        let block_offset = inode_offset / self.block_size as u64;
        let offset_in_block = inode_offset % self.block_size as u64;

        // Use checked arithmetic to prevent overflow and validate bounds.
        if block_offset > u32::MAX as u64 {
            return Err(FsError::Invalid);
        }
        let inode_block = inode_table_block
            .checked_add(block_offset as u32)
            .filter(|b| *b < blocks_count)
            .ok_or(FsError::Invalid)?;

        // Fallible inode write buffer allocation (up to 64 KiB).
        // Inode write is a recoverable path — OOM here returns FsError::NoSpace.
        let copy_len = cmp::min(self.inode_size as usize, size_of::<Ext2InodeRaw>());
        let start = offset_in_block as usize;
        let end = start
            .checked_add(self.inode_size as usize)
            .ok_or(FsError::Invalid)?;
        if end > self.block_size as usize {
            return Err(FsError::Invalid);
        }

        Ok(InodeWriteTarget {
            block: inode_block,
            start,
            copy_len,
        })
    }

    /// inode RMW primitive for callers that already retain
    /// `meta_lock` across the complete in-place write commit.
    fn write_inode_raw_locked(
        &self,
        target: InodeWriteTarget,
        raw: &Ext2InodeRaw,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        let block_buf = scratch.block_mut();
        self.read_block(target.block, block_buf)?;

        let raw_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(raw as *const _ as *const u8, target.copy_len) };
        block_buf[target.start..target.start + target.copy_len].copy_from_slice(raw_bytes);
        // Preserve bytes beyond the 128-byte base inode.  Revision-1 images
        // commonly use a 256-byte inode whose tail stores i_extra_isize,
        // creation time, and checksum fields owned by the on-disk format.

        self.write_block(target.block, block_buf)
    }

    fn group_desc_write_target(&self, group: usize) -> Result<GroupDescWriteTarget, FsError> {
        let stride = self.group_desc_size;
        let descs_per_block = self.block_size as usize / stride;
        if descs_per_block == 0 {
            return Err(FsError::Invalid);
        }
        let first: u32 = if self.block_size == 1024 { 2 } else { 1 };
        let block = first
            .checked_add(u32::try_from(group / descs_per_block).map_err(|_| FsError::Invalid)?)
            .ok_or(FsError::Invalid)?;
        let offset = (group % descs_per_block)
            .checked_mul(stride)
            .ok_or(FsError::Invalid)?;
        if offset.checked_add(stride).ok_or(FsError::Invalid)? > self.block_size as usize
            || block >= self.blocks_count
        {
            return Err(FsError::Invalid);
        }
        Ok(GroupDescWriteTarget { block, offset })
    }

    #[inline]
    fn superblock_home_target(&self) -> (u32, usize) {
        if self.block_size == 1024 {
            (1, 0)
        } else {
            (0, SUPERBLOCK_OFFSET as usize)
        }
    }

    fn write_primary_superblock(
        &self,
        superblock: &Ext2Superblock,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        let (home, offset) = self.superblock_home_target();
        self.read_physical_block(home, scratch.block_mut())?;
        let bytes = unsafe {
            core::slice::from_raw_parts(
                superblock as *const Ext2Superblock as *const u8,
                size_of::<Ext2Superblock>(),
            )
        };
        let end = offset.checked_add(bytes.len()).ok_or(FsError::Invalid)?;
        scratch
            .block_mut()
            .get_mut(offset..end)
            .ok_or(FsError::Invalid)?
            .copy_from_slice(bytes);
        self.write_physical_block(home, scratch.block())
    }

    /// EXT2-MUT: the indirect kinds share the direct kinds' bitmap, count and inode
    /// edits. Only the mapping-block home (`None` here) has its own image.
    fn delegated_block_plan<'a>(
        plan: JournalMetadataPlan<'a>,
        index: usize,
    ) -> Option<(JournalMetadataPlan<'a>, usize)> {
        match plan {
            JournalMetadataPlan::Tree(plan) if plan.edge.parent.is_none() || index != 3 => {
                let direct = if plan.kind == tree::DETACH {
                    JournalMetadataPlan::DirectFree(plan.block)
                } else {
                    JournalMetadataPlan::DirectAllocation(plan.block)
                };
                Some((direct, if index == 4 { 3 } else { index }))
            }
            JournalMetadataPlan::IndirectRootAllocation(plan) => {
                Some((JournalMetadataPlan::DirectAllocation(plan), index))
            }
            JournalMetadataPlan::IndirectRootFree(plan) => {
                Some((JournalMetadataPlan::DirectFree(plan), index))
            }
            JournalMetadataPlan::IndirectData { plan, freeing } if index != 3 => {
                let direct = if freeing {
                    JournalMetadataPlan::DirectFree(plan.block)
                } else {
                    JournalMetadataPlan::DirectAllocation(plan.block)
                };
                Some((direct, if index == 4 { 3 } else { index }))
            }
            _ => None,
        }
    }

    fn metadata_home_block(
        &self,
        plan: JournalMetadataPlan<'_>,
        index: usize,
    ) -> Result<u32, FsError> {
        if let Some((plan, index)) = Self::delegated_block_plan(plan, index) {
            return self.metadata_home_block(plan, index);
        }
        match plan {
            JournalMetadataPlan::Tree(plan) => Ok(plan.edge.parent.ok_or(FsError::Invalid)?.0),
            JournalMetadataPlan::Namespace(plan) => plan.home(index),
            JournalMetadataPlan::Extent(plan) => {
                if index >= plan.metadata_count || index >= JOURNAL_MAX_METADATA_BLOCKS {
                    return Err(FsError::Invalid);
                }
                Ok(plan.homes[index])
            }
            JournalMetadataPlan::IndirectData { plan, .. } => Ok(plan.mapping_block),
            JournalMetadataPlan::IndirectRootAllocation(_)
            | JournalMetadataPlan::IndirectRootFree(_) => Err(FsError::Invalid),
            JournalMetadataPlan::DirectAllocation(plan) | JournalMetadataPlan::DirectFree(plan) => {
                match index {
                    0 => Ok(plan.bitmap_block),
                    1 => Ok(plan.group_desc_target.block),
                    2 => Ok(self.superblock_home_target().0),
                    3 => Ok(plan.inode_target.block),
                    _ => Err(FsError::Invalid),
                }
            }
            JournalMetadataPlan::InodeUpdate { inode_target, .. }
            | JournalMetadataPlan::InodeShrink { inode_target, .. }
            | JournalMetadataPlan::InodeSetAttr { inode_target, .. } => {
                if index == 0 {
                    Ok(inode_target.block)
                } else {
                    Err(FsError::Invalid)
                }
            }
            JournalMetadataPlan::FileCreate(plan) => {
                let role = plan.home_role_at(index)?;
                Ok(match role {
                    FileCreateHomeRole::Bitmap => plan.bitmap_block,
                    FileCreateHomeRole::GroupDesc => plan.group_desc_target.block,
                    FileCreateHomeRole::Superblock => self.superblock_home_target().0,
                    FileCreateHomeRole::NewInode | FileCreateHomeRole::CoalescedInode => {
                        plan.new_inode_target.block
                    }
                    FileCreateHomeRole::ParentInode => plan.parent_inode_target.block,
                    FileCreateHomeRole::DirData => plan.dir_block,
                })
            }
            JournalMetadataPlan::Rename(plan) => match index {
                0 => Ok(plan.dir_block),
                1 => Ok(plan.parent_target.block),
                _ => Err(FsError::Invalid),
            },
        }
    }

    fn build_metadata_image(
        &self,
        plan: JournalMetadataPlan<'_>,
        index: usize,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<u32, FsError> {
        if let Some((plan, index)) = Self::delegated_block_plan(plan, index) {
            return self.build_metadata_image(plan, index, scratch);
        }
        if let JournalMetadataPlan::Namespace(plan) = plan {
            return plan.build(self, index, scratch);
        }
        if let JournalMetadataPlan::Extent(plan) = plan {
            if index >= plan.metadata_count || index >= JOURNAL_MAX_METADATA_BLOCKS {
                return Err(FsError::Invalid);
            }
            let bs = self.block_size as usize;
            let start = index.checked_mul(bs).ok_or(FsError::Invalid)?;
            let end = start.checked_add(bs).ok_or(FsError::Invalid)?;
            let src = plan.post_images.get(start..end).ok_or(FsError::Invalid)?;
            scratch.block_mut()[..bs].copy_from_slice(src);
            return Ok(plan.homes[index]);
        }
        let home = self.metadata_home_block(plan, index)?;
        self.read_physical_block(home, scratch.block_mut())?;
        let block = scratch.block_mut();
        let freeing = matches!(plan, JournalMetadataPlan::DirectFree(_));
        match plan {
            JournalMetadataPlan::Tree(plan) => {
                let (_, pointer) = plan.edge.parent.ok_or(FsError::Invalid)?;
                let before = if plan.kind == tree::DETACH {
                    plan.block.phys_block
                } else {
                    0
                };
                if read_u32_le(block, pointer)? != before {
                    return Err(FsError::Invalid);
                }
                let after = if plan.kind == tree::DETACH {
                    0
                } else {
                    plan.block.phys_block
                };
                block[pointer * 4..pointer * 4 + 4].copy_from_slice(&after.to_le_bytes());
            }
            JournalMetadataPlan::Namespace(_) | JournalMetadataPlan::Extent(_) => {
                return Err(FsError::Invalid)
            }
            JournalMetadataPlan::IndirectData { plan, freeing } => {
                let after = if freeing { 0 } else { plan.block.phys_block };
                let end = plan.pointer_offset.checked_add(4).ok_or(FsError::Invalid)?;
                block
                    .get_mut(plan.pointer_offset..end)
                    .ok_or(FsError::Invalid)?
                    .copy_from_slice(&after.to_le_bytes());
            }
            JournalMetadataPlan::IndirectRootAllocation(_)
            | JournalMetadataPlan::IndirectRootFree(_) => return Err(FsError::Invalid),
            JournalMetadataPlan::DirectAllocation(plan) | JournalMetadataPlan::DirectFree(plan) => {
                match index {
                    0 => {
                        let byte = block.get_mut(plan.bitmap_byte).ok_or(FsError::Invalid)?;
                        if freeing {
                            *byte &= !plan.bitmap_mask;
                        } else {
                            *byte |= plan.bitmap_mask;
                        }
                    }
                    1 => {
                        let bytes = unsafe {
                            core::slice::from_raw_parts(
                                &plan.new_group_desc as *const _ as *const u8,
                                size_of::<Ext2GroupDesc>(),
                            )
                        };
                        let end = plan
                            .group_desc_target
                            .offset
                            .checked_add(bytes.len())
                            .ok_or(FsError::Invalid)?;
                        block
                            .get_mut(plan.group_desc_target.offset..end)
                            .ok_or(FsError::Invalid)?
                            .copy_from_slice(bytes);
                    }
                    2 => {
                        let offset = self.superblock_home_target().1
                            + core::mem::offset_of!(Ext2Superblock, free_blocks_count);
                        let bytes = block.get_mut(offset..offset + 4).ok_or(FsError::Invalid)?;
                        if bytes != plan.old_super_free_blocks.to_le_bytes() {
                            return Err(FsError::Invalid);
                        }
                        bytes.copy_from_slice(&plan.new_super_free_blocks.to_le_bytes());
                    }
                    3 => Self::replace_inode_in_block(block, plan.inode_target, &plan.new_inode)?,
                    _ => return Err(FsError::Invalid),
                }
            }
            JournalMetadataPlan::InodeUpdate {
                inode_target,
                new_inode,
                ..
            }
            | JournalMetadataPlan::InodeShrink {
                inode_target,
                new_inode,
                ..
            }
            | JournalMetadataPlan::InodeSetAttr {
                inode_target,
                new_inode,
                ..
            } => {
                if index != 0 {
                    return Err(FsError::Invalid);
                }
                Self::replace_inode_in_block(block, inode_target, &new_inode)?;
            }
            JournalMetadataPlan::FileCreate(plan) => {
                let role = plan.home_role_at(index)?;
                match role {
                    FileCreateHomeRole::Bitmap => {
                        let byte = block.get_mut(plan.bitmap_byte).ok_or(FsError::Invalid)?;
                        *byte |= plan.bitmap_mask;
                    }
                    FileCreateHomeRole::GroupDesc => {
                        let bytes = unsafe {
                            core::slice::from_raw_parts(
                                &plan.new_group_desc as *const _ as *const u8,
                                size_of::<Ext2GroupDesc>(),
                            )
                        };
                        let end = plan
                            .group_desc_target
                            .offset
                            .checked_add(bytes.len())
                            .ok_or(FsError::Invalid)?;
                        block
                            .get_mut(plan.group_desc_target.offset..end)
                            .ok_or(FsError::Invalid)?
                            .copy_from_slice(bytes);
                    }
                    FileCreateHomeRole::Superblock => {
                        let (_, offset) = self.superblock_home_target();
                        let bytes = unsafe {
                            core::slice::from_raw_parts(
                                &plan.new_superblock as *const _ as *const u8,
                                size_of::<Ext2Superblock>(),
                            )
                        };
                        let end = offset.checked_add(bytes.len()).ok_or(FsError::Invalid)?;
                        block
                            .get_mut(offset..end)
                            .ok_or(FsError::Invalid)?
                            .copy_from_slice(bytes);
                    }
                    FileCreateHomeRole::NewInode | FileCreateHomeRole::CoalescedInode => {
                        // Zero the full on-disk inode slot, initialize `i_extra_isize`
                        // when `EXTRA_ISIZE` is enabled, then write the 128-byte raw inode.
                        let start = plan.new_inode_target.start;
                        let slot_end = start
                            .checked_add(self.inode_size as usize)
                            .ok_or(FsError::Invalid)?;
                        block
                            .get_mut(start..slot_end)
                            .ok_or(FsError::Invalid)?
                            .fill(0);
                        let tail_len =
                            usize::from(self.inode_size).saturating_sub(size_of::<Ext2InodeRaw>());
                        if tail_len > 0 && tail_len <= 128 {
                            let new_tail = self.new_inode_tail()?;
                            let tail_start = start + size_of::<Ext2InodeRaw>();
                            block
                                .get_mut(tail_start..tail_start + tail_len)
                                .ok_or(FsError::Invalid)?
                                .copy_from_slice(&new_tail[..tail_len]);
                        }
                        Self::replace_inode_in_block(
                            block,
                            plan.new_inode_target,
                            &plan.new_inode_raw,
                        )?;
                        if role == FileCreateHomeRole::CoalescedInode {
                            Self::replace_inode_in_block(
                                block,
                                plan.parent_inode_target,
                                &plan.new_parent_inode,
                            )?;
                        }
                    }
                    FileCreateHomeRole::ParentInode => {
                        Self::replace_inode_in_block(
                            block,
                            plan.parent_inode_target,
                            &plan.new_parent_inode,
                        )?;
                    }
                    FileCreateHomeRole::DirData => {
                        self.write_file_create_dirent(plan, block)?;
                    }
                }
            }
            JournalMetadataPlan::Rename(plan) => match index {
                0 => Self::write_rename_dirent(&plan, block)?,
                1 => {
                    Self::replace_inode_in_block(block, plan.parent_target, &plan.new_parent_inode)?
                }
                _ => return Err(FsError::Invalid),
            },
        }
        Ok(home)
    }

    /// Rewrite the renamed dirent's name in place: the entry's inode and
    /// rec_len are unchanged; only name_len, name, and the trailing padding
    /// change.  The dest name must fit in `rec_len` (gated at plan-build).
    fn write_rename_dirent(plan: &RenamePlan, block: &mut [u8]) -> Result<(), FsError> {
        let slot_len = usize::from(plan.rec_len);
        let slot_start = plan.dir_off;
        let slot_end = slot_start.checked_add(slot_len).ok_or(FsError::Invalid)?;
        // `slot` is block[dir_off..dir_off+rec_len]; index within it is 0..rec_len.
        let slot = block
            .get_mut(slot_start..slot_end)
            .ok_or(FsError::Invalid)?;
        slot[6] = plan.new_name_len;
        let new_len = usize::from(plan.new_name_len);
        let name_end = 8usize.checked_add(new_len).ok_or(FsError::Invalid)?;
        slot.get_mut(8..name_end)
            .ok_or(FsError::Invalid)?
            .copy_from_slice(&plan.new_name[..new_len]);
        // Zero the padding between the new name and the entry's rec_len end so
        // the preimage reversal (restore old name + zero tail) is exact.
        let clear_end = if plan.logical.is_some() {
            name_end.max(8 + usize::from(plan.old_name_len))
        } else {
            slot_len
        };
        slot.get_mut(name_end..clear_end)
            .ok_or(FsError::Invalid)?
            .fill(0);
        Ok(())
    }

    /// Write the carved directory entry for a FileCreate transaction into the
    /// dir-data block image: shrink the former-last entry's `rec_len` to its
    /// minimal size and place the new entry in the freed tail.  The pre-image
    /// tail is all zero (gated at plan-build), so the new entry's padding stays
    /// zero and the preimage reversal is exact.
    fn write_file_create_dirent(
        &self,
        plan: &FileCreatePlan,
        block: &mut [u8],
    ) -> Result<(), FsError> {
        let rec_len_off = plan
            .dir_last_off
            .checked_add(core::mem::offset_of!(Ext2DirEntryHead, rec_len))
            .ok_or(FsError::Invalid)?;
        block
            .get_mut(rec_len_off..rec_len_off.checked_add(2).ok_or(FsError::Invalid)?)
            .ok_or(FsError::Invalid)?
            .copy_from_slice(&plan.dir_minimal_rec_len.to_le_bytes());
        let new_end = plan
            .dir_new_off
            .checked_add(plan.dir_new_rec_len as usize)
            .ok_or(FsError::Invalid)?;
        let slot = block
            .get_mut(plan.dir_new_off..new_end)
            .ok_or(FsError::Invalid)?;
        slot.fill(0);
        // Ext2DirEntryHead: inode@0, rec_len@4, name_len@6, file_type@7
        slot[0..4].copy_from_slice(&plan.new_ino.to_le_bytes());
        slot[4..6].copy_from_slice(&plan.dir_new_rec_len.to_le_bytes());
        slot[6] = plan.dir_name_len;
        slot[7] = self.disk_dirent_type(EXT2_FT_REG_FILE);
        let name_len = usize::from(plan.dir_name_len);
        let name_end = 8usize.checked_add(name_len).ok_or(FsError::Invalid)?;
        slot.get_mut(8..name_end)
            .ok_or(FsError::Invalid)?
            .copy_from_slice(&plan.dir_name[..name_len]);
        Ok(())
    }

    fn hash_block_replacement(
        block: &[u8],
        start: usize,
        replacement: &[u8],
    ) -> Result<[u8; 32], FsError> {
        let end = start
            .checked_add(replacement.len())
            .filter(|end| *end <= block.len())
            .ok_or(FsError::Invalid)?;
        let mut hasher = Sha256::new();
        hasher.update(&block[..start]);
        hasher.update(replacement);
        hasher.update(&block[end..]);
        Ok(hasher.finalize())
    }

    fn inode_bytes(inode: &Ext2InodeRaw) -> &[u8] {
        unsafe {
            core::slice::from_raw_parts(
                inode as *const Ext2InodeRaw as *const u8,
                size_of::<Ext2InodeRaw>(),
            )
        }
    }

    fn metadata_preimage_hash(
        &self,
        plan: JournalMetadataPlan<'_>,
        index: usize,
        post_image: &[u8],
        preimage_buf: Option<&mut [u8]>,
    ) -> Result<[u8; 32], FsError> {
        if post_image.len() != self.block_size as usize {
            return Err(FsError::Invalid);
        }
        if let Some((plan, index)) = Self::delegated_block_plan(plan, index) {
            return self.metadata_preimage_hash(plan, index, post_image, preimage_buf);
        }
        let freeing = matches!(plan, JournalMetadataPlan::DirectFree(_));
        match plan {
            JournalMetadataPlan::Tree(plan) => {
                let (_, pointer) = plan.edge.parent.ok_or(FsError::Invalid)?;
                let before = if plan.kind == tree::DETACH {
                    plan.block.phys_block
                } else {
                    0
                };
                Self::hash_block_replacement(post_image, pointer * 4, &before.to_le_bytes())
            }
            JournalMetadataPlan::Namespace(plan) => {
                plan.home(index)?;
                Ok(plan.intent.preimage_hashes[index])
            }
            JournalMetadataPlan::Extent(plan) => {
                if index >= plan.metadata_count || index >= JOURNAL_MAX_METADATA_BLOCKS {
                    return Err(FsError::Invalid);
                }
                let bs = self.block_size as usize;
                let start = index.checked_mul(bs).ok_or(FsError::Invalid)?;
                let end = start.checked_add(bs).ok_or(FsError::Invalid)?;
                let pre = plan.pre_images.get(start..end).ok_or(FsError::Invalid)?;
                Ok(Sha256::digest(pre))
            }
            JournalMetadataPlan::IndirectData { plan, freeing } => {
                let before = if freeing { plan.block.phys_block } else { 0 };
                Self::hash_block_replacement(post_image, plan.pointer_offset, &before.to_le_bytes())
            }
            JournalMetadataPlan::IndirectRootAllocation(_)
            | JournalMetadataPlan::IndirectRootFree(_) => Err(FsError::Invalid),
            JournalMetadataPlan::DirectAllocation(plan) | JournalMetadataPlan::DirectFree(plan) => {
                match index {
                    0 => {
                        let after = *post_image.get(plan.bitmap_byte).ok_or(FsError::Invalid)?;
                        if (after & plan.bitmap_mask != 0) != !freeing
                            || plan.bitmap_mask.count_ones() != 1
                        {
                            return Err(FsError::Invalid);
                        }
                        let before = after ^ plan.bitmap_mask;
                        Self::hash_block_replacement(post_image, plan.bitmap_byte, &[before])
                    }
                    1 => Self::hash_block_replacement(
                        post_image,
                        plan.group_desc_target.offset,
                        unsafe {
                            core::slice::from_raw_parts(
                                &plan.old_group_desc as *const Ext2GroupDesc as *const u8,
                                size_of::<Ext2GroupDesc>(),
                            )
                        },
                    ),
                    2 => Self::hash_block_replacement(
                        post_image,
                        self.superblock_home_target().1
                            + core::mem::offset_of!(Ext2Superblock, free_blocks_count),
                        &plan.old_super_free_blocks.to_le_bytes(),
                    ),
                    3 => Self::hash_block_replacement(
                        post_image,
                        plan.inode_target.start,
                        &Self::inode_bytes(&plan.old_inode)[..plan.inode_target.copy_len],
                    ),
                    _ => Err(FsError::Invalid),
                }
            }
            JournalMetadataPlan::InodeUpdate {
                inode_target,
                old_inode,
                ..
            }
            | JournalMetadataPlan::InodeShrink {
                inode_target,
                old_inode,
                ..
            }
            | JournalMetadataPlan::InodeSetAttr {
                inode_target,
                old_inode,
                ..
            } => {
                if index != 0 {
                    return Err(FsError::Invalid);
                }
                Self::hash_block_replacement(
                    post_image,
                    inode_target.start,
                    &Self::inode_bytes(&old_inode)[..inode_target.copy_len],
                )
            }
            JournalMetadataPlan::FileCreate(plan) => {
                let role = plan.home_role_at(index)?;
                // Build the pre-image by reversing this home's edit on a copy of
                // the post-image, then hash the whole block.  This is the exact
                // inverse of `build_metadata_image`'s FileCreate arm and must
                // stay byte-identical to the recovery-side reversal in
                // `validate_recovery_grammar` (verified by the 5/6-block
                // FileCreate round-trip self-test).
                let mut fallback_pre: Vec<u8> = Vec::new();
                let pre: &mut [u8] = match preimage_buf {
                    Some(buf) if buf.len() == self.block_size as usize => {
                        buf.copy_from_slice(post_image);
                        buf
                    }
                    _ => {
                        fallback_pre
                            .try_reserve_exact(self.block_size as usize)
                            .map_err(|_| FsError::NoMem)?;
                        fallback_pre.extend_from_slice(post_image);
                        &mut fallback_pre
                    }
                };
                match role {
                    FileCreateHomeRole::Bitmap => {
                        let byte = pre.get_mut(plan.bitmap_byte).ok_or(FsError::Invalid)?;
                        *byte &= !plan.bitmap_mask;
                    }
                    FileCreateHomeRole::GroupDesc => {
                        let bytes = unsafe {
                            core::slice::from_raw_parts(
                                &plan.old_group_desc as *const _ as *const u8,
                                size_of::<Ext2GroupDesc>(),
                            )
                        };
                        let end = plan
                            .group_desc_target
                            .offset
                            .checked_add(bytes.len())
                            .ok_or(FsError::Invalid)?;
                        pre.get_mut(plan.group_desc_target.offset..end)
                            .ok_or(FsError::Invalid)?
                            .copy_from_slice(bytes);
                    }
                    FileCreateHomeRole::Superblock => {
                        let (_, offset) = self.superblock_home_target();
                        let bytes = unsafe {
                            core::slice::from_raw_parts(
                                &plan.old_superblock as *const _ as *const u8,
                                size_of::<Ext2Superblock>(),
                            )
                        };
                        let end = offset.checked_add(bytes.len()).ok_or(FsError::Invalid)?;
                        pre.get_mut(offset..end)
                            .ok_or(FsError::Invalid)?
                            .copy_from_slice(bytes);
                    }
                    FileCreateHomeRole::NewInode | FileCreateHomeRole::CoalescedInode => {
                        // Pre-image slot was all zero (all-zero-slot gate).
                        let start = plan.new_inode_target.start;
                        let slot_end = start
                            .checked_add(self.inode_size as usize)
                            .ok_or(FsError::Invalid)?;
                        pre.get_mut(start..slot_end)
                            .ok_or(FsError::Invalid)?
                            .fill(0);
                        if role == FileCreateHomeRole::CoalescedInode {
                            Self::replace_inode_in_block(
                                pre,
                                plan.parent_inode_target,
                                &plan.old_parent_inode,
                            )?;
                        }
                    }
                    FileCreateHomeRole::ParentInode => {
                        Self::replace_inode_in_block(
                            pre,
                            plan.parent_inode_target,
                            &plan.old_parent_inode,
                        )?;
                    }
                    FileCreateHomeRole::DirData => {
                        let rec_len_off = plan
                            .dir_last_off
                            .checked_add(core::mem::offset_of!(Ext2DirEntryHead, rec_len))
                            .ok_or(FsError::Invalid)?;
                        pre.get_mut(
                            rec_len_off..rec_len_off.checked_add(2).ok_or(FsError::Invalid)?,
                        )
                        .ok_or(FsError::Invalid)?
                        .copy_from_slice(&plan.dir_old_rec_len.to_le_bytes());
                        let new_end = plan
                            .dir_new_off
                            .checked_add(plan.dir_new_rec_len as usize)
                            .ok_or(FsError::Invalid)?;
                        pre.get_mut(plan.dir_new_off..new_end)
                            .ok_or(FsError::Invalid)?
                            .fill(0);
                    }
                }
                Ok(Sha256::digest(&pre))
            }
            JournalMetadataPlan::Rename(plan) => {
                // Reverse the in-place name rewrite on a copy of the
                // post-image, then hash the whole block.  This is the exact
                // inverse of `write_rename_dirent` and must match the
                // recovery-side reversal in `validate_recovery_rename`.
                let mut fallback_pre: Vec<u8> = Vec::new();
                let pre: &mut [u8] = match preimage_buf {
                    Some(buf) if buf.len() == self.block_size as usize => {
                        buf.copy_from_slice(post_image);
                        buf
                    }
                    _ => {
                        fallback_pre
                            .try_reserve_exact(self.block_size as usize)
                            .map_err(|_| FsError::NoMem)?;
                        fallback_pre.extend_from_slice(post_image);
                        &mut fallback_pre
                    }
                };
                match index {
                    0 => {
                        // Dir data: restore the old name at dir_off and zero the
                        // tail.  `slot` is pre[dir_off..dir_off+rec_len]; index
                        // within it is 0..rec_len, so the zero-tail end is
                        // `rec_len`, not the absolute dir_off+rec_len.
                        let rec_len = usize::from(plan.rec_len);
                        let slot_end = plan.dir_off.checked_add(rec_len).ok_or(FsError::Invalid)?;
                        let slot = pre
                            .get_mut(plan.dir_off..slot_end)
                            .ok_or(FsError::Invalid)?;
                        slot[6] = plan.old_name_len;
                        let old_len = usize::from(plan.old_name_len);
                        let name_end = 8usize.checked_add(old_len).ok_or(FsError::Invalid)?;
                        slot.get_mut(8..name_end)
                            .ok_or(FsError::Invalid)?
                            .copy_from_slice(&plan.old_name[..old_len]);
                        let clear_end = if plan.logical.is_some() {
                            name_end.max(8 + usize::from(plan.new_name_len))
                        } else {
                            rec_len
                        };
                        slot.get_mut(name_end..clear_end)
                            .ok_or(FsError::Invalid)?
                            .fill(0);
                    }
                    1 => {
                        Self::replace_inode_in_block(
                            pre,
                            plan.parent_target,
                            &plan.old_parent_inode,
                        )?;
                    }
                    _ => return Err(FsError::Invalid),
                }
                Ok(Sha256::digest(&pre))
            }
        }
    }

    fn intent_for_plan(
        plan: JournalMetadataPlan<'_>,
        preimage_hashes: [[u8; 32]; JOURNAL_MAX_METADATA_BLOCKS],
    ) -> JournalCommitIntent {
        if let JournalMetadataPlan::Tree(plan) = plan {
            let mut intent = Self::intent_for_plan(
                JournalMetadataPlan::DirectAllocation(plan.block),
                preimage_hashes,
            );
            intent.kind = plan.kind;
            intent.metadata_count = plan.metadata_blocks() as u8;
            intent.tree_level = plan.edge.level;
            return intent;
        }
        let block_kind = match plan {
            JournalMetadataPlan::DirectFree(_) => ZERO_INTENT_KIND_DIRECT_FREE,
            JournalMetadataPlan::IndirectRootAllocation(_) => {
                ZERO_INTENT_KIND_INDIRECT_ROOT_ALLOCATION
            }
            JournalMetadataPlan::IndirectRootFree(_) => ZERO_INTENT_KIND_INDIRECT_ROOT_FREE,
            JournalMetadataPlan::IndirectData { freeing: true, .. } => {
                ZERO_INTENT_KIND_INDIRECT_DATA_FREE
            }
            JournalMetadataPlan::IndirectData { freeing: false, .. } => {
                ZERO_INTENT_KIND_INDIRECT_DATA_ALLOCATION
            }
            _ => ZERO_INTENT_KIND_DIRECT_ALLOCATION,
        };
        let plan = match plan {
            JournalMetadataPlan::IndirectData { plan, .. } => {
                let mut intent = Self::intent_for_plan(
                    JournalMetadataPlan::DirectAllocation(plan.block),
                    preimage_hashes,
                );
                intent.kind = block_kind;
                intent.metadata_count = INDIRECT_DATA_METADATA_BLOCKS as u8;
                return intent;
            }
            JournalMetadataPlan::IndirectRootAllocation(plan)
            | JournalMetadataPlan::IndirectRootFree(plan) => {
                let mut intent = Self::intent_for_plan(
                    JournalMetadataPlan::DirectAllocation(&plan),
                    preimage_hashes,
                );
                intent.kind = block_kind;
                return intent;
            }
            plan => plan,
        };
        let inode_kind = match plan {
            JournalMetadataPlan::InodeShrink { .. } => ZERO_INTENT_KIND_INODE_SHRINK,
            JournalMetadataPlan::InodeSetAttr { .. } => ZERO_INTENT_KIND_INODE_SETATTR,
            _ => ZERO_INTENT_KIND_INODE_UPDATE,
        };
        match plan {
            JournalMetadataPlan::Namespace(plan) => {
                let mut intent = plan.intent;
                intent.preimage_hashes = preimage_hashes;
                intent
            }
            JournalMetadataPlan::Extent(plan) => JournalCommitIntent {
                kind: ZERO_INTENT_KIND_EXTENT_MUTATION,
                metadata_count: plan.metadata_count as u8,
                inode_number: plan.inode_number,
                file_block: u32::from(plan.is_free),
                physical: plan.alloc_or_free_phys,
                preimage_hashes,
                old_inode: plan.old_inode,
                new_ino: 0,
                parent_ino: 0,
                rename_dir_off: 0,
                rename_rec_len: 0,
                rename_old_name_len: 0,
                rename_old_name: [0; 255],
                namespace: NamespaceExtra::default(),
                tree_level: 0,
            },
            JournalMetadataPlan::DirectAllocation(plan) | JournalMetadataPlan::DirectFree(plan) => {
                JournalCommitIntent {
                    kind: block_kind,
                    metadata_count: DIRECT_ALLOCATION_METADATA_BLOCKS as u8,
                    inode_number: plan.inode_number,
                    file_block: plan.file_block,
                    physical: plan.phys_block,
                    preimage_hashes,
                    old_inode: plan.old_inode,
                    new_ino: 0,
                    parent_ino: 0,
                    rename_dir_off: 0,
                    rename_rec_len: 0,
                    rename_old_name_len: 0,
                    rename_old_name: [0; 255],
                    namespace: NamespaceExtra::default(),
                    tree_level: 0,
                }
            }
            JournalMetadataPlan::InodeUpdate {
                inode_number,
                old_inode,
                ..
            }
            | JournalMetadataPlan::InodeShrink {
                inode_number,
                old_inode,
                ..
            }
            | JournalMetadataPlan::InodeSetAttr {
                inode_number,
                old_inode,
                ..
            } => JournalCommitIntent {
                kind: inode_kind,
                metadata_count: 1,
                inode_number,
                file_block: u32::MAX,
                physical: 0,
                preimage_hashes,
                old_inode,
                new_ino: 0,
                parent_ino: 0,
                rename_dir_off: 0,
                rename_rec_len: 0,
                rename_old_name_len: 0,
                rename_old_name: [0; 255],
                namespace: NamespaceExtra::default(),
                tree_level: 0,
            },
            JournalMetadataPlan::FileCreate(plan) => JournalCommitIntent {
                kind: ZERO_INTENT_KIND_FILE_CREATE,
                metadata_count: plan.home_count() as u8,
                // `inode_number` carries the parent inode; recovery uses
                // `parent_ino` directly, and the equality is a cheap cross-field
                // invariant validated by `decode_commit_intent`.
                inode_number: plan.parent_ino,
                file_block: u32::MAX,
                physical: 0,
                preimage_hashes,
                old_inode: plan.old_parent_inode,
                new_ino: plan.new_ino,
                parent_ino: plan.parent_ino,
                rename_dir_off: 0,
                rename_rec_len: 0,
                rename_old_name_len: 0,
                rename_old_name: [0; 255],
                namespace: NamespaceExtra::default(),
                tree_level: 0,
            },
            JournalMetadataPlan::IndirectRootAllocation(_)
            | JournalMetadataPlan::IndirectRootFree(_)
            | JournalMetadataPlan::IndirectData { .. }
            | JournalMetadataPlan::Tree(_) => {
                unreachable!("indirect intents return above")
            }
            JournalMetadataPlan::Rename(plan) => JournalCommitIntent {
                kind: if plan.logical.is_some() {
                    tree::RENAME
                } else {
                    ZERO_INTENT_KIND_FILE_RENAME
                },
                metadata_count: 2,
                inode_number: plan.parent_ino,
                file_block: plan.logical.unwrap_or(u32::MAX),
                physical: if plan.logical.is_some() {
                    plan.dir_block
                } else {
                    0
                },
                preimage_hashes,
                old_inode: plan.old_parent_inode,
                new_ino: 0,
                parent_ino: 0,
                rename_dir_off: plan.dir_off as u32,
                rename_rec_len: plan.rec_len,
                rename_old_name_len: plan.old_name_len,
                rename_old_name: plan.old_name,
                namespace: NamespaceExtra::default(),
                tree_level: 0,
            },
        }
    }

    fn encode_commit_intent(block: &mut [u8], intent: &JournalCommitIntent) -> Result<(), FsError> {
        if block.len() < ZERO_INTENT_END {
            return Err(FsError::Invalid);
        }
        block[ZERO_INTENT_MAGIC_OFFSET..ZERO_INTENT_MAGIC_OFFSET + 4]
            .copy_from_slice(&ZERO_INTENT_MAGIC);
        write_be_u16(block, ZERO_INTENT_VERSION_OFFSET, ZERO_INTENT_VERSION)?;
        block[ZERO_INTENT_KIND_OFFSET] = intent.kind;
        block[ZERO_INTENT_COUNT_OFFSET] = intent.metadata_count;
        write_be_u32(block, ZERO_INTENT_INODE_OFFSET, intent.inode_number)?;
        write_be_u32(block, ZERO_INTENT_FILE_BLOCK_OFFSET, intent.file_block)?;
        write_be_u32(block, ZERO_INTENT_PHYSICAL_OFFSET, intent.physical)?;
        for (index, digest) in intent.preimage_hashes.iter().enumerate() {
            let start = ZERO_INTENT_PREIMAGE_HASHES_OFFSET + index * 32;
            block[start..start + 32].copy_from_slice(digest);
        }
        block[ZERO_INTENT_OLD_INODE_OFFSET..ZERO_INTENT_DIGEST_OFFSET]
            .copy_from_slice(Self::inode_bytes(&intent.old_inode));
        block[ZERO_INTENT_DIGEST_OFFSET..ZERO_INTENT_END].fill(0);
        if namespace::is_kind(intent.kind) {
            write_be_u32(block, ZERO_INTENT_NEW_INO_OFFSET, intent.new_ino)?;
            write_be_u32(block, ZERO_INTENT_PARENT_INO_OFFSET, intent.parent_ino)?;
            write_be_u32(
                block,
                ZERO_INTENT_RENAME_DIR_OFF_OFFSET,
                intent.rename_dir_off,
            )?;
            write_be_u16(
                block,
                ZERO_INTENT_RENAME_REC_LEN_OFFSET,
                intent.rename_rec_len,
            )?;
            block[ZERO_INTENT_RENAME_OLD_NAME_LEN_OFFSET] = intent.rename_old_name_len;
            block[ZERO_INTENT_RENAME_OLD_NAME_OFFSET..ZERO_INTENT_RENAME_OLD_NAME_OFFSET + 255]
                .copy_from_slice(&intent.rename_old_name);
            return namespace::encode_extra(block, intent);
        }
        if tree::is_kind(intent.kind) {
            if block.len() < tree::INTENT_END {
                return Err(FsError::Invalid);
            }
            block[ZERO_INTENT_END] = intent.tree_level;
            block[tree::INTENT_END..].fill(0);
        } else if intent.kind == ZERO_INTENT_KIND_FILE_CREATE {
            if block.len() < ZERO_INTENT_FILE_CREATE_END {
                return Err(FsError::Invalid);
            }
            write_be_u32(block, ZERO_INTENT_NEW_INO_OFFSET, intent.new_ino)?;
            write_be_u32(block, ZERO_INTENT_PARENT_INO_OFFSET, intent.parent_ino)?;
            block[ZERO_INTENT_FILE_CREATE_END..].fill(0);
        } else if matches!(intent.kind, ZERO_INTENT_KIND_FILE_RENAME | tree::RENAME) {
            if block.len() < ZERO_INTENT_FILE_RENAME_END {
                return Err(FsError::Invalid);
            }
            write_be_u32(
                block,
                ZERO_INTENT_RENAME_DIR_OFF_OFFSET,
                intent.rename_dir_off,
            )?;
            block[ZERO_INTENT_RENAME_REC_LEN_OFFSET..ZERO_INTENT_RENAME_REC_LEN_OFFSET + 2]
                .copy_from_slice(&intent.rename_rec_len.to_be_bytes());
            block[ZERO_INTENT_RENAME_OLD_NAME_LEN_OFFSET] = intent.rename_old_name_len;
            block[ZERO_INTENT_RENAME_OLD_NAME_OFFSET..ZERO_INTENT_RENAME_OLD_NAME_OFFSET + 255]
                .copy_from_slice(&intent.rename_old_name);
            block[ZERO_INTENT_FILE_RENAME_END..].fill(0);
        } else {
            block[ZERO_INTENT_END..].fill(0);
        }
        Ok(())
    }

    fn transaction_hasher(journal: &Ext2Journal, sequence: u32, descriptor: &[u8]) -> Sha256 {
        let mut hasher = Sha256::new();
        hasher.update(ZERO_INTENT_HASH_DOMAIN);
        hasher.update(&journal.uuid);
        hasher.update(&sequence.to_be_bytes());
        hasher.update(descriptor);
        hasher
    }

    fn finish_transaction_digest(mut hasher: Sha256, commit: &[u8]) -> Result<[u8; 32], FsError> {
        if commit.len() < ZERO_INTENT_END {
            return Err(FsError::Invalid);
        }
        hasher.update(&commit[..ZERO_INTENT_DIGEST_OFFSET]);
        hasher.update(&[0u8; 32]);
        hasher.update(&commit[ZERO_INTENT_END..]);
        Ok(hasher.finalize())
    }

    fn replace_inode_in_block(
        block: &mut [u8],
        target: InodeWriteTarget,
        inode: &Ext2InodeRaw,
    ) -> Result<(), FsError> {
        let bytes =
            unsafe { core::slice::from_raw_parts(inode as *const _ as *const u8, target.copy_len) };
        let end = target
            .start
            .checked_add(bytes.len())
            .ok_or(FsError::Invalid)?;
        block
            .get_mut(target.start..end)
            .ok_or(FsError::Invalid)?
            .copy_from_slice(bytes);
        Ok(())
    }

    /// EXT2-MUT: plan freeing `phys_block`, the inverse of `plan_direct_allocation`.
    /// `inode_pointer` names the inode slot to clear, if the block hangs off the
    /// inode. Every value is proved before the plan exists, so a corrupt pointer or
    /// bitmap cannot reach the journal.
    fn plan_direct_free(
        &self,
        inode_number: u32,
        committed_raw: &Ext2InodeRaw,
        mut next_raw: Ext2InodeRaw,
        file_block: u32,
        inode_pointer: Option<usize>,
        phys_block: u32,
        inode_target: InodeWriteTarget,
        journal: &Ext2Journal,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<DirectAllocationPlan, FsError> {
        if self.validate_block(phys_block)?.is_none()
            || journal.contains_physical(phys_block)
            || self.is_structural_metadata_block(phys_block)?
        {
            return Err(FsError::Invalid);
        }
        if let Some(pointer) = inode_pointer {
            if pointer >= next_raw.block.len() || committed_raw.block[pointer] != phys_block {
                return Err(FsError::Invalid);
            }
            next_raw.block[pointer] = 0;
        }
        next_raw.blocks_lo = committed_raw
            .blocks_lo
            .checked_sub(self.block_size / 512)
            .ok_or(FsError::Invalid)?;

        let (first_data_block, blocks_per_group, blocks_count, old_super_free_blocks) = {
            let sb = self.superblock.read();
            (
                sb.first_data_block,
                sb.blocks_per_group,
                sb.blocks_count,
                sb.free_blocks_count,
            )
        };
        let relative = phys_block
            .checked_sub(first_data_block)
            .ok_or(FsError::Invalid)?;
        let group = usize::try_from(relative / blocks_per_group).map_err(|_| FsError::Invalid)?;
        let bit = relative % blocks_per_group;
        let desc = self
            .group_descs
            .read()
            .get(group)
            .copied()
            .ok_or(FsError::Invalid)?;
        if desc.block_bitmap == 0 || desc.block_bitmap >= self.blocks_count {
            return Err(FsError::Invalid);
        }
        self.read_physical_block(desc.block_bitmap, scratch.block_mut())?;
        let group_start = first_data_block
            .checked_add(
                u32::try_from(group)
                    .map_err(|_| FsError::Invalid)?
                    .checked_mul(blocks_per_group)
                    .ok_or(FsError::Invalid)?,
            )
            .ok_or(FsError::Invalid)?;
        let group_blocks = cmp::min(
            blocks_per_group,
            blocks_count
                .checked_sub(group_start)
                .ok_or(FsError::Invalid)?,
        );
        if Self::bitmap_free_count(scratch.block(), group_blocks)? != desc.free_blocks_count as u32
        {
            return Err(FsError::Invalid);
        }
        let bitmap_byte = usize::try_from(bit / 8).map_err(|_| FsError::Invalid)?;
        let bitmap_mask = 1u8 << (bit % 8);
        if scratch
            .block()
            .get(bitmap_byte)
            .copied()
            .ok_or(FsError::Invalid)?
            & bitmap_mask
            == 0
        {
            return Err(FsError::Invalid);
        }

        let mut new_desc = desc;
        new_desc.free_blocks_count = new_desc
            .free_blocks_count
            .checked_add(1)
            .ok_or(FsError::Invalid)?;
        let new_super_free_blocks = old_super_free_blocks
            .checked_add(1)
            .ok_or(FsError::Invalid)?;
        let plan = DirectAllocationPlan {
            inode_number,
            file_block,
            phys_block,
            bitmap_block: desc.block_bitmap,
            bitmap_byte,
            bitmap_mask,
            group,
            group_desc_target: self.group_desc_write_target(group)?,
            old_group_desc: desc,
            new_group_desc: new_desc,
            old_super_free_blocks,
            new_super_free_blocks,
            inode_target,
            old_inode: *committed_raw,
            new_inode: next_raw,
        };
        let mut homes = [0u32; DIRECT_ALLOCATION_METADATA_BLOCKS];
        let metadata_plan = JournalMetadataPlan::DirectFree(&plan);
        for index in 0..DIRECT_ALLOCATION_METADATA_BLOCKS {
            homes[index] = self.metadata_home_block(metadata_plan, index)?;
            if journal.contains_physical(homes[index]) || homes[..index].contains(&homes[index]) {
                return Err(FsError::Invalid);
            }
        }
        Ok(plan)
    }

    /// EXT2-MUT: wrap a block plan with the mapping-block edit. An indirect data
    /// transaction is one home larger than the smallest journal must hold, so a
    /// journal too small for it refuses before anything is written.
    fn indirect_data_plan<'a>(
        &self,
        block: &'a DirectAllocationPlan,
        mapping_block: u32,
        journal: &Ext2Journal,
    ) -> Result<IndirectDataPlan<'a>, FsError> {
        let blocks = INDIRECT_DATA_METADATA_BLOCKS as u32 + 2;
        if journal
            .first
            .checked_add(blocks)
            .is_none_or(|end| end > journal.max_len)
        {
            return Err(FsError::NotSupported);
        }
        if journal.contains_physical(mapping_block)
            || self.is_structural_metadata_block(mapping_block)?
            || mapping_block == block.phys_block
        {
            return Err(FsError::Invalid);
        }
        let pointer = block
            .file_block
            .checked_sub(EXT2_NDIR_BLOCKS as u32)
            .filter(|pointer| *pointer < self.block_size / 4)
            .ok_or(FsError::NotSupported)?;
        Ok(IndirectDataPlan {
            block,
            mapping_block,
            pointer_offset: usize::try_from(pointer).map_err(|_| FsError::Invalid)? * 4,
        })
    }

    fn plan_direct_allocation(
        &self,
        inode_number: u32,
        committed_raw: &Ext2InodeRaw,
        mut next_raw: Ext2InodeRaw,
        file_block: u32,
        inode_pointer: Option<usize>,
        inode_target: InodeWriteTarget,
        journal: &Ext2Journal,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<DirectAllocationPlan, FsError> {
        if let Some(pointer) = inode_pointer {
            if pointer >= committed_raw.block.len() || committed_raw.block[pointer] != 0 {
                return Err(FsError::NotSupported);
            }
        }
        next_raw.blocks_lo = committed_raw
            .blocks_lo
            .checked_add(self.block_size / 512)
            .ok_or(FsError::Invalid)?;

        let (first_data_block, blocks_per_group, blocks_count, old_super_free_blocks) = {
            let sb = self.superblock.read();
            (
                sb.first_data_block,
                sb.blocks_per_group,
                sb.blocks_count,
                sb.free_blocks_count,
            )
        };
        self.check_allocation_budget(1)?;
        let group_descs = self.group_descs.read();
        let groups_count = blocks_count
            .checked_sub(first_data_block)
            .ok_or(FsError::Invalid)?
            .checked_add(blocks_per_group - 1)
            .ok_or(FsError::Invalid)?
            / blocks_per_group;
        if groups_count as usize > group_descs.len() {
            return Err(FsError::Invalid);
        }

        for group in 0..groups_count as usize {
            let desc = group_descs[group];
            if desc.free_blocks_count == 0 {
                continue;
            }
            if desc.block_bitmap == 0 || desc.block_bitmap >= self.blocks_count {
                return Err(FsError::Invalid);
            }
            self.read_physical_block(desc.block_bitmap, scratch.block_mut())?;

            let group_offset = u32::try_from(group)
                .map_err(|_| FsError::Invalid)?
                .checked_mul(blocks_per_group)
                .ok_or(FsError::Invalid)?;
            let group_start = first_data_block
                .checked_add(group_offset)
                .ok_or(FsError::Invalid)?;
            let group_blocks = cmp::min(
                blocks_per_group,
                blocks_count
                    .checked_sub(group_start)
                    .ok_or(FsError::Invalid)?,
            );
            if Self::bitmap_free_count(scratch.block(), group_blocks)?
                != desc.free_blocks_count as u32
            {
                return Err(FsError::Invalid);
            }

            let bitmap_bytes =
                usize::try_from((group_blocks + 7) / 8).map_err(|_| FsError::Invalid)?;
            for byte_idx in 0..bitmap_bytes {
                let valid_bits = if byte_idx + 1 == bitmap_bytes && group_blocks % 8 != 0 {
                    group_blocks % 8
                } else {
                    8
                };
                let valid_mask = if valid_bits == 8 {
                    u8::MAX
                } else {
                    (1u8 << valid_bits) - 1
                };
                let byte = scratch
                    .block()
                    .get(byte_idx)
                    .copied()
                    .ok_or(FsError::Invalid)?;
                let free_bits = !byte & valid_mask;
                if free_bits != 0 {
                    let bit_in_byte = free_bits.trailing_zeros();
                    let bit = u32::try_from(byte_idx)
                        .ok()
                        .and_then(|byte| byte.checked_mul(8))
                        .and_then(|base| base.checked_add(bit_in_byte))
                        .ok_or(FsError::Invalid)?;
                    let bit_mask = 1u8 << bit_in_byte;
                    let phys_block = group_start.checked_add(bit).ok_or(FsError::Invalid)?;
                    if phys_block == 0
                        || phys_block >= self.blocks_count
                        || committed_raw.block.contains(&phys_block)
                        || journal.contains_physical(phys_block)
                        || self.is_structural_metadata_block(phys_block)?
                    {
                        return Err(FsError::Invalid);
                    }

                    let mut new_desc = desc;
                    new_desc.free_blocks_count = new_desc
                        .free_blocks_count
                        .checked_sub(1)
                        .ok_or(FsError::Invalid)?;
                    let new_super_free_blocks = old_super_free_blocks
                        .checked_sub(1)
                        .ok_or(FsError::Invalid)?;
                    if let Some(pointer) = inode_pointer {
                        next_raw.block[pointer] = phys_block;
                    }

                    let plan = DirectAllocationPlan {
                        inode_number,
                        file_block,
                        phys_block,
                        bitmap_block: desc.block_bitmap,
                        bitmap_byte: byte_idx,
                        bitmap_mask: bit_mask,
                        group,
                        group_desc_target: self.group_desc_write_target(group)?,
                        old_group_desc: desc,
                        new_group_desc: new_desc,
                        old_super_free_blocks,
                        new_super_free_blocks,
                        inode_target,
                        old_inode: *committed_raw,
                        new_inode: next_raw,
                    };
                    let mut homes = [0u32; DIRECT_ALLOCATION_METADATA_BLOCKS];
                    let metadata_plan = JournalMetadataPlan::DirectAllocation(&plan);
                    for index in 0..DIRECT_ALLOCATION_METADATA_BLOCKS {
                        homes[index] = self.metadata_home_block(metadata_plan, index)?;
                        if journal.contains_physical(homes[index]) {
                            return Err(FsError::Invalid);
                        }
                        for prior in 0..index {
                            if homes[prior] == homes[index] {
                                return Err(FsError::Invalid);
                            }
                        }
                    }
                    return Ok(plan);
                }
            }
        }
        Err(FsError::NoSpace)
    }

    fn abort_uncommitted_journal(
        &self,
        journal: &mut Ext2Journal,
        sequence: u32,
        original: FsError,
        scratch: &mut Ext2MutationScratch,
    ) -> JournalTxFailure {
        let cleared = self
            .write_journal_state(journal, sequence, 0, scratch)
            .and_then(|_| self.flush_device());
        if cleared.is_ok() {
            journal.start = 0;
            JournalTxFailure {
                error: original,
                committed: false,
                poison: false,
            }
        } else {
            JournalTxFailure {
                error: FsError::Io,
                committed: false,
                poison: true,
            }
        }
    }

    fn commit_metadata_transaction(
        &self,
        journal: &mut Ext2Journal,
        plan: JournalMetadataPlan<'_>,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), JournalTxFailure> {
        self.commit_metadata_transaction_with_data(journal, plan, None, scratch)
    }

    fn commit_metadata_transaction_with_data(
        &self,
        journal: &mut Ext2Journal,
        plan: JournalMetadataPlan<'_>,
        ordered_data: Option<(u32, &[u8])>,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), JournalTxFailure> {
        // All callers hold meta_lock through planning, commit and publication.
        // Compute the counter transition before persistence, then publish it
        // exactly once even when a durable commit's checkpoint subsequently fails.
        let delta = match plan {
            JournalMetadataPlan::IndirectRootAllocation(_) => 1,
            JournalMetadataPlan::IndirectRootFree(_) => -1,
            JournalMetadataPlan::Tree(tree) if tree.edge.level > 0 => match tree.kind {
                tree::ATTACH => 1,
                tree::DETACH => -1,
                _ => 0,
            },
            JournalMetadataPlan::Extent(ext) => ext.mapping_delta,
            _ => 0,
        };
        let next = self
            .mapping_usage_after(delta)
            .map_err(|error| JournalTxFailure {
                error,
                committed: false,
                poison: error != FsError::NoSpace,
            })?;
        let result = self.commit_metadata_transaction_inner(journal, plan, ordered_data, scratch);
        if result.is_ok() || result.as_ref().is_err_and(|failure| failure.committed) {
            self.mapping_bytes.store(next, Ordering::Release);
        }
        result
    }

    fn commit_metadata_transaction_inner(
        &self,
        journal: &mut Ext2Journal,
        plan: JournalMetadataPlan<'_>,
        ordered_data: Option<(u32, &[u8])>,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), JournalTxFailure> {
        let metadata_blocks = plan.metadata_blocks();
        let transaction_blocks = u32::try_from(metadata_blocks)
            .ok()
            .and_then(|blocks| blocks.checked_add(2))
            .ok_or(JournalTxFailure {
                error: FsError::Invalid,
                committed: false,
                poison: true,
            })?;
        let journal_state_valid = (journal.pending_txs == 0 && journal.start == 0)
            || (journal.pending_txs > 0 && journal.start == journal.first);
        if journal.feature_incompat & JBD2_FEATURE_INCOMPAT_ZERO_INTENT == 0
            || journal.first != 1
            || !journal_state_valid
            || journal
                .first
                .checked_add(transaction_blocks)
                .is_none_or(|end| end > journal.max_len)
        {
            return Err(JournalTxFailure {
                error: FsError::Invalid,
                committed: false,
                poison: true,
            });
        }

        let block_len = self.block_size as usize;
        let use_staged_images = journal.tx_images.len() >= (metadata_blocks + 2) * block_len;
        let coalesce_device = self.dev.supports_coalesced_write();
        let tx_allows_delayed = coalesce_device
            && use_staged_images
            && block_len == PAGE_SIZE
            && (matches!(
                plan,
                JournalMetadataPlan::InodeUpdate { .. }
                    | JournalMetadataPlan::InodeShrink { .. }
                    | JournalMetadataPlan::InodeSetAttr { .. }
                    | JournalMetadataPlan::DirectAllocation(_)
                    | JournalMetadataPlan::FileCreate(_)
                    | JournalMetadataPlan::Namespace(_)
            ) || matches!(plan, JournalMetadataPlan::Rename(r) if r.logical.is_none()));

        // Checkpoint the active delayed epoch first if this transaction requires
        // a clean sync boundary (block-freeing / indirect tree) or if the ring
        // tail / pending-tx cap cannot fit this transaction.
        if journal.pending_txs > 0
            && (!tx_allows_delayed
                || journal.pending_txs >= PENDING_CHECKPOINT_MAX_TXS
                || journal
                    .tail_logical
                    .checked_add(transaction_blocks)
                    .is_none_or(|end| end > journal.max_len))
        {
            if let Err(error) = self.checkpoint_pending_journal(journal, scratch) {
                return Err(JournalTxFailure {
                    error,
                    committed: false,
                    poison: true,
                });
            }
        }

        let sequence = journal.next_sequence;
        let mut escaped = [false; JOURNAL_MAX_METADATA_BLOCKS];
        let mut homes = [0u32; JOURNAL_MAX_METADATA_BLOCKS];
        let mut preimage_hashes = [[0u8; 32]; JOURNAL_MAX_METADATA_BLOCKS];
        for index in 0..metadata_blocks {
            homes[index] = self
                .build_metadata_image(plan, index, scratch)
                .map_err(|error| JournalTxFailure {
                    error,
                    committed: false,
                    poison: false,
                })?;
            escaped[index] = read_be_u32(scratch.block(), 0).ok() == Some(JBD2_MAGIC);
            preimage_hashes[index] = self
                .metadata_preimage_hash(
                    plan,
                    index,
                    scratch.block(),
                    (journal.checkpoint_buf.len() >= block_len)
                        .then(|| &mut journal.checkpoint_buf[..block_len]),
                )
                .map_err(|error| JournalTxFailure {
                    error,
                    committed: false,
                    poison: false,
                })?;
            if use_staged_images {
                let dst = &mut journal.tx_images[(2 + index) * block_len..(3 + index) * block_len];
                dst.copy_from_slice(&scratch.block()[..block_len]);
            }
        }

        // If appending to an active delayed epoch would exceed the unique-home
        // frame cap, checkpoint the previous epoch now (preserving `tx_images`
        // and `preimage_hashes` because checkpoint uses `checkpoint_buf`).
        if tx_allows_delayed
            && journal.pending_txs > 0
            && !self
                .pending_checkpoint
                .lock()
                .can_accept(&homes[..metadata_blocks])
        {
            if let Err(error) = self.checkpoint_pending_journal(journal, scratch) {
                return Err(JournalTxFailure {
                    error,
                    committed: false,
                    poison: true,
                });
            }
        }
        if tx_allows_delayed {
            // Pre-allocate physical frames before any disk I/O so storing
            // committed post-images after Flush #2 is strictly infallible.
            if let Err(error) = self
                .pending_checkpoint
                .lock()
                .prepare_slots(&homes[..metadata_blocks])
            {
                return Err(JournalTxFailure {
                    error,
                    committed: false,
                    poison: false,
                });
            }
        }

        let appending_epoch = tx_allows_delayed && journal.pending_txs > 0;
        let slot_start = if appending_epoch {
            journal.tail_logical
        } else {
            journal.first
        };
        let commit_logical = slot_start
            .checked_add(metadata_blocks as u32 + 1)
            .filter(|&logical| logical < journal.max_len)
            .ok_or(JournalTxFailure {
                error: FsError::Invalid,
                committed: false,
                poison: true,
            })?;
        // On 4 KiB filesystems (the only geometry that emits delayed multi-tx
        // epochs), durably zero `commit_logical + 1` BEFORE Flush #1 for EVERY
        // transaction (both delayed AND synchronous). Because the zero tail
        // sentinel is flushed BEFORE `commit_logical` is ever submitted, a crash
        // after commit can NEVER observe a stale trailing transaction left by a
        // prior longer epoch after 32-bit sequence wrap, and synchronous
        // transactions (`DirectFree` / `Indirect*` / `Tree`) equally invalidate
        // any stale suffix.
        let tail_sentinel_logical = if block_len == PAGE_SIZE {
            commit_logical
                .checked_add(1)
                .filter(|&next| next < journal.max_len)
        } else {
            None
        };
        let max_io_bytes =
            (self.dev.max_sectors_per_bio() as usize).saturating_mul(self.sector_size as usize);

        let mut transaction_hasher;
        if appending_epoch {
            // Active epoch already has durable J[0] (s_start = 1, s_sequence = epoch_start).
            // Write [descriptor | metadata_0..k] (plus [zero_commit | zero_sentinel]
            // when contiguous) at `slot_start`, pipelined with `ordered_data`,
            // BEFORE Flush #1.
            {
                let descriptor = &mut journal.tx_images[block_len..2 * block_len];
                descriptor.fill(0);
                if write_be_u32(descriptor, 0, JBD2_MAGIC).is_err()
                    || write_be_u32(descriptor, 4, JBD2_DESCRIPTOR_BLOCK).is_err()
                    || write_be_u32(descriptor, 8, sequence).is_err()
                {
                    return Err(JournalTxFailure {
                        error: FsError::Invalid,
                        committed: false,
                        poison: true,
                    });
                }
                let mut offset = JBD2_HEADER_BYTES;
                for index in 0..metadata_blocks {
                    let home = homes[index];
                    let escape = escaped[index];
                    let mut flags = if escape { JBD2_FLAG_ESCAPE } else { 0 };
                    if index != 0 {
                        flags |= JBD2_FLAG_SAME_UUID;
                    }
                    if index + 1 == metadata_blocks {
                        flags |= JBD2_FLAG_LAST_TAG;
                    }
                    if write_be_u32(descriptor, offset, home).is_err()
                        || write_be_u16(descriptor, offset + 4, 0).is_err()
                        || write_be_u16(descriptor, offset + 6, flags).is_err()
                    {
                        return Err(JournalTxFailure {
                            error: FsError::Invalid,
                            committed: false,
                            poison: true,
                        });
                    }
                    offset += JBD2_TAG_BYTES;
                    if index == 0 {
                        descriptor[offset..offset + 16].copy_from_slice(&journal.uuid);
                        offset += 16;
                    }
                }
            }
            for (index, escape) in escaped[..metadata_blocks].iter().copied().enumerate() {
                if escape {
                    let start = (2 + index) * block_len;
                    journal.tx_images[start..start + 4].fill(0);
                }
            }
            transaction_hasher = Self::transaction_hasher(
                journal,
                sequence,
                &journal.tx_images[block_len..2 * block_len],
            );
            for index in 0..metadata_blocks {
                let start = (2 + index) * block_len;
                transaction_hasher.update(&journal.tx_images[start..start + block_len]);
            }

            let slot_base = journal.physical(slot_start).ok();
            let append_blocks_with_sentinel = metadata_blocks + 3;
            let coalesce_append_sentinel = tail_sentinel_logical.is_some()
                && append_blocks_with_sentinel.saturating_mul(block_len) <= max_io_bytes
                && journal.tx_images.len() >= (metadata_blocks + 4) * block_len
                && slot_base.is_some_and(|base| {
                    (1..append_blocks_with_sentinel as u32).all(|delta| {
                        journal.physical(slot_start + delta).ok() == base.checked_add(delta)
                    })
                });
            let append_blocks = if coalesce_append_sentinel {
                journal.tx_images
                    [(metadata_blocks + 2) * block_len..(metadata_blocks + 4) * block_len]
                    .fill(0);
                append_blocks_with_sentinel
            } else {
                metadata_blocks + 1
            };
            let append_bytes = append_blocks.saturating_mul(block_len);
            let contiguous_append = coalesce_append_sentinel
                || (append_bytes <= max_io_bytes
                    && slot_base.is_some_and(|base| {
                        (1..append_blocks as u32).all(|delta| {
                            journal.physical(slot_start + delta).ok() == base.checked_add(delta)
                        })
                    }));
            let append_slice = &journal.tx_images[block_len..(1 + append_blocks) * block_len];
            let precommit_res = if contiguous_append {
                let base = slot_base.ok_or(JournalTxFailure {
                    error: FsError::Invalid,
                    committed: false,
                    poison: true,
                })?;
                if let Some((data_block, data_bytes)) = ordered_data {
                    self.write_physical_block_pair((data_block, data_bytes), (base, append_slice))
                } else {
                    self.write_contiguous_physical_blocks(base, append_slice)
                }
            } else {
                let mut res = Ok(());
                if let Some((data_block, data_bytes)) = ordered_data {
                    res = self.write_block(data_block, data_bytes);
                }
                if res.is_ok() {
                    for delta in 0..append_blocks {
                        let off = delta * block_len;
                        res = self.write_journal_block(
                            journal,
                            slot_start + delta as u32,
                            &append_slice[off..off + block_len],
                        );
                        if res.is_err() {
                            break;
                        }
                    }
                }
                res
            };
            for (index, escape) in escaped[..metadata_blocks].iter().copied().enumerate() {
                if escape {
                    let start = (2 + index) * block_len;
                    journal.tx_images[start..start + 4].copy_from_slice(&JBD2_MAGIC.to_be_bytes());
                }
            }
            if let Err(error) = precommit_res {
                // Never clear s_start=0 while earlier epoch transactions are
                // uncheckpointed. Clean NoMem before submission keeps epoch healthy;
                // any other failure poisons the mount fail-closed.
                return Err(JournalTxFailure {
                    error,
                    committed: false,
                    poison: !(contiguous_append && error == FsError::NoMem),
                });
            }
            if !coalesce_append_sentinel {
                if let Some(sentinel_logical) = tail_sentinel_logical {
                    let zero = scratch.block_mut();
                    zero.fill(0);
                    if let Err(error) = self.write_journal_block(journal, sentinel_logical, zero) {
                        return Err(JournalTxFailure {
                            error,
                            committed: false,
                            poison: true,
                        });
                    }
                }
            }
            if let Err(error) = self.flush_device() {
                return Err(JournalTxFailure {
                    error,
                    committed: false,
                    poison: true,
                });
            }
        } else {
            let precommit_blocks_no_sentinel = metadata_blocks + 2;
            let precommit_blocks_with_sentinel = metadata_blocks + 4;
            let journal_base = journal.physical(0).ok();
            let coalesce_precommit_sentinel = coalesce_device
                && use_staged_images
                && tail_sentinel_logical.is_some()
                && precommit_blocks_with_sentinel.saturating_mul(block_len) <= max_io_bytes
                && journal.tx_images.len() >= precommit_blocks_with_sentinel * block_len
                && journal_base.is_some_and(|base| {
                    (1..precommit_blocks_with_sentinel as u32)
                        .all(|logical| journal.physical(logical).ok() == base.checked_add(logical))
                });
            let precommit_blocks = if coalesce_precommit_sentinel {
                precommit_blocks_with_sentinel
            } else {
                precommit_blocks_no_sentinel
            };
            let precommit_bytes = precommit_blocks.saturating_mul(block_len);
            let can_coalesce_precommit = coalesce_precommit_sentinel
                || (coalesce_device
                    && use_staged_images
                    && precommit_bytes <= max_io_bytes
                    && journal_base.is_some_and(|base| {
                        (1..precommit_blocks as u32).all(|logical| {
                            journal.physical(logical).ok() == base.checked_add(logical)
                        })
                    }));

            if can_coalesce_precommit {
                // Prepare J[0] (s_start = journal.first, sequence) into tx_images[0..block_len].
                let cached_sb_valid = journal.superblock_image.len() == block_len
                    && read_be_u32(&journal.superblock_image, 0).ok() == Some(JBD2_MAGIC)
                    && read_be_u32(&journal.superblock_image, 4).ok() == Some(JBD2_SUPERBLOCK_V2);
                if cached_sb_valid {
                    journal.tx_images[..block_len].copy_from_slice(&journal.superblock_image);
                } else {
                    let sb_phys = journal_base.ok_or(JournalTxFailure {
                        error: FsError::Invalid,
                        committed: false,
                        poison: true,
                    })?;
                    if let Err(error) =
                        self.read_physical_block(sb_phys, &mut journal.tx_images[..block_len])
                    {
                        return Err(JournalTxFailure {
                            error,
                            committed: false,
                            poison: error != FsError::NoMem,
                        });
                    }
                }
                {
                    let sb_blk = &mut journal.tx_images[..block_len];
                    if read_be_u32(sb_blk, 0).ok() != Some(JBD2_MAGIC)
                        || read_be_u32(sb_blk, 4).ok() != Some(JBD2_SUPERBLOCK_V2)
                        || write_be_u32(sb_blk, JBD2_SUPER_SEQUENCE_OFFSET, sequence).is_err()
                        || write_be_u32(sb_blk, JBD2_SUPER_START_OFFSET, journal.first).is_err()
                    {
                        return Err(JournalTxFailure {
                            error: FsError::Invalid,
                            committed: false,
                            poison: true,
                        });
                    }
                    if journal.superblock_image.len() == block_len {
                        journal.superblock_image.copy_from_slice(sb_blk);
                    }
                }

                // Prepare J[1] (descriptor) into tx_images[block_len..2*block_len].
                {
                    let descriptor = &mut journal.tx_images[block_len..2 * block_len];
                    descriptor.fill(0);
                    if write_be_u32(descriptor, 0, JBD2_MAGIC).is_err()
                        || write_be_u32(descriptor, 4, JBD2_DESCRIPTOR_BLOCK).is_err()
                        || write_be_u32(descriptor, 8, sequence).is_err()
                    {
                        return Err(JournalTxFailure {
                            error: FsError::Invalid,
                            committed: false,
                            poison: true,
                        });
                    }
                    let mut offset = JBD2_HEADER_BYTES;
                    for index in 0..metadata_blocks {
                        let home = homes[index];
                        let escape = escaped[index];
                        let mut flags = if escape { JBD2_FLAG_ESCAPE } else { 0 };
                        if index != 0 {
                            flags |= JBD2_FLAG_SAME_UUID;
                        }
                        if index + 1 == metadata_blocks {
                            flags |= JBD2_FLAG_LAST_TAG;
                        }
                        if write_be_u32(descriptor, offset, home).is_err()
                            || write_be_u16(descriptor, offset + 4, 0).is_err()
                            || write_be_u16(descriptor, offset + 6, flags).is_err()
                        {
                            return Err(JournalTxFailure {
                                error: FsError::Invalid,
                                committed: false,
                                poison: true,
                            });
                        }
                        offset += JBD2_TAG_BYTES;
                        if index == 0 {
                            descriptor[offset..offset + 16].copy_from_slice(&journal.uuid);
                            offset += 16;
                        }
                    }
                }

                for (index, escape) in escaped[..metadata_blocks].iter().copied().enumerate() {
                    if escape {
                        let start = (2 + index) * block_len;
                        journal.tx_images[start..start + 4].fill(0);
                    }
                }
                transaction_hasher = Self::transaction_hasher(
                    journal,
                    sequence,
                    &journal.tx_images[block_len..2 * block_len],
                );
                for index in 0..metadata_blocks {
                    let start = (2 + index) * block_len;
                    transaction_hasher.update(&journal.tx_images[start..start + block_len]);
                }
                if coalesce_precommit_sentinel {
                    journal.tx_images
                        [(metadata_blocks + 2) * block_len..(metadata_blocks + 4) * block_len]
                        .fill(0);
                }

                let base = journal_base.ok_or(JournalTxFailure {
                    error: FsError::Invalid,
                    committed: false,
                    poison: true,
                })?;
                journal.start = journal.first;
                let precommit_res = if let Some((data_block, data_bytes)) = ordered_data {
                    self.write_physical_block_pair(
                        (data_block, data_bytes),
                        (base, &journal.tx_images[..precommit_bytes]),
                    )
                } else {
                    self.write_contiguous_physical_blocks(
                        base,
                        &journal.tx_images[..precommit_bytes],
                    )
                };
                if let Err(error) = precommit_res {
                    for (index, escape) in escaped[..metadata_blocks].iter().copied().enumerate() {
                        if escape {
                            let start = (2 + index) * block_len;
                            journal.tx_images[start..start + 4]
                                .copy_from_slice(&JBD2_MAGIC.to_be_bytes());
                        }
                    }
                    if error == FsError::NoMem {
                        journal.start = 0;
                        return Err(JournalTxFailure {
                            error,
                            committed: false,
                            poison: false,
                        });
                    }
                    let mut failure =
                        self.abort_uncommitted_journal(journal, sequence, error, scratch);
                    if ordered_data.is_some() {
                        failure.poison = true;
                    }
                    return Err(failure);
                }
                for (index, escape) in escaped[..metadata_blocks].iter().copied().enumerate() {
                    if escape {
                        let start = (2 + index) * block_len;
                        journal.tx_images[start..start + 4]
                            .copy_from_slice(&JBD2_MAGIC.to_be_bytes());
                    }
                }
                if !coalesce_precommit_sentinel {
                    if let Some(sentinel_logical) = tail_sentinel_logical {
                        let zero = scratch.block_mut();
                        zero.fill(0);
                        if let Err(error) =
                            self.write_journal_block(journal, sentinel_logical, zero)
                        {
                            let mut failure =
                                self.abort_uncommitted_journal(journal, sequence, error, scratch);
                            if ordered_data.is_some() {
                                failure.poison = true;
                            }
                            return Err(failure);
                        }
                    }
                }
                if let Err(error) = self.flush_device() {
                    let mut failure =
                        self.abort_uncommitted_journal(journal, sequence, error, scratch);
                    if ordered_data.is_some() {
                        failure.poison = true;
                    }
                    return Err(failure);
                }
            } else {
                if let Some((data_block, data_bytes)) = ordered_data {
                    if let Err(error) = self.write_block(data_block, data_bytes) {
                        return Err(JournalTxFailure {
                            error,
                            committed: false,
                            poison: error != FsError::NoMem,
                        });
                    }
                }
                if let Err(error) =
                    self.write_journal_state(journal, sequence, journal.first, scratch)
                {
                    return Err(JournalTxFailure {
                        error,
                        committed: false,
                        poison: true,
                    });
                }
                journal.start = journal.first;

                let descriptor = scratch.block_mut();
                descriptor.fill(0);
                write_be_u32(descriptor, 0, JBD2_MAGIC).map_err(|error| JournalTxFailure {
                    error,
                    committed: false,
                    poison: true,
                })?;
                write_be_u32(descriptor, 4, JBD2_DESCRIPTOR_BLOCK).map_err(|error| {
                    JournalTxFailure {
                        error,
                        committed: false,
                        poison: true,
                    }
                })?;
                write_be_u32(descriptor, 8, sequence).map_err(|error| JournalTxFailure {
                    error,
                    committed: false,
                    poison: true,
                })?;
                let mut offset = JBD2_HEADER_BYTES;
                for index in 0..metadata_blocks {
                    let home = homes[index];
                    let escape = escaped[index];
                    let mut flags = if escape { JBD2_FLAG_ESCAPE } else { 0 };
                    if index != 0 {
                        flags |= JBD2_FLAG_SAME_UUID;
                    }
                    if index + 1 == metadata_blocks {
                        flags |= JBD2_FLAG_LAST_TAG;
                    }
                    write_be_u32(descriptor, offset, home).map_err(|error| JournalTxFailure {
                        error,
                        committed: false,
                        poison: true,
                    })?;
                    write_be_u16(descriptor, offset + 4, 0).map_err(|error| JournalTxFailure {
                        error,
                        committed: false,
                        poison: true,
                    })?;
                    write_be_u16(descriptor, offset + 6, flags).map_err(|error| {
                        JournalTxFailure {
                            error,
                            committed: false,
                            poison: true,
                        }
                    })?;
                    offset += JBD2_TAG_BYTES;
                    if index == 0 {
                        descriptor[offset..offset + 16].copy_from_slice(&journal.uuid);
                        offset += 16;
                    }
                }

                let abort_after_data = |journal: &mut Ext2Journal,
                                        error: FsError,
                                        scratch: &mut Ext2MutationScratch|
                 -> JournalTxFailure {
                    let mut failure =
                        self.abort_uncommitted_journal(journal, sequence, error, scratch);
                    if ordered_data.is_some() {
                        failure.poison = true;
                    }
                    failure
                };
                if let Err(error) = self.write_journal_block(journal, journal.first, descriptor) {
                    return Err(abort_after_data(journal, error, scratch));
                }
                transaction_hasher = Self::transaction_hasher(journal, sequence, descriptor);
                for (index, escape) in escaped[..metadata_blocks].iter().copied().enumerate() {
                    let logical =
                        journal
                            .advance(journal.first, index as u32 + 1)
                            .map_err(|error| JournalTxFailure {
                                error,
                                committed: false,
                                poison: true,
                            })?;
                    if use_staged_images && !escape {
                        let staged =
                            &journal.tx_images[(2 + index) * block_len..(3 + index) * block_len];
                        transaction_hasher.update(staged);
                        if let Err(error) = self.write_journal_block(journal, logical, staged) {
                            return Err(abort_after_data(journal, error, scratch));
                        }
                    } else {
                        if use_staged_images {
                            let staged = &journal.tx_images
                                [(2 + index) * block_len..(3 + index) * block_len];
                            scratch.block_mut()[..block_len].copy_from_slice(staged);
                        } else if let Err(error) = self.build_metadata_image(plan, index, scratch) {
                            return Err(abort_after_data(journal, error, scratch));
                        }
                        if escape {
                            scratch.block_mut()[..4].fill(0);
                        }
                        transaction_hasher.update(scratch.block());
                        if let Err(error) =
                            self.write_journal_block(journal, logical, scratch.block())
                        {
                            return Err(abort_after_data(journal, error, scratch));
                        }
                    }
                }
                if let Some(sentinel_logical) = tail_sentinel_logical {
                    let zero = scratch.block_mut();
                    zero.fill(0);
                    if let Err(error) = self.write_journal_block(journal, sentinel_logical, zero) {
                        return Err(abort_after_data(journal, error, scratch));
                    }
                }
                if let Err(error) = self.flush_device() {
                    return Err(abort_after_data(journal, error, scratch));
                }
            }
        }

        let commit = scratch.block_mut();
        commit.fill(0);
        if write_be_u32(commit, 0, JBD2_MAGIC)
            .and_then(|_| write_be_u32(commit, 4, JBD2_COMMIT_BLOCK))
            .and_then(|_| write_be_u32(commit, 8, sequence))
            .is_err()
        {
            return Err(JournalTxFailure {
                error: FsError::Invalid,
                committed: false,
                poison: true,
            });
        }
        let intent = Self::intent_for_plan(plan, preimage_hashes);
        if let Err(error) = Self::encode_commit_intent(commit, &intent) {
            return Err(JournalTxFailure {
                error,
                committed: false,
                poison: true,
            });
        }
        let digest = match Self::finish_transaction_digest(transaction_hasher, commit) {
            Ok(digest) => digest,
            Err(error) => {
                return Err(JournalTxFailure {
                    error,
                    committed: false,
                    poison: true,
                })
            }
        };
        commit[ZERO_INTENT_DIGEST_OFFSET..ZERO_INTENT_END].copy_from_slice(&digest);
        if let Err(error) = self.write_journal_block(journal, commit_logical, commit) {
            return Err(JournalTxFailure {
                error,
                committed: false,
                poison: true,
            });
        }
        if let Err(error) = self.flush_device() {
            return Err(JournalTxFailure {
                error,
                committed: false,
                poison: true,
            });
        }

        if tx_allows_delayed {
            // Transaction is now 100% durable in the JBD2 journal ring.
            // Defer home-block checkpointing to batch amortize Flush #3 across
            // the entire epoch; `pending_checkpoint` keeps all readers coherent.
            {
                let mut pending = self.pending_checkpoint.lock();
                for index in 0..metadata_blocks {
                    let staged =
                        &journal.tx_images[(2 + index) * block_len..(3 + index) * block_len];
                    pending.record_committed(homes[index], staged);
                }
                self.pending_checkpoint_count
                    .store(pending.len, Ordering::Release);
            }
            if self.meta_cache_enabled.load(Ordering::Acquire) {
                let mut cache = self.meta_cache.lock();
                for index in 0..metadata_blocks {
                    let staged =
                        &journal.tx_images[(2 + index) * block_len..(3 + index) * block_len];
                    cache.update_if_present(homes[index], staged);
                }
            }
            journal.start = journal.first;
            journal.next_sequence = sequence.wrapping_add(1);
            journal.tail_logical = commit_logical + 1;
            journal.pending_txs += 1;
            return Ok(());
        }

        if coalesce_device
            && use_staged_images
            && metadata_blocks > 1
            && journal.checkpoint_buf.len() >= metadata_blocks * block_len
        {
            // Sort (home, index) ascending on stack and coalesce contiguous
            // physical runs into single multi-block checkpoint writes.
            let mut order = [(0u32, 0usize); JOURNAL_MAX_METADATA_BLOCKS];
            for i in 0..metadata_blocks {
                order[i] = (homes[i], i);
            }
            for i in 1..metadata_blocks {
                let key = order[i];
                let mut j = i;
                while j > 0 && order[j - 1].0 > key.0 {
                    order[j] = order[j - 1];
                    j -= 1;
                }
                order[j] = key;
            }
            let mut runs = [(0u32, 0usize, 0usize); JOURNAL_MAX_METADATA_BLOCKS];
            let mut run_count = 0usize;
            let mut ckpt_off = 0usize;
            let mut pos = 0usize;
            while pos < metadata_blocks {
                let run_base = order[pos].0;
                let mut run_len = 1usize;
                while pos + run_len < metadata_blocks
                    && order[pos + run_len].0 == run_base.wrapping_add(run_len as u32)
                    && (run_len + 1).saturating_mul(block_len) <= max_io_bytes
                {
                    run_len += 1;
                }
                let run_bytes = run_len * block_len;
                for step in 0..run_len {
                    let orig = order[pos + step].1;
                    let src = &journal.tx_images[(2 + orig) * block_len..(3 + orig) * block_len];
                    let dst = &mut journal.checkpoint_buf
                        [ckpt_off + step * block_len..ckpt_off + (step + 1) * block_len];
                    dst.copy_from_slice(src);
                }
                runs[run_count] = (run_base, ckpt_off, run_bytes);
                run_count += 1;
                ckpt_off += run_bytes;
                pos += run_len;
            }
            let mut idx = 0usize;
            while idx < run_count {
                if idx + 1 < run_count {
                    let (b0, o0, l0) = runs[idx];
                    let (b1, o1, l1) = runs[idx + 1];
                    if let Err(error) = self.write_physical_block_pair(
                        (b0, &journal.checkpoint_buf[o0..o0 + l0]),
                        (b1, &journal.checkpoint_buf[o1..o1 + l1]),
                    ) {
                        return Err(JournalTxFailure {
                            error,
                            committed: true,
                            poison: true,
                        });
                    }
                    idx += 2;
                } else {
                    let (b0, o0, l0) = runs[idx];
                    let res = if l0 == block_len {
                        self.write_physical_block(b0, &journal.checkpoint_buf[o0..o0 + l0])
                    } else {
                        self.write_contiguous_physical_blocks(
                            b0,
                            &journal.checkpoint_buf[o0..o0 + l0],
                        )
                    };
                    if let Err(error) = res {
                        return Err(JournalTxFailure {
                            error,
                            committed: true,
                            poison: true,
                        });
                    }
                    idx += 1;
                }
            }
        } else {
            for index in 0..metadata_blocks {
                if use_staged_images {
                    let staged =
                        &journal.tx_images[(2 + index) * block_len..(3 + index) * block_len];
                    if let Err(error) = self.write_physical_block(homes[index], staged) {
                        return Err(JournalTxFailure {
                            error,
                            committed: true,
                            poison: true,
                        });
                    }
                } else {
                    let home = match self.build_metadata_image(plan, index, scratch) {
                        Ok(home) => home,
                        Err(error) => {
                            return Err(JournalTxFailure {
                                error,
                                committed: true,
                                poison: true,
                            })
                        }
                    };
                    if let Err(error) = self.write_physical_block(home, scratch.block()) {
                        return Err(JournalTxFailure {
                            error,
                            committed: true,
                            poison: true,
                        });
                    }
                }
            }
        }
        if let Err(error) = self.flush_device() {
            return Err(JournalTxFailure {
                error,
                committed: true,
                poison: true,
            });
        }

        let next_sequence = sequence.wrapping_add(1);
        if let Err(error) = self.write_journal_state(journal, next_sequence, 0, scratch) {
            return Err(JournalTxFailure {
                error,
                committed: true,
                poison: true,
            });
        }
        if !coalesce_device {
            if let Err(error) = self.flush_device() {
                return Err(JournalTxFailure {
                    error,
                    committed: true,
                    poison: true,
                });
            }
        }
        journal.next_sequence = next_sequence;
        journal.start = 0;
        journal.tail_logical = journal.first;
        journal.pending_txs = 0;
        Ok(())
    }

    /// Construct one in-memory wrapper from validated on-disk inode state.
    /// All production construction and deterministic identity tests use this
    /// single allocation site; publication remains the cache's responsibility.
    fn new_inode_from_raw(
        self: &Arc<Self>,
        ino: u32,
        raw: Ext2InodeRaw,
    ) -> Result<Arc<Ext2Inode>, FsError> {
        let size = if raw.mode & EXT2_S_IFREG != 0 {
            // Regular file: use size_high for large files.
            ((raw.size_high_or_dir_acl as u64) << 32) | raw.size_lo as u64
        } else {
            // Directories and symlinks use size_lo in the current ext2 slice.
            raw.size_lo as u64
        };

        Arc::try_new(Ext2Inode {
            fs: Arc::downgrade(self),
            fs_id: self.fs_id,
            ino,
            cache_id: NEXT_EXT2_CACHE_ID
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
                .map_err(|_| FsError::NoMem)?,
            unlinked: AtomicBool::new(raw.links_count == 0),
            raw: RwLock::new(raw),
            size: AtomicU64::new(size),
            write_lock: Mutex::new(()),
            dirty: RwLock::new(Ext2DirtyState::new()),
            shared_mmap_count: AtomicUsize::new(0),
            write_count: core::sync::atomic::AtomicI32::new(0),
        })
        .map_err(|_| FsError::NoMem)
    }

    #[inline]
    fn buffered_writeback_enabled(&self) -> bool {
        self.block_size as usize == PAGE_SIZE && self.dev.supports_coalesced_write()
    }

    /// Pin a dirty linked inode in the leaf-locked `dirty_inodes` list.
    /// Returns `Ok(true)` if present/inserted, `Ok(false)` if the list is at
    /// `MAX_DIRTY_INODES_PER_FS` capacity and needs writeback first.
    fn register_dirty_inode(&self, inode: &Arc<Ext2Inode>) -> Result<bool, FsError> {
        let mut dirty = self.dirty_inodes.lock();
        if dirty
            .iter()
            .any(|existing| existing.inode.cache_id == inode.cache_id)
        {
            return Ok(true);
        }
        if dirty.len() >= MAX_DIRTY_INODES_PER_FS {
            return Ok(false);
        }
        dirty.try_reserve(1).map_err(|_| FsError::NoMem)?;
        // lint-fallible: PREALLOCATED(try_reserve(1) on previous line)
        dirty.push(DirtyInodeEntry {
            inode: inode.clone(),
            claiming_unlink: false,
        });
        Ok(true)
    }

    /// Remove a specific inode instance from `dirty_inodes` by its unique
    /// `cache_id` (never by raw `ino`), so a stale snapshot from an unlinked
    /// generation can never unregister a newly allocated inode reusing `ino`.
    pub(super) fn unregister_dirty_inode(&self, cache_id: u64) {
        let mut dirty = self.dirty_inodes.lock();
        if let Some(pos) = dirty
            .iter()
            .position(|existing| existing.inode.cache_id == cache_id)
        {
            dirty.swap_remove(pos);
        }
    }

    /// Atomically verify that `child` has no external strong references (other
    /// than the caller's local `Arc` and optionally its `dirty_inodes` slot)
    /// AND mark its `dirty_inodes` slot `claiming_unlink = true` so concurrent
    /// `flush_all_dirty_inodes()` calls cannot clone a snapshot while
    /// `UNLINK_FREE` is committing.
    pub(super) fn try_claim_for_unlink_free(&self, child: &Arc<Ext2Inode>) -> bool {
        let mut dirty = self.dirty_inodes.lock();
        let slot_idx = dirty
            .iter()
            .position(|existing| existing.inode.cache_id == child.cache_id);
        let expected = 1usize + usize::from(slot_idx.is_some());
        if Arc::strong_count(child) != expected {
            return false;
        }
        if let Some(idx) = slot_idx {
            dirty[idx].claiming_unlink = true;
        }
        true
    }

    /// Roll back an uncommitted `UNLINK_FREE` claim (infallible).
    pub(super) fn release_unlink_free_claim(&self, cache_id: u64) {
        let mut dirty = self.dirty_inodes.lock();
        if let Some(entry) = dirty
            .iter_mut()
            .find(|existing| existing.inode.cache_id == cache_id)
        {
            entry.claiming_unlink = false;
        }
    }

    /// Flush all committed-but-uncheckpointed metadata post-images from the
    /// active delayed-checkpoint JBD2 epoch to their on-disk home blocks,
    /// stabilize them with a single barrier, then durably clear `s_start = 0`.
    ///
    /// Caller must hold `meta_lock` and `journal`. On any I/O error, the
    /// pending epoch remains intact in `pending_checkpoint` and `s_start` stays
    /// non-zero so reboot recovery replays the full committed chain cleanly.
    fn checkpoint_pending_journal(
        &self,
        journal: &mut Ext2Journal,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        if journal.pending_txs == 0 {
            return Ok(());
        }
        let block_len = self.block_size as usize;
        if block_len != PAGE_SIZE {
            return Err(FsError::Invalid);
        }
        let mut order = [(0u32, 0usize); PENDING_CHECKPOINT_MAX_BLOCKS];
        let count = {
            let pending = self.pending_checkpoint.lock();
            let len = pending.len;
            for (idx, entry) in pending.entries[..len].iter().enumerate() {
                order[idx] = (entry.home, idx);
            }
            len
        };
        if count > 0 {
            for i in 1..count {
                let key = order[i];
                let mut j = i;
                while j > 0 && order[j - 1].0 > key.0 {
                    order[j] = order[j - 1];
                    j -= 1;
                }
                order[j] = key;
            }
            let max_io_bytes =
                (self.dev.max_sectors_per_bio() as usize).saturating_mul(self.sector_size as usize);
            let max_run_blocks = (max_io_bytes / block_len).clamp(1, JOURNAL_MAX_METADATA_BLOCKS);
            let can_pair = self.dev.supports_coalesced_write()
                && journal.checkpoint_buf.len() >= JOURNAL_MAX_METADATA_BLOCKS * 2 * block_len;

            if can_pair {
                let mut runs = [(0u32, 0usize, 0usize); PENDING_CHECKPOINT_MAX_BLOCKS];
                let mut run_count = 0usize;
                let mut pos = 0usize;
                while pos < count {
                    let base = order[pos].0;
                    let mut len = 1usize;
                    while pos + len < count
                        && len < max_run_blocks
                        && order[pos + len].0 == base.wrapping_add(len as u32)
                    {
                        len += 1;
                    }
                    runs[run_count] = (base, pos, len);
                    run_count += 1;
                    pos += len;
                }

                let mut idx = 0usize;
                while idx < run_count {
                    if idx + 1 < run_count {
                        let (b0, p0, n0) = runs[idx];
                        let (b1, p1, n1) = runs[idx + 1];
                        let bytes0 = n0 * block_len;
                        let bytes1 = n1 * block_len;
                        {
                            let pending = self.pending_checkpoint.lock();
                            for step in 0..n0 {
                                let slot = order[p0 + step].1;
                                let src = pending.entries[slot]
                                    .frame
                                    .as_ref()
                                    .ok_or(FsError::Invalid)?
                                    .as_slice();
                                journal.checkpoint_buf[step * block_len..(step + 1) * block_len]
                                    .copy_from_slice(&src[..block_len]);
                            }
                            for step in 0..n1 {
                                let slot = order[p1 + step].1;
                                let src = pending.entries[slot]
                                    .frame
                                    .as_ref()
                                    .ok_or(FsError::Invalid)?
                                    .as_slice();
                                journal.checkpoint_buf
                                    [bytes0 + step * block_len..bytes0 + (step + 1) * block_len]
                                    .copy_from_slice(&src[..block_len]);
                            }
                        }
                        self.write_physical_block_pair(
                            (b0, &journal.checkpoint_buf[..bytes0]),
                            (b1, &journal.checkpoint_buf[bytes0..bytes0 + bytes1]),
                        )?;
                        idx += 2;
                    } else {
                        let (b0, p0, n0) = runs[idx];
                        let bytes0 = n0 * block_len;
                        {
                            let pending = self.pending_checkpoint.lock();
                            for step in 0..n0 {
                                let slot = order[p0 + step].1;
                                let src = pending.entries[slot]
                                    .frame
                                    .as_ref()
                                    .ok_or(FsError::Invalid)?
                                    .as_slice();
                                journal.checkpoint_buf[step * block_len..(step + 1) * block_len]
                                    .copy_from_slice(&src[..block_len]);
                            }
                        }
                        if n0 == 1 {
                            self.write_physical_block(b0, &journal.checkpoint_buf[..bytes0])?;
                        } else {
                            self.write_contiguous_physical_blocks(
                                b0,
                                &journal.checkpoint_buf[..bytes0],
                            )?;
                        }
                        idx += 1;
                    }
                }
            } else {
                for &(home, slot) in &order[..count] {
                    {
                        let pending = self.pending_checkpoint.lock();
                        let src = pending.entries[slot]
                            .frame
                            .as_ref()
                            .ok_or(FsError::Invalid)?
                            .as_slice();
                        scratch.block_mut()[..block_len].copy_from_slice(&src[..block_len]);
                    }
                    self.write_physical_block(home, scratch.block())?;
                }
            }
            self.flush_device()?;
        }

        // Homes are now durable on media (and updated in meta_cache by the
        // physical write helpers above), so clear the pending buffer before
        // durably resetting `s_start = 0`.
        {
            let mut pending = self.pending_checkpoint.lock();
            pending.clear();
            self.pending_checkpoint_count.store(0, Ordering::Release);
        }
        self.write_journal_state(journal, journal.next_sequence, 0, scratch)?;
        // Persist `s_start = 0` before any future epoch can reuse J[1..] so
        // device write reordering cannot tear an older multi-tx epoch.
        self.flush_device()?;
        journal.start = 0;
        journal.tail_logical = journal.first;
        journal.pending_txs = 0;
        Ok(())
    }

    fn checkpoint_pending_journal_locked(&self) -> Result<(), FsError> {
        if self.pending_checkpoint_count.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let _meta = self.meta_lock.lock();
        self.ensure_io_healthy()?;
        let mut guard = self.journal.lock();
        let Some(journal) = guard.as_mut() else {
            return Ok(());
        };
        if journal.pending_txs == 0 {
            return Ok(());
        }
        // Allocate admitted scratch strictly after acquiring `meta_lock` and
        // confirming work exists so waiters never hold unadmitted heap buffers.
        let mut scratch = Ext2MutationScratch::try_new_admitted(self.block_size)?;
        if let Err(error) = self.checkpoint_pending_journal(journal, &mut scratch) {
            self.io_faulted.store(true, Ordering::Release);
            return Err(error);
        }
        Ok(())
    }

    fn dec_dirty_pages_total(&self, count: usize) {
        if count == 0 {
            return;
        }
        let _ = self
            .dirty_pages_total
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_sub(count))
            });
    }

    #[inline]
    fn max_dirty_pages_limit() -> usize {
        (page_cache::runtime_page_cache_max_pages() as usize / 4)
            .clamp(MAX_DIRTY_PAGES_PER_FS, MAX_DIRTY_PAGES_PER_FS_MAX)
    }

    fn inc_dirty_pages_total(&self) -> Result<(), FsError> {
        let limit = Self::max_dirty_pages_limit();
        self.dirty_pages_total
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                if cur < limit {
                    cur.checked_add(1)
                } else {
                    None
                }
            })
            .map(|_| {
                mm::page_cache::note_external_dirty_pages();
            })
            .map_err(|_| FsError::Busy)
    }

    /// Flush all buffered dirty inodes through the ordered-data JBD2 write path.
    /// Returns `Ok(true)` if at least one JBD2 transaction completed a device
    /// flush barrier during this call.
    fn flush_all_dirty_inodes(&self) -> Result<bool, FsError> {
        let mut flushed_tx = false;
        loop {
            let mut snapshot: [Option<Arc<Ext2Inode>>; MAX_DIRTY_INODES_PER_FS] =
                [const { None }; MAX_DIRTY_INODES_PER_FS];
            let mut count = 0usize;
            let mut skipped_claimed = false;
            {
                let dirty = self.dirty_inodes.lock();
                for entry in dirty.iter().take(MAX_DIRTY_INODES_PER_FS) {
                    if entry.claiming_unlink {
                        skipped_claimed = true;
                        continue;
                    }
                    snapshot[count] = Some(entry.inode.clone());
                    count += 1;
                }
            }
            for slot in snapshot.iter_mut().take(count) {
                if let Some(inode) = slot.take() {
                    if inode.flush_dirty_to_disk_with_fs(self)? {
                        flushed_tx = true;
                    }
                }
            }
            if !skipped_claimed {
                return Ok(flushed_tx);
            }
            // An `UNLINK_FREE` claim is held exclusively under `self.meta_lock`.
            // Acquiring and releasing `meta_lock` waits deterministically for
            // the in-flight unlink to either commit (removing the entry) or roll
            // back (clearing `claiming_unlink`), so `sync()` can never succeed
            // while a rolled-back file still holds volatile buffered data.
            drop(self.meta_lock.lock());
        }
    }
}

impl Drop for Ext2Fs {
    fn drop(&mut self) {
        if !self.io_faulted.load(Ordering::Acquire) && !self.dev.is_read_only() {
            let _ = self.flush_all_dirty_inodes();
            let _ = self.checkpoint_pending_journal_locked();
        }
        crate::cache::invalidate_fs(self.fs_id);
    }
}

impl Ext2Fs {
    /// Serialize cache publication with bitmap allocation/free. Orphans remain
    /// reachable through existing handles, but cannot be loaded through a stale
    /// directory entry. The atomic flag avoids taking raw after meta_lock.
    fn load_inode(self: &Arc<Self>, ino: u32) -> Result<Arc<Ext2Inode>, FsError> {
        let _meta = self.meta_lock.lock();
        self.ensure_io_healthy()?;
        let cached = self.inode_cache.get_or_try_insert_with(ino, || {
            let raw = self.read_inode_raw(ino)?;
            if raw.links_count == 0 {
                return Err(FsError::NotFound);
            }
            self.new_inode_from_raw(ino, raw)
        })?;
        if cached.unlinked.load(Ordering::Acquire) {
            return Err(FsError::NotFound);
        }
        Ok(cached)
    }

    /// Calculate group and index for an inode number
    fn inode_group_index(&self, ino: u32) -> Option<(usize, usize)> {
        if ino == 0 || self.inodes_per_group == 0 {
            return None;
        }
        let zero_based = ino.checked_sub(1)?;
        let group = (zero_based / self.inodes_per_group) as usize;
        let index = (zero_based % self.inodes_per_group) as usize;
        Some((group, index))
    }

    /// Validate block number against filesystem bounds.
    ///
    /// # R99-4 FIX: Lock-free block validation via cached `blocks_count`
    ///
    /// The cached immutable block count avoids taking the superblock lock from
    /// data and inode I/O validation paths.
    #[inline]
    fn validate_block(&self, block: u32) -> Result<Option<u32>, FsError> {
        if block == 0 {
            Ok(None)
        } else if block >= self.blocks_count {
            Err(FsError::Invalid)
        } else {
            Ok(Some(block))
        }
    }

    /// Map a file block number to physical block number
    fn map_file_block(&self, raw: &Ext2InodeRaw, file_block: u32) -> Result<Option<u32>, FsError> {
        if (raw.flags & EXT4_EXTENTS_FL) != 0 {
            let mut scratch = Ext2MutationScratch::try_new(self.block_size)?;
            return self.map_extent_block(raw, file_block, &[], &[], &mut scratch);
        }
        // Preserve the allocation-free direct-block fast path for reads.
        if file_block < EXT2_NDIR_BLOCKS as u32 {
            return self.validate_block(raw.block[file_block as usize]);
        }
        let mut scratch = Ext2MutationScratch::try_new(self.block_size)?;
        self.map_file_block_with_scratch(raw, file_block, &mut scratch)
    }

    /// Map direct/indirect/extent blocks using a caller-owned scratch.
    /// Mutation callers allocate it once before their first persistent write.
    fn map_file_block_with_scratch(
        &self,
        raw: &Ext2InodeRaw,
        file_block: u32,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<Option<u32>, FsError> {
        if (raw.flags & EXT4_EXTENTS_FL) != 0 {
            return self.map_extent_block(raw, file_block, &[], &[], scratch);
        }
        self.map_tree_block(raw, file_block, &[], &[], scratch)
    }

    fn validate_sparse_gap_identity(
        &self,
        journal: &Ext2Journal,
        physical: u32,
    ) -> Result<u32, FsError> {
        let physical = self.validate_block(physical)?.ok_or(FsError::Invalid)?;
        if self.is_structural_metadata_block(physical)? || journal.contains_physical(physical) {
            return Err(FsError::Invalid);
        }
        Ok(physical)
    }

    fn validate_sparse_gap_block(
        &self,
        journal: &Ext2Journal,
        physical: u32,
        bitmap_scratch: &mut Ext2MutationScratch,
        loaded_bitmap_group: &mut Option<usize>,
    ) -> Result<u32, FsError> {
        let physical = self.validate_sparse_gap_identity(journal, physical)?;

        let sb = *self.superblock.read();
        let relative = physical
            .checked_sub(sb.first_data_block)
            .ok_or(FsError::Invalid)?;
        let group =
            usize::try_from(relative / sb.blocks_per_group).map_err(|_| FsError::Invalid)?;
        let bit = relative % sb.blocks_per_group;
        if *loaded_bitmap_group != Some(group) {
            let desc = self
                .group_descs
                .read()
                .get(group)
                .copied()
                .ok_or(FsError::Invalid)?;
            self.read_physical_block(desc.block_bitmap, bitmap_scratch.block_mut())?;
            *loaded_bitmap_group = Some(group);
        }
        let allocated = bitmap_scratch
            .block()
            .get((bit / 8) as usize)
            .copied()
            .ok_or(FsError::Invalid)?
            & (1u8 << (bit % 8))
            != 0;
        if !allocated {
            return Err(FsError::Invalid);
        }
        Ok(physical)
    }

    fn visit_sparse_gap_mapping_node<V: SparseGapVisitor>(
        &self,
        journal: &Ext2Journal,
        physical: u32,
        branch: Option<u16>,
        bitmap_scratch: &mut Ext2MutationScratch,
        loaded_bitmap_group: &mut Option<usize>,
        visitor: &mut V,
    ) -> Result<u32, FsError> {
        let physical =
            self.validate_sparse_gap_block(journal, physical, bitmap_scratch, loaded_bitmap_group)?;
        visitor.mapping_node(physical, branch)?;
        Ok(physical)
    }

    fn visit_sparse_gap_target<V: SparseGapVisitor>(
        &self,
        journal: &Ext2Journal,
        physical: u32,
        file_block: u32,
        gap_start: u64,
        gap_end: u64,
        bitmap_scratch: &mut Ext2MutationScratch,
        loaded_bitmap_group: &mut Option<usize>,
        visitor: &mut V,
    ) -> Result<(), FsError> {
        let physical =
            self.validate_sparse_gap_block(journal, physical, bitmap_scratch, loaded_bitmap_group)?;
        visitor.data_target(
            file_block,
            self.sparse_gap_target(physical, file_block, gap_start, gap_end)?,
        )
    }

    fn sparse_gap_target(
        &self,
        physical: u32,
        file_block: u32,
        gap_start: u64,
        gap_end: u64,
    ) -> Result<SparseGapTarget, FsError> {
        let block_start = (file_block as u64)
            .checked_mul(self.block_size as u64)
            .ok_or(FsError::Invalid)?;
        let block_end = block_start
            .checked_add(self.block_size as u64)
            .ok_or(FsError::Invalid)?;
        let covered_start = gap_start.max(block_start);
        let covered_end = gap_end.min(block_end);
        if covered_start >= covered_end {
            return Err(FsError::Invalid);
        }
        let start = u32::try_from(covered_start - block_start).map_err(|_| FsError::Invalid)?;
        let end = u32::try_from(covered_end - block_start).map_err(|_| FsError::Invalid)?;
        if end > self.block_size {
            return Err(FsError::Invalid);
        }
        Ok(SparseGapTarget {
            physical,
            start,
            end,
        })
    }

    /// Walk every present sparse-gap mapping and data target without retaining
    /// logical holes.  The caller supplies either the allocation-free counting
    /// visitor or the exact-capacity collection visitor.
    fn walk_sparse_gap<V: SparseGapVisitor>(
        &self,
        raw: &Ext2InodeRaw,
        gap_start: u64,
        gap_end: u64,
        journal: &Ext2Journal,
        mapping: &mut Ext2MutationScratch,
        scratch: &mut SparseGapTraversalScratch,
        visitor: &mut V,
    ) -> Result<(), FsError> {
        if gap_start >= gap_end {
            return Ok(());
        }
        self.check_tree_size(raw, gap_end)?;
        let mut cursor = TreeCursor::new(
            gap_start / u64::from(self.block_size),
            (gap_end - 1) / u64::from(self.block_size) + 1,
            false,
        );
        let mut loaded = None;
        while let Some((edge, exiting)) = cursor.next(self, raw, mapping)? {
            if exiting {
                continue;
            }
            if edge.level != 0 {
                self.visit_sparse_gap_mapping_node(
                    journal,
                    edge.physical,
                    edge.parent.map(|(_, index)| index as u16),
                    &mut scratch.bitmap,
                    &mut loaded,
                    visitor,
                )?;
            } else {
                self.visit_sparse_gap_target(
                    journal,
                    edge.physical,
                    edge.logical,
                    gap_start,
                    gap_end,
                    &mut scratch.bitmap,
                    &mut loaded,
                    visitor,
                )?;
            }
        }
        Ok(())
    }

    /// Re-walk the fully validated tree into exact-capacity compact plans.
    /// The first pass already proved allocation-bit ownership while the inode,
    /// filesystem metadata, and journal locks were held.  This pass rechecks
    /// pointer geometry plus structural/journal identity and requires exact
    /// count agreement, but deliberately does not retain a second 64 KiB
    /// bitmap scratch alongside the 65,536-entry target plan.
    fn collect_sparse_gap(
        &self,
        raw: &Ext2InodeRaw,
        gap_start: u64,
        gap_end: u64,
        journal: &Ext2Journal,
        mapping: &mut Ext2MutationScratch,
        collector: &mut SparseGapCollectVisitor<'_>,
    ) -> Result<(), FsError> {
        if gap_start >= gap_end {
            return Ok(());
        }
        self.check_tree_size(raw, gap_end)?;
        let mut cursor = TreeCursor::new(
            gap_start / u64::from(self.block_size),
            (gap_end - 1) / u64::from(self.block_size) + 1,
            false,
        );
        while let Some((edge, exiting)) = cursor.next(self, raw, mapping)? {
            if exiting {
                continue;
            }
            let physical = self.validate_sparse_gap_identity(journal, edge.physical)?;
            if edge.level != 0 {
                collector.mapping_node(physical, edge.parent.map(|(_, index)| index as u16))?;
            } else {
                collector.data_target(
                    edge.logical,
                    self.sparse_gap_target(physical, edge.logical, gap_start, gap_end)?,
                )?;
            }
        }
        Ok(())
    }

    fn preflight_sparse_gap(
        &self,
        raw: &Ext2InodeRaw,
        gap_start: u64,
        gap_end: u64,
        journal: &Ext2Journal,
        mapping_scratch: &mut Ext2MutationScratch,
    ) -> Result<SparseGapPlan, FsError> {
        if gap_start >= gap_end {
            let reservation =
                mm::try_reserve_heap(HeapClass::FilesystemIo, 0).map_err(|_| FsError::NoMem)?;
            return Ok(SparseGapPlan {
                targets: Vec::new(),
                boundaries: [None, None],
                _reservation: reservation,
            });
        }
        if (raw.flags & EXT4_EXTENTS_FL) != 0 {
            // Seek directly across written extents covering `[gap_start, gap_end)`
            // in O(depth + written extents) time so huge sparse holes never scan
            // block-by-block under `meta_lock` + `journal.lock()`.
            let bs = u64::from(self.block_size);
            let start_blk = gap_start / bs;
            let end_blk = gap_end.div_ceil(bs);
            let mut targets = Vec::new();
            let mut boundaries: [Option<SparseGapTarget>; 2] = [None, None];
            let mut cur_blk = start_blk;
            while cur_blk < end_blk {
                let Ok(cur_u32) = u32::try_from(cur_blk) else {
                    break;
                };
                let Some((ext_logical, ext_phys, ext_len)) =
                    self.next_written_extent_from(raw, cur_u32, mapping_scratch)?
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
                for blk in first..last {
                    let offset_in_ext = (blk - ext_start) as u32;
                    let p = ext_phys
                        .checked_add(offset_in_ext)
                        .ok_or(FsError::Invalid)?;
                    let physical = self.validate_sparse_gap_identity(journal, p)?;
                    let target =
                        self.sparse_gap_target(physical, blk as u32, gap_start, gap_end)?;
                    if targets.len() >= MAX_SPARSE_GAP_DATA_BLOCKS {
                        return Err(FsError::NoSpace);
                    }
                    targets.try_reserve(1).map_err(|_| FsError::NoMem)?;
                    targets.push(target.physical);
                    if target.start != 0 || target.end != self.block_size {
                        if boundaries[0].is_none() {
                            boundaries[0] = Some(target);
                        } else if boundaries[1].is_none() {
                            boundaries[1] = Some(target);
                        }
                    }
                }
                cur_blk = last;
            }
            let bytes = targets
                .len()
                .checked_mul(size_of::<u32>())
                .ok_or(FsError::NoMem)?;
            let reservation =
                mm::try_reserve_heap(HeapClass::FilesystemIo, bytes).map_err(|_| FsError::NoMem)?;
            return Ok(SparseGapPlan {
                targets,
                boundaries,
                _reservation: reservation,
            });
        }

        let mut traversal = SparseGapTraversalScratch::try_new(self.block_size)?;
        let mut counter = SparseGapCountVisitor {
            counts: SparseGapCounts::default(),
            block_size: self.block_size,
            transcript: SparseGapTranscript::new(self.block_size, gap_start, gap_end),
        };
        self.walk_sparse_gap(
            raw,
            gap_start,
            gap_end,
            journal,
            mapping_scratch,
            &mut traversal,
            &mut counter,
        )?;
        let counts = counter.counts;
        let expected_transcript = counter.transcript.finish();
        // The full allocation-bitmap validation is complete.  Its bitmap and
        // branch scratch must be deallocated before the exact retained plan is
        // admitted, so the two bounded phases never stack their maxima.
        drop(traversal);
        let estimated = sparse_gap_plan_charge_bytes(counts)?;
        // Reservation precedes all allocations.  Local reverse-drop order and
        // the returned plan's field order release backing before accounting.
        let mut reservation =
            mm::try_reserve_heap(HeapClass::FilesystemIo, estimated).map_err(|_| FsError::NoMem)?;
        let mut targets = Vec::new();
        targets
            .try_reserve_exact(counts.data_targets)
            .map_err(|_| FsError::NoMem)?;
        let mut mapping_nodes = Vec::new();
        mapping_nodes
            .try_reserve_exact(counts.mapping_nodes)
            .map_err(|_| FsError::NoMem)?;
        let mut branch_indices = Vec::new();
        branch_indices
            .try_reserve_exact(counts.branch_nodes)
            .map_err(|_| FsError::NoMem)?;
        let actual = sparse_gap_backing_charge_bytes(
            mapping_nodes.capacity(),
            targets.capacity(),
            branch_indices.capacity(),
        )?;
        reservation.resize(actual).map_err(|_| FsError::NoMem)?;

        let mut boundaries = [None, None];
        let collected_transcript = {
            let mut collector = SparseGapCollectVisitor {
                mapping_nodes: &mut mapping_nodes,
                branch_indices: &mut branch_indices,
                targets: &mut targets,
                boundaries: &mut boundaries,
                block_size: self.block_size,
                expected: counts,
                transcript: SparseGapTranscript::new(self.block_size, gap_start, gap_end),
            };
            self.collect_sparse_gap(
                raw,
                gap_start,
                gap_end,
                journal,
                mapping_scratch,
                &mut collector,
            )?;
            collector.transcript.finish()
        };
        if mapping_nodes.len() != counts.mapping_nodes
            || branch_indices.len() != counts.branch_nodes
            || targets.len() != counts.data_targets
            || boundaries.iter().flatten().count() != counts.boundary_targets
            || collected_transcript != expected_transcript
        {
            return Err(FsError::Invalid);
        }

        // Revalidate the transcript-matched collected set against allocation
        // bitmaps before sorting or persistence.  The caller's mapping scratch
        // is no longer needed for pointer traversal, so this closes both
        // pointer-graph and allocation-bit TOCTOU without another allocation or
        // a higher heap peak.
        let mut loaded_bitmap_group = None;
        for &physical in mapping_nodes.iter().chain(targets.iter()) {
            self.validate_sparse_gap_block(
                journal,
                physical,
                mapping_scratch,
                &mut loaded_bitmap_group,
            )?;
        }

        mapping_nodes.sort_unstable();
        if mapping_nodes.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(FsError::Invalid);
        }
        targets.sort_unstable();
        if targets.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(FsError::Invalid);
        }
        let mut node_index = 0usize;
        let mut target_index = 0usize;
        while node_index < mapping_nodes.len() && target_index < targets.len() {
            match mapping_nodes[node_index].cmp(&targets[target_index]) {
                cmp::Ordering::Less => node_index += 1,
                cmp::Ordering::Greater => target_index += 1,
                cmp::Ordering::Equal => return Err(FsError::Invalid),
            }
        }
        for boundary in boundaries.iter().flatten() {
            if boundary.start >= boundary.end
                || boundary.end > self.block_size
                || targets.binary_search(&boundary.physical).is_err()
            {
                return Err(FsError::Invalid);
            }
        }
        drop(mapping_nodes);
        drop(branch_indices);
        let target_charge =
            mm::vec_charge_bytes::<u32>(targets.capacity()).map_err(|_| FsError::NoMem)?;
        reservation
            .resize(target_charge)
            .map_err(|_| FsError::NoMem)?;
        Ok(SparseGapPlan {
            targets,
            boundaries,
            _reservation: reservation,
        })
    }

    fn zero_sparse_gap(
        &self,
        plan: &SparseGapPlan,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        for &physical in &plan.targets {
            let (start, end) =
                sparse_gap_target_bounds(&plan.boundaries, physical, self.block_size);
            debug_assert!(start < end && end <= self.block_size as usize);
            if start != 0 || end != self.block_size as usize {
                self.read_block(physical, scratch.block_mut())?;
            } else {
                scratch.block_mut().fill(0);
            }
            scratch.block_mut()[start..end].fill(0);
            self.write_block(physical, scratch.block())?;
        }
        if !plan.targets.is_empty() {
            self.flush_device()?;
        }
        Ok(())
    }
}

impl Ext2Fs {
    // Do not reserve the regular-create plan frame while mkdir initializes a
    // child through write_mutation_inner and the device/interrupt stack.
    #[inline(never)]
    fn create_regular(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        mode: FileMode,
        context: &crate::topology::MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        self.ensure_io_healthy()?;
        if !mode.is_file() {
            // Directory and symlink initialization use the namespace builder.
            return Err(FsError::NotSupported);
        }
        namespace::valid_name(name)?;
        let parent_ext2 = parent
            .as_any()
            .downcast_ref::<Ext2Inode>()
            .ok_or(FsError::Invalid)?;
        if !parent_ext2.is_dir_inner() {
            return Err(FsError::NotDir);
        }
        let fs = parent_ext2.fs.upgrade().ok_or(FsError::Invalid)?;
        if parent_ext2.fs_id != self.fs_id {
            return Err(FsError::Invalid);
        }
        if fs.dev.is_read_only() {
            return Err(FsError::ReadOnly);
        }
        let parent_ino = parent_ext2.ino;
        let on_disk_mode = EXT2_S_IFREG as u32 | (mode.perm as u32 & 0o7777);
        let mut scratch = Ext2MutationScratch::try_new_admitted(fs.block_size)?;
        let block_size_us = fs.block_size as usize;

        // Lock order mirrors write_mutation: parent.write_lock -> parent.raw
        // -> fs.meta_lock -> ensure_io_healthy -> read-only checks -> fs.journal.
        let _parent_guard = parent_ext2.write_lock.lock();
        let mut raw_guard = parent_ext2.raw.write();
        let _meta = fs.meta_lock.lock();
        fs.ensure_io_healthy()?;
        let committed_parent = *raw_guard;
        if committed_parent.links_count == 0 {
            return Err(FsError::NotFound);
        }
        fs.check_directory_shape(&committed_parent)?;
        if committed_parent.flags & EXT2_IMMUTABLE_FL != 0 {
            return Err(FsError::PermDenied);
        }
        if committed_parent.flags & (EXT2_INDEX_FL | EXT2_UNSUPPORTED_WRITE_LAYOUT_FL) != 0 {
            return Err(FsError::NotSupported);
        }
        let journal_inum = fs.superblock.read().journal_inum;
        let mut journal_guard = fs.journal.lock();
        let journal = journal_guard.as_mut().ok_or(FsError::ReadOnly)?;
        if parent_ino == journal_inum {
            return Err(FsError::PermDenied);
        }

        // Dirent space: resolve the parent's last directory data block and carve
        // the new entry from the last dirent's rec_len tail (Case A).
        let dir_size = committed_parent.size_lo as u64;
        if dir_size == 0 {
            return Err(FsError::NotSupported);
        }
        let block_size = fs.block_size as u64;
        let last_block_idx =
            u32::try_from(dir_size.checked_sub(1).ok_or(FsError::Invalid)? / block_size)
                .map_err(|_| FsError::Invalid)?;
        // The dir-data home is re-derived at recovery time as the parent inode's
        // highest non-zero DIRECT block pointer (the block array is unchanged in
        // Case A).  An indirect-mapped last block (last_block_idx >=
        // EXT2_NDIR_BLOCKS) would commit a home recovery cannot re-derive, so a
        // crash after the commit would make the filesystem unmountable.  Reject
        // indirect last blocks here; create() falls back to namespace insertion
        // and directory growth with an authenticated mapped directory home.
        if last_block_idx >= EXT2_NDIR_BLOCKS as u32 {
            return Err(FsError::NoSpace);
        }
        // The legacy recovery grammar requires this name to be absent across
        // the entire parent. For single-block directories (`last_block_idx == 0`
        // and `dir_size == block_size`), verify name absence and locate the
        // tail entry in one block read; multi-block directories validate all
        // blocks via `require_absent_name`.
        let single_block_dir = last_block_idx == 0 && dir_size == block_size;
        if !single_block_dir {
            fs.require_absent_name(&committed_parent, name, &mut scratch)?;
        }
        let dir_block_home = match fs.map_file_block_with_scratch(
            &committed_parent,
            last_block_idx,
            &mut scratch,
        )? {
            Some(phys) => phys,
            None => return Err(FsError::NotSupported),
        };
        let sb_inodes_count = fs.superblock.read().inodes_count;
        if single_block_dir && fs.is_structural_metadata_block(dir_block_home)? {
            return Err(FsError::Invalid);
        }
        fs.read_block(dir_block_home, scratch.block_mut())?;
        let dir_block = scratch.block();
        let head_size = size_of::<Ext2DirEntryHead>();
        let mut off = 0usize;
        let mut last_off = 0usize;
        let mut last_rec_len = 0u16;
        let mut last_name_len = 0u8;
        let mut found_existing = false;
        while off
            .checked_add(head_size)
            .map_or(false, |end| end <= block_size_us)
        {
            let head: Ext2DirEntryHead =
                unsafe { core::ptr::read_unaligned(dir_block[off..].as_ptr() as *const _) };
            let rec_len = usize::from(head.rec_len);
            // ext2 requires rec_len to be 4-aligned; reject a corrupt block up
            // front so the carved entry stays 4-aligned.
            let Some(entry_end) = off.checked_add(rec_len) else {
                return Err(FsError::Invalid);
            };
            let Some(name_end) = off.checked_add(head_size + usize::from(head.name_len)) else {
                return Err(FsError::Invalid);
            };
            if rec_len < head_size
                || rec_len % 4 != 0
                || entry_end > block_size_us
                || name_end > entry_end
                || (single_block_dir && head.inode > sb_inodes_count)
            {
                return Err(FsError::Invalid);
            }
            if single_block_dir
                && head.inode != 0
                && &dir_block[off + head_size..name_end] == name.as_bytes()
            {
                // Continue validating the full directory block so duplicate
                // matching entries or trailing corruption still report
                // `FsError::Invalid` (matching `walk_namespace_directory`).
                if found_existing {
                    return Err(FsError::Invalid);
                }
                found_existing = true;
            }
            last_off = off;
            last_rec_len = head.rec_len;
            last_name_len = head.name_len;
            off = entry_end;
        }
        if single_block_dir {
            if off != block_size_us {
                return Err(FsError::Invalid);
            }
            if found_existing {
                return Err(FsError::Exists);
            }
        }
        // The last entry must extend to the end of the block (Carve Case A).
        if last_off
            .checked_add(usize::from(last_rec_len))
            .map_or(true, |end| end != block_size_us)
        {
            return Err(FsError::NotSupported);
        }
        let last_minimal = (8usize + usize::from(last_name_len) + 3) & !3;
        if last_minimal > usize::from(last_rec_len) {
            return Err(FsError::Invalid);
        }
        let new_rec_len = usize::from(last_rec_len) - last_minimal;
        let new_entry_min = (8usize + name.len() + 3) & !3;
        if new_rec_len < new_entry_min {
            // Full direct directory: retry through growable namespace insertion.
            return Err(FsError::NoSpace);
        }
        let dir_new_off = last_off.checked_add(last_minimal).ok_or(FsError::Invalid)?;
        let dir_old_rec_len = last_rec_len;
        let dir_minimal_rec_len = u16::try_from(last_minimal).map_err(|_| FsError::Invalid)?;
        let dir_new_rec_len = u16::try_from(new_rec_len).map_err(|_| FsError::Invalid)?;
        // Clean-tail gate: the carved region must be all zero in the pre-image so
        // the recovery preimage reversal is exact.
        let carve_end = dir_new_off
            .checked_add(new_rec_len)
            .ok_or(FsError::Invalid)?;
        if dir_block[dir_new_off..carve_end].iter().any(|&b| b != 0) {
            return Err(FsError::NoSpace);
        }

        // Allocate an inode in the parent's group (single-group scope).
        let new_group = fs.inode_group_index(parent_ino).ok_or(FsError::Invalid)?.0;
        let (bitmap_block, old_group_desc) = {
            let descs = fs.group_descs.read();
            let desc = descs.get(new_group).copied().ok_or(FsError::Invalid)?;
            (desc.inode_bitmap, desc)
        };
        if bitmap_block == 0 || bitmap_block >= fs.blocks_count {
            return Err(FsError::Invalid);
        }
        let first_ino = fs.superblock.read().first_ino;
        fs.read_block(bitmap_block, scratch.block_mut())?;
        let bitmap = scratch.block();
        let mut new_ino = 0u32;
        let mut new_index = 0usize;
        for i in 0..fs.inodes_per_group as usize {
            let ino = (new_group as u32)
                .checked_mul(fs.inodes_per_group)
                .and_then(|base| base.checked_add(i as u32 + 1))
                .ok_or(FsError::Invalid)?;
            if ino > sb_inodes_count {
                break;
            }
            if ino < first_ino || ino == journal_inum {
                continue;
            }
            if bitmap[i / 8] & (1u8 << (i % 8)) == 0 {
                new_ino = ino;
                new_index = i;
                break;
            }
        }
        if new_ino == 0 {
            return Err(FsError::NoSpace);
        }
        if new_ino == journal_inum {
            return Err(FsError::PermDenied);
        }
        let bitmap_byte = new_index / 8;
        let bitmap_mask = 1u8 << (new_index % 8);
        // bitmap_free_count cross-check (defense against a corrupt descriptor).
        if old_group_desc.free_inodes_count as u32
            != Ext2Fs::bitmap_free_count(bitmap, fs.inodes_per_group)?
        {
            return Err(FsError::Invalid);
        }

        // New inode target + all-zero-slot gate (reversal assumes a clean slot).
        let new_inode_target = fs.inode_write_target(new_ino)?;
        let slot_end = new_inode_target
            .start
            .checked_add(fs.inode_size as usize)
            .ok_or(FsError::Invalid)?;
        fs.read_block(new_inode_target.block, scratch.block_mut())?;
        if scratch.block()[new_inode_target.start..slot_end]
            .iter()
            .any(|&b| b != 0)
        {
            // Deleted Ext2 inodes can retain their old bytes. The namespace
            // transaction records that preimage; the legacy create cannot.
            return Err(FsError::NoSpace);
        }
        let now = TimeSpec::now();
        let mut new_inode_raw = Ext2InodeRaw::default();
        new_inode_raw.mode = on_disk_mode as u16;
        let creator_os = fs.superblock.read().creator_os;
        let gid = if committed_parent.mode & 0o2000 != 0 {
            committed_parent.owner_ids(creator_os).1
        } else {
            context.gid
        };
        new_inode_raw.set_owner_ids(creator_os, context.uid, gid)?;
        new_inode_raw.links_count = 1;
        new_inode_raw.atime = now.sec as u32;
        new_inode_raw.ctime = now.sec as u32;
        new_inode_raw.mtime = now.sec as u32;

        // Parent transition: mtime/ctime bump; size/blocks unchanged (Case A).
        let mut new_parent_inode = committed_parent;
        new_parent_inode.mtime = now.sec as u32;
        new_parent_inode.ctime = now.sec as u32;

        // Free-count transitions (checked_sub, no u16/u32 wrap).
        let new_group_desc = Ext2GroupDesc {
            free_inodes_count: old_group_desc
                .free_inodes_count
                .checked_sub(1)
                .ok_or(FsError::Invalid)?,
            ..old_group_desc
        };
        let (old_superblock, new_superblock) = {
            let sb = *fs.superblock.read();
            let new_sb = Ext2Superblock {
                free_inodes_count: sb
                    .free_inodes_count
                    .checked_sub(1)
                    .ok_or(FsError::Invalid)?,
                ..sb
            };
            (sb, new_sb)
        };

        let parent_inode_target = fs.inode_write_target(parent_ino)?;
        let group_desc_target = fs.group_desc_write_target(new_group)?;
        let super_home = fs.superblock_home_target().0;
        let coalesced = new_inode_target.block == parent_inode_target.block;
        let home_count = if coalesced { 5 } else { 6 };

        // Distinct-home invariant + no journal-owned home + dir-data not structural.
        let home_of = |role: FileCreateHomeRole| -> u32 {
            match role {
                FileCreateHomeRole::Bitmap => bitmap_block,
                FileCreateHomeRole::GroupDesc => group_desc_target.block,
                FileCreateHomeRole::Superblock => super_home,
                FileCreateHomeRole::NewInode | FileCreateHomeRole::CoalescedInode => {
                    new_inode_target.block
                }
                FileCreateHomeRole::ParentInode => parent_inode_target.block,
                FileCreateHomeRole::DirData => dir_block_home,
            }
        };
        for a in 0..home_count {
            let ra = file_create_role(coalesced, a).ok_or(FsError::Invalid)?;
            let ha = home_of(ra);
            for b in (a + 1)..home_count {
                let rb = file_create_role(coalesced, b).ok_or(FsError::Invalid)?;
                if ha == home_of(rb) {
                    return Err(FsError::NotSupported);
                }
            }
            if journal.contains_physical(ha) {
                return Err(FsError::Invalid);
            }
        }
        if fs.is_structural_metadata_block(dir_block_home)? {
            return Err(FsError::NotSupported);
        }

        // Journal capacity check (fail-closed NotSupported, never poison).
        let transaction_blocks = u32::try_from(home_count)
            .ok()
            .and_then(|c| c.checked_add(2))
            .ok_or(FsError::Invalid)?;
        if journal
            .first
            .checked_add(transaction_blocks)
            .map_or(true, |end| end > journal.max_len)
        {
            return Err(FsError::NotSupported);
        }

        // Build the plan and commit atomically.
        let mut dir_name = [0u8; 255];
        dir_name[..name.len()].copy_from_slice(name.as_bytes());
        let new_inode_raw_for_publish = new_inode_raw;
        let plan = FileCreatePlan {
            new_ino,
            parent_ino,
            group: new_group,
            bitmap_block,
            bitmap_byte,
            bitmap_mask,
            group_desc_target,
            old_group_desc,
            new_group_desc,
            old_superblock,
            new_superblock,
            new_inode_target,
            new_inode_raw,
            parent_inode_target,
            old_parent_inode: committed_parent,
            new_parent_inode,
            coalesced,
            dir_block: dir_block_home,
            dir_last_off: last_off,
            dir_old_rec_len,
            dir_minimal_rec_len,
            dir_new_off,
            dir_new_rec_len,
            dir_name_len: name.len() as u8,
            dir_name,
        };
        let transaction_failure = match fs.commit_metadata_transaction(
            journal,
            JournalMetadataPlan::FileCreate(&plan),
            &mut scratch,
        ) {
            Ok(()) => None,
            Err(failure) if failure.committed => Some(failure),
            Err(failure) => {
                if failure.poison {
                    fs.io_faulted.store(true, Ordering::Release);
                }
                return Err(failure.error);
            }
        };

        // Publish the in-memory state recovery will reconstruct.
        *fs.superblock.write() = new_superblock;
        fs.group_descs.write()[new_group] = new_group_desc;
        *raw_guard = new_parent_inode;
        let new_inode = fs.inode_cache.get_or_try_insert_with(new_ino, || {
            fs.new_inode_from_raw(new_ino, new_inode_raw_for_publish)
        })?;
        if let Some(failure) = transaction_failure {
            if failure.poison {
                fs.io_faulted.store(true, Ordering::Release);
            }
            return Err(failure.error);
        }
        Ok(new_inode as Arc<dyn Inode>)
    }
}

impl FileSystem for Ext2Fs {
    fn is_loop_backed(&self) -> bool {
        self.dev.dev_major() == block::LOOP_DEV_MAJOR
            || self.dev.dev_major() == block::BLOCK_EXT_MAJOR
                && self
                    .dev
                    .parent_name()
                    .is_some_and(|p| p.starts_with("loop"))
    }

    /// `Ok` means the mount is healthy, every buffered dirty write has
    /// been persisted via ordered-data JBD2 transactions, and a device barrier
    /// that the device can stand behind completed after this call began.
    fn sync(&self) -> Result<(), FsError> {
        self.ensure_io_healthy()?;
        if self.dev.is_read_only() {
            return Ok(());
        }
        if self.dev.durability() == block::DurabilityGuarantee::Unsupported {
            return Err(FsError::Io);
        }
        let flushed_tx = self.flush_all_dirty_inodes()?;
        let owner = self.self_ref.lock().as_ref().and_then(Weak::upgrade);
        if let Some(owner) = owner {
            owner.reap_orphans()?;
        }
        // Burst-aware checkpointing on explicit `fsync()`/`sync()`:
        // - Isolated syncs (first sync after mount/recovery or >100 ms idle)
        //   checkpoint any pending delayed epoch cleanly to `s_start == 0`.
        // - Sustained sync bursts (<=100 ms inter-sync spacing) keep the epoch
        //   active in the JBD2 ring (every committed transaction is already
        //   100% durable after its commit Flush #2) until the ring rolls over
        //   or `shutdown_sync()` / an isolated sync checkpoints the batch.
        const SYNC_BURST_WINDOW_MS: u64 = 100;
        let now_ms = kernel_core::current_timestamp_ms();
        let prev_ms = self.last_sync_ms.swap(now_ms, Ordering::AcqRel);
        let in_sync_burst =
            prev_ms != 0 && now_ms != 0 && now_ms.saturating_sub(prev_ms) <= SYNC_BURST_WINDOW_MS;
        let checkpointed =
            if !in_sync_burst && self.pending_checkpoint_count.load(Ordering::Acquire) != 0 {
                self.checkpoint_pending_journal_locked()?;
                true
            } else {
                false
            };
        // If `flush_all_dirty_inodes()` or `checkpoint_pending_journal_locked()`
        // already completed a device flush barrier after this `sync()` entered,
        // all written data and metadata are already stable on media. Otherwise
        // issue a standalone ST-K4 barrier.
        if !flushed_tx && !checkpointed {
            self.flush_with_retry()?;
        }
        // A concurrent writer may have poisoned the mount during the barrier.
        self.ensure_io_healthy()
    }

    fn shutdown_sync(&self) -> Result<(), FsError> {
        self.sync()?;
        self.checkpoint_pending_journal_locked()?;
        self.ensure_io_healthy()
    }

    fn writeback_dirty(&self, target_pages: usize, nonblocking: bool) -> usize {
        if target_pages == 0
            || self.io_faulted.load(Ordering::Acquire)
            || self.dev.is_read_only()
            || self.dirty_pages_total.load(Ordering::Acquire) == 0
        {
            return 0;
        }
        let mut snapshot: [Option<Arc<Ext2Inode>>; MAX_DIRTY_INODES_PER_FS] =
            [const { None }; MAX_DIRTY_INODES_PER_FS];
        let mut count = 0usize;
        {
            let dirty_guard = if nonblocking {
                let Some(g) = self.dirty_inodes.try_lock() else {
                    mm::page_cache::note_external_dirty_pages();
                    return 0;
                };
                g
            } else {
                self.dirty_inodes.lock()
            };
            for entry in dirty_guard.iter().take(MAX_DIRTY_INODES_PER_FS) {
                if entry.claiming_unlink {
                    continue;
                }
                snapshot[count] = Some(entry.inode.clone());
                count += 1;
            }
        }

        let mut flushed_pages = 0usize;
        for slot in snapshot.iter_mut().take(count) {
            if flushed_pages >= target_pages {
                break;
            }
            let Some(inode) = slot.take() else {
                continue;
            };
            let Some(_write_guard) = inode.write_lock.try_lock() else {
                continue;
            };
            if nonblocking {
                // Probe inner locks non-blockingly as defense-in-depth (background
                // writeback already runs strictly from top-level IF=1 context with
                // zero locks held).
                if inode.raw.try_write().is_none()
                    || self.meta_lock.try_lock().is_none()
                    || self.journal.try_lock().is_none()
                    || self.meta_cache.try_lock().is_none()
                {
                    continue;
                }
            }
            let before = self.dirty_pages_total.load(Ordering::Acquire);
            if before == 0 {
                break;
            }
            if let Ok(true) = inode.flush_dirty_holding_write_lock(self) {
                let after = self.dirty_pages_total.load(Ordering::Acquire);
                let delta = before.saturating_sub(after).max(1);
                flushed_pages = flushed_pages.saturating_add(delta);
            }
        }
        // Re-arm the external dirty hint if any dirty pages remain buffered
        // (e.g., skipped due to lock contention or exceeding `target_pages`).
        if self.dirty_pages_total.load(Ordering::Acquire) > 0 {
            mm::page_cache::note_external_dirty_pages();
        }
        flushed_pages
    }

    fn check_io_health(&self) -> Result<(), FsError> {
        self.ensure_io_healthy()
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        if self.superblock.read().has_extents() {
            "ext4"
        } else {
            "ext2"
        }
    }

    fn vfs_cache_mode(&self) -> crate::traits::VfsCacheMode {
        crate::traits::VfsCacheMode::StrongInode
    }

    fn is_cache_healthy(&self) -> bool {
        !self.io_faulted.load(Ordering::Acquire)
    }

    fn is_inherently_readonly(&self) -> bool {
        self.dev.is_read_only()
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        self.root.read().as_ref().unwrap().clone()
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        self.ensure_io_healthy()?;
        // Downcast to Ext2Inode
        let parent = parent
            .as_any()
            .downcast_ref::<Ext2Inode>()
            .ok_or(FsError::Invalid)?;

        if !parent.is_dir_inner() {
            return Err(FsError::NotDir);
        }

        // Search directory entries
        parent.dir_lookup(name)
    }

    fn unlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        expected_ino: u64,
        must_be_dir: Option<bool>,
        _context: &crate::topology::MutationContext<'_>,
    ) -> Result<(), FsError> {
        self.unlink_namespace(parent, name, expected_ino, must_be_dir)
    }

    fn symlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        target: &str,
        context: &crate::topology::MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        self.create_namespace(
            parent,
            name,
            FileMode::symlink(0o777),
            Some(target),
            context,
        )
    }

    /// Create through the legacy single-transaction path when the parent tail
    /// and free inode slot are clean. Otherwise use orphan allocation and name
    /// publication, including reused inodes, other groups and directory growth.
    /// Recovery either publishes the complete name or reclaims the orphan;
    /// a failed create may leave valid extra directory capacity.
    fn create(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        mode: FileMode,
        context: &crate::topology::MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        if mode.is_dir() || self.superblock.read().has_extents() {
            return self.create_namespace(parent, name, mode, None, context);
        }
        match self.create_regular(parent, name, mode, context) {
            Err(FsError::NoSpace) => self.create_namespace(parent, name, mode, None, context),
            result => result,
        }
    }

    /// Transactional same-directory rename for a regular file (POSIX `rename(2)`
    /// and `renameat2(RENAME_NOREPLACE)`).
    ///
    /// When `!noreplace` and `expected_dest_ino == Some(dest_ino)`:
    /// - If `dest_ino == expected_src_ino`: validates both names resolve to that
    ///   inode and returns `Ok(())` (POSIX same-inode no-op).
    /// - Otherwise: flushes buffered source writes and commits a single atomic
    ///   JBD2 `RENAME_OVERWRITE` (`kind 22`) transaction via
    ///   `rename_overwrite_namespace` that rewrites the destination dirent's
    ///   inode to `source_ino`, removes `old_name`'s dirent, and decrements
    ///   `dest_ino.links_count` (chaining onto `sb.last_orphan` if it reaches 0).
    ///
    /// Scope: same-directory, regular-file source/dest. Cross-directory rename,
    /// directory rename, and an absent-dest rename whose new name does not fit
    /// in the source entry's `rec_len` return `NotSupported`.
    #[allow(clippy::too_many_arguments)]
    fn rename(
        &self,
        old_parent: &Arc<dyn Inode>,
        old_name: &str,
        new_parent: &Arc<dyn Inode>,
        new_name: &str,
        noreplace: bool,
        expected_src_ino: u64,
        expected_dest_ino: Option<u64>,
        _context: &crate::topology::MutationContext<'_>,
    ) -> Result<(), FsError> {
        self.ensure_io_healthy()?;
        // Name validation for both ends (including rejecting "." and "..").
        namespace::valid_name(old_name)?;
        namespace::valid_name(new_name)?;
        let old_parent_ext2 = old_parent
            .as_any()
            .downcast_ref::<Ext2Inode>()
            .ok_or(FsError::Invalid)?;
        let new_parent_ext2 = new_parent
            .as_any()
            .downcast_ref::<Ext2Inode>()
            .ok_or(FsError::Invalid)?;
        if !old_parent_ext2.is_dir_inner() || !new_parent_ext2.is_dir_inner() {
            return Err(FsError::NotDir);
        }
        // Same-directory only (cross-directory rename is out of scope).
        if old_parent_ext2.ino != new_parent_ext2.ino
            || old_parent_ext2.fs_id != new_parent_ext2.fs_id
            || old_parent_ext2.fs_id != self.fs_id
        {
            return Err(FsError::NotSupported);
        }
        if noreplace && expected_dest_ino.is_some() {
            return Err(FsError::Exists);
        }
        let fs = old_parent_ext2.fs.upgrade().ok_or(FsError::Invalid)?;
        if fs.dev.is_read_only() {
            return Err(FsError::ReadOnly);
        }
        let source_ino = u32::try_from(expected_src_ino).map_err(|_| FsError::Invalid)?;
        if source_ino == old_parent_ext2.ino {
            return Err(FsError::NotSupported);
        }
        let src_inode = fs.load_inode(source_ino)?;
        // Ext4 `auto_da_alloc` crash-safety contract: serialize with and flush
        // any buffered dirty writes on the renamed source file BEFORE committing
        // any unlink/rename transaction so `open(tmp) -> write -> close -> rename`
        // never exposes a zero-length or partially written target on crash.
        if src_inode.is_file_inner() {
            let _ = src_inode.flush_dirty_to_disk_with_fs(&fs)?;
        }
        let parent_ino = old_parent_ext2.ino;
        let mut scratch = Ext2MutationScratch::try_new_admitted(fs.block_size)?;
        let block_size_us = fs.block_size as usize;

        // Handle POSIX `!noreplace` when an existing destination entry was
        // resolved by VFS: same-inode no-op or journaled regular-file overwrite.
        if let Some(dest_ino_u64) = expected_dest_ino {
            let dest_ino = u32::try_from(dest_ino_u64).map_err(|_| FsError::Invalid)?;
            if dest_ino == source_ino {
                // POSIX: renaming a file onto itself (or another link to the
                // exact same inode) is a successful no-op after verifying both
                // directory entries still resolve to `source_ino`.
                let _parent_guard = old_parent_ext2.write_lock.lock();
                let raw_guard = old_parent_ext2.raw.read();
                let _meta = fs.meta_lock.lock();
                fs.ensure_io_healthy()?;
                let committed_parent = *raw_guard;
                if committed_parent.links_count == 0 {
                    return Err(FsError::NotFound);
                }
                fs.check_directory_shape(&committed_parent)?;
                let dir_size = committed_parent.size_lo as u64;
                if dir_size == 0 {
                    return Err(FsError::NotFound);
                }
                let block_size = fs.block_size as u64;
                let last_block_idx =
                    u32::try_from(dir_size.checked_sub(1).ok_or(FsError::Invalid)? / block_size)
                        .map_err(|_| FsError::Invalid)?;
                let head_size = size_of::<Ext2DirEntryHead>();
                let mut found_old = false;
                let mut found_new = false;
                for block_idx in 0..=last_block_idx {
                    let dir_block_home = match fs.map_file_block_with_scratch(
                        &committed_parent,
                        block_idx,
                        &mut scratch,
                    )? {
                        Some(phys) => phys,
                        None => return Err(FsError::NotSupported),
                    };
                    fs.read_block(dir_block_home, scratch.block_mut())?;
                    let dir_block = scratch.block();
                    let mut off = 0usize;
                    while off
                        .checked_add(head_size)
                        .map_or(false, |end| end <= block_size_us)
                    {
                        let head: Ext2DirEntryHead = unsafe {
                            core::ptr::read_unaligned(dir_block[off..].as_ptr() as *const _)
                        };
                        let rec_len = usize::from(head.rec_len);
                        if rec_len < head_size
                            || rec_len % 4 != 0
                            || off.checked_add(rec_len).map_or(true, |e| e > block_size_us)
                        {
                            return Err(FsError::Invalid);
                        }
                        if head.inode != 0
                            && head.name_len > 0
                            && usize::from(head.name_len) <= rec_len - head_size
                        {
                            let name_start = off.checked_add(head_size).ok_or(FsError::Invalid)?;
                            let name_end = name_start
                                .checked_add(usize::from(head.name_len))
                                .ok_or(FsError::Invalid)?;
                            let nb = &dir_block[name_start..name_end];
                            if nb == old_name.as_bytes() && head.inode == source_ino {
                                found_old = true;
                            }
                            if nb == new_name.as_bytes() && head.inode == source_ino {
                                found_new = true;
                            }
                        }
                        off = off.checked_add(rec_len).ok_or(FsError::Invalid)?;
                    }
                }
                if !found_old || !found_new {
                    return Err(FsError::NotFound);
                }
                return Ok(());
            }

            // Overwrite rename (`dest_ino != source_ino`): commit atomically in
            // ONE single JBD2 `RENAME_OVERWRITE` transaction so `new_name` never
            // disappears on crash or to concurrent readers, and any `new_name`
            // length is supported.
            return self
                .rename_overwrite_namespace(old_parent, old_name, new_name, source_ino, dest_ino);
        }

        // Lock order mirrors create/write_mutation.
        let _parent_guard = old_parent_ext2.write_lock.lock();
        let mut raw_guard = old_parent_ext2.raw.write();
        let source_raw = src_inode.raw.read();
        let _meta = fs.meta_lock.lock();
        fs.ensure_io_healthy()?;
        let committed_parent = *raw_guard;
        if committed_parent.links_count == 0 {
            return Err(FsError::NotFound);
        }
        fs.check_directory_shape(&committed_parent)?;
        if (committed_parent.flags | source_raw.flags) & (EXT2_IMMUTABLE_FL | EXT2_APPEND_FL) != 0 {
            return Err(FsError::PermDenied);
        }
        if committed_parent.flags & (EXT2_INDEX_FL | EXT2_UNSUPPORTED_WRITE_LAYOUT_FL) != 0 {
            return Err(FsError::NotSupported);
        }
        let journal_inum = fs.superblock.read().journal_inum;
        let mut journal_guard = fs.journal.lock();
        let journal = journal_guard.as_mut().ok_or(FsError::ReadOnly)?;
        if parent_ino == journal_inum {
            return Err(FsError::PermDenied);
        }

        // Under-lock revalidation via a MANUAL directory walk (dir_lookup would
        // take raw.read() while we hold raw.write() → self-deadlock).  Walk all
        // mapped blocks: find the source and verify that the destination name
        // is globally absent (NOREPLACE). Kind 18 authenticates non-tail homes.
        let dir_size = committed_parent.size_lo as u64;
        if dir_size == 0 {
            return Err(FsError::NotSupported);
        }
        let block_size = fs.block_size as u64;
        let last_block_idx =
            u32::try_from(dir_size.checked_sub(1).ok_or(FsError::Invalid)? / block_size)
                .map_err(|_| FsError::Invalid)?;
        let head_size = size_of::<Ext2DirEntryHead>();
        let mut src_ino: u32 = 0;
        let mut dir_off = 0usize;
        let mut src_rec_len = 0u16;
        let mut found_src = false;
        let mut source_block = 0;
        for block_idx in 0..=last_block_idx {
            let dir_block_home =
                match fs.map_file_block_with_scratch(&committed_parent, block_idx, &mut scratch)? {
                    Some(phys) => phys,
                    None => return Err(FsError::NotSupported),
                };
            fs.read_block(dir_block_home, scratch.block_mut())?;
            let dir_block = scratch.block();
            let mut off = 0usize;
            while off
                .checked_add(head_size)
                .map_or(false, |end| end <= block_size_us)
            {
                let head: Ext2DirEntryHead =
                    unsafe { core::ptr::read_unaligned(dir_block[off..].as_ptr() as *const _) };
                let rec_len = usize::from(head.rec_len);
                if rec_len < head_size
                    || rec_len % 4 != 0
                    || off.checked_add(rec_len).map_or(true, |e| e > block_size_us)
                {
                    return Err(FsError::Invalid);
                }
                if head.inode != 0
                    && head.name_len > 0
                    && usize::from(head.name_len) <= rec_len - head_size
                {
                    let name_start = off.checked_add(head_size).ok_or(FsError::Invalid)?;
                    let name_end = name_start
                        .checked_add(usize::from(head.name_len))
                        .ok_or(FsError::Invalid)?;
                    let nb = &dir_block[name_start..name_end];
                    if nb == new_name.as_bytes() {
                        // NOREPLACE: dest must be absent.
                        return Err(FsError::Exists);
                    }
                    if nb == old_name.as_bytes() {
                        if found_src {
                            return Err(FsError::Invalid);
                        }
                        src_ino = head.inode;
                        dir_off = off;
                        src_rec_len = head.rec_len;
                        found_src = true;
                        source_block = block_idx;
                    }
                }
                off = off.checked_add(rec_len).ok_or(FsError::Invalid)?;
            }
        }
        if !found_src {
            return Err(FsError::NotSupported);
        }
        let rec_len = src_rec_len;
        // Verify the source inode matches the caller's expectation and is a
        // regular file. The source was pinned before the metadata gate; this
        // avoids both recursive metadata locking and raw/meta lock inversion.
        if src_ino as u64 != expected_src_ino {
            return Err(FsError::PermDenied);
        }
        if source_raw.mode & EXT2_S_IFMT != EXT2_S_IFREG {
            return Err(FsError::NotSupported);
        }
        // The dir-data home is the last block (re-derive it for the plan).
        let dir_block_home =
            match fs.map_file_block_with_scratch(&committed_parent, source_block, &mut scratch)? {
                Some(phys) => phys,
                None => return Err(FsError::NotSupported),
            };

        // Dest name must fit in the source entry's rec_len (in-place rewrite).
        let new_entry_min = (8usize + new_name.len() + 3) & !3;
        if new_entry_min > usize::from(rec_len) {
            return Err(FsError::NotSupported);
        }

        fs.read_block(dir_block_home, scratch.block_mut())?;
        let old_end = dir_off + 8 + old_name.len();
        let new_end = dir_off + 8 + new_name.len();
        let tail_end = dir_off + usize::from(rec_len);
        let clean_tail = scratch.block()[old_end..tail_end]
            .iter()
            .all(|byte| *byte == 0);
        if new_end > old_end
            && scratch.block()[old_end..new_end]
                .iter()
                .any(|byte| *byte != 0)
        {
            return Err(FsError::NotSupported);
        }

        // Parent transition: mtime/ctime bump; size/blocks unchanged.
        let now = TimeSpec::now();
        let mut new_parent_inode = committed_parent;
        new_parent_inode.mtime = now.sec as u32;
        new_parent_inode.ctime = now.sec as u32;
        let parent_target = fs.inode_write_target(parent_ino)?;

        // Distinct-home invariant: dir data block != parent inode table block,
        // and neither is journal-owned.
        if dir_block_home == parent_target.block {
            return Err(FsError::NotSupported);
        }
        if journal.contains_physical(dir_block_home)
            || journal.contains_physical(parent_target.block)
        {
            return Err(FsError::Invalid);
        }
        // Journal capacity (2 metadata blocks → 4 transaction blocks).
        if journal
            .first
            .checked_add(4)
            .map_or(true, |end| end > journal.max_len)
        {
            return Err(FsError::NotSupported);
        }

        let mut old_name_buf = [0u8; 255];
        old_name_buf[..old_name.len()].copy_from_slice(old_name.as_bytes());
        let mut new_name_buf = [0u8; 255];
        new_name_buf[..new_name.len()].copy_from_slice(new_name.as_bytes());
        let plan = RenamePlan {
            logical: if clean_tail
                && source_block == last_block_idx
                && source_block < 12
                && (committed_parent.flags & EXT4_EXTENTS_FL) == 0
            {
                None
            } else {
                Some(source_block)
            },
            parent_ino,
            parent_target,
            old_parent_inode: committed_parent,
            new_parent_inode,
            dir_block: dir_block_home,
            dir_off,
            rec_len,
            old_name_len: old_name.len() as u8,
            old_name: old_name_buf,
            new_name_len: new_name.len() as u8,
            new_name: new_name_buf,
        };
        match fs.commit_metadata_transaction(
            journal,
            JournalMetadataPlan::Rename(&plan),
            &mut scratch,
        ) {
            Ok(()) => {}
            Err(failure) if failure.committed => {
                *raw_guard = new_parent_inode;
                if failure.poison {
                    fs.io_faulted.store(true, Ordering::Release);
                }
                return Err(failure.error);
            }
            Err(failure) => {
                if failure.poison {
                    fs.io_faulted.store(true, Ordering::Release);
                }
                return Err(failure.error);
            }
        }
        // Publish the in-memory parent state recovery will reconstruct.
        *raw_guard = new_parent_inode;
        Ok(())
    }
}

// ============================================================================
// Ext2 Inode
// ============================================================================

/// Ext2 inode wrapper
pub struct Ext2Inode {
    fs: Weak<Ext2Fs>,
    fs_id: u64,
    ino: u32,
    cache_id: u64,
    unlinked: AtomicBool,
    /// On-disk inode data (protected for write updates)
    raw: RwLock<Ext2InodeRaw>,
    /// File size (atomic for concurrent reads)
    size: AtomicU64,
    /// Serialize writes to this inode
    write_lock: Mutex<()>,
    /// Buffered dirty 4 KiB pages for POSIX non-O_SYNC writeback.
    /// Lock ordering: always acquired strictly inside `write_lock` or `raw`.
    dirty: RwLock<Ext2DirtyState>,
    /// Active `MAP_SHARED` file mappings attached to this inode.
    shared_mmap_count: AtomicUsize,
    /// Linux `i_writecount`: `> 0` for writable open FDs, `< 0` while write-denied
    /// by active demand-paged executable mappings.
    write_count: core::sync::atomic::AtomicI32,
}

impl Drop for Ext2Inode {
    fn drop(&mut self) {
        if self.unlinked.load(Ordering::Acquire) {
            kernel_core::fs_notify::notify_inode_destroyed(self.fs_id, self.ino as u64);
        }
        page_cache::PAGE_CACHE.retire_inode(self.cache_id);
        let dropped_pages = {
            let dirty = self.dirty.get_mut();
            let count = dirty.pages.len();
            dirty.pages.clear();
            dirty.size_dirty = false;
            dirty.logical_size = 0;
            count
        };
        if let Some(fs) = self.fs.upgrade() {
            fs.dec_dirty_pages_total(dropped_pages);
            if self.unlinked.load(Ordering::Acquire) && self.raw.get_mut().mode != 0 {
                // A busy metadata/orphan lane leaves a durable orphan for the
                // next sync/mutation. Reentrant drops must never wait on it.
                let _ = fs.reap_orphans();
            }
        }
    }
}

impl Ext2Inode {
    /// Boot/integration proof that this inode belongs to a mount with a fully
    /// validated internal journal. Production tests use this to ensure the
    /// shipped image exercises the transactional path instead of silently
    /// falling back to plain-Ext2 mapped writes.
    #[doc(hidden)]
    pub fn uses_internal_journal(&self) -> Result<bool, FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Invalid)?;
        fs.ensure_io_healthy()?;
        let journaled = fs.journal.lock().is_some();
        Ok(journaled)
    }

    /// Check if this is a directory
    fn is_dir_inner(&self) -> bool {
        (self.raw.read().mode & EXT2_S_IFMT) == EXT2_S_IFDIR
    }

    /// Check if this is a regular file
    fn is_file_inner(&self) -> bool {
        (self.raw.read().mode & EXT2_S_IFMT) == EXT2_S_IFREG
    }

    /// Look up a name in this directory
    fn dir_lookup(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Invalid)?;
        fs.ensure_io_healthy()?;

        let mut offset = 0u64;
        let file_size = self.size.load(Ordering::Acquire);
        let raw_guard = self.raw.read();
        let raw = *raw_guard;
        if raw.links_count == 0 {
            return Err(FsError::NotFound);
        }
        // Fallible directory listing buffer allocation (up to 64 KiB).
        let mut block_buf = Vec::new();
        block_buf
            .try_reserve_exact(fs.block_size as usize)
            .map_err(|_| FsError::NoMem)?;
        block_buf.resize(fs.block_size as usize, 0u8);

        while offset < file_size {
            // Calculate which block to read
            let file_block_u64 = offset / fs.block_size as u64;
            // Use try_from instead of truncating cast to prevent wraparound
            let file_block = u32::try_from(file_block_u64).map_err(|_| FsError::Invalid)?;
            let offset_in_block = offset % fs.block_size as u64;

            // Map to physical block
            let phys_block = fs.map_file_block(&raw, file_block)?;
            if let Some(phys) = phys_block {
                fs.read_block(phys, &mut block_buf)?;
            } else {
                // Hole - zero-filled
                block_buf.fill(0);
            }

            // Parse directory entry
            let data = &block_buf[offset_in_block as usize..];
            if data.len() < size_of::<Ext2DirEntryHead>() {
                break;
            }

            // Use read_unaligned to avoid UB from unaligned access.
            // Vec<u8> only guarantees 1-byte alignment, but Ext2DirEntryHead
            // contains u32/u16 fields that may require higher alignment.
            let head: Ext2DirEntryHead =
                unsafe { core::ptr::read_unaligned(data.as_ptr() as *const _) };

            if head.rec_len == 0 {
                break;
            }

            // Validate rec_len and name_len against buffer boundaries
            let rec_len = head.rec_len as usize;
            let min_rec = size_of::<Ext2DirEntryHead>();
            if rec_len < min_rec || (offset_in_block as usize) + rec_len > block_buf.len() {
                return Err(FsError::Invalid);
            }
            if (head.name_len as usize) > rec_len.saturating_sub(min_rec) {
                return Err(FsError::Invalid);
            }

            if head.inode != 0 && head.name_len > 0 {
                let name_bytes = &data[min_rec..min_rec + head.name_len as usize];
                if let Ok(entry_name) = core::str::from_utf8(name_bytes) {
                    if entry_name == name {
                        // Every lookup of this `(fs, ino)` returns the
                        // same wrapper, including its raw/size/write state.
                        return Ok(fs.load_inode(head.inode)?);
                    }
                }
            }

            offset += head.rec_len as u64;
        }

        Err(FsError::NotFound)
    }

    /// Read file data at offset using page cache
    ///
    /// This implementation routes all file reads through the global page cache,
    /// providing caching and reducing disk I/O for repeated accesses.
    fn read_file_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Invalid)?;
        fs.ensure_io_healthy()?;
        let file_size = self.size.load(Ordering::Acquire);
        if offset >= file_size {
            return Ok(0);
        }

        let block_size = fs.block_size as usize;

        // Retired objects never lend cached pages to a reused disk inode.
        let cache_inode_id = self.cache_id;
        // Writers retain `raw.write()` through their page-cache publication.
        // Hold the matching read guard through every cached-page copy so an
        // Uptodate fast-path reader cannot alias a concurrent raw-pointer write.
        let raw_guard = self.raw.read();
        // A writer may have poisoned the mount while this reader waited for
        // the raw-inode lock.  Recheck under the serialization edge before
        // trusting either inode metadata or cached page bytes.
        fs.ensure_io_healthy()?;
        let raw_inode = *raw_guard;
        // EXT2-MUT: a truncate may have finished while this reader waited.
        let file_size = self.size.load(Ordering::Acquire);
        if offset >= file_size {
            return Ok(0);
        }

        let to_read = buf.len().min((file_size - offset) as usize);
        let mut bytes_read = 0;

        while bytes_read < to_read {
            let file_offset = offset + bytes_read as u64;
            let page_index = file_offset / PAGE_SIZE as u64;
            let offset_in_page = (file_offset % PAGE_SIZE as u64) as usize;
            let remaining_in_page = PAGE_SIZE - offset_in_page;
            let copy_len = cmp::min(remaining_in_page, to_read - bytes_read);

            // Serve buffered dirty writes directly under the raw read guard so
            // POSIX read-your-writes coherence holds before fsync/writeback.
            // When a `MAP_SHARED` mapping is attached, resident `PAGE_CACHE`
            // pages carry live CPU stores and take precedence over stale dirty buffers.
            if block_size == PAGE_SIZE && self.shared_mmap_count.load(Ordering::Acquire) == 0 {
                if let Ok(block_idx) = u32::try_from(page_index) {
                    let dirty_guard = self.dirty.read();
                    if let Some(dirty_page) = dirty_guard.find_page(block_idx) {
                        buf[bytes_read..bytes_read + copy_len].copy_from_slice(
                            &dirty_page.frame.as_slice()[offset_in_page..offset_in_page + copy_len],
                        );
                        bytes_read += copy_len;
                        continue;
                    }
                }
            }

            // bind each cache miss to the cgroup current for this
            // page's admission. A multi-page read may straddle a concurrent
            // migration; operation-start identity would mischarge later pages.
            let page_cache_owner = kernel_core::process::current_cgroup_id().unwrap_or(0);

            // Clone fs for the I/O closure
            let fs_for_io = fs.clone();

            // Allocate physical frame for new page (preserves retryable Busy contention).
            let alloc_pfn = page_cache::alloc_page_cache_pfn;

            // Read page from cache, or load from disk if not cached
            let page = page_cache::read_page(
                cache_inode_id,
                page_index,
                page_cache_owner,
                |cgroup_id, bytes| kernel_core::cgroup::try_charge_memory(cgroup_id, bytes).is_ok(),
                kernel_core::cgroup::uncharge_memory,
                alloc_pfn,
                |page_entry: &PageCacheEntry| {
                    // This closure populates the page on a cache miss only
                    // (already-resident MAP_SHARED frames never enter here).
                    let page_phys = page_entry.physical_address();
                    let page_virt = (page_phys + PHYSICAL_MEMORY_OFFSET) as *mut u8;

                    // If a buffered write could not populate PAGE_CACHE earlier
                    // (e.g. above readahead headroom while another page has
                    // MAP_SHARED active), initialize the new cache frame from
                    // the pending dirty frame rather than stale disk blocks.
                    if block_size == PAGE_SIZE {
                        if let Ok(block_idx) = u32::try_from(page_entry.index) {
                            let dirty_guard = self.dirty.read();
                            if let Some(dirty_page) = dirty_guard.find_page(block_idx) {
                                // SAFETY: `page_entry` owns a 4 KiB direct-mapped frame under `io_lock`.
                                let dst = unsafe {
                                    core::slice::from_raw_parts_mut(page_virt, PAGE_SIZE)
                                };
                                Self::copy_eof_zeroed_page(
                                    dirty_page.frame.as_slice(),
                                    file_size,
                                    page_entry.index,
                                    dst,
                                );
                                return Ok(());
                            }
                        }
                    }

                    // Zero the page first (handles sparse files and EOF)
                    unsafe {
                        core::ptr::write_bytes(page_virt, 0, PAGE_SIZE);
                    }

                    // Calculate file offset for this page
                    let page_start_offset = page_entry.index * PAGE_SIZE as u64;
                    let mut filled = 0usize;

                    // Fill the page from disk blocks
                    while filled < PAGE_SIZE {
                        let global_offset = page_start_offset + filled as u64;

                        // Stop at end of file
                        if global_offset >= file_size {
                            break;
                        }

                        // Calculate which file block and offset within block
                        // Use try_from instead of truncating cast
                        let file_block =
                            u32::try_from(global_offset / block_size as u64).map_err(|_| ())?;
                        let offset_in_block = (global_offset % block_size as u64) as usize;

                        // Fallible block buffer allocation inside page cache loader (up to 64 KiB),
                        // retrying with bounded clean-page reclaim under memory pressure.
                        let mut block_buf = Vec::new();
                        page_cache::try_reserve_scratch_buf(&mut block_buf, block_size)?;
                        block_buf.resize(block_size, 0u8);
                        let phys_block = match fs_for_io.map_file_block(&raw_inode, file_block) {
                            Ok(Some(b)) => Some(b),
                            Ok(None) => None, // Hole in file
                            Err(_) => return Err(()),
                        };

                        if let Some(phys) = phys_block {
                            if fs_for_io.read_block(phys, &mut block_buf).is_err() {
                                return Err(());
                            }
                        }
                        // For holes, block_buf is already zeroed

                        // Calculate how much to copy from this block
                        let bytes_left_in_block = block_size.saturating_sub(offset_in_block);
                        let bytes_left_in_page = PAGE_SIZE - filled;
                        let bytes_left_in_file = (file_size - global_offset) as usize;
                        let chunk = cmp::min(
                            cmp::min(bytes_left_in_block, bytes_left_in_page),
                            bytes_left_in_file,
                        );

                        if chunk == 0 {
                            break;
                        }

                        // Copy data to page
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                block_buf.as_ptr().add(offset_in_block),
                                page_virt.add(filled),
                                chunk,
                            );
                        }

                        filled += chunk;
                    }

                    Ok(())
                },
            )
            .ok_or(FsError::Io)?;

            // Copy data from cached page to user buffer
            let page_virt = (page.physical_address() + PHYSICAL_MEMORY_OFFSET) as *const u8;
            let src =
                unsafe { core::slice::from_raw_parts(page_virt.add(offset_in_page), copy_len) };
            buf[bytes_read..bytes_read + copy_len].copy_from_slice(src);

            // Balance the page cache refcount so shrink() can reclaim this page.
            // find_get_page increments refcount, we must call put() when done using the page.
            page.put();

            bytes_read += copy_len;
        }

        drop(raw_guard);
        Ok(bytes_read)
    }

    fn publish_cached_write(&self, cursor: u64, data: &[u8], mark_dirty: bool) -> bool {
        self.publish_cached_write_inner(cursor, data, mark_dirty, true)
    }

    fn publish_cached_write_inner(
        &self,
        cursor: u64,
        data: &[u8],
        mark_dirty: bool,
        copy_bytes: bool,
    ) -> bool {
        let inode_id = self.cache_id;
        let mut remaining = data.len();
        let mut cache_cursor = cursor;
        let mut all_resident_uptodate = !data.is_empty();
        #[cfg(not(any(test, feature = "host_harness")))]
        let mut data_pos = 0usize;
        while remaining > 0 {
            let page_index = cache_cursor / PAGE_SIZE as u64;
            let offset_in_page = (cache_cursor % PAGE_SIZE as u64) as usize;
            let page_room = PAGE_SIZE - offset_in_page;
            let chunk = cmp::min(remaining, page_room);
            let mut hit_uptodate = false;
            if let Some(page) = PAGE_CACHE.find_get_page(inode_id, page_index) {
                // Serialize with a concurrent cache-miss fill or writeback.
                // Without the page I/O lock, a loader can overwrite these
                // committed bytes and leave a stale Uptodate cache page.
                let _io_lock = page.lock_io();
                if page.is_uptodate() {
                    hit_uptodate = true;
                    #[cfg(not(any(test, feature = "host_harness")))]
                    if copy_bytes {
                        let page_virt =
                            (page.physical_address() + PHYSICAL_MEMORY_OFFSET) as *mut u8;
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                data[data_pos..].as_ptr(),
                                page_virt.add(offset_in_page),
                                chunk,
                            );
                        }
                    }
                    #[cfg(any(test, feature = "host_harness"))]
                    let _ = copy_bytes;
                    // writeback alignment): volatile buffered writes
                    // mark resident cache pages dirty so LRU reclaim never evicts
                    // unpersisted bytes; durable ordered-data JBD2/flush commits
                    // clear the dirty bit so committed pages become immediately
                    // eligible for clean reclaim under buddy low-watermark pressure.
                    if mark_dirty {
                        PAGE_CACHE.mark_dirty(&page);
                    } else {
                        PAGE_CACHE.clear_dirty(&page);
                    }
                }
            }
            if !hit_uptodate {
                all_resident_uptodate = false;
            }
            remaining -= chunk;
            cache_cursor += chunk as u64;
            #[cfg(not(any(test, feature = "host_harness")))]
            {
                data_pos += chunk;
            }
        }
        all_resident_uptodate
    }

    /// Copy valid bytes `[0..valid_len)` of `src` for `page_index` under
    /// `file_size` into `dst` and zero the EOF tail `[valid_len..PAGE_SIZE)`
    /// so partial last pages never expose on-disk padding beyond EOF.
    #[inline]
    fn copy_eof_zeroed_page(src: &[u8], file_size: u64, page_index: u64, dst: &mut [u8]) {
        let page_start = page_index.saturating_mul(PAGE_SIZE as u64);
        let valid_len = file_size
            .saturating_sub(page_start)
            .min(PAGE_SIZE as u64)
            .min(src.len() as u64)
            .min(dst.len() as u64) as usize;
        if valid_len > 0 {
            dst[..valid_len].copy_from_slice(&src[..valid_len]);
        }
        if valid_len < dst.len() {
            dst[valid_len..].fill(0);
        }
    }

    fn publish_or_populate_cached_write(
        &self,
        cursor: u64,
        data: &[u8],
        mark_dirty: bool,
        full_page_slice: Option<&[u8]>,
        file_size: u64,
    ) -> bool {
        if self.publish_cached_write(cursor, data, mark_dirty) {
            return true;
        }
        #[cfg(not(any(test, feature = "host_harness")))]
        if let Some(page_bytes) = full_page_slice {
            if page_bytes.len() == PAGE_SIZE && PAGE_CACHE.has_readahead_headroom(1) {
                let page_index = cursor / PAGE_SIZE as u64;
                let owner_cgroup = kernel_core::process::current_cgroup_id().unwrap_or(0);
                if let Some(page) = page_cache::find_or_create_page(
                    self.cache_id,
                    page_index,
                    owner_cgroup,
                    |cgroup_id, bytes| {
                        kernel_core::cgroup::try_charge_memory(cgroup_id, bytes).is_ok()
                    },
                    kernel_core::cgroup::uncharge_memory,
                    page_cache::alloc_page_cache_pfn,
                ) {
                    let _io_lock = page.lock_io();
                    let page_virt = (page.physical_address() + PHYSICAL_MEMORY_OFFSET) as *mut u8;
                    // SAFETY: `page` owns a valid 4 KiB physical frame mapped in the direct map
                    // and `page.lock_io()` serializes concurrent cache loaders/writers.
                    let dst = unsafe { core::slice::from_raw_parts_mut(page_virt, PAGE_SIZE) };
                    Self::copy_eof_zeroed_page(page_bytes, file_size, page_index, dst);
                    page.set_state(page_cache::PageState::Uptodate);
                    if mark_dirty {
                        PAGE_CACHE.mark_dirty(&page);
                    } else {
                        PAGE_CACHE.clear_dirty(&page);
                    }
                    page.put();
                    return true;
                }
            }
        }
        #[cfg(any(test, feature = "host_harness"))]
        let _ = (full_page_slice, file_size);
        false
    }

    /// Overlay already-resident `Uptodate` `PAGE_CACHE` bytes onto `dst`
    /// (without allocating any new cache entries) so `O_DIRECT` reads stay
    /// coherent with live writable `MAP_SHARED` CPU stores prior to `msync`.
    fn overlay_resident_page_cache_locked(&self, offset: u64, dst: &mut [u8]) {
        if dst.is_empty() {
            return;
        }
        let mut pos = 0usize;
        while pos < dst.len() {
            let file_off = offset.saturating_add(pos as u64);
            let page_index = file_off / PAGE_SIZE as u64;
            let off_in_page = (file_off % PAGE_SIZE as u64) as usize;
            let chunk = cmp::min(PAGE_SIZE - off_in_page, dst.len() - pos);
            if let Some(page) = PAGE_CACHE.find_get_page(self.cache_id, page_index) {
                {
                    let _io_lock = page.lock_io();
                    if page.is_uptodate() {
                        #[cfg(not(any(test, feature = "host_harness")))]
                        {
                            let page_virt =
                                (page.physical_address() + PHYSICAL_MEMORY_OFFSET) as *const u8;
                            // SAFETY: `page` is resident and `Uptodate` under `io_lock` and `raw.read()`.
                            let src = unsafe {
                                core::slice::from_raw_parts(page_virt.add(off_in_page), chunk)
                            };
                            dst[pos..pos + chunk].copy_from_slice(src);
                        }
                    }
                }
                page.put();
            }
            pos += chunk;
        }
    }

    /// Read a contiguous range of physical filesystem blocks through an
    /// asynchronous [`block::BioChain`] (falling back to `read_sync` only for
    /// test devices whose `submit_bio` returns `BlockError::NotSupported`).
    fn read_phys_run_via_bio_chain(
        fs: &Ext2Fs,
        start_phys_block: u32,
        block_count: usize,
        dst: &mut [u8],
    ) -> Result<(), FsError> {
        let block_size = fs.block_size as usize;
        let expected_bytes = block_count
            .checked_mul(block_size)
            .ok_or(FsError::Invalid)?;
        if dst.len() < expected_bytes || block_count == 0 {
            return Err(FsError::Invalid);
        }
        let sector_size = fs.dev.sector_size() as usize;
        if sector_size == 0 || !block_size.is_multiple_of(sector_size) {
            return Err(FsError::Invalid);
        }
        let sectors_per_block = (block_size / sector_size) as u64;
        let max_sectors = fs
            .dev
            .max_sectors_per_bio()
            .min(block::MAX_BIO_SECTORS)
            .max(sectors_per_block as u32) as usize;
        let max_blocks_per_bio = (max_sectors / sectors_per_block as usize)
            .min(block::MAX_BIO_BYTES / block_size)
            .max(1);

        let chain = block::BioChain::try_new().map_err(|_| FsError::NoMem)?;
        let shared_buf =
            Arc::try_new(spin::Mutex::new(Vec::<u8>::new())).map_err(|_| FsError::NoMem)?;
        {
            let mut guard = shared_buf.lock();
            guard
                .try_reserve_exact(expected_bytes)
                .map_err(|_| FsError::NoMem)?;
            guard.resize(expected_bytes, 0);
        }

        let mut submitted_any = false;
        let mut fallback_to_sync = false;
        let mut blk_offset = 0usize;
        while blk_offset < block_count {
            let chunk_blocks = (block_count - blk_offset).min(max_blocks_per_bio);
            let chunk_bytes = chunk_blocks * block_size;
            let phys = (start_phys_block as u64)
                .checked_add(blk_offset as u64)
                .ok_or(FsError::Invalid)?;
            let sector = phys
                .checked_mul(sectors_per_block)
                .ok_or(FsError::Invalid)?;
            let mut bio =
                block::Bio::new(block::BioOp::Read, sector).map_err(|_| FsError::NoMem)?;
            let bv = block::BioVec::zeroed(chunk_bytes).map_err(|_| FsError::NoMem)?;
            bio.push_vec(bv).map_err(|_| FsError::NoMem)?;
            let byte_pos = blk_offset * block_size;
            let sink = Arc::clone(&shared_buf);
            let cb = alloc::boxed::Box::try_new(move |res: block::BioResult, bio: block::Bio| {
                if res.is_ok() {
                    let mut out = sink.lock();
                    let mut pos = byte_pos;
                    for vec in bio.vectors() {
                        let slice = vec.as_slice();
                        if pos + slice.len() <= out.len() {
                            out[pos..pos + slice.len()].copy_from_slice(slice);
                            pos += slice.len();
                        }
                    }
                }
            })
            .map_err(|_| FsError::NoMem)?;
            bio = bio.with_completion(cb);

            match chain.submit_bio(&*fs.dev, bio) {
                Ok(()) => {
                    submitted_any = true;
                    blk_offset += chunk_blocks;
                }
                Err(block::BlockError::NotSupported) if !submitted_any => {
                    fallback_to_sync = true;
                    break;
                }
                Err(_) => {
                    let _ = chain.finish_and_wait();
                    return Err(FsError::Io);
                }
            }
        }

        if fallback_to_sync {
            let _ = chain.finish_and_wait();
            for i in 0..block_count {
                let phys = start_phys_block
                    .checked_add(i as u32)
                    .ok_or(FsError::Invalid)?;
                let start = i * block_size;
                fs.read_block(phys, &mut dst[start..start + block_size])?;
            }
            return Ok(());
        }

        match chain.finish_and_wait() {
            Ok(bytes) if bytes >= expected_bytes => {
                let guard = shared_buf.lock();
                dst[..expected_bytes].copy_from_slice(&guard[..expected_bytes]);
                Ok(())
            }
            _ => Err(FsError::Io),
        }
    }

    /// Direct (`O_DIRECT`) read bypassing `PAGE_CACHE`, flushing pending dirty
    /// writes first and coalescing contiguous physical blocks through `BioChain`.
    fn read_direct_at_impl(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        if !self.is_file_inner() {
            return Err(FsError::IsDir);
        }
        let fs = self.fs.upgrade().ok_or(FsError::Invalid)?;
        fs.ensure_io_healthy()?;
        let align = (fs.dev.sector_size() as usize).max(512);
        if !offset.is_multiple_of(align as u64) || !buf.len().is_multiple_of(align) {
            return Err(FsError::Invalid);
        }
        if buf.is_empty() {
            return Ok(0);
        }
        // Hold `write_lock` across both the dirty flush and acquisition of
        // `self.raw.read()` (canonical `write_lock -> raw` order) so no
        // concurrent buffered append can advance `self.size` with an unflushed
        // dirty block between the flush and our direct-read snapshot.
        let raw_guard = {
            let _inode_guard = self.write_lock.lock();
            let _ = self.flush_dirty_holding_write_lock(&fs)?;
            self.raw.read()
        };
        fs.ensure_io_healthy()?;
        let raw_inode = *raw_guard;
        let file_size = self.size.load(Ordering::Acquire);
        if offset >= file_size {
            return Ok(0);
        }
        let block_size = fs.block_size as usize;
        let to_read = buf.len().min((file_size - offset) as usize);
        let mut bytes_read = 0usize;

        // Scratch buffer sized to at most 8 blocks (32 KiB on 4 KiB ext2) for
        // contiguous BioChain reads.
        const MAX_DIRECT_RUN_BLOCKS: usize = 8;
        let mut run_buf = Vec::new();
        let max_run_bytes = block_size.saturating_mul(MAX_DIRECT_RUN_BLOCKS);
        run_buf
            .try_reserve_exact(max_run_bytes)
            .map_err(|_| FsError::NoMem)?;

        while bytes_read < to_read {
            let cur_off = offset + bytes_read as u64;
            let first_fblk =
                u32::try_from(cur_off / block_size as u64).map_err(|_| FsError::Invalid)?;
            let off_in_first = (cur_off % block_size as u64) as usize;
            let first_phys = fs.map_file_block(&raw_inode, first_fblk)?;

            let Some(phys0) = first_phys else {
                // Sparse hole: zero-fill up to end of this block or `to_read`.
                let chunk = cmp::min(block_size - off_in_first, to_read - bytes_read);
                buf[bytes_read..bytes_read + chunk].fill(0);
                bytes_read += chunk;
                continue;
            };

            // Coalesce contiguous on-disk physical blocks covered by remaining `to_read`.
            let rem_after_first = to_read.saturating_sub(bytes_read);
            let blocks_needed = ((off_in_first + rem_after_first) + block_size - 1) / block_size;
            let max_blocks = blocks_needed.min(MAX_DIRECT_RUN_BLOCKS);
            let mut run_blocks = 1usize;
            while run_blocks < max_blocks {
                let next_fblk = match first_fblk.checked_add(run_blocks as u32) {
                    Some(b) => b,
                    None => break,
                };
                match fs.map_file_block(&raw_inode, next_fblk)? {
                    Some(p) if p == phys0.wrapping_add(run_blocks as u32) => {
                        run_blocks += 1;
                    }
                    _ => break,
                }
            }

            let run_bytes = run_blocks * block_size;
            run_buf.clear();
            run_buf.resize(run_bytes, 0);
            Self::read_phys_run_via_bio_chain(&fs, phys0, run_blocks, &mut run_buf[..run_bytes])?;

            let avail = run_bytes - off_in_first;
            let copy_len = cmp::min(avail, to_read - bytes_read);
            buf[bytes_read..bytes_read + copy_len]
                .copy_from_slice(&run_buf[off_in_first..off_in_first + copy_len]);
            bytes_read += copy_len;
        }

        if bytes_read > 0 && self.shared_mmap_count.load(Ordering::Acquire) > 0 {
            self.overlay_resident_page_cache_locked(offset, &mut buf[..bytes_read]);
        }

        drop(raw_guard);
        page_cache::record_direct_io_read();
        Ok(bytes_read)
    }

    /// Direct (`O_DIRECT`) positioned write bypassing `PAGE_CACHE` with
    /// pre/post page-cache invalidation and optional `O_SYNC` flush barrier.
    fn write_direct_at_impl(&self, offset: u64, data: &[u8], sync: bool) -> Result<usize, FsError> {
        if !self.is_file_inner() {
            return Err(FsError::IsDir);
        }
        let fs = self.fs.upgrade().ok_or(FsError::Invalid)?;
        fs.ensure_io_healthy()?;
        if fs.dev.is_read_only() {
            return Err(FsError::ReadOnly);
        }
        let align = (fs.dev.sector_size() as usize).max(512);
        if !offset.is_multiple_of(align as u64) || !data.len().is_multiple_of(align) {
            return Err(FsError::Invalid);
        }
        if data.is_empty() {
            return Ok(0);
        }
        let first_page = offset / PAGE_SIZE as u64;
        let last_page =
            offset.saturating_add(data.len() as u64).saturating_sub(1) / PAGE_SIZE as u64;
        // Flush any dirty buffered pages and evict clean cache pages before writing.
        let _ = self.flush_dirty_to_disk_with_fs(&fs)?;
        let _ = PAGE_CACHE.invalidate_range(self.cache_id, first_page, last_page);
        let (written, _) =
            self.write_mutation_inner(Ext2WriteMode::Positioned(offset), data, false, Some(align))?;
        // Post-invalidate catches any reader that populated cache concurrently.
        let _ = PAGE_CACHE.invalidate_range(self.cache_id, first_page, last_page);
        if sync {
            match fs.dev.flush() {
                Ok(()) | Err(block::BlockError::NotSupported) => {}
                Err(_) => return Err(FsError::Io),
            }
        }
        page_cache::record_direct_io_write();
        Ok(written)
    }

    /// Direct (`O_DIRECT | O_APPEND`) atomic append validating EOF alignment
    /// under `self.write_lock` after flushing buffered dirty data.
    fn append_write_direct_impl(&self, data: &[u8], sync: bool) -> Result<(usize, u64), FsError> {
        if !self.is_file_inner() {
            return Err(FsError::IsDir);
        }
        let fs = self.fs.upgrade().ok_or(FsError::Invalid)?;
        fs.ensure_io_healthy()?;
        if fs.dev.is_read_only() {
            return Err(FsError::ReadOnly);
        }
        let align = (fs.dev.sector_size() as usize).max(512);
        if !data.len().is_multiple_of(align) {
            return Err(FsError::Invalid);
        }
        if data.is_empty() {
            return Ok((0, self.size.load(Ordering::Acquire)));
        }
        let (written, end_offset) =
            self.write_mutation_inner(Ext2WriteMode::Append, data, false, Some(align))?;
        if written > 0 {
            let start_off = end_offset.saturating_sub(written as u64);
            let first_page = start_off / PAGE_SIZE as u64;
            let last_page = end_offset.saturating_sub(1) / PAGE_SIZE as u64;
            let _ = PAGE_CACHE.invalidate_range(self.cache_id, first_page, last_page);
        }
        if sync {
            match fs.dev.flush() {
                Ok(()) | Err(block::BlockError::NotSupported) => {}
                Err(_) => return Err(FsError::Io),
            }
        }
        page_cache::record_direct_io_write();
        Ok((written, end_offset))
    }

    /// Speculatively prefetch up to `nr_pages` starting at `start_page` via
    /// coalesced `BioChain` reads into `PAGE_CACHE`, marking `PG_readahead` on
    /// `async_marker_offset`. Returns the number of pages populated.
    fn readahead_pages_inner<A>(
        &self,
        start_page: u64,
        nr_pages: u32,
        async_marker_offset: Option<u32>,
        owner_cgroup: u64,
        mut alloc_pfn: A,
    ) -> usize
    where
        A: FnMut() -> Option<u64>,
    {
        if nr_pages == 0 || !self.is_file_inner() {
            return 0;
        }
        let Some(fs) = self.fs.upgrade() else {
            return 0;
        };
        if !fs.is_cache_healthy() || fs.block_size as usize != PAGE_SIZE {
            return 0;
        }
        let want = nr_pages.min(page_cache::RA_MAX_PAGES) as usize;
        if !PAGE_CACHE.has_readahead_headroom(1) {
            return 0;
        }

        let raw_guard = self.raw.read();
        if !fs.is_cache_healthy() {
            return 0;
        }
        let raw_inode = *raw_guard;
        let file_size = self.size.load(Ordering::Acquire);
        let max_file_pages = (file_size + PAGE_SIZE as u64 - 1) / PAGE_SIZE as u64;
        if start_page >= max_file_pages {
            return 0;
        }
        let actual_want = (max_file_pages - start_page).min(want as u64) as usize;
        if actual_want == 0 {
            return 0;
        }

        // Plan contiguous physical block runs on the stack (zero heap allocation).
        #[derive(Clone, Copy)]
        struct RaRun {
            start_page: u64,
            start_phys: u32,
            count: usize,
        }
        const MAX_RA_RUNS: usize = 64;
        let mut runs = [RaRun {
            start_page: 0,
            start_phys: 0,
            count: 0,
        }; MAX_RA_RUNS];
        let mut run_count = 0usize;
        let dirty_guard = self.dirty.read();

        let mut i = 0usize;
        while i < actual_want && run_count < MAX_RA_RUNS {
            let pg = start_page + i as u64;
            if PAGE_CACHE.is_page_uptodate(self.cache_id, pg) {
                i += 1;
                continue;
            }
            let Ok(fblk) = u32::try_from(pg) else {
                break;
            };
            if dirty_guard.find_page(fblk).is_some() {
                i += 1;
                continue;
            }
            let phys_opt = match fs.map_file_block(&raw_inode, fblk) {
                Ok(p) => p,
                Err(_) => break,
            };
            let Some(phys) = phys_opt else {
                i += 1;
                continue;
            };
            if run_count > 0 {
                let prev = &mut runs[run_count - 1];
                if prev.start_page + prev.count as u64 == pg
                    && prev.start_phys.wrapping_add(prev.count as u32) == phys
                    && prev.count < 16
                {
                    prev.count += 1;
                    i += 1;
                    continue;
                }
            }
            runs[run_count] = RaRun {
                start_page: pg,
                start_phys: phys,
                count: 1,
            };
            run_count += 1;
            i += 1;
        }
        drop(dirty_guard);

        if run_count == 0 {
            return 0;
        }

        let marker_page = async_marker_offset.map(|off| start_page.saturating_add(u64::from(off)));
        let mut populated = 0usize;
        let mut scratch = Vec::new();

        for run in &runs[..run_count] {
            if !PAGE_CACHE.has_readahead_headroom(run.count as u64) {
                break;
            }
            let run_bytes = run.count * PAGE_SIZE;
            if scratch.capacity() < run_bytes
                && scratch
                    .try_reserve_exact(run_bytes - scratch.len())
                    .is_err()
            {
                break;
            }
            scratch.clear();
            scratch.resize(run_bytes, 0);
            if Self::read_phys_run_via_bio_chain(&fs, run.start_phys, run.count, &mut scratch)
                .is_err()
            {
                break;
            }
            for step in 0..run.count {
                let pg = run.start_page + step as u64;
                if PAGE_CACHE.is_page_uptodate(self.cache_id, pg) {
                    continue;
                }
                let Some(page) = page_cache::find_or_create_page(
                    self.cache_id,
                    pg,
                    owner_cgroup,
                    |cgroup_id, bytes| {
                        kernel_core::cgroup::try_charge_memory(cgroup_id, bytes).is_ok()
                    },
                    kernel_core::cgroup::uncharge_memory,
                    &mut alloc_pfn,
                ) else {
                    break;
                };
                {
                    let _io_lock = page.lock_io();
                    if !page.is_uptodate() {
                        #[cfg(not(any(test, feature = "host_harness")))]
                        {
                            let src = &scratch[step * PAGE_SIZE..(step + 1) * PAGE_SIZE];
                            let dst_ptr =
                                (page.physical_address() + PHYSICAL_MEMORY_OFFSET) as *mut u8;
                            // SAFETY: `page` owns a valid 4 KiB physical frame in the direct map.
                            let dst =
                                unsafe { core::slice::from_raw_parts_mut(dst_ptr, PAGE_SIZE) };
                            Self::copy_eof_zeroed_page(src, file_size, pg, dst);
                        }
                        page.set_state(page_cache::PageState::Uptodate);
                    }
                    if marker_page == Some(pg) {
                        page.set_readahead();
                    }
                }
                page.put();
                populated += 1;
            }
        }

        drop(raw_guard);
        if populated > 0 {
            page_cache::record_readahead_pages(populated as u64);
        }
        populated
    }

    /// EXT2-MUT: zero resident cache bytes in `[start, end)` under the writer's
    /// `raw` guard, which excludes every cache fill and copy. Dirty pages cannot be
    /// removed from the cache, and a later grow must not expose these bytes.
    fn zero_cached_range(&self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        let inode_id = self.cache_id;
        let mut next = start / PAGE_SIZE as u64;
        while let Some(page) =
            PAGE_CACHE.next_inode_page(inode_id, next, (end - 1) / PAGE_SIZE as u64)
        {
            let page_index = page.index;
            next = page_index + 1;
            let _io_lock = page.lock_io();
            if !page.is_uptodate() {
                continue;
            }
            #[cfg(not(any(test, feature = "host_harness")))]
            {
                let page_start = page_index * PAGE_SIZE as u64;
                let from = start.max(page_start) - page_start;
                let to = end.min(page_start + PAGE_SIZE as u64) - page_start;
                let page_virt = (page.physical_address() + PHYSICAL_MEMORY_OFFSET) as *mut u8;
                // SAFETY: the page is resident and uptodate, `from..to` lies inside its
                // PAGE_SIZE bytes, and the raw write guard plus the page I/O lock exclude
                // every reader, loader and writer of these bytes.
                unsafe {
                    core::ptr::write_bytes(page_virt.add(from as usize), 0, (to - from) as usize);
                }
            }
            PAGE_CACHE.clear_dirty(&page);
        }
    }

    /// EXT2-MUT: set file size through all three indirect levels. Shrink visits
    /// allocated leaves and empty mapping nodes without scanning sparse holes.
    ///
    /// N4: Persist `chmod` / `chown` / `utimensat` inode metadata mutations
    /// through the dedicated replayable `InodeSetAttr` journal intent so
    /// changes survive crash recovery and reboot while preserving Ext3 crash
    /// consistency and explicit-timestamp ordering across buffered writeback.
    fn setattr_mutation(&self, attr: &crate::types::SetAttr) -> Result<(), FsError> {
        let encoded_atime = match attr.atime {
            Some(ts) => Some(encode_ext2_timestamp(ts.sec)?),
            None => None,
        };
        let encoded_mtime = match attr.mtime {
            Some(ts) => Some(encode_ext2_timestamp(ts.sec)?),
            None => None,
        };
        let fs = self.fs.upgrade().ok_or(FsError::Invalid)?;
        fs.ensure_io_healthy()?;
        if fs.dev.is_read_only() {
            return Err(FsError::ReadOnly);
        }
        let mut scratch = Ext2MutationScratch::try_new_admitted(fs.block_size)?;
        let _inode_guard = self.write_lock.lock();
        let mut raw_guard = self.raw.write();
        if !ext2_setattr_kind_supported(raw_guard.mode & EXT2_S_IFMT)
            || (raw_guard.links_count != 0 && raw_guard.dtime != 0)
        {
            return Err(FsError::NotSupported);
        }
        if raw_guard.flags & (EXT2_IMMUTABLE_FL | EXT2_APPEND_FL) != 0 {
            return Err(FsError::PermDenied);
        }
        let (journal_inum, creator_os) = {
            let sb = fs.superblock.read();
            (sb.journal_inum, sb.creator_os)
        };
        if self.ino == journal_inum {
            return Err(FsError::PermDenied);
        }
        if fs.journal.lock().is_none() {
            return Err(FsError::ReadOnly);
        }
        // Flush pending buffered writeback BEFORE committing setattr so a later
        // `fsync()` cannot overwrite an explicit `utimensat()` mtime/ctime with
        // the earlier buffered write's timestamp.
        if (raw_guard.mode & EXT2_S_IFMT) == EXT2_S_IFREG && !self.dirty.read().is_empty() {
            drop(raw_guard);
            let _ =
                self.flush_dirty_holding_write_lock_with_scratch(&fs, &mut scratch, None, None)?;
            raw_guard = self.raw.write();
        }
        let _meta = fs.meta_lock.lock();
        fs.ensure_io_healthy()?;
        if raw_guard.flags & (EXT2_IMMUTABLE_FL | EXT2_APPEND_FL) != 0 {
            return Err(FsError::PermDenied);
        }
        let inode_target = fs.inode_write_target(self.ino)?;
        let mut journal_guard = fs.journal.lock();
        let journal = journal_guard.as_mut().ok_or(FsError::ReadOnly)?;

        let committed_raw = *raw_guard;
        let mut next_raw = committed_raw;
        if let Some(mode) = attr.mode {
            next_raw.mode = (next_raw.mode & EXT2_S_IFMT) | ((mode & 0o7777) as u16);
        }
        if attr.uid.is_some() || attr.gid.is_some() {
            let (cur_uid, cur_gid) = next_raw.owner_ids(creator_os);
            next_raw.set_owner_ids(
                creator_os,
                attr.uid.unwrap_or(cur_uid),
                attr.gid.unwrap_or(cur_gid),
            )?;
        }
        if attr.clear_setid && (next_raw.mode & EXT2_S_IFMT) != EXT2_S_IFDIR {
            next_raw.mode &= !0o6000;
        }
        if let Some(atime) = encoded_atime {
            next_raw.atime = atime;
        }
        if let Some(mtime) = encoded_mtime {
            next_raw.mtime = mtime;
        }
        let realtime_sec = TimeSpec::realtime_now().sec;
        next_raw.ctime =
            encode_ext2_timestamp(realtime_sec.clamp(i64::from(i32::MIN), i64::from(i32::MAX)))
                .unwrap_or(i32::MAX as u32);

        let result = fs.commit_metadata_transaction(
            journal,
            JournalMetadataPlan::InodeSetAttr {
                inode_number: self.ino,
                inode_target,
                old_inode: committed_raw,
                new_inode: next_raw,
            },
            &mut scratch,
        );
        if let Err(failure) = result {
            if failure.poison {
                fs.io_faulted.store(true, Ordering::Release);
            }
            if !failure.committed {
                return Err(failure.error);
            }
            *raw_guard = next_raw;
            if encoded_mtime.is_some() {
                let mut dirty = self.dirty.write();
                dirty.ts_dirty = false;
            }
            return Err(failure.error);
        }
        *raw_guard = next_raw;
        if encoded_mtime.is_some() {
            let mut dirty = self.dirty.write();
            dirty.ts_dirty = false;
        }
        Ok(())
    }

    /// Shrinking frees one block per transaction, highest first, lowering the size
    /// past each block before it leaves the bitmap. A crash therefore leaves a
    /// shorter, consistent file, and a retry finishes the job.
    fn truncate_mutation(&self, new_size: u64) -> Result<(), FsError> {
        self.truncate_mutation_inner(new_size, false, false)
    }

    fn truncate_mutation_inner(
        &self,
        new_size: u64,
        reclaim: bool,
        grow_only: bool,
    ) -> Result<(), FsError> {
        if !reclaim && !self.is_file_inner() {
            return Err(FsError::IsDir);
        }
        let fs = self.fs.upgrade().ok_or(FsError::Invalid)?;
        fs.ensure_io_healthy()?;
        if fs.dev.is_read_only() {
            return Err(FsError::ReadOnly);
        }
        let mut scratch = Ext2MutationScratch::try_new_admitted(fs.block_size)?;
        let _inode_guard = self.write_lock.lock();
        let mut raw_guard = self.raw.write();
        let prev_logical = self.size.load(Ordering::Acquire);
        if grow_only && new_size <= prev_logical {
            return Ok(());
        }
        let mut flushed_tx = false;
        if !reclaim && !self.dirty.read().is_empty() {
            if raw_guard.flags & (EXT2_IMMUTABLE_FL | EXT2_APPEND_FL) != 0 {
                return Err(FsError::PermDenied);
            }
            if raw_guard.flags & EXT2_UNSUPPORTED_WRITE_LAYOUT_FL != 0 {
                return Err(FsError::NotSupported);
            }
            let journal_inum = fs.superblock.read().journal_inum;
            if self.ino == journal_inum {
                return Err(FsError::PermDenied);
            }
            if fs.journal.lock().is_none() {
                return Err(FsError::ReadOnly);
            }
            fs.check_tree_size(&raw_guard, new_size)?;
            let trunc_now = TimeSpec::now().sec as u32;
            let on_disk_size =
                ((raw_guard.size_high_or_dir_acl as u64) << 32) | u64::from(raw_guard.size_lo);
            if new_size == 0 && on_disk_size == 0 && raw_guard.blocks_lo == 0 {
                // Purely RAM-buffered file truncated to 0 (e.g. O_TRUNC):
                // discard buffered pages without touching disk or diverging
                // `raw_guard` from on-disk bytes. Record the truncate timestamp
                // in `self.dirty` so `stat()` sees it and a later `fsync()`
                // commits it via `InodeUpdate`.
                if prev_logical != 0 {
                    self.discard_dirty_locked(&fs);
                    let mut dirty = self.dirty.write();
                    dirty.ts = trunc_now;
                    dirty.ts_dirty = true;
                    self.size.store(0, Ordering::Release);
                    self.zero_cached_range(0, prev_logical);
                }
                return Ok(());
            }
            // Flush only buffered pages starting below `new_size` using the
            // pre-admitted `scratch`. Pages at/beyond `new_size` remain in
            // `self.dirty` until the corresponding shrink commits, so a
            // recoverable pre-commit failure (e.g. ENOSPC or NoMem) preserves
            // all buffered data, page cache contents, and `self.size`.
            let keep_boundary_full = on_disk_size > new_size;
            let trunc_ts = (new_size != prev_logical).then_some(trunc_now);
            drop(raw_guard);
            flushed_tx = self.flush_dirty_holding_write_lock_with_scratch(
                &fs,
                &mut scratch,
                Some((new_size, keep_boundary_full, trunc_ts)),
                None,
            )?;
            raw_guard = self.raw.write();
        }
        let _meta = fs.meta_lock.lock();
        fs.ensure_io_healthy()?;
        if reclaim && (raw_guard.links_count != 0 || new_size != 0) {
            return Err(FsError::Invalid);
        }
        if raw_guard.flags & (EXT2_IMMUTABLE_FL | EXT2_APPEND_FL) != 0 {
            return Err(FsError::PermDenied);
        }
        if raw_guard.flags & EXT2_UNSUPPORTED_WRITE_LAYOUT_FL != 0 {
            return Err(FsError::NotSupported);
        }
        let inode_target = fs.inode_write_target(self.ino)?;
        let journal_inum = fs.superblock.read().journal_inum;
        let mut journal_guard = fs.journal.lock();
        if journal_guard.is_none() {
            return Err(FsError::ReadOnly);
        }
        if self.ino == journal_inum {
            return Err(FsError::PermDenied);
        }

        let block_size = fs.block_size as u64;
        let old_size = if (raw_guard.mode & EXT2_S_IFMT) == EXT2_S_IFREG {
            ((raw_guard.size_high_or_dir_acl as u64) << 32) | u64::from(raw_guard.size_lo)
        } else {
            u64::from(raw_guard.size_lo)
        };
        fs.check_tree_size(&raw_guard, old_size)?;
        fs.check_tree_size(&raw_guard, new_size)?;

        let now = TimeSpec::now();
        if (raw_guard.flags & EXT4_EXTENTS_FL) != 0 {
            let journal = journal_guard.as_mut().ok_or(FsError::ReadOnly)?;
            return fs.extent_truncate_locked(
                self,
                &mut raw_guard,
                journal,
                inode_target,
                &mut scratch,
                old_size,
                new_size,
                now.sec as u32,
            );
        }
        let stamped = |raw: &Ext2InodeRaw, size: u64| {
            let mut next = *raw;
            next.size_lo = size as u32;
            next.size_high_or_dir_acl = (size >> 32) as u32;
            next.mtime = now.sec as u32;
            next.ctime = now.sec as u32;
            next
        };

        let mut publication = Ext2DataPublication {
            faulted: &fs.io_faulted,
            pending: false,
        };
        if new_size > old_size {
            // Growing never allocates. Clear any stale bytes the new size would
            // expose before the size that exposes them can commit.
            let journal = journal_guard.as_ref().ok_or(FsError::ReadOnly)?;
            let committed_raw = *raw_guard;
            let sparse_gap =
                fs.preflight_sparse_gap(&committed_raw, old_size, new_size, journal, &mut scratch)?;
            publication.pending = !sparse_gap.targets.is_empty();
            fs.zero_sparse_gap(&sparse_gap, &mut scratch)?;
            drop(sparse_gap);
            let next_raw = stamped(&committed_raw, new_size);
            let journal = journal_guard.as_mut().ok_or(FsError::ReadOnly)?;
            let result = fs.commit_metadata_transaction(
                journal,
                JournalMetadataPlan::InodeUpdate {
                    inode_number: self.ino,
                    inode_target,
                    old_inode: committed_raw,
                    new_inode: next_raw,
                },
                &mut scratch,
            );
            let result = self.finish_truncate_step(
                &fs,
                &mut raw_guard,
                next_raw,
                old_size,
                new_size,
                result,
            );
            publication.pending = result.is_err() && publication.pending;
            return result;
        }

        // Ordered-data rule: when shrinking into the middle of a kept block,
        // clear its tail first so a later cache fill cannot bring truncated
        // bytes back from disk before a grow zeroes them.
        let offset_in_block = (new_size % block_size) as usize;
        if offset_in_block != 0 && new_size < old_size {
            let file_block = u32::try_from(new_size / block_size).map_err(|_| FsError::Invalid)?;
            let committed_raw = *raw_guard;
            if let Some(physical) =
                fs.map_file_block_with_scratch(&committed_raw, file_block, &mut scratch)?
            {
                fs.read_block(physical, scratch.block_mut())?;
                scratch.block_mut()[offset_in_block..].fill(0);
                publication.pending = true;
                if let Err(error) = fs
                    .write_block(physical, scratch.block())
                    .and_then(|()| fs.flush_device())
                {
                    fs.io_faulted.store(true, Ordering::Release);
                    return Err(error);
                }
            }
        }

        let mut disk_size = old_size;
        let first_freed = new_size.div_ceil(block_size);
        let mut cursor = TreeCursor::new(first_freed, fs.tree_block_limit(), true);
        while let Some((edge, exiting)) = cursor.next(&fs, &raw_guard, &mut scratch)? {
            cursor.invalidate_buffer();
            if edge.level != 0 {
                if !exiting {
                    continue;
                }
                fs.read_block(edge.physical, scratch.block_mut())?;
                if scratch.block().iter().any(|byte| *byte != 0) {
                    continue;
                }
            }
            let committed_raw = *raw_guard;
            let current_size = disk_size;
            let step_size = current_size
                .min(u64::from(edge.logical) * block_size)
                .max(new_size);
            let journal = journal_guard.as_mut().ok_or(FsError::ReadOnly)?;
            let block = fs.plan_direct_free(
                self.ino,
                &committed_raw,
                stamped(&committed_raw, step_size),
                edge.logical,
                edge.parent.is_none().then_some(edge.root),
                edge.physical,
                inode_target,
                journal,
                &mut scratch,
            )?;
            let tree_plan = fs.tree_metadata_plan(&block, edge, tree::DETACH, journal)?;
            let indirect_plan;
            let metadata = if edge.root < 12 {
                JournalMetadataPlan::DirectFree(&block)
            } else if edge.root == EXT2_IND_BLOCK && edge.level == 0 {
                indirect_plan =
                    fs.indirect_data_plan(&block, edge.parent.ok_or(FsError::Invalid)?.0, journal)?;
                JournalMetadataPlan::IndirectData {
                    plan: &indirect_plan,
                    freeing: true,
                }
            } else if edge.root == EXT2_IND_BLOCK && edge.level == 1 && step_size <= 12 * block_size
            {
                JournalMetadataPlan::IndirectRootFree(&block)
            } else {
                JournalMetadataPlan::Tree(&tree_plan)
            };
            let result = fs.commit_metadata_transaction(journal, metadata, &mut scratch);
            if !result.as_ref().is_err_and(|failure| !failure.committed) {
                fs.superblock.write().free_blocks_count = block.new_super_free_blocks;
                fs.group_descs.write()[block.group] = block.new_group_desc;
            }
            self.finish_truncate_step(
                &fs,
                &mut raw_guard,
                block.new_inode,
                current_size,
                step_size,
                result,
            )?;
            disk_size = step_size;
        }

        if disk_size != new_size {
            let committed_raw = *raw_guard;
            let next_raw = stamped(&committed_raw, new_size);
            let journal = journal_guard.as_mut().ok_or(FsError::ReadOnly)?;
            let result = fs.commit_metadata_transaction(
                journal,
                JournalMetadataPlan::InodeShrink {
                    inode_number: self.ino,
                    inode_target,
                    old_inode: committed_raw,
                    new_inode: next_raw,
                },
                &mut scratch,
            );
            self.finish_truncate_step(&fs, &mut raw_guard, next_raw, disk_size, new_size, result)?;
        } else if prev_logical != new_size && !flushed_tx {
            // Buffered tail was truncated back to the existing on-disk size
            // without flushing a prefix: commit the truncate timestamps so
            // `mtime`/`ctime` advance durably before discarding the tail.
            let committed_raw = *raw_guard;
            let next_raw = stamped(&committed_raw, new_size);
            let journal = journal_guard.as_mut().ok_or(FsError::ReadOnly)?;
            let result = fs.commit_metadata_transaction(
                journal,
                JournalMetadataPlan::InodeUpdate {
                    inode_number: self.ino,
                    inode_target,
                    old_inode: committed_raw,
                    new_inode: next_raw,
                },
                &mut scratch,
            );
            self.finish_truncate_step(&fs, &mut raw_guard, next_raw, disk_size, new_size, result)?;
        }
        // Now that the on-disk size has reached `new_size` and every buffered
        // prefix `< new_size` is durable on disk, discard any deferred boundary
        // or tail pages and clear cached bytes beyond `new_size`.
        self.discard_dirty_locked(&fs);
        fs.unregister_dirty_inode(self.cache_id);
        self.size.store(new_size, Ordering::Release);
        if prev_logical > new_size {
            self.zero_cached_range(new_size, prev_logical);
        }
        publication.pending = false;
        Ok(())
    }

    /// Publish one truncate transaction. A committed transaction is published even
    /// when checkpointing failed, matching what recovery will rebuild.
    fn finish_truncate_step(
        &self,
        fs: &Ext2Fs,
        raw_guard: &mut Ext2InodeRaw,
        next_raw: Ext2InodeRaw,
        old_size: u64,
        new_size: u64,
        result: Result<(), JournalTxFailure>,
    ) -> Result<(), FsError> {
        if let Err(failure) = result {
            if failure.poison {
                fs.io_faulted.store(true, Ordering::Release);
            }
            if !failure.committed {
                return Err(failure.error);
            }
        }
        *raw_guard = next_raw;
        self.discard_dirty_from_locked(fs, new_size);
        self.size.store(new_size, Ordering::Release);
        let (low, high) = (old_size.min(new_size), old_size.max(new_size));
        self.zero_cached_range(low, high);
        match result {
            Ok(()) => Ok(()),
            Err(failure) => Err(failure.error),
        }
    }

    pub(super) fn discard_dirty_locked(&self, fs: &Ext2Fs) {
        let mut dirty = self.dirty.write();
        let count = dirty.pages.len();
        dirty.pages.clear();
        dirty.size_dirty = false;
        dirty.logical_size = 0;
        dirty.ts_dirty = false;
        dirty.ts = 0;
        drop(dirty);
        fs.dec_dirty_pages_total(count);
    }

    pub(super) fn sync_dirty_ts_after_metadata_change(&self, ts: u32) {
        let mut dirty = self.dirty.write();
        if dirty.ts_dirty {
            dirty.ts = ts;
        }
    }

    fn discard_dirty_from_locked(&self, fs: &Ext2Fs, min_offset: u64) {
        let mut dirty = self.dirty.write();
        if dirty.is_empty() {
            return;
        }
        let before = dirty.pages.len();
        dirty
            .pages
            .retain(|p| u64::from(p.block_index) * (PAGE_SIZE as u64) < min_offset);
        let removed = before - dirty.pages.len();
        if dirty.logical_size > min_offset {
            dirty.logical_size = min_offset;
        }
        let now_empty = dirty.pages.is_empty();
        if now_empty {
            dirty.size_dirty = false;
            dirty.logical_size = 0;
            dirty.ts_dirty = false;
            dirty.ts = 0;
        }
        drop(dirty);
        fs.dec_dirty_pages_total(removed);
        if now_empty {
            fs.unregister_dirty_inode(self.cache_id);
        }
    }

    /// Flush buffered dirty pages for this inode while caller already holds
    /// `self.write_lock` (and does NOT hold `self.raw` or `fs.meta_lock`),
    /// reusing a caller-provided `scratch`.
    ///
    /// When `truncate_limit` is `Some((limit, keep_boundary_full, ts))`, only
    /// pages starting below `limit` are flushed and pages at/beyond `limit`
    /// remain in `self.dirty` until the caller's shrink commits. Recoverable
    /// pre-commit errors (such as `NoSpace` or `NoMem`) restore unwritten pages
    /// into `self.dirty` without poisoning the mount. Returns `Ok(true)` if at
    /// least one JBD2 transaction completed.
    fn flush_dirty_holding_write_lock_with_scratch(
        &self,
        fs: &Ext2Fs,
        scratch: &mut Ext2MutationScratch,
        truncate_limit: Option<(u64, bool, Option<u32>)>,
        mut track_committed: Option<(u64, &mut u64)>,
    ) -> Result<bool, FsError> {
        let mut raw_guard = self.raw.write();
        if self.dirty.read().is_empty() {
            drop(raw_guard);
            fs.unregister_dirty_inode(self.cache_id);
            fs.ensure_io_healthy()?;
            return Ok(false);
        }
        let _meta = fs.meta_lock.lock();
        fs.ensure_io_healthy()?;
        if fs.dev.is_read_only() {
            return Err(FsError::ReadOnly);
        }
        let inode_target = fs.inode_write_target(self.ino)?;
        let mut journal_guard = fs.journal.lock();
        if journal_guard.is_none() {
            return Err(FsError::ReadOnly);
        }

        let (mut pages, saved_logical_size, saved_ts, saved_ts_dirty) = {
            let mut dirty = self.dirty.write();
            let pages = core::mem::take(&mut dirty.pages);
            let logical_size = dirty.logical_size;
            let ts = dirty.ts;
            let ts_dirty = dirty.ts_dirty;
            dirty.size_dirty = false;
            dirty.logical_size = 0;
            dirty.ts_dirty = false;
            (pages, logical_size, ts, ts_dirty)
        };
        let total_pages = pages.len();
        let mut flushed_count = 0usize;
        let mut drain_count = 0usize;
        let mut flushed_tx = false;
        let mut flush_err: Option<FsError> = None;
        let mut recoverable = false;
        let mut completed_pages = 0usize;
        let flush_ts = truncate_limit.and_then(|(_, _, ts)| ts).unwrap_or(saved_ts);

        if pages.is_empty() && saved_ts_dirty && truncate_limit.is_none() {
            // Pure timestamp update deferred from a RAM-only `truncate(0)`.
            let committed_raw = *raw_guard;
            let mut next_raw = committed_raw;
            next_raw.mtime = flush_ts;
            next_raw.ctime = flush_ts;
            let journal = journal_guard.as_mut().ok_or(FsError::ReadOnly)?;
            let tx_res = fs.commit_metadata_transaction(
                journal,
                JournalMetadataPlan::InodeUpdate {
                    inode_number: self.ino,
                    inode_target,
                    old_inode: committed_raw,
                    new_inode: next_raw,
                },
                scratch,
            );
            match tx_res {
                Ok(()) => {
                    *raw_guard = next_raw;
                    flushed_tx = true;
                }
                Err(failure) if failure.committed => {
                    *raw_guard = next_raw;
                    flushed_tx = true;
                    if failure.poison {
                        fs.io_faulted.store(true, Ordering::Release);
                    }
                    flush_err = Some(failure.error);
                }
                Err(failure) => {
                    if !failure.poison
                        && !fs.io_faulted.load(Ordering::Acquire)
                        && matches!(
                            failure.error,
                            FsError::NoSpace
                                | FsError::NoMem
                                | FsError::ReadOnly
                                | FsError::PermDenied
                                | FsError::NotSupported
                        )
                    {
                        let mut dirty = self.dirty.write();
                        dirty.ts = saved_ts;
                        dirty.ts_dirty = true;
                        drop(journal_guard);
                        drop(_meta);
                        drop(raw_guard);
                        return Err(failure.error);
                    }
                    fs.io_faulted.store(true, Ordering::Release);
                    flush_err = Some(failure.error);
                }
            }
        }

        for page in &mut pages {
            let page_offset = u64::from(page.block_index) * PAGE_SIZE as u64;
            if page_offset >= saved_logical_size {
                break;
            }
            if let Some((limit, _, _)) = truncate_limit {
                if page_offset >= limit {
                    break;
                }
            }
            let full_page_len = cmp::min(PAGE_SIZE, (saved_logical_size - page_offset) as usize);
            let page_len = match truncate_limit {
                Some((limit, false, _)) => cmp::min(
                    PAGE_SIZE,
                    (saved_logical_size.min(limit) - page_offset) as usize,
                ),
                _ => full_page_len,
            };
            // When writable MAP_SHARED mappings are attached, CPU stores update
            // the resident PAGE_CACHE frame directly without modifying our
            // private `self.dirty` copy. Refresh `page.frame` from the resident
            // PAGE_CACHE frame before writeback and skip overwriting live
            // mapped cache bytes on completion so newer mapped writes survive.
            let preserve_mapped_cache = self.shared_mmap_count.load(Ordering::Acquire) > 0;
            if preserve_mapped_cache {
                self.overlay_resident_page_cache_locked(
                    page_offset,
                    &mut page.frame.as_mut_slice()[..page_len],
                );
            }
            match self.write_data_locked(
                fs,
                &mut raw_guard,
                &mut journal_guard,
                inode_target,
                scratch,
                page_offset,
                &page.frame.as_slice()[..page_len],
                Some(flush_ts),
                preserve_mapped_cache,
            ) {
                Ok((n, _)) => {
                    flushed_tx = true;
                    flushed_count += 1;
                    // Only drain pages whose full buffered payload was written;
                    // a partial boundary page stays in `self.dirty` until
                    // `truncate_mutation_inner` finishes cleanly, so any later
                    // recoverable error preserves its unwritten tail bytes.
                    if page_len == full_page_len {
                        drain_count = flushed_count;
                    }
                    if let Some((track_end, committed_end)) = track_committed.as_mut() {
                        let page_end = page_offset.saturating_add(n as u64);
                        if page_offset <= **committed_end && page_end > **committed_end {
                            **committed_end = page_end.min(*track_end);
                        }
                    }
                    if n < page_len {
                        fs.io_faulted.store(true, Ordering::Release);
                        flush_err = Some(FsError::Io);
                        break;
                    }
                    if let Err(error) = fs.ensure_io_healthy() {
                        flush_err = Some(error);
                        break;
                    }
                    completed_pages += 1;
                }
                Err(error) => {
                    if !fs.io_faulted.load(Ordering::Acquire)
                        && matches!(
                            error,
                            FsError::NoSpace
                                | FsError::NoMem
                                | FsError::ReadOnly
                                | FsError::PermDenied
                                | FsError::NotSupported
                        )
                    {
                        recoverable = true;
                    } else {
                        fs.io_faulted.store(true, Ordering::Release);
                    }
                    flush_err = Some(error);
                    break;
                }
            }
        }

        if completed_pages > 0 {
            mm::page_cache::record_pages_written(completed_pages as u64);
        }

        if let Some(error) = flush_err {
            if recoverable {
                pages.drain(0..drain_count);
                if flushed_count > drain_count {
                    if let Some(boundary) = pages.first_mut() {
                        if !boundary.counted_external {
                            boundary.counted_external = true;
                            mm::page_cache::add_external_dirty_pages(1);
                        }
                    }
                }
                fs.dec_dirty_pages_total(drain_count);
                let still_dirty = !pages.is_empty();
                if still_dirty {
                    let mut dirty = self.dirty.write();
                    dirty.pages = pages;
                    dirty.logical_size = saved_logical_size;
                    dirty.size_dirty = true;
                    dirty.ts = saved_ts;
                    dirty.ts_dirty = saved_ts_dirty;
                }
                drop(journal_guard);
                drop(_meta);
                drop(raw_guard);
                if !still_dirty {
                    fs.unregister_dirty_inode(self.cache_id);
                }
                return Err(error);
            }
            drop(pages);
            fs.dec_dirty_pages_total(total_pages);
            drop(journal_guard);
            drop(_meta);
            drop(raw_guard);
            fs.unregister_dirty_inode(self.cache_id);
            return Err(error);
        }

        if truncate_limit.is_some() {
            pages.drain(0..drain_count);
            if flushed_count > drain_count {
                if let Some(boundary) = pages.first_mut() {
                    if !boundary.counted_external {
                        boundary.counted_external = true;
                        mm::page_cache::add_external_dirty_pages(1);
                    }
                }
            }
            fs.dec_dirty_pages_total(drain_count);
            let still_dirty = !pages.is_empty() || (saved_ts_dirty && !flushed_tx);
            if still_dirty {
                let mut dirty = self.dirty.write();
                dirty.size_dirty = !pages.is_empty();
                dirty.pages = pages;
                dirty.logical_size = if dirty.size_dirty {
                    saved_logical_size
                } else {
                    0
                };
                dirty.ts = saved_ts;
                dirty.ts_dirty = saved_ts_dirty;
            }
            drop(journal_guard);
            drop(_meta);
            drop(raw_guard);
            if !still_dirty {
                PAGE_CACHE.clear_inode_dirty(self.cache_id);
                fs.unregister_dirty_inode(self.cache_id);
            }
        } else {
            drop(pages);
            fs.dec_dirty_pages_total(total_pages);
            drop(journal_guard);
            drop(_meta);
            drop(raw_guard);
            PAGE_CACHE.clear_inode_dirty(self.cache_id);
            fs.unregister_dirty_inode(self.cache_id);
        }
        fs.ensure_io_healthy()?;
        Ok(flushed_tx)
    }

    fn flush_dirty_holding_write_lock(&self, fs: &Ext2Fs) -> Result<bool, FsError> {
        if self.dirty.read().is_empty() {
            fs.unregister_dirty_inode(self.cache_id);
            fs.ensure_io_healthy()?;
            return Ok(false);
        }
        let mut scratch = Ext2MutationScratch::try_new_admitted(fs.block_size)?;
        self.flush_dirty_holding_write_lock_with_scratch(fs, &mut scratch, None, None)
    }

    pub(super) fn flush_dirty_to_disk_with_fs(&self, fs: &Ext2Fs) -> Result<bool, FsError> {
        // Always serialize with `write_lock` before deciding the inode is clean
        // so a concurrent `fsync()`/`sync()` cannot observe temporarily emptied
        // `dirty.pages` and return success before active writeback completes.
        let _inode_guard = self.write_lock.lock();
        self.flush_dirty_holding_write_lock(fs)
    }

    fn flush_dirty_to_disk(&self) -> Result<bool, FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Invalid)?;
        self.flush_dirty_to_disk_with_fs(&fs)
    }

    /// Flush this inode's buffered dirty pages and synchronously write
    /// `remaining` at `cursor` while the caller STILL holds `self.write_lock`
    /// (and does NOT hold `self.raw` or `fs.meta_lock`).
    ///
    /// Keeping `self.write_lock` held across the spill prevents concurrent
    /// `O_APPEND` writers or truncates from interleaving between the buffered
    /// prefix (`written`) and `remaining`.
    fn finish_buffered_write_synchronously(
        &self,
        fs: &Ext2Fs,
        start_offset: u64,
        written: usize,
        cursor: u64,
        remaining: &[u8],
    ) -> Result<(usize, u64), FsError> {
        let finish_err = |error: FsError| -> Result<(usize, u64), FsError> {
            if written == 0 {
                Err(error)
            } else {
                Ok((written, cursor))
            }
        };
        let mut scratch = match Ext2MutationScratch::try_new_admitted(fs.block_size) {
            Ok(scratch) => scratch,
            Err(error) => return finish_err(error),
        };
        let mut committed_end = start_offset;
        if let Err(error) = self.flush_dirty_holding_write_lock_with_scratch(
            fs,
            &mut scratch,
            None,
            Some((cursor, &mut committed_end)),
        ) {
            if written > 0 {
                if !fs.io_faulted.load(Ordering::Acquire) {
                    return Ok((written, cursor));
                }
                let committed_len = committed_end.saturating_sub(start_offset) as usize;
                if committed_len > 0 {
                    return Ok((committed_len, committed_end));
                }
            }
            return Err(error);
        }
        let mut raw_guard = self.raw.write();
        let _meta = fs.meta_lock.lock();
        if let Err(error) = fs.ensure_io_healthy() {
            return finish_err(error);
        }
        let inode_target = match fs.inode_write_target(self.ino) {
            Ok(target) => target,
            Err(error) => return finish_err(error),
        };
        let mut journal_guard = fs.journal.lock();
        if journal_guard.is_none() {
            return finish_err(FsError::ReadOnly);
        }
        let preflight_raw = *raw_guard;
        if let Err(error) = preflight_write_range(
            cursor,
            remaining.len(),
            fs.block_size as u64,
            |file_block| match fs.map_file_block_with_scratch(
                &preflight_raw,
                file_block,
                &mut scratch,
            )? {
                Some(physical) => {
                    if fs.is_structural_metadata_block(physical)?
                        || journal_guard
                            .as_ref()
                            .is_some_and(|journal| journal.contains_physical(physical))
                    {
                        return Err(FsError::Invalid);
                    }
                    Ok(true)
                }
                None => Ok((file_block as u64) < fs.tree_block_limit()),
            },
        ) {
            return finish_err(error);
        }
        match self.write_data_locked(
            fs,
            &mut raw_guard,
            &mut journal_guard,
            inode_target,
            &mut scratch,
            cursor,
            remaining,
            None,
            false,
        ) {
            Ok((rest, final_off)) => Ok((written + rest, final_off)),
            Err(error) => finish_err(error),
        }
    }

    /// Buffered POSIX `write`/`pwrite` for non-`O_SYNC` handles on 4 KiB
    /// coalescing devices. Copies into bounded physical page frames and defers
    /// ordered-data JBD2 writeback until `fsync`/`sync`, dirty pressure, or
    /// direct mutation; discarded without disk I/O if unlinked before flush.
    fn write_buffered_mutation(
        &self,
        mode: Ext2WriteMode,
        data: &[u8],
    ) -> Result<(usize, u64), FsError> {
        if !self.is_file_inner() {
            return Err(FsError::IsDir);
        }
        let fs = self.fs.upgrade().ok_or(FsError::Invalid)?;
        fs.ensure_io_healthy()?;
        if data.is_empty() {
            let offset = match mode {
                Ext2WriteMode::Positioned(offset) => offset,
                Ext2WriteMode::Append => self.size.load(Ordering::Acquire),
            };
            return Ok((0, offset));
        }
        if !fs.buffered_writeback_enabled() {
            return self.write_mutation(mode, data);
        }
        if fs.dev.is_read_only() {
            return Err(FsError::ReadOnly);
        }

        // Apply dirty-page backpressure before taking inode locks to respect
        // lock ordering (`dirty_inodes` is leaf; writeback takes `write_lock`).
        if fs.dirty_pages_total.load(Ordering::Acquire) >= Ext2Fs::max_dirty_pages_limit() {
            fs.flush_all_dirty_inodes()?;
        }

        // Acquire `write_lock` and validate/register under it. If the dirty
        // inode cap forces a drop-and-flush retry, loop so `current_size`,
        // `O_APPEND` offset, and flags are recomputed atomically on re-entry.
        let mut retried_inode_cap = false;
        let (inode_guard, raw_guard, offset) = loop {
            let inode_guard = self.write_lock.lock();
            let raw_guard = self.raw.write();
            fs.ensure_io_healthy()?;

            let current_size = self.size.load(Ordering::Acquire);
            let offset = match mode {
                Ext2WriteMode::Positioned(offset) => offset,
                Ext2WriteMode::Append => current_size,
            };
            if (raw_guard.flags & EXT2_IMMUTABLE_FL) != 0 {
                return Err(FsError::PermDenied);
            }
            if raw_guard.flags & EXT2_UNSUPPORTED_WRITE_LAYOUT_FL != 0 {
                return Err(FsError::NotSupported);
            }
            if (raw_guard.flags & EXT2_APPEND_FL) != 0
                && matches!(mode, Ext2WriteMode::Positioned(_))
                && offset != current_size
            {
                return Err(FsError::PermDenied);
            }
            let end_offset = offset
                .checked_add(data.len() as u64)
                .ok_or(FsError::Invalid)?;
            fs.check_tree_size(&raw_guard, end_offset)?;
            {
                let journal_inum = fs.superblock.read().journal_inum;
                if self.ino == journal_inum {
                    return Err(FsError::PermDenied);
                }
                if fs.journal.lock().is_none() {
                    return Err(FsError::ReadOnly);
                }
            }

            // Sparse writes beyond current EOF fall back to the synchronous
            // ordered-data path so sparse-gap zeroing remains exact.
            if offset > current_size {
                drop(raw_guard);
                let _ = self.flush_dirty_holding_write_lock(&fs)?;
                drop(inode_guard);
                return self.write_mutation(mode, data);
            }

            // Pin canonical Arc in `fs.dirty_inodes` while linked so
            // close()+open() preserves buffered writes.
            if !self.unlinked.load(Ordering::Acquire) {
                if let Some(canonical) = fs.inode_cache.get(self.ino) {
                    if !fs.register_dirty_inode(&canonical)? {
                        drop(raw_guard);
                        drop(inode_guard);
                        if !retried_inode_cap {
                            retried_inode_cap = true;
                            fs.flush_all_dirty_inodes()?;
                            continue;
                        }
                        return self.write_mutation(mode, data);
                    }
                }
            }
            break (inode_guard, raw_guard, offset);
        };

        let mut scratch_opt: Option<Ext2MutationScratch> = None;
        let mut written = 0usize;
        let mut cursor = offset;
        let now_sec = TimeSpec::now().sec as u32;

        while written < data.len() {
            let block_idx = match u32::try_from(cursor / PAGE_SIZE as u64) {
                Ok(idx) => idx,
                Err(_) => {
                    if self.dirty.read().is_empty() {
                        fs.unregister_dirty_inode(self.cache_id);
                    }
                    return if written == 0 {
                        Err(FsError::Invalid)
                    } else {
                        Ok((written, cursor))
                    };
                }
            };
            let off_in_page = (cursor % PAGE_SIZE as u64) as usize;
            let to_copy = cmp::min(PAGE_SIZE - off_in_page, data.len() - written);

            let already_present = {
                let mut dirty = self.dirty.write();
                if let Ok(pos) = dirty
                    .pages
                    .binary_search_by_key(&block_idx, |p| p.block_index)
                {
                    dirty.pages[pos].frame.as_mut_slice()[off_in_page..off_in_page + to_copy]
                        .copy_from_slice(&data[written..written + to_copy]);
                    true
                } else {
                    false
                }
            };

            if !already_present {
                if fs.inc_dirty_pages_total().is_err() {
                    // Hit global dirty cap mid-write: flush and finish remaining
                    // bytes synchronously while STILL holding `inode_guard`.
                    drop(raw_guard);
                    let result = self.finish_buffered_write_synchronously(
                        &fs,
                        offset,
                        written,
                        cursor,
                        &data[written..],
                    );
                    drop(inode_guard);
                    return result;
                }
                let mut frame = match Ext2PageFrame::try_new() {
                    Ok(frame) => frame,
                    Err(_) => {
                        fs.dec_dirty_pages_total(1);
                        drop(raw_guard);
                        let result = self.finish_buffered_write_synchronously(
                            &fs,
                            offset,
                            written,
                            cursor,
                            &data[written..],
                        );
                        drop(inode_guard);
                        return result;
                    }
                };
                let rollback_page = |error: FsError| -> Result<(usize, u64), FsError> {
                    fs.dec_dirty_pages_total(1);
                    if self.dirty.read().is_empty() {
                        fs.unregister_dirty_inode(self.cache_id);
                    }
                    if written == 0 {
                        Err(error)
                    } else {
                        Ok((written, cursor))
                    }
                };
                if to_copy != PAGE_SIZE {
                    let scratch = match scratch_opt.as_mut() {
                        Some(s) => s,
                        None => match Ext2MutationScratch::try_new_admitted(fs.block_size) {
                            Ok(s) => {
                                scratch_opt = Some(s);
                                match scratch_opt.as_mut() {
                                    Some(s) => s,
                                    None => return rollback_page(FsError::NoMem),
                                }
                            }
                            Err(error) => return rollback_page(error),
                        },
                    };
                    let phys_opt =
                        match fs.map_file_block_with_scratch(&raw_guard, block_idx, scratch) {
                            Ok(phys_opt) => phys_opt,
                            Err(error) => return rollback_page(error),
                        };
                    if let Some(phys) = phys_opt {
                        if let Err(error) = fs.read_block(phys, frame.as_mut_slice()) {
                            return rollback_page(error);
                        }
                    }
                }
                frame.as_mut_slice()[off_in_page..off_in_page + to_copy]
                    .copy_from_slice(&data[written..written + to_copy]);

                let mut dirty = self.dirty.write();
                match dirty
                    .pages
                    .binary_search_by_key(&block_idx, |p| p.block_index)
                {
                    Ok(pos) => {
                        dirty.pages[pos].frame = frame;
                        drop(dirty);
                        fs.dec_dirty_pages_total(1);
                    }
                    Err(pos) => {
                        if dirty.pages.try_reserve(1).is_err() {
                            drop(dirty);
                            return rollback_page(FsError::NoMem);
                        }
                        // lint-fallible: PREALLOCATED(try_reserve(1) on previous branch)
                        dirty.pages.insert(
                            pos,
                            Ext2DirtyPage {
                                block_index: block_idx,
                                frame,
                                counted_external: false,
                            },
                        );
                    }
                }
            }

            let chunk_end = match cursor.checked_add(to_copy as u64) {
                Some(end) => end,
                None => {
                    return if written == 0 {
                        Err(FsError::Invalid)
                    } else {
                        Ok((written, cursor))
                    };
                }
            };
            let new_size = self.size.load(Ordering::Acquire).max(chunk_end);
            {
                let mut dirty = self.dirty.write();
                dirty.logical_size = dirty.logical_size.max(new_size);
                dirty.size_dirty = true;
                dirty.ts = now_sec;
                dirty.ts_dirty = true;
            }
            self.size.store(new_size, Ordering::Release);
            let cached_dirty = {
                #[cfg(not(any(test, feature = "host_harness")))]
                let page_copy_opt = {
                    let dirty = self.dirty.read();
                    dirty.find_page(block_idx).map(|p| {
                        let mut copy = [0u8; PAGE_SIZE];
                        copy.copy_from_slice(p.frame.as_slice());
                        copy
                    })
                };
                #[cfg(any(test, feature = "host_harness"))]
                let page_copy_opt: Option<[u8; PAGE_SIZE]> = None;
                self.publish_or_populate_cached_write(
                    cursor,
                    &data[written..written + to_copy],
                    true,
                    page_copy_opt.as_ref().map(|a| a.as_slice()),
                    new_size,
                )
            };
            {
                let mut dirty = self.dirty.write();
                if let Ok(pos) = dirty
                    .pages
                    .binary_search_by_key(&block_idx, |p| p.block_index)
                {
                    let page = &mut dirty.pages[pos];
                    if cached_dirty && page.counted_external {
                        page.counted_external = false;
                        mm::page_cache::sub_external_dirty_pages(1);
                    } else if !cached_dirty && !page.counted_external {
                        page.counted_external = true;
                        mm::page_cache::add_external_dirty_pages(1);
                    }
                }
            }
            written += to_copy;
            cursor = chunk_end;
        }

        drop(raw_guard);
        drop(inode_guard);
        Ok((written, cursor))
    }

    /// Mapped blocks retain the ordered in-place update path, while
    /// holes on a validated Ext3/JBD2 image use one ordered-data transaction
    /// per allocated block. Unsupported geometry is found before the first write. Earlier durable chunks are returned as a POSIX
    /// short-write prefix if a later chunk fails.
    fn write_mutation(&self, mode: Ext2WriteMode, data: &[u8]) -> Result<(usize, u64), FsError> {
        self.write_mutation_inner(mode, data, false, None)
    }

    fn write_mutation_inner(
        &self,
        mode: Ext2WriteMode,
        data: &[u8],
        initializing: bool,
        direct_align: Option<usize>,
    ) -> Result<(usize, u64), FsError> {
        if !initializing && !self.is_file_inner() {
            return Err(FsError::IsDir);
        }
        let fs = self.fs.upgrade().ok_or(FsError::Invalid)?;
        fs.ensure_io_healthy()?;
        if data.is_empty() {
            let offset = match mode {
                Ext2WriteMode::Positioned(offset) => offset,
                Ext2WriteMode::Append => self.size.load(Ordering::Acquire),
            };
            return Ok((0, offset));
        }

        if fs.dev.is_read_only() {
            return Err(FsError::ReadOnly);
        }
        let mut scratch = Ext2MutationScratch::try_new_admitted(fs.block_size)?;
        let _inode_guard = self.write_lock.lock();
        if !initializing && !self.dirty.read().is_empty() {
            let _ =
                self.flush_dirty_holding_write_lock_with_scratch(&fs, &mut scratch, None, None)?;
        }
        let mut raw_guard = self.raw.write();
        // Different inodes can share one inode-table block.  Retaining the
        // filesystem metadata gate across preflight and every inode RMW avoids
        // both pointer-block TOCTOU and lost updates between those inodes.
        let _meta = fs.meta_lock.lock();
        fs.ensure_io_healthy()?;
        if initializing
            && (raw_guard.links_count != 0
                || !matches!(raw_guard.mode & EXT2_S_IFMT, EXT2_S_IFDIR | EXT2_S_IFLNK))
        {
            return Err(FsError::Invalid);
        }
        let current_size = self.size.load(Ordering::Acquire);
        let offset = match mode {
            Ext2WriteMode::Positioned(offset) => offset,
            Ext2WriteMode::Append => current_size,
        };
        if let Some(align) = direct_align {
            if !offset.is_multiple_of(align as u64) || !data.len().is_multiple_of(align) {
                return Err(FsError::Invalid);
            }
        }

        if (raw_guard.flags & EXT2_IMMUTABLE_FL) != 0 {
            return Err(FsError::PermDenied);
        }
        if raw_guard.flags & EXT2_UNSUPPORTED_WRITE_LAYOUT_FL != 0 {
            return Err(FsError::NotSupported);
        }
        if (raw_guard.flags & EXT2_APPEND_FL) != 0
            && matches!(mode, Ext2WriteMode::Positioned(_))
            && offset != current_size
        {
            return Err(FsError::PermDenied);
        }
        let inode_target = fs.inode_write_target(self.ino)?;
        let journal_inum = fs.superblock.read().journal_inum;
        let mut journal_guard = fs.journal.lock();
        let journaled = journal_guard.is_some();
        if !journaled {
            // Defense in depth for any future in-memory constructor that does
            // not pass through `read_super`: refusing before preflight/data I/O
            // is what makes the plain-Ext2 read-only contract real.
            return Err(FsError::ReadOnly);
        }
        if journaled && self.ino == journal_inum {
            return Err(FsError::PermDenied);
        }
        let preflight_raw = *raw_guard;
        fs.check_tree_size(
            &preflight_raw,
            offset
                .checked_add(data.len() as u64)
                .ok_or(FsError::Invalid)?,
        )?;
        preflight_write_range(
            offset,
            data.len(),
            fs.block_size as u64,
            |file_block| match fs.map_file_block_with_scratch(
                &preflight_raw,
                file_block,
                &mut scratch,
            )? {
                Some(physical) => {
                    if fs.is_structural_metadata_block(physical)?
                        || journal_guard
                            .as_ref()
                            .is_some_and(|journal| journal.contains_physical(physical))
                    {
                        return Err(FsError::Invalid);
                    }
                    Ok(true)
                }
                None => Ok(journaled && (file_block as u64) < fs.tree_block_limit()),
            },
        )?;
        if offset > current_size {
            if (preflight_raw.flags & EXT4_EXTENTS_FL) == 0 {
                fs.check_tree_allocation_budget(
                    &preflight_raw,
                    u32::try_from(offset / u64::from(fs.block_size))
                        .map_err(|_| FsError::Invalid)?,
                    &mut scratch,
                )?;
            } else {
                fs.check_allocation_budget(1)?;
            }
        }
        let sparse_gap = fs.preflight_sparse_gap(
            &preflight_raw,
            current_size,
            offset,
            journal_guard.as_ref().ok_or(FsError::ReadOnly)?,
            &mut scratch,
        )?;
        fs.zero_sparse_gap(&sparse_gap, &mut scratch)?;
        // The target backing has served its only purpose.  Destroy it before
        // releasing admission and before the ordinary data/journal loop starts.
        drop(sparse_gap);

        self.write_data_locked(
            &fs,
            &mut raw_guard,
            &mut journal_guard,
            inode_target,
            &mut scratch,
            offset,
            data,
            None,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn write_data_locked(
        &self,
        fs: &Ext2Fs,
        raw_guard: &mut Ext2InodeRaw,
        journal_guard: &mut Option<Ext2Journal>,
        inode_target: InodeWriteTarget,
        scratch: &mut Ext2MutationScratch,
        offset: u64,
        data: &[u8],
        timestamp_override: Option<u32>,
        preserve_mapped_cache: bool,
    ) -> Result<(usize, u64), FsError> {
        let block_size = fs.block_size as usize;
        let mut written = 0usize;
        let mut cursor = offset;
        while written < data.len() {
            let fail = |error: FsError, committed: usize| {
                if committed == 0 {
                    Err(error)
                } else {
                    Ok((committed, offset + committed as u64))
                }
            };
            let file_block =
                u32::try_from(cursor / fs.block_size as u64).map_err(|_| FsError::Invalid)?;
            let offset_in_block = (cursor % fs.block_size as u64) as usize;
            let to_copy = cmp::min(block_size - offset_in_block, data.len() - written);
            let committed_raw = *raw_guard;
            if (committed_raw.flags & EXT4_EXTENTS_FL) != 0 {
                let chunk_end = cursor.checked_add(to_copy as u64).ok_or(FsError::Invalid)?;
                let on_disk_size = if committed_raw.mode & EXT2_S_IFMT == EXT2_S_IFREG {
                    ((committed_raw.size_high_or_dir_acl as u64) << 32)
                        | u64::from(committed_raw.size_lo)
                } else {
                    u64::from(committed_raw.size_lo)
                };
                let published_size = on_disk_size.max(chunk_end);
                let ts = timestamp_override.unwrap_or_else(|| TimeSpec::now().sec as u32);
                let journal = journal_guard.as_mut().ok_or(FsError::ReadOnly)?;
                if let Err(error) = fs.extent_write_chunk_locked(
                    self,
                    raw_guard,
                    journal,
                    inode_target,
                    scratch,
                    cursor,
                    file_block,
                    offset_in_block,
                    &data[written..written + to_copy],
                    published_size,
                    ts,
                ) {
                    return fail(error, written);
                }
                written += to_copy;
                cursor += to_copy as u64;
                continue;
            }
            let phys_block =
                match fs.map_file_block_with_scratch(&committed_raw, file_block, scratch) {
                    Ok(block) => block,
                    Err(error) => return fail(error, written),
                };
            let chunk_end = cursor.checked_add(to_copy as u64).ok_or(FsError::Invalid)?;
            let on_disk_size = if committed_raw.mode & EXT2_S_IFMT == EXT2_S_IFREG {
                ((committed_raw.size_high_or_dir_acl as u64) << 32)
                    | u64::from(committed_raw.size_lo)
            } else {
                u64::from(committed_raw.size_lo)
            };
            let published_size = on_disk_size.max(chunk_end);
            let mut next_raw = committed_raw;
            next_raw.size_lo = published_size as u32;
            next_raw.size_high_or_dir_acl = (published_size >> 32) as u32;
            let ts = timestamp_override.unwrap_or_else(|| TimeSpec::now().sec as u32);
            next_raw.mtime = ts;
            next_raw.ctime = ts;

            if let Some(phys_block) = phys_block {
                // Fast path for coalescing devices: overwriting an already-mapped
                // block without changing a single byte of on-disk inode metadata
                // (same size, same 1-second mtime/ctime, same block map) needs no
                // JBD2 metadata transaction — write the data block and issue one
                // durability flush barrier (matching Linux fdatasync/unchanged-inode
                // semantics while leaving the journal completely clean).
                let metadata_unchanged = fs.dev.supports_coalesced_write()
                    && Ext2Fs::inode_bytes(&next_raw) == Ext2Fs::inode_bytes(&committed_raw);
                if metadata_unchanged {
                    let write_res = if to_copy == block_size {
                        fs.write_block(phys_block, &data[written..written + block_size])
                    } else {
                        let block_buf = scratch.block_mut();
                        if let Err(error) = fs.read_block(phys_block, block_buf) {
                            return fail(error, written);
                        }
                        block_buf[offset_in_block..offset_in_block + to_copy]
                            .copy_from_slice(&data[written..written + to_copy]);
                        fs.write_block(phys_block, block_buf)
                    };
                    if let Err(error) = write_res {
                        if error != FsError::NoMem {
                            fs.io_faulted.store(true, Ordering::Release);
                        }
                        return fail(error, written);
                    }
                    if let Err(error) = fs.flush_device() {
                        fs.io_faulted.store(true, Ordering::Release);
                        return fail(error, written);
                    }
                    self.publish_cached_write_inner(
                        cursor,
                        &data[written..written + to_copy],
                        false,
                        !preserve_mapped_cache,
                    );
                    written += to_copy;
                    cursor += to_copy as u64;
                    continue;
                }

                let batch_full_block = fs.dev.supports_coalesced_write() && to_copy == block_size;
                let ordered_data = if batch_full_block {
                    Some((phys_block, &data[written..written + block_size]))
                } else {
                    let block_buf = scratch.block_mut();
                    if to_copy != block_size {
                        if let Err(error) = fs.read_block(phys_block, block_buf) {
                            return fail(error, written);
                        }
                    }
                    block_buf[offset_in_block..offset_in_block + to_copy]
                        .copy_from_slice(&data[written..written + to_copy]);
                    if let Err(error) = fs.write_block(phys_block, block_buf) {
                        if error != FsError::NoMem {
                            fs.io_faulted.store(true, Ordering::Release);
                        }
                        return fail(error, written);
                    }
                    None
                };
                // Ordered-data barrier: `commit_metadata_transaction_with_data`
                // issues any pipelined data write together with `s_start`,
                // descriptor, and metadata images and flushes strictly before
                // writing the JBD2 commit block, so `phys_block` is stabilized
                // before any commit can become durable.
                let journal = journal_guard.as_mut().ok_or(FsError::ReadOnly)?;
                let transaction_failure = match fs.commit_metadata_transaction_with_data(
                    journal,
                    JournalMetadataPlan::InodeUpdate {
                        inode_number: self.ino,
                        inode_target,
                        old_inode: committed_raw,
                        new_inode: next_raw,
                    },
                    ordered_data,
                    scratch,
                ) {
                    Ok(()) => None,
                    Err(failure) if failure.committed => Some(failure),
                    Err(failure) => {
                        // If `ordered_data` was already submitted (either in the
                        // non-pipelined branch above or before a post-submit
                        // failure), an existing-size overwrite may be visible on
                        // disk while page cache holds old bytes, so poison the
                        // mount. A pre-submission allocation failure on the
                        // pipelined path leaves disk and cache coherent.
                        if failure.poison || ordered_data.is_none() {
                            fs.io_faulted.store(true, Ordering::Release);
                        }
                        return fail(failure.error, written);
                    }
                };
                debug_assert_eq!(next_raw.block, committed_raw.block);
                debug_assert_eq!(next_raw.blocks_lo, committed_raw.blocks_lo);

                *raw_guard = next_raw;
                let logical_size = self.size.load(Ordering::Acquire).max(published_size);
                self.size.store(logical_size, Ordering::Release);
                self.publish_cached_write_inner(
                    cursor,
                    &data[written..written + to_copy],
                    false,
                    !preserve_mapped_cache,
                );
                written += to_copy;
                cursor += to_copy as u64;
                if let Some(failure) = transaction_failure {
                    if failure.poison {
                        fs.io_faulted.store(true, Ordering::Release);
                    }
                    return fail(failure.error, written);
                }
                continue;
            }

            let journal = journal_guard.as_mut().ok_or(FsError::ReadOnly)?;
            if let Err(error) =
                fs.ensure_tree_path(self, raw_guard, file_block, journal, scratch, Some(ts))
            {
                return fail(error, written);
            }
            if raw_guard.blocks_lo != committed_raw.blocks_lo {
                continue;
            }
            let path = match fs.block_path(file_block) {
                Ok(path) => path,
                Err(error) => return fail(error, written),
            };
            let edge = match fs.tree_edge(&committed_raw, file_block, 0, &[], &[], scratch) {
                Ok(edge) => edge,
                Err(error) => return fail(error, written),
            };
            let inode_pointer = edge.parent.is_none().then_some(edge.root);
            let plan = match fs.plan_direct_allocation(
                self.ino,
                &committed_raw,
                next_raw,
                file_block,
                inode_pointer,
                inode_target,
                journal,
                scratch,
            ) {
                Ok(plan) => plan,
                Err(error) => return fail(error, written),
            };
            debug_assert_eq!(plan.file_block, file_block);
            let tree_plan = match fs.tree_metadata_plan(&plan, edge, tree::ATTACH, journal) {
                Ok(plan) => plan,
                Err(error) => return fail(error, written),
            };
            let indirect_plan;
            let metadata_plan = if path.depth > 1 {
                JournalMetadataPlan::Tree(&tree_plan)
            } else if path.depth == 1 {
                indirect_plan = match fs.indirect_data_plan(
                    &plan,
                    committed_raw.block[EXT2_IND_BLOCK],
                    journal,
                ) {
                    Ok(plan) => plan,
                    Err(error) => return fail(error, written),
                };
                JournalMetadataPlan::IndirectData {
                    plan: &indirect_plan,
                    freeing: false,
                }
            } else {
                JournalMetadataPlan::DirectAllocation(&plan)
            };

            // Ordered-data rule: initialize the complete new block before the
            // metadata transaction runs; `commit_metadata_transaction_with_data`
            // issues its pre-commit `flush_device()` strictly before writing
            // the JBD2 commit block, stabilizing the new data block before any
            // metadata can make it reachable.
            let batch_full_block = fs.dev.supports_coalesced_write() && to_copy == block_size;
            let ordered_data = if batch_full_block {
                Some((plan.phys_block, &data[written..written + block_size]))
            } else {
                let block_buf = scratch.block_mut();
                block_buf.fill(0);
                block_buf[offset_in_block..offset_in_block + to_copy]
                    .copy_from_slice(&data[written..written + to_copy]);
                if let Err(error) = fs.write_block(plan.phys_block, block_buf) {
                    return fail(error, written);
                }
                None
            };

            let transaction_failure = match fs.commit_metadata_transaction_with_data(
                journal,
                metadata_plan,
                ordered_data,
                scratch,
            ) {
                Ok(()) => None,
                Err(failure) if failure.committed => Some(failure),
                Err(failure) => {
                    if failure.poison {
                        fs.io_faulted.store(true, Ordering::Release);
                    }
                    return fail(failure.error, written);
                }
            };

            // The commit is durable at this point even when checkpoint or log
            // clearing subsequently failed. Publish exactly the state recovery
            // will reconstruct, count this chunk, then fail-stop the mount.
            fs.superblock.write().free_blocks_count = plan.new_super_free_blocks;
            fs.group_descs.write()[plan.group] = plan.new_group_desc;
            *raw_guard = plan.new_inode;
            let logical_size = self.size.load(Ordering::Acquire).max(published_size);
            self.size.store(logical_size, Ordering::Release);
            self.publish_cached_write_inner(
                cursor,
                &data[written..written + to_copy],
                false,
                !preserve_mapped_cache,
            );
            written += to_copy;
            cursor += to_copy as u64;

            if let Some(failure) = transaction_failure {
                if failure.poison {
                    fs.io_faulted.store(true, Ordering::Release);
                }
                return fail(failure.error, written);
            }
        }
        Ok((written, cursor))
    }

    /// Convert raw mode to FileType
    fn file_type(&self) -> FileType {
        match self.raw.read().mode & EXT2_S_IFMT {
            EXT2_S_IFREG => FileType::Regular,
            EXT2_S_IFDIR => FileType::Directory,
            EXT2_S_IFLNK => FileType::Symlink,
            _ => FileType::Regular, // Default
        }
    }
}

impl Inode for Ext2Inode {
    fn ino(&self) -> u64 {
        self.ino as u64
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Invalid)?;
        fs.ensure_io_healthy()?;
        let raw_guard = self.raw.read();
        let raw = *raw_guard;
        let (mtime, ctime) = {
            let dirty = self.dirty.read();
            if dirty.ts_dirty {
                (dirty.ts, dirty.ts)
            } else {
                (raw.mtime, raw.ctime)
            }
        };
        drop(raw_guard);
        let size = self.size.load(Ordering::Acquire);
        let (uid, gid) = raw.owner_ids(fs.superblock.read().creator_os);

        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino as u64,
            mode: FileMode::new(self.file_type(), raw.mode & 0o7777),
            nlink: raw.links_count as u32,
            uid,
            gid,
            rdev: 0,
            size,
            blksize: fs.block_size,
            blocks: raw.blocks_lo as u64,
            atime: TimeSpec::new(decode_ext2_timestamp(raw.atime), 0),
            mtime: TimeSpec::new(decode_ext2_timestamp(mtime), 0),
            ctime: TimeSpec::new(decode_ext2_timestamp(ctime), 0),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Invalid)?;
        fs.ensure_io_healthy()?;
        let canonical = fs.inode_cache.get(self.ino).ok_or(FsError::Invalid)?;
        if !Arc::ptr_eq(&self, &canonical) {
            // Every Ext2Inode entering VFS must be the cache's canonical object.
            // Fail closed instead of manufacturing another stale wrapper.
            return Err(FsError::Invalid);
        }
        drop(canonical);

        // Directories can only be opened for read-only operations (getdents64)
        if self.is_dir_inner() {
            if flags.is_writable() {
                return Err(FsError::IsDir);
            }
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }

        // Regular files must use the shared-offset FileHandle so
        // O_APPEND reaches Ext2Inode::append_write.
        let inode: Arc<dyn Inode> = self;
        let prepared = if flags.is_writable() && !flags.is_path() {
            let guard = crate::traits::InodeWriteGuard::try_acquire(&inode)?;
            prepared.with_inode_write_guard(Some(guard))
        } else {
            prepared
        };
        Ok(prepared.finalize(inode, flags, true))
    }

    fn is_dir(&self) -> bool {
        self.is_dir_inner()
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Invalid)?;
        fs.ensure_io_healthy()?;
        if !self.is_dir_inner() {
            return Err(FsError::NotDir);
        }

        let file_size = self.size.load(Ordering::Acquire);
        let raw_guard = self.raw.read();
        let raw = *raw_guard;
        if raw.links_count == 0 {
            return Ok(None);
        }
        let _meta = fs.meta_lock.lock();
        fs.ensure_io_healthy()?;
        let block_size = fs.block_size as u64;
        // Fallible directory lookup buffer allocation (up to 64 KiB).
        let mut block_buf = Vec::new();
        block_buf
            .try_reserve_exact(fs.block_size as usize)
            .map_err(|_| FsError::NoMem)?;
        // lint-fallible: PREALLOCATED(exact try_reserve_exact on the line above)
        block_buf.resize(fs.block_size as usize, 0u8);
        let min_rec = size_of::<Ext2DirEntryHead>();

        // read the inode count ONCE here instead of re-acquiring the
        // superblock read lock for every candidate entry (previously O(N) lock
        // acquisitions per call, O(N^2) across a full enumeration).
        let inodes_count = fs.superblock.read().inodes_count;

        // `offset` is now an OPAQUE BYTE OFFSET into the directory
        // file (the resume cookie), not a logical entry index. Each call resumes
        // near `target` instead of rescanning from byte 0, turning a full
        // enumeration from O(N^2) into O(N) (bounded per call by one block's
        // worth of records). The cookie stays internal: `sys_getdents64` writes
        // `d_off` as the in-buffer position and persists this cookie as the dir
        // fd offset, so no userspace ABI changes.
        let target = offset as u64;
        if target >= file_size {
            return Ok(None);
        }

        // Begin parsing at the START of the block CONTAINING `target` and walk
        // records forward. ext2 directory records never cross block boundaries,
        // so the first record of every block sits at offset 0. Walking from the
        // block boundary lets us (a) reject a malicious `lseek` to a mid-record
        // offset (it will not coincide with any record boundary -> Invalid)
        // rather than misparsing arbitrary bytes as a directory entry, and
        // (b) keep the per-call cost bounded to a single block.
        let mut current_offset = target - (target % block_size);
        let mut loaded_block: Option<u32> = None;

        while current_offset < file_size {
            let file_block_u64 = current_offset / block_size;
            // Use try_from instead of truncating cast
            let file_block = u32::try_from(file_block_u64).map_err(|_| FsError::Invalid)?;
            let offset_in_block = (current_offset % block_size) as usize;

            // (Re)load the block only when we enter a new one.
            if loaded_block != Some(file_block) {
                match fs.map_file_block(&raw, file_block)? {
                    Some(phys) => fs.read_block(phys, &mut block_buf)?,
                    None => block_buf.fill(0),
                }
                loaded_block = Some(file_block);
            }

            let data = &block_buf[offset_in_block..];
            if data.len() < min_rec {
                break;
            }

            // Use read_unaligned to avoid UB from unaligned access.
            // Vec<u8> only guarantees 1-byte alignment, but Ext2DirEntryHead
            // contains u32/u16 fields that may require higher alignment.
            let head: Ext2DirEntryHead =
                unsafe { core::ptr::read_unaligned(data.as_ptr() as *const _) };

            // A zero rec_len inside file_size is malformed (a
            // well-formed ext2 directory pads the last record of each block to
            // the block end, so current_offset reaches file_size exactly). With
            // byte-offset cookies, treating it as silent EOF would let a crafted
            // image / malicious lseek into a zero-filled block truncate the
            // enumeration; reject it instead. Only `target >= file_size`
            // (checked above) legitimately ends iteration.
            if head.rec_len == 0 {
                return Err(FsError::Invalid);
            }

            // Validate rec_len against buffer boundaries
            let rec_len = head.rec_len as usize;
            if rec_len < min_rec || offset_in_block + rec_len > block_buf.len() {
                return Err(FsError::Invalid);
            }

            let next_offset = current_offset + head.rec_len as u64;

            // Records before the resume point are only walked to
            // validate that `target` lands on a real record boundary. If `target`
            // falls strictly inside this record, the cookie is mid-record (e.g. a
            // crafted lseek) and is rejected rather than misparsed.
            if current_offset < target {
                if next_offset > target {
                    return Err(FsError::Invalid);
                }
                current_offset = next_offset;
                continue;
            }

            // Validate inode against inodes_count to reject crafted
            // images with out-of-range inode numbers. inode==0 marks a deleted
            // slot; both cases are skipped (advance to the next record).
            if head.inode != 0 && head.inode <= inodes_count && head.name_len > 0 {
                // Validate name_len before accessing
                if (head.name_len as usize) > rec_len.saturating_sub(min_rec) {
                    return Err(FsError::Invalid);
                }
                let name_bytes = &data[min_rec..min_rec + head.name_len as usize];
                let name = fallible_lossy_name(name_bytes)?;

                // One allocation-bound gate for every live dirent.
                // `read_inode_raw` first proves the bitmap bit, then loads the
                // inode. Deriving the type from mode also prevents a crafted
                // known d_type from contradicting the authoritative inode.
                let raw_inode = fs.read_inode_raw(head.inode)?;
                let actual_type = match raw_inode.mode & EXT2_S_IFMT {
                    EXT2_S_IFREG => FileType::Regular,
                    EXT2_S_IFDIR => FileType::Directory,
                    EXT2_S_IFLNK => FileType::Symlink,
                    0x2000 => FileType::CharDevice,
                    0x6000 => FileType::BlockDevice,
                    0x1000 => FileType::Fifo,
                    0xC000 => FileType::Socket,
                    _ => return Err(FsError::Invalid),
                };

                let advertised_type = match head.file_type {
                    // EXT2_FT_UNKNOWN trusts the allocation-bound inode mode.
                    0 => actual_type,
                    EXT2_FT_REG_FILE => FileType::Regular,
                    EXT2_FT_DIR => FileType::Directory,
                    EXT2_FT_SYMLINK => FileType::Symlink,
                    EXT2_FT_CHRDEV => FileType::CharDevice,
                    EXT2_FT_BLKDEV => FileType::BlockDevice,
                    // Map FIFO/SOCK to correct FileType variants
                    // instead of silently defaulting to Regular.
                    EXT2_FT_FIFO => FileType::Fifo,
                    EXT2_FT_SOCK => FileType::Socket,
                    _ => return Err(FsError::Invalid),
                };
                if advertised_type != actual_type {
                    return Err(FsError::Invalid);
                }
                let file_type = actual_type;

                // Return the byte offset of the NEXT record as the
                // resume cookie; the next call starts exactly here.
                return Ok(Some((
                    usize::try_from(next_offset).map_err(|_| FsError::Invalid)?,
                    DirEntry {
                        name,
                        ino: head.inode as u64,
                        file_type,
                    },
                )));
            }

            current_offset = next_offset;
        }

        Ok(None)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Invalid)?;
        fs.ensure_io_healthy()?;
        let raw = self.raw.read();
        match raw.mode & EXT2_S_IFMT {
            EXT2_S_IFREG => {}
            EXT2_S_IFLNK if raw.blocks_lo == 0 && raw.size_lo < 60 => {
                let start = usize::try_from(offset)
                    .unwrap_or(usize::MAX)
                    .min(raw.size_lo as usize);
                let len = buf.len().min(raw.size_lo as usize - start);
                for (index, byte) in buf[..len].iter_mut().enumerate() {
                    let source = start + index;
                    *byte = (raw.block[source / 4] >> ((source % 4) * 8)) as u8;
                }
                return Ok(len);
            }
            EXT2_S_IFLNK => {}
            _ => return Err(FsError::IsDir),
        }
        drop(raw);
        self.read_file_at(offset, buf)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        self.write_mutation(Ext2WriteMode::Positioned(offset), data)
            .map(|(written, _)| written)
    }

    fn write_buffered_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        self.write_buffered_mutation(Ext2WriteMode::Positioned(offset), data)
            .map(|(written, _)| written)
    }

    fn append_write(&self, data: &[u8]) -> Result<(usize, u64), FsError> {
        self.write_mutation(Ext2WriteMode::Append, data)
    }

    fn append_write_buffered(&self, data: &[u8]) -> Result<(usize, u64), FsError> {
        self.write_buffered_mutation(Ext2WriteMode::Append, data)
    }

    fn direct_io_align(&self) -> Option<usize> {
        if !self.is_file_inner() {
            return None;
        }
        let fs = self.fs.upgrade()?;
        Some((fs.dev.sector_size() as usize).max(512))
    }

    fn read_direct_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        self.read_direct_at_impl(offset, buf)
    }

    fn write_direct_at(&self, offset: u64, data: &[u8], sync: bool) -> Result<usize, FsError> {
        self.write_direct_at_impl(offset, data, sync)
    }

    fn append_write_direct(&self, data: &[u8], sync: bool) -> Result<(usize, u64), FsError> {
        self.append_write_direct_impl(data, sync)
    }

    fn supports_readahead(&self) -> bool {
        self.is_file_inner()
            && self
                .fs
                .upgrade()
                .is_some_and(|fs| fs.is_cache_healthy() && fs.block_size as usize == PAGE_SIZE)
    }

    fn readahead_pages(
        &self,
        start_page: u64,
        nr_pages: u32,
        async_marker_offset: Option<u32>,
        owner_cgroup_id: u64,
    ) -> usize {
        self.readahead_pages_inner(
            start_page,
            nr_pages,
            async_marker_offset,
            owner_cgroup_id,
            page_cache::alloc_page_cache_pfn,
        )
    }

    fn evict_cached_range(&self, start_page: u64, end_page: u64) -> usize {
        PAGE_CACHE.invalidate_range(self.cache_id, start_page, end_page)
    }

    fn check_and_clear_readahead_marker(&self, start_page: u64, end_page: u64) -> bool {
        PAGE_CACHE.check_and_clear_readahead_marker(self.cache_id, start_page, end_page)
    }

    fn flush_buffered(&self) -> Result<(), FsError> {
        let _ = self.flush_dirty_to_disk()?;
        Ok(())
    }

    fn has_writable_shared_mappings(&self) -> bool {
        self.shared_mmap_count.load(Ordering::SeqCst) > 0
    }

    fn try_get_write_access(&self) -> Result<(), FsError> {
        crate::traits::inode_write_count_try_get(&self.write_count)
    }

    fn put_write_access(&self) {
        crate::traits::inode_write_count_put(&self.write_count);
    }

    fn try_deny_write_access(&self) -> Result<(), FsError> {
        crate::traits::inode_write_count_try_deny(&self.write_count)
    }

    fn allow_write_access(&self) {
        crate::traits::inode_write_count_allow(&self.write_count);
    }

    fn is_write_denied(&self) -> bool {
        self.write_count.load(Ordering::SeqCst) < 0
    }

    fn mmap_shared_attach(&self) {
        let _ = self
            .shared_mmap_count
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1));
    }

    fn mmap_shared_detach(&self) {
        let _ = self
            .shared_mmap_count
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| {
                Some(c.saturating_sub(1))
            });
    }

    fn mmap_get_page(&self, page_index: u64) -> Result<Arc<PageCacheEntry>, FsError> {
        let fs = self.fs.upgrade().ok_or(FsError::Invalid)?;
        fs.ensure_io_healthy()?;
        if !self.dirty.read().pages.is_empty() {
            let _ = self.flush_dirty_to_disk()?;
        }
        let block_size = fs.block_size as usize;
        let cache_inode_id = self.cache_id;
        let raw_guard = self.raw.read();
        fs.ensure_io_healthy()?;
        let raw_inode = *raw_guard;
        if (raw_inode.mode & EXT2_S_IFMT) != EXT2_S_IFREG {
            return Err(FsError::Invalid);
        }
        let file_size = self.size.load(Ordering::Acquire);
        let page_cache_owner = kernel_core::process::current_cgroup_id().unwrap_or(0);
        let fs_for_io = fs.clone();
        let alloc_pfn = page_cache::alloc_page_cache_pfn;
        let page = page_cache::read_page(
            cache_inode_id,
            page_index,
            page_cache_owner,
            |cgroup_id, bytes| kernel_core::cgroup::try_charge_memory(cgroup_id, bytes).is_ok(),
            kernel_core::cgroup::uncharge_memory,
            alloc_pfn,
            |page_entry: &PageCacheEntry| {
                #[cfg(not(any(test, feature = "host_harness")))]
                {
                    let page_phys = page_entry.physical_address();
                    let page_virt = (page_phys + PHYSICAL_MEMORY_OFFSET) as *mut u8;
                    if block_size == PAGE_SIZE {
                        if let Ok(block_idx) = u32::try_from(page_entry.index) {
                            let dirty_guard = self.dirty.read();
                            if let Some(dirty_page) = dirty_guard.find_page(block_idx) {
                                // SAFETY: `page_entry` owns a 4 KiB direct-mapped frame under `io_lock`.
                                let dst = unsafe {
                                    core::slice::from_raw_parts_mut(page_virt, PAGE_SIZE)
                                };
                                Self::copy_eof_zeroed_page(
                                    dirty_page.frame.as_slice(),
                                    file_size,
                                    page_entry.index,
                                    dst,
                                );
                                return Ok(());
                            }
                        }
                    }
                    unsafe {
                        core::ptr::write_bytes(page_virt, 0, PAGE_SIZE);
                    }
                    let page_start_offset = page_entry.index * PAGE_SIZE as u64;
                    let mut filled = 0usize;
                    while filled < PAGE_SIZE {
                        let global_offset = page_start_offset + filled as u64;
                        if global_offset >= file_size {
                            break;
                        }
                        let file_block =
                            u32::try_from(global_offset / block_size as u64).map_err(|_| ())?;
                        let offset_in_block = (global_offset % block_size as u64) as usize;
                        let mut block_buf = Vec::new();
                        page_cache::try_reserve_scratch_buf(&mut block_buf, block_size)?;
                        block_buf.resize(block_size, 0u8);
                        let phys_block = match fs_for_io.map_file_block(&raw_inode, file_block) {
                            Ok(Some(b)) => Some(b),
                            Ok(None) => None,
                            Err(_) => return Err(()),
                        };
                        if let Some(phys) = phys_block {
                            if fs_for_io.read_block(phys, &mut block_buf).is_err() {
                                return Err(());
                            }
                        }
                        let bytes_left_in_block = block_size.saturating_sub(offset_in_block);
                        let bytes_left_in_page = PAGE_SIZE - filled;
                        let bytes_left_in_file = (file_size - global_offset) as usize;
                        let chunk = cmp::min(
                            cmp::min(bytes_left_in_block, bytes_left_in_page),
                            bytes_left_in_file,
                        );
                        if chunk == 0 {
                            break;
                        }
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                block_buf.as_ptr().add(offset_in_block),
                                page_virt.add(filled),
                                chunk,
                            );
                        }
                        filled += chunk;
                    }
                }
                #[cfg(any(test, feature = "host_harness"))]
                {
                    let _ = (page_entry, &fs_for_io, block_size, file_size, &raw_inode);
                }
                Ok(())
            },
        )
        .ok_or(FsError::Io)?;
        page.put();
        drop(raw_guard);
        Ok(page)
    }

    fn mmap_sync_page(
        &self,
        page_index: u64,
        page: &PageCacheEntry,
        sync_to_disk: bool,
    ) -> Result<(), FsError> {
        let mut tmp = [0u8; PAGE_SIZE];
        #[cfg(not(any(test, feature = "host_harness")))]
        {
            let page_virt = (page.physical_address() + PHYSICAL_MEMORY_OFFSET) as *const u8;
            unsafe {
                core::ptr::copy_nonoverlapping(page_virt, tmp.as_mut_ptr(), PAGE_SIZE);
            }
        }
        let page_off = page_index
            .checked_mul(PAGE_SIZE as u64)
            .ok_or(FsError::Invalid)?;
        let file_size = self.size.load(Ordering::Acquire);
        let valid_len = file_size.saturating_sub(page_off).min(PAGE_SIZE as u64) as usize;
        if valid_len > 0 {
            if sync_to_disk {
                let _ = self.write_at(page_off, &tmp[..valid_len])?;
                PAGE_CACHE.clear_dirty(page);
                mm::page_cache::record_pages_written(1);
            } else {
                let _ = self.write_buffered_at(page_off, &tmp[..valid_len])?;
            }
        } else if sync_to_disk {
            PAGE_CACHE.clear_dirty(page);
        }
        Ok(())
    }

    fn mmap_sync_file(&self) -> Result<(), FsError> {
        let _ = self.flush_dirty_to_disk()?;
        let fs = self.fs.upgrade().ok_or(FsError::Invalid)?;
        fs.sync()
    }

    fn truncate(&self, len: u64) -> Result<(), FsError> {
        self.truncate_mutation(len)
    }

    fn fallocate(&self, mode: i32, offset: u64, len: u64) -> Result<(), FsError> {
        const FALLOC_FL_KEEP_SIZE: i32 = 0x01;
        const FALLOC_FL_PUNCH_HOLE: i32 = 0x02;
        const FALLOC_FL_ZERO_RANGE: i32 = 0x10;
        const FALLOC_FL_SUPPORTED: i32 =
            FALLOC_FL_KEEP_SIZE | FALLOC_FL_PUNCH_HOLE | FALLOC_FL_ZERO_RANGE;

        if (mode & !FALLOC_FL_SUPPORTED) != 0 {
            return Err(FsError::NotSupported);
        }
        let keep_size = (mode & FALLOC_FL_KEEP_SIZE) != 0;
        let punch_hole = (mode & FALLOC_FL_PUNCH_HOLE) != 0;
        let zero_range = (mode & FALLOC_FL_ZERO_RANGE) != 0;
        if punch_hole && (!keep_size || zero_range) {
            return Err(FsError::NotSupported);
        }
        if !self.is_file_inner() {
            return Err(FsError::IsDir);
        }
        let end = offset.checked_add(len).ok_or(FsError::Invalid)?;

        let fs = self.fs.upgrade().ok_or(FsError::Invalid)?;
        fs.ensure_io_healthy()?;
        if fs.dev.is_read_only() {
            return Err(FsError::ReadOnly);
        }
        if fs.journal.lock().is_none() {
            return Err(FsError::ReadOnly);
        }
        {
            let raw_guard = self.raw.read();
            if raw_guard.flags & (EXT2_IMMUTABLE_FL | EXT2_APPEND_FL) != 0 {
                return Err(FsError::PermDenied);
            }
            if raw_guard.flags & EXT2_UNSUPPORTED_WRITE_LAYOUT_FL != 0 {
                return Err(FsError::NotSupported);
            }
            let journal_inum = fs.superblock.read().journal_inum;
            if self.ino == journal_inum {
                return Err(FsError::PermDenied);
            }
            fs.check_tree_size(&raw_guard, end)?;
        }

        // Grow-only extension serialized under `self.write_lock` (never truncates
        // downward and never overwrites concurrent writers' bytes).
        if !keep_size && end > 0 {
            self.truncate_mutation_inner(end, false, true)?;
        }

        if punch_hole || zero_range {
            let cur_size = self.size.load(Ordering::Acquire);
            let zero_end = end.min(cur_size);
            let zeros = [0u8; 4096];
            let mut pos = offset;
            let mut since_yield: u64 = 0;
            while pos < zero_end {
                if let Some(pid) = kernel_core::current_pid() {
                    if kernel_core::process::wait_should_abort(pid)
                        || kernel_core::signal::has_deliverable_signal(pid)
                    {
                        return Err(FsError::Interrupted);
                    }
                }
                let chunk = ((zero_end - pos) as usize).min(zeros.len());
                let written = self.write_at(pos, &zeros[..chunk])?;
                if written == 0 {
                    break;
                }
                pos = pos.saturating_add(written as u64);
                since_yield += written as u64;
                if since_yield >= 65536 {
                    since_yield = 0;
                    kernel_core::reschedule_if_needed();
                }
            }
        }
        Ok(())
    }

    fn setattr(
        &self,
        attr: &crate::types::SetAttr,
        _context: &crate::topology::MutationContext<'_>,
    ) -> Result<(), FsError> {
        self.setattr_mutation(attr)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod barrier_tests {
    use super::*;
    use block::{BlockError, DurabilityGuarantee};
    use core::sync::atomic::AtomicUsize;

    struct BarrierDevice {
        durability: DurabilityGuarantee,
        read_only: bool,
        flushes: AtomicUsize,
        transient_failures: AtomicUsize,
        hard_failure: AtomicBool,
        poison_during_flush: Mutex<Weak<Ext2Fs>>,
    }

    impl BlockDevice for BarrierDevice {
        fn name(&self) -> &str {
            "ext2-st-k4-barrier"
        }
        fn capacity_sectors(&self) -> u64 {
            1
        }
        fn submit_bio(&self, _bio: block::Bio) -> Result<(), BlockError> {
            Err(BlockError::NotSupported)
        }
        fn is_read_only(&self) -> bool {
            self.read_only
        }
        fn durability(&self) -> DurabilityGuarantee {
            self.durability
        }
        fn flush(&self) -> Result<(), BlockError> {
            // lint-fetch-add: allow (test-only call counter)
            self.flushes.fetch_add(1, Ordering::SeqCst);
            if let Some(fs) = self.poison_during_flush.lock().upgrade() {
                fs.io_faulted.store(true, Ordering::Release);
            }
            if self.hard_failure.load(Ordering::SeqCst) {
                return Err(BlockError::Io);
            }
            if self
                .transient_failures
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
                    left.checked_sub(1)
                })
                .is_ok()
            {
                return Err(BlockError::Busy);
            }
            Ok(())
        }
    }

    fn fixture(
        durability: DurabilityGuarantee,
        read_only: bool,
    ) -> (Arc<BarrierDevice>, Arc<Ext2Fs>) {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let device = Arc::try_new(BarrierDevice {
            durability,
            read_only,
            flushes: AtomicUsize::new(0),
            transient_failures: AtomicUsize::new(0),
            hard_failure: AtomicBool::new(false),
            poison_during_flush: Mutex::new(Weak::new()),
        })
        .expect("barrier device");
        let dev: Arc<dyn BlockDevice> = device.clone();
        // SAFETY: Ext2Superblock contains only integers and byte arrays, for which
        // all-zero is valid. Barrier paths never consult the superblock.
        let superblock: Ext2Superblock = unsafe { core::mem::zeroed() };
        let fs = Arc::try_new(Ext2Fs {
            fs_id: crate::identity::allocate_fs_id().expect("filesystem ID"),
            dev,
            superblock: RwLock::new(superblock),
            group_descs: RwLock::new(Vec::new()),
            block_size: 4096,
            sector_size: 512,
            blocks_count: 1,
            blocks_per_group: 1,
            inodes_per_group: 1,
            inode_size: size_of::<Ext2InodeRaw>() as u16,
            root: RwLock::new(None),
            inode_cache: WeakArcCache::new(),
            orphan_lock: Mutex::new(()),
            meta_lock: Mutex::new(()),
            journal: Mutex::new(None),
            resize_reserved_blocks: RwLock::new(Vec::new()),
            io_faulted: AtomicBool::new(false),
            mapping_bytes: AtomicUsize::new(0),
            self_ref: Mutex::new(None),
            meta_cache: Mutex::new(MetadataBlockCache::new()),
            meta_cache_enabled: AtomicBool::new(false),
            pending_checkpoint: Mutex::new(PendingCheckpointBuffer::new()),
            pending_checkpoint_count: AtomicUsize::new(0),
            last_sync_ms: AtomicU64::new(0),
            dirty_pages_total: AtomicUsize::new(0),
            dirty_inodes: Mutex::new(Vec::new()),
            group_desc_size: size_of::<Ext2GroupDesc>(),
            _mount_lease: None,
        })
        .expect("synthetic ext2 filesystem");
        (device, fs)
    }

    fn poisoned(fs: &Ext2Fs) -> bool {
        fs.io_faulted.load(Ordering::Acquire)
    }

    #[test]
    fn success_requires_one_barrier_after_entry() {
        let (device, fs) = fixture(DurabilityGuarantee::FlushBarrier, false);
        assert_eq!(FileSystem::sync(&*fs), Ok(()));
        assert_eq!(device.flushes.load(Ordering::SeqCst), 1);
        assert_eq!(FileSystem::sync(&*fs), Ok(()));
        assert_eq!(device.flushes.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn a_device_without_a_guarantee_is_never_acknowledged() {
        let (device, fs) = fixture(DurabilityGuarantee::Unsupported, false);
        assert_eq!(FileSystem::sync(&*fs), Err(FsError::Io));
        assert_eq!(device.flushes.load(Ordering::SeqCst), 0);
        assert!(!poisoned(&fs));
    }

    #[test]
    fn a_read_only_mount_has_nothing_to_flush() {
        let (device, fs) = fixture(DurabilityGuarantee::FlushBarrier, true);
        assert_eq!(FileSystem::sync(&*fs), Ok(()));
        assert_eq!(device.flushes.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_poisoned_mount_fails_without_a_barrier() {
        let (device, fs) = fixture(DurabilityGuarantee::FlushBarrier, false);
        fs.io_faulted.store(true, Ordering::Release);
        assert_eq!(FileSystem::sync(&*fs), Err(FsError::Io));
        assert_eq!(FileSystem::check_io_health(&*fs), Err(FsError::Io));
        assert_eq!(device.flushes.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn poison_set_during_the_barrier_is_reported() {
        let (device, fs) = fixture(DurabilityGuarantee::FlushBarrier, false);
        *device.poison_during_flush.lock() = Arc::downgrade(&fs);
        assert_eq!(FileSystem::sync(&*fs), Err(FsError::Io));
        assert_eq!(device.flushes.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn transient_failures_retry_a_bounded_number_of_times_without_poison() {
        let (device, fs) = fixture(DurabilityGuarantee::FlushBarrier, false);
        device.transient_failures.store(3, Ordering::SeqCst);
        assert_eq!(FileSystem::sync(&*fs), Ok(()));
        assert_eq!(device.flushes.load(Ordering::SeqCst), 4);

        device.flushes.store(0, Ordering::SeqCst);
        device
            .transient_failures
            .store(usize::MAX, Ordering::SeqCst);
        assert_eq!(FileSystem::sync(&*fs), Err(FsError::Io));
        assert_eq!(device.flushes.load(Ordering::SeqCst), 4);
        assert!(!poisoned(&fs));
    }

    #[test]
    fn a_failed_barrier_is_reported_once_and_does_not_poison() {
        let (device, fs) = fixture(DurabilityGuarantee::FlushBarrier, false);
        device.hard_failure.store(true, Ordering::SeqCst);
        assert_eq!(FileSystem::sync(&*fs), Err(FsError::Io));
        assert_eq!(device.flushes.load(Ordering::SeqCst), 1);
        assert!(!poisoned(&fs));

        device.hard_failure.store(false, Ordering::SeqCst);
        assert_eq!(FileSystem::sync(&*fs), Ok(()));
    }
}

#[cfg(test)]
mod ext2_fastpath_tests {
    use super::*;
    use block::{BlockError, DurabilityGuarantee};
    use core::sync::atomic::AtomicUsize;

    const BLK: usize = 4096;
    const TOTAL_BLOCKS: usize = 64;
    const JOURNAL_INO: u32 = 8;
    const FILE_INO: u32 = 12;
    const JOURNAL_FIRST_PHYS: u32 = 6;
    const JOURNAL_LEN: u32 = 12;
    const FIRST_FREE_BLOCK: u32 = 18;

    struct CoalescingState {
        live: Vec<u8>,
        durable: Vec<u8>,
    }

    struct CoalescingCrashDevice {
        state: Mutex<CoalescingState>,
        reads: AtomicUsize,
        writes: AtomicUsize,
        batch_writes: AtomicUsize,
        flushes: AtomicUsize,
        fail_writes: AtomicBool,
        fail_read_sector: AtomicU64,
    }

    impl CoalescingCrashDevice {
        fn new(image: Vec<u8>) -> Self {
            Self {
                state: Mutex::new(CoalescingState {
                    live: image.clone(),
                    durable: image,
                }),
                reads: AtomicUsize::new(0),
                writes: AtomicUsize::new(0),
                batch_writes: AtomicUsize::new(0),
                flushes: AtomicUsize::new(0),
                fail_writes: AtomicBool::new(false),
                fail_read_sector: AtomicU64::new(u64::MAX),
            }
        }

        fn reset_counters(&self) {
            self.reads.store(0, Ordering::SeqCst);
            self.writes.store(0, Ordering::SeqCst);
            self.batch_writes.store(0, Ordering::SeqCst);
            self.flushes.store(0, Ordering::SeqCst);
        }

        fn durable_snapshot(&self) -> Vec<u8> {
            self.state.lock().durable.clone()
        }
    }

    impl BlockDevice for CoalescingCrashDevice {
        fn name(&self) -> &str {
            "ext2-coalescing-test"
        }

        fn sector_size(&self) -> u32 {
            512
        }

        fn max_sectors_per_bio(&self) -> u32 {
            128
        }

        fn capacity_sectors(&self) -> u64 {
            (self.state.lock().live.len() / 512) as u64
        }

        fn submit_bio(&self, _bio: block::Bio) -> Result<(), BlockError> {
            Err(BlockError::NotSupported)
        }

        fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
            // lint-fetch-add: allow (test-only counter)
            self.reads.fetch_add(1, Ordering::SeqCst);
            if sector == self.fail_read_sector.load(Ordering::SeqCst) {
                return Err(BlockError::Io);
            }
            let start = (sector as usize) * 512;
            let state = self.state.lock();
            buf.copy_from_slice(&state.live[start..start + buf.len()]);
            Ok(buf.len())
        }

        fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
            if self.fail_writes.load(Ordering::SeqCst) {
                return Err(BlockError::Io);
            }
            // lint-fetch-add: allow (test-only counter)
            self.writes.fetch_add(1, Ordering::SeqCst);
            let start = (sector as usize) * 512;
            let mut state = self.state.lock();
            state.live[start..start + buf.len()].copy_from_slice(buf);
            Ok(buf.len())
        }

        fn write_batch_sync(&self, writes: &[(u64, &[u8])]) -> Result<(), BlockError> {
            if self.fail_writes.load(Ordering::SeqCst) {
                return Err(BlockError::Io);
            }
            // lint-fetch-add: allow (test-only counter)
            self.batch_writes.fetch_add(1, Ordering::SeqCst);
            let mut state = self.state.lock();
            for &(sector, buf) in writes {
                let start = (sector as usize) * 512;
                state.live[start..start + buf.len()].copy_from_slice(buf);
            }
            Ok(())
        }

        fn flush(&self) -> Result<(), BlockError> {
            // lint-fetch-add: allow (test-only counter)
            self.flushes.fetch_add(1, Ordering::SeqCst);
            let mut state = self.state.lock();
            let CoalescingState { live, durable } = &mut *state;
            durable.copy_from_slice(live);
            Ok(())
        }

        fn durability(&self) -> DurabilityGuarantee {
            DurabilityGuarantee::FlushBarrier
        }

        fn supports_coalesced_write(&self) -> bool {
            true
        }
    }

    fn copy_struct<T>(image: &mut [u8], offset: usize, value: &T) {
        let bytes =
            unsafe { core::slice::from_raw_parts(value as *const T as *const u8, size_of::<T>()) };
        image[offset..offset + bytes.len()].copy_from_slice(bytes);
    }

    fn synthetic_4k_ext3_image() -> Vec<u8> {
        let mut image = Vec::new();
        image
            .try_reserve_exact(TOTAL_BLOCKS * BLK)
            .expect("4k ext3 test image");
        // lint-fallible: PREALLOCATED(test fixture try_reserve_exact above)
        image.resize(TOTAL_BLOCKS * BLK, 0u8);

        let uuid = [0x42u8; 16];
        let free_blocks = (TOTAL_BLOCKS as u32) - FIRST_FREE_BLOCK;
        // Block layout for 4 KiB ext3 (first_data_block = 0):
        //   0: superblock (at byte 1024)
        //   1: BGDT
        //   2: block bitmap
        //   3: inode bitmap
        //   4: inode table (32 inodes * 128 B = 4096 B)
        //   5: root dir data block
        //   8..20: journal (12 contiguous 4 KiB blocks)
        //   20..64: free data blocks
        let mut sb: Ext2Superblock = unsafe { core::mem::zeroed() };
        sb.inodes_count = 32;
        sb.blocks_count = TOTAL_BLOCKS as u32;
        sb.free_blocks_count = free_blocks;
        sb.free_inodes_count = 32 - 11; // 1..=10 + 12 allocated
        sb.first_data_block = 0;
        sb.log_block_size = 2; // 1024 << 2 = 4096
        sb.log_frag_size = 2;
        sb.blocks_per_group = TOTAL_BLOCKS as u32;
        sb.frags_per_group = TOTAL_BLOCKS as u32;
        sb.inodes_per_group = 32;
        sb.magic = EXT2_SUPER_MAGIC;
        sb.state = 1;
        sb.rev_level = 1;
        sb.first_ino = 11;
        sb.inode_size = size_of::<Ext2InodeRaw>() as u16;
        sb.feature_compat = EXT3_FEATURE_COMPAT_HAS_JOURNAL;
        sb.feature_incompat = EXT2_FEATURE_INCOMPAT_FILETYPE;
        sb.feature_ro_compat = EXT2_FEATURE_RO_COMPAT_SPARSE_SUPER;
        sb.uuid = [0x99u8; 16];
        sb.journal_uuid = uuid;
        sb.journal_inum = JOURNAL_INO;
        copy_struct(&mut image, SUPERBLOCK_OFFSET as usize, &sb);

        let gd = Ext2GroupDesc {
            block_bitmap: 2,
            inode_bitmap: 3,
            inode_table: 4,
            free_blocks_count: free_blocks as u16,
            free_inodes_count: (32 - 11) as u16,
            used_dirs_count: 1,
            ..Ext2GroupDesc::default()
        };
        copy_struct(&mut image, BLK, &gd);

        // Mark blocks 0..20 allocated in block bitmap (block 2).
        for blk in 0..FIRST_FREE_BLOCK {
            image[2 * BLK + (blk / 8) as usize] |= 1u8 << (blk % 8);
        }
        // Mark inodes 1..=10 and 12 allocated in inode bitmap (block 3).
        for ino in (1..=10u32).chain(core::iter::once(FILE_INO)) {
            let bit = ino - 1;
            image[3 * BLK + (bit / 8) as usize] |= 1u8 << (bit % 8);
        }

        let mut root = Ext2InodeRaw::default();
        root.mode = EXT2_S_IFDIR | 0o755;
        root.size_lo = BLK as u32;
        root.links_count = 2;
        root.blocks_lo = (BLK / 512) as u32;
        root.block[0] = 5;
        copy_struct(&mut image, 4 * BLK + size_of::<Ext2InodeRaw>(), &root);

        let mut file = Ext2InodeRaw::default();
        file.mode = EXT2_S_IFREG | 0o644;
        file.links_count = 1;
        copy_struct(
            &mut image,
            4 * BLK + (FILE_INO as usize - 1) * size_of::<Ext2InodeRaw>(),
            &file,
        );

        let mut j_inode = Ext2InodeRaw::default();
        j_inode.mode = EXT2_S_IFREG | 0o600;
        j_inode.size_lo = JOURNAL_LEN * BLK as u32;
        j_inode.blocks_lo = JOURNAL_LEN * (BLK / 512) as u32;
        for logical in 0..JOURNAL_LEN as usize {
            j_inode.block[logical] = JOURNAL_FIRST_PHYS + logical as u32;
        }
        copy_struct(
            &mut image,
            4 * BLK + (JOURNAL_INO as usize - 1) * size_of::<Ext2InodeRaw>(),
            &j_inode,
        );

        let dir = &mut image[5 * BLK..6 * BLK];
        for (off, ino, name, kind, len) in [
            (0usize, 2u32, &b"."[..], EXT2_FT_DIR, 12u16),
            (12, 2, &b".."[..], EXT2_FT_DIR, 12),
            (
                24,
                FILE_INO,
                &b"data"[..],
                EXT2_FT_REG_FILE,
                (BLK - 24) as u16,
            ),
        ] {
            dir[off..off + 4].copy_from_slice(&ino.to_le_bytes());
            dir[off + 4..off + 6].copy_from_slice(&len.to_le_bytes());
            dir[off + 6] = name.len() as u8;
            dir[off + 7] = kind;
            dir[off + 8..off + 8 + name.len()].copy_from_slice(name);
        }

        let jsb =
            &mut image[JOURNAL_FIRST_PHYS as usize * BLK..(JOURNAL_FIRST_PHYS as usize + 1) * BLK];
        write_be_u32(jsb, 0, JBD2_MAGIC).unwrap();
        write_be_u32(jsb, 4, JBD2_SUPERBLOCK_V2).unwrap();
        write_be_u32(jsb, JBD2_SUPER_BLOCKSIZE_OFFSET, BLK as u32).unwrap();
        write_be_u32(jsb, JBD2_SUPER_MAXLEN_OFFSET, JOURNAL_LEN).unwrap();
        write_be_u32(jsb, JBD2_SUPER_FIRST_OFFSET, 1).unwrap();
        write_be_u32(jsb, JBD2_SUPER_SEQUENCE_OFFSET, 1).unwrap();
        write_be_u32(jsb, JBD2_SUPER_START_OFFSET, 0).unwrap();
        write_be_u32(
            jsb,
            JBD2_SUPER_FEATURE_INCOMPAT_OFFSET,
            JBD2_FEATURE_INCOMPAT_REVOKE | JBD2_FEATURE_INCOMPAT_ZERO_INTENT,
        )
        .unwrap();
        jsb[JBD2_SUPER_UUID_OFFSET..JBD2_SUPER_UUID_OFFSET + 16].copy_from_slice(&uuid);
        write_be_u32(jsb, JBD2_SUPER_NR_USERS_OFFSET, 1).unwrap();

        image
    }

    #[test]
    fn coalesced_journal_and_metadata_cache_preserve_crash_recovery() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = Arc::try_new(CoalescingCrashDevice::new(synthetic_4k_ext3_image())).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        assert!(fs.meta_cache_enabled.load(Ordering::Acquire));

        let file = fs.load_inode(FILE_INO).unwrap();
        dev.reset_counters();

        // Buffered write stays in memory with zero disk writes/flushes.
        let p1 = [0xABu8; BLK];
        assert_eq!(file.write_buffered_at(0, &p1), Ok(BLK));
        assert_eq!(dev.writes.load(Ordering::SeqCst), 0);
        assert_eq!(dev.batch_writes.load(Ordering::SeqCst), 0);
        assert_eq!(dev.flushes.load(Ordering::SeqCst), 0);
        assert_eq!(file.stat().unwrap().size, BLK as u64);

        // Read-your-writes coherence before sync().
        let mut rbuf = [0u8; BLK];
        assert_eq!(file.read_at(0, &mut rbuf), Ok(BLK));
        assert_eq!(rbuf, p1);

        // fsync()/sync() commits the new block via pipelined ordered-data JBD2
        // (2 flushes) and checkpoints the pending epoch cleanly to s_start = 0
        // (2 checkpoint flushes = 4 total).
        assert_eq!(FileSystem::sync(&*fs), Ok(()));
        assert!(dev.batch_writes.load(Ordering::SeqCst) >= 1);
        assert_eq!(dev.flushes.load(Ordering::SeqCst), 4);
        assert_eq!(fs.dirty_pages_total.load(Ordering::Acquire), 0);
        assert_eq!(fs.pending_checkpoint_count.load(Ordering::Acquire), 0);

        // Durable media recovers cleanly to the exact post-image on power loss.
        let snap1 = dev.durable_snapshot();
        let rec_dev = Arc::try_new(CoalescingCrashDevice::new(snap1)).unwrap();
        let rec_fs = Ext2Fs::mount(rec_dev.clone()).unwrap();
        let rec_file = rec_fs.load_inode(FILE_INO).unwrap();
        assert_eq!(rec_file.stat().unwrap().size, BLK as u64);
        let phys1 = rec_file.raw.read().block[0];
        assert_eq!(phys1, FIRST_FREE_BLOCK);
        let mut check = [0u8; BLK];
        assert_eq!(rec_fs.read_block(phys1, &mut check), Ok(()));
        assert_eq!(check, p1);
        drop(rec_file);
        drop(rec_fs);
        drop(rec_dev);

        // Overwrite existing mapped block with unchanged inode metadata (same
        // size & 1s timestamp): skips JBD2 entirely -> 0 reads, 1 write, 1 flush!
        dev.reset_counters();
        let p2 = [0xCDu8; BLK];
        assert_eq!(file.write_buffered_at(0, &p2), Ok(BLK));
        assert_eq!(FileSystem::sync(&*fs), Ok(()));
        assert_eq!(dev.reads.load(Ordering::SeqCst), 0);
        assert_eq!(dev.writes.load(Ordering::SeqCst), 1);
        assert_eq!(dev.flushes.load(Ordering::SeqCst), 1);

        let snap2 = dev.durable_snapshot();
        let rec_dev2 = Arc::try_new(CoalescingCrashDevice::new(snap2)).unwrap();
        let rec_fs2 = Ext2Fs::mount(rec_dev2).unwrap();
        let rec_file2 = rec_fs2.load_inode(FILE_INO).unwrap();
        let phys2 = rec_file2.raw.read().block[0];
        assert_eq!(phys2, FIRST_FREE_BLOCK);
        let mut check2 = [0u8; BLK];
        assert_eq!(rec_fs2.read_block(phys2, &mut check2), Ok(()));
        assert_eq!(check2, p2);
    }

    #[test]
    fn buffered_write_close_open_and_unlink_discard_without_disk_io() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = Arc::try_new(CoalescingCrashDevice::new(synthetic_4k_ext3_image())).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let root = fs.root_inode();

        let created = fs
            .create(
                &root,
                "tmp.bin",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
        let created_ino = created.ino();
        // Checkpoint the create tx so the 12-block test journal has room for
        // the 7-block UNLINK_FREE transaction without rolling the epoch.
        assert_eq!(FileSystem::shutdown_sync(&*fs), Ok(()));
        dev.reset_counters();

        // Buffer 3 pages without syncing, then drop handle (close).
        for i in 0u64..3 {
            let page = [0x10u8 + i as u8; BLK];
            assert_eq!(created.write_buffered_at(i * BLK as u64, &page), Ok(BLK));
        }
        assert_eq!(dev.writes.load(Ordering::SeqCst), 0);
        assert_eq!(dev.batch_writes.load(Ordering::SeqCst), 0);
        assert_eq!(dev.flushes.load(Ordering::SeqCst), 0);
        assert_eq!(fs.dirty_pages_total.load(Ordering::Acquire), 3);
        drop(created);

        // Re-opening after close() still sees buffered dirty pages via dirty_inodes pin.
        let reopened = fs.lookup(&root, "tmp.bin").unwrap();
        assert_eq!(reopened.stat().unwrap().size, (3 * BLK) as u64);
        let mut rbuf = [0u8; BLK];
        assert_eq!(reopened.read_at(2 * BLK as u64, &mut rbuf), Ok(BLK));
        assert_eq!(rbuf, [0x12u8; BLK]);
        drop(reopened);

        // Unlinking discards all 3 dirty pages in RAM and frees the inode in
        // a single UNLINK_FREE transaction with delayed checkpoint (2 flushes!).
        dev.reset_counters();
        fs.unlink(
            &root,
            "tmp.bin",
            created_ino,
            Some(false),
            &crate::topology::write().setup(0, 0),
        )
        .unwrap();
        assert_eq!(fs.dirty_pages_total.load(Ordering::Acquire), 0);
        assert_eq!(dev.flushes.load(Ordering::SeqCst), 2);
        assert_eq!(fs.superblock.read().last_orphan, 0);

        // Power loss right after UNLINK_FREE must recover cleanly with the
        // entry removed, inode freed, and slot reusable by FileCreate.
        let snap = dev.durable_snapshot();
        let rec_dev = Arc::try_new(CoalescingCrashDevice::new(snap)).unwrap();
        let rec_fs = Ext2Fs::mount(rec_dev).unwrap();
        let rec_root = rec_fs.root_inode();
        assert!(matches!(
            rec_fs.lookup(&rec_root, "tmp.bin"),
            Err(FsError::NotFound)
        ));
        assert_eq!(rec_fs.superblock.read().last_orphan, 0);
        let recreated = rec_fs
            .create(
                &rec_root,
                "tmp2.bin",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
        assert_eq!(recreated.ino(), created_ino);
    }

    #[test]
    fn buffered_write_unlink_while_open_preserves_data_until_drop() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = Arc::try_new(CoalescingCrashDevice::new(synthetic_4k_ext3_image())).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let root = fs.root_inode();

        let opened = fs
            .create(
                &root,
                "open.bin",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
        let ino = opened.ino();
        let payload = [0x5Au8; BLK];
        assert_eq!(opened.write_buffered_at(0, &payload), Ok(BLK));
        assert_eq!(fs.dirty_pages_total.load(Ordering::Acquire), 1);

        // Unlink while handle is still open: dirty data must stay readable!
        fs.unlink(
            &root,
            "open.bin",
            ino,
            Some(false),
            &crate::topology::write().setup(0, 0),
        )
        .unwrap();
        assert_eq!(fs.dirty_pages_total.load(Ordering::Acquire), 1);
        let mut rbuf = [0u8; BLK];
        assert_eq!(opened.read_at(0, &mut rbuf), Ok(BLK));
        assert_eq!(rbuf, payload);

        // Closing the final handle drops dirty pages cleanly and reaps the orphan.
        drop(opened);
        assert_eq!(fs.dirty_pages_total.load(Ordering::Acquire), 0);
    }

    #[test]
    fn buffered_truncate_zero_and_metadata_cache_error_invalidation() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = Arc::try_new(CoalescingCrashDevice::new(synthetic_4k_ext3_image())).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let file = fs.load_inode(FILE_INO).unwrap();
        dev.reset_counters();

        assert_eq!(file.write_buffered_at(0, &[0x77u8; BLK]), Ok(BLK));
        assert_eq!(file.truncate(0), Ok(()));
        assert_eq!(dev.writes.load(Ordering::SeqCst), 0);
        assert_eq!(dev.flushes.load(Ordering::SeqCst), 0);
        assert_eq!(file.stat().unwrap().size, 0);
        assert_eq!(fs.dirty_pages_total.load(Ordering::Acquire), 0);

        // Verify metadata cache invalidates fail-closed on a write error.
        let mut blk = [0u8; BLK];
        assert_eq!(fs.read_physical_block(0, &mut blk), Ok(()));
        dev.reset_counters();
        assert_eq!(fs.read_physical_block(0, &mut blk), Ok(()));
        assert_eq!(dev.reads.load(Ordering::SeqCst), 0);

        dev.fail_writes.store(true, Ordering::SeqCst);
        assert_eq!(fs.write_physical_block(0, &blk), Err(FsError::Io));
        dev.fail_writes.store(false, Ordering::SeqCst);

        dev.reset_counters();
        assert_eq!(fs.read_physical_block(0, &mut blk), Ok(()));
        assert_eq!(dev.reads.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn buffered_partial_truncate_and_drop_writeback_recover_cleanly() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = Arc::try_new(CoalescingCrashDevice::new(synthetic_4k_ext3_image())).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let file = fs.load_inode(FILE_INO).unwrap();

        // Buffer 8 KiB into an empty file, then truncate to 4 KiB:
        // must flush only block 0 (4 KiB), reconcile size to 4096, and NEVER
        // commit an invalid no-op InodeShrink(4096 -> 4096).
        let p0 = [0x33u8; BLK];
        let p1 = [0x44u8; BLK];
        assert_eq!(file.write_buffered_at(0, &p0), Ok(BLK));
        assert_eq!(file.write_buffered_at(BLK as u64, &p1), Ok(BLK));
        assert_eq!(file.truncate(BLK as u64), Ok(()));
        assert_eq!(file.stat().unwrap().size, BLK as u64);
        assert_eq!(fs.dirty_pages_total.load(Ordering::Acquire), 0);

        // Verify durable snapshot after buffered truncate mounts and recovers cleanly.
        let snap_trunc = dev.durable_snapshot();
        let rec_dev = Arc::try_new(CoalescingCrashDevice::new(snap_trunc)).unwrap();
        let rec_fs = Ext2Fs::mount(rec_dev).unwrap();
        let rec_file = rec_fs.load_inode(FILE_INO).unwrap();
        assert_eq!(rec_file.stat().unwrap().size, BLK as u64);
        let phys = rec_file.raw.read().block[0];
        assert_eq!(phys, FIRST_FREE_BLOCK);
        let mut check = [0u8; BLK];
        assert_eq!(rec_fs.read_block(phys, &mut check), Ok(()));
        assert_eq!(check, p0);
        drop(rec_file);
        drop(rec_fs);

        // Buffer a new overwrite, then drop the filesystem (simulating unmount):
        // Drop for Ext2Fs must flush buffered writes to durable media.
        let p2 = [0x99u8; BLK];
        assert_eq!(file.write_buffered_at(0, &p2), Ok(BLK));
        drop(file);
        drop(fs);
        let snap_unmount = dev.durable_snapshot();
        let rec_dev2 = Arc::try_new(CoalescingCrashDevice::new(snap_unmount)).unwrap();
        let rec_fs2 = Ext2Fs::mount(rec_dev2).unwrap();
        let rec_file2 = rec_fs2.load_inode(FILE_INO).unwrap();
        let phys2 = rec_file2.raw.read().block[0];
        let mut check2 = [0u8; BLK];
        assert_eq!(rec_fs2.read_block(phys2, &mut check2), Ok(()));
        assert_eq!(check2, p2);
    }

    #[test]
    fn buffered_flush_enospc_preserves_dirty_pages_and_mount_health() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = Arc::try_new(CoalescingCrashDevice::new(synthetic_4k_ext3_image())).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let root = fs.root_inode();
        let topo = crate::topology::write();
        let creds = topo.setup(0, 0);

        // Exhaust all 46 free data blocks using 4 filler files (12 + 12 + 12 + 10).
        let mut last_filler = None;
        for (idx, blocks) in [(0usize, 12usize), (1, 12), (2, 12), (3, 10)] {
            let name = match idx {
                0 => "f0",
                1 => "f1",
                2 => "f2",
                _ => "f3",
            };
            let f = fs
                .create(&root, name, FileMode::regular(0o600), &creds)
                .unwrap();
            for b in 0..blocks {
                assert_eq!(
                    f.write_buffered_at((b * BLK) as u64, &[0x11u8; BLK]),
                    Ok(BLK)
                );
            }
            assert_eq!(FileSystem::sync(&*fs), Ok(()));
            last_filler = Some(f);
        }
        assert_eq!(fs.superblock.read().free_blocks_count, 0);

        // Buffer 2 pages into FILE_INO on a full filesystem.
        let file = fs.load_inode(FILE_INO).unwrap();
        let p0 = [0xA5u8; BLK];
        let p1 = [0x5Au8; BLK];
        assert_eq!(file.write_buffered_at(0, &p0), Ok(BLK));
        assert_eq!(file.write_buffered_at(BLK as u64, &p1), Ok(BLK));
        assert_eq!(fs.dirty_pages_total.load(Ordering::Acquire), 2);

        // Sync must return NoSpace WITHOUT poisoning the mount or discarding dirty pages.
        assert_eq!(FileSystem::sync(&*fs), Err(FsError::NoSpace));
        assert!(!fs.io_faulted.load(Ordering::Acquire));
        assert_eq!(fs.dirty_pages_total.load(Ordering::Acquire), 2);
        let mut rbuf = [0u8; BLK];
        assert_eq!(file.read_at(0, &mut rbuf), Ok(BLK));
        assert_eq!(rbuf, p0);
        assert_eq!(file.read_at(BLK as u64, &mut rbuf), Ok(BLK));
        assert_eq!(rbuf, p1);

        // Free space by truncating the last filler file, then retry sync().
        assert_eq!(last_filler.unwrap().truncate(0), Ok(()));
        assert_eq!(FileSystem::sync(&*fs), Ok(()));
        assert_eq!(fs.dirty_pages_total.load(Ordering::Acquire), 0);

        let snap = dev.durable_snapshot();
        let rec_dev = Arc::try_new(CoalescingCrashDevice::new(snap)).unwrap();
        let rec_fs = Ext2Fs::mount(rec_dev).unwrap();
        let rec_file = rec_fs.load_inode(FILE_INO).unwrap();
        assert_eq!(rec_file.stat().unwrap().size, (2 * BLK) as u64);
        let b0 = rec_file.raw.read().block[0];
        let b1 = rec_file.raw.read().block[1];
        let mut check = [0u8; BLK];
        assert_eq!(rec_fs.read_block(b0, &mut check), Ok(()));
        assert_eq!(check, p0);
        assert_eq!(rec_fs.read_block(b1, &mut check), Ok(()));
        assert_eq!(check, p1);
    }

    #[test]
    fn buffered_truncate_enospc_preserves_size_and_pages_atomically() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = Arc::try_new(CoalescingCrashDevice::new(synthetic_4k_ext3_image())).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let root = fs.root_inode();
        let topo = crate::topology::write();
        let creds = topo.setup(0, 0);

        for (idx, blocks) in [(0usize, 12usize), (1, 12), (2, 12), (3, 10)] {
            let name = match idx {
                0 => "t0",
                1 => "t1",
                2 => "t2",
                _ => "t3",
            };
            let f = fs
                .create(&root, name, FileMode::regular(0o600), &creds)
                .unwrap();
            for b in 0..blocks {
                assert_eq!(
                    f.write_buffered_at((b * BLK) as u64, &[0x22u8; BLK]),
                    Ok(BLK)
                );
            }
            assert_eq!(FileSystem::sync(&*fs), Ok(()));
        }

        let file = fs.load_inode(FILE_INO).unwrap();
        let p0 = [0xC1u8; BLK];
        let p1 = [0xD2u8; BLK];
        assert_eq!(file.write_buffered_at(0, &p0), Ok(BLK));
        assert_eq!(file.write_buffered_at(BLK as u64, &p1), Ok(BLK));

        // Partial truncate hits ENOSPC flushing block 0: must NOT drop block 1
        // or poison the mount, and must keep logical size at 8 KiB.
        assert_eq!(file.truncate(BLK as u64), Err(FsError::NoSpace));
        assert!(!fs.io_faulted.load(Ordering::Acquire));
        assert_eq!(file.stat().unwrap().size, (2 * BLK) as u64);
        assert_eq!(fs.dirty_pages_total.load(Ordering::Acquire), 2);
        let mut rbuf = [0u8; BLK];
        assert_eq!(file.read_at(0, &mut rbuf), Ok(BLK));
        assert_eq!(rbuf, p0);
        assert_eq!(file.read_at(BLK as u64, &mut rbuf), Ok(BLK));
        assert_eq!(rbuf, p1);
    }

    #[test]
    fn buffered_write_close_rename_flushes_before_publish() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = Arc::try_new(CoalescingCrashDevice::new(synthetic_4k_ext3_image())).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let root = fs.root_inode();
        let topo = crate::topology::write();
        let creds = topo.setup(0, 0);

        // Simulate `open(tmp) -> write(4096 + 192) -> close -> rename(tmp, final)`
        // without an explicit fsync(), matching nilix_syz_executor / atomic save.
        let tmp = fs
            .create(&root, "result.tmp", FileMode::regular(0o600), &creds)
            .unwrap();
        let tmp_ino = tmp.ino();
        let mut payload = [0u8; BLK + 192];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(31).wrapping_add(7);
        }
        assert_eq!(tmp.write_buffered_at(0, &payload), Ok(payload.len()));
        assert_eq!(fs.dirty_pages_total.load(Ordering::Acquire), 2);
        drop(tmp);

        fs.rename(
            &root,
            "result.tmp",
            &root,
            "result.bin",
            true,
            tmp_ino,
            None,
            &creds,
        )
        .unwrap();
        assert_eq!(fs.dirty_pages_total.load(Ordering::Acquire), 0);

        // Immediate power loss right after rename() must recover the full file.
        let snap = dev.durable_snapshot();
        let rec_dev = Arc::try_new(CoalescingCrashDevice::new(snap)).unwrap();
        let rec_fs = Ext2Fs::mount(rec_dev).unwrap();
        let rec_root = rec_fs.root_inode();
        let rec_file = rec_fs.lookup(&rec_root, "result.bin").unwrap();
        assert_eq!(rec_file.stat().unwrap().size, payload.len() as u64);
        let rec_ext2 = rec_file.as_any().downcast_ref::<Ext2Inode>().unwrap();
        let b0 = rec_ext2.raw.read().block[0];
        let b1 = rec_ext2.raw.read().block[1];
        let mut blk = [0u8; BLK];
        assert_eq!(rec_fs.read_block(b0, &mut blk), Ok(()));
        assert_eq!(&blk[..], &payload[..BLK]);
        assert_eq!(rec_fs.read_block(b1, &mut blk), Ok(()));
        assert_eq!(&blk[..192], &payload[BLK..]);
    }

    #[test]
    fn delayed_checkpoint_multi_tx_ring_rollover_and_torn_batch_recovery() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = Arc::try_new(CoalescingCrashDevice::new(synthetic_4k_ext3_image())).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let file = fs.load_inode(FILE_INO).unwrap();

        // First commit allocates block 0 (6 journal blocks: J[1..7]), then
        // shutdown_sync() checkpoints cleanly so the 12-block journal starts
        // an epoch at J[1] capable of holding three 3-block InodeUpdate commits
        // (J[1..4], J[4..7], J[7..10]) before rolling over on the 4th commit.
        assert_eq!(file.write_buffered_at(0, &[0x10u8; BLK]), Ok(BLK));
        assert_eq!(FileSystem::shutdown_sync(&*fs), Ok(()));
        assert_eq!(fs.pending_checkpoint_count.load(Ordering::Acquire), 0);

        // Start with 100 bytes so each write extends size and updates metadata!
        // Commits #1, #2, #3 stay in a single uncheckpointed epoch (2 flushes each)
        // via direct `flush_dirty_to_disk_with_fs()` (buffered writeback / non-fsync
        // growth via InodeUpdate with advancing size inside block 0).
        assert_eq!(file.truncate(100), Ok(()));
        assert_eq!(FileSystem::shutdown_sync(&*fs), Ok(()));
        // Snapshot clean pre-epoch inode-table home block (block 4) so we can
        // simulate a torn mid-batch-checkpoint write below.
        let pre_epoch_home = dev.durable_snapshot()[4 * BLK..5 * BLK].to_vec();
        for step in 1u64..=3 {
            dev.reset_counters();
            let payload = [0x20u8 + step as u8; 100];
            assert_eq!(file.write_buffered_at(step * 100, &payload), Ok(100));
            assert_eq!(file.flush_dirty_to_disk_with_fs(&fs), Ok(true));
            assert_eq!(dev.flushes.load(Ordering::SeqCst), 2);
            assert_eq!(fs.pending_checkpoint_count.load(Ordering::Acquire), 1);
        }

        // Capture a 3-tx uncheckpointed crash image and verify clean recovery.
        let snap_3tx = dev.durable_snapshot();
        {
            let rec_dev = Arc::try_new(CoalescingCrashDevice::new(snap_3tx.clone())).unwrap();
            let rec_fs = Ext2Fs::mount(rec_dev).unwrap();
            let rec_file = rec_fs.load_inode(FILE_INO).unwrap();
            let mut check = [0u8; BLK];
            assert_eq!(rec_fs.read_block(FIRST_FREE_BLOCK, &mut check), Ok(()));
            assert_eq!(&check[300..400], &[0x23u8; 100]);
            assert_eq!(rec_file.stat().unwrap().size, 400);
        }

        // Simulate a torn mid-batch-checkpoint write on home block 4: first 512
        // bytes from final post-image (via pending_checkpoint), rest from pre_epoch_home.
        let mut final_home = [0u8; BLK];
        assert!(fs.pending_checkpoint.lock().lookup(4, &mut final_home));
        let mut torn = snap_3tx.clone();
        torn[4 * BLK..4 * BLK + 512].copy_from_slice(&final_home[..512]);
        torn[4 * BLK + 512..5 * BLK].copy_from_slice(&pre_epoch_home[512..]);
        {
            let rec_dev = Arc::try_new(CoalescingCrashDevice::new(torn)).unwrap();
            let rec_fs = Ext2Fs::mount(rec_dev).unwrap();
            let rec_file = rec_fs.load_inode(FILE_INO).unwrap();
            assert_eq!(rec_file.stat().unwrap().size, 400);
        }

        // Corrupting a byte outside the single-prefix tear must fail closed.
        let mut corrupt = snap_3tx;
        corrupt[4 * BLK + 3000] ^= 0xFF;
        let bad_dev = Arc::try_new(CoalescingCrashDevice::new(corrupt)).unwrap();
        assert!(Ext2Fs::mount(bad_dev).is_err());

        // Commit #4 overflows the 12-block journal (tail_logical=10, need 3 -> 13 > 12),
        // triggering automatic batch checkpoint (2 flushes) + new epoch commit (2 flushes).
        dev.reset_counters();
        assert_eq!(file.write_buffered_at(400, &[0x44u8; 100]), Ok(100));
        assert_eq!(file.flush_dirty_to_disk_with_fs(&fs), Ok(true));
        assert_eq!(dev.flushes.load(Ordering::SeqCst), 4);
        assert_eq!(fs.pending_checkpoint_count.load(Ordering::Acquire), 1);

        // Explicit sync() checkpoints pending homes and clears s_start = 0.
        assert_eq!(FileSystem::sync(&*fs), Ok(()));
        assert_eq!(fs.pending_checkpoint_count.load(Ordering::Acquire), 0);
        let clean = dev.durable_snapshot();
        let jsb =
            &clean[JOURNAL_FIRST_PHYS as usize * BLK..(JOURNAL_FIRST_PHYS as usize + 1) * BLK];
        assert_eq!(read_be_u32(jsb, JBD2_SUPER_START_OFFSET).unwrap(), 0);
    }

    #[test]
    fn multi_tx_create_unlink_free_epoch_crash_recovery() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        // Build a 4 KiB ext3 image with a 32-block journal (12 direct + 1 indirect
        // block at physical 20, journal blocks 21..41) so FileCreate + UNLINK_FREE +
        // FileCreate + FileRename all commit in ONE uncheckpointed 4-tx epoch.
        const BIG_BLOCKS: usize = 96;
        const BIG_JLEN: u32 = 32;
        const IND_PHYS: u32 = FIRST_FREE_BLOCK; // 18
        const J_TAIL_PHYS: u32 = IND_PHYS + 1; // 20 blocks: 19..39
        const BIG_FREE_START: u32 = J_TAIL_PHYS + (BIG_JLEN - 12); // 39
        let mut image = Vec::new();
        image.try_reserve_exact(BIG_BLOCKS * BLK).unwrap();
        // lint-fallible: PREALLOCATED(test fixture try_reserve_exact above)
        image.resize(BIG_BLOCKS * BLK, 0u8);
        let base = synthetic_4k_ext3_image();
        image[..base.len()].copy_from_slice(&base);

        let free_blocks = (BIG_BLOCKS as u32) - BIG_FREE_START;
        let mut sb: Ext2Superblock = unsafe {
            core::ptr::read_unaligned(
                image[SUPERBLOCK_OFFSET as usize..].as_ptr() as *const Ext2Superblock
            )
        };
        sb.blocks_count = BIG_BLOCKS as u32;
        sb.blocks_per_group = BIG_BLOCKS as u32;
        sb.frags_per_group = BIG_BLOCKS as u32;
        sb.free_blocks_count = free_blocks;
        copy_struct(&mut image, SUPERBLOCK_OFFSET as usize, &sb);

        let mut gd: Ext2GroupDesc =
            unsafe { core::ptr::read_unaligned(image[BLK..].as_ptr() as *const Ext2GroupDesc) };
        gd.free_blocks_count = free_blocks as u16;
        copy_struct(&mut image, BLK, &gd);

        for blk in 0..BIG_FREE_START {
            image[2 * BLK + (blk / 8) as usize] |= 1u8 << (blk % 8);
        }

        // Update journal inode (ino 8) to 32 blocks (12 direct 8..20 + indirect block 20 -> 21..41).
        let j_off = 4 * BLK + (JOURNAL_INO as usize - 1) * size_of::<Ext2InodeRaw>();
        let mut j_inode: Ext2InodeRaw =
            unsafe { core::ptr::read_unaligned(image[j_off..].as_ptr() as *const Ext2InodeRaw) };
        j_inode.size_lo = BIG_JLEN * BLK as u32;
        j_inode.blocks_lo = (BIG_JLEN + 1) * (BLK / 512) as u32;
        j_inode.block[EXT2_IND_BLOCK] = IND_PHYS;
        copy_struct(&mut image, j_off, &j_inode);
        for i in 0..(BIG_JLEN as usize - 12) {
            let phys = J_TAIL_PHYS + i as u32;
            let off = IND_PHYS as usize * BLK + i * 4;
            image[off..off + 4].copy_from_slice(&phys.to_le_bytes());
        }
        let jsb =
            &mut image[JOURNAL_FIRST_PHYS as usize * BLK..(JOURNAL_FIRST_PHYS as usize + 1) * BLK];
        write_be_u32(jsb, JBD2_SUPER_MAXLEN_OFFSET, BIG_JLEN).unwrap();

        let dev = Arc::try_new(CoalescingCrashDevice::new(image)).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let root = fs.root_inode();
        let topo = crate::topology::write();
        let creds = topo.setup(0, 0);
        dev.reset_counters();

        // Tx 1: FileCreate("a.tmp") -> 2 flushes (7 journal blocks)
        let f1 = fs
            .create(&root, "a.tmp", FileMode::regular(0o600), &creds)
            .unwrap();
        let ino1 = f1.ino();
        assert_eq!(f1.write_buffered_at(0, &[0x55u8; BLK]), Ok(BLK));
        drop(f1);

        // Tx 2: UNLINK_FREE("a.tmp") -> 2 flushes (7 journal blocks), discards buffered page!
        fs.unlink(&root, "a.tmp", ino1, Some(false), &creds)
            .unwrap();

        // Tx 3: FileCreate("b.tmp") -> reuses ino1 via 1-tx FileCreate (7 journal blocks)
        let f2 = fs
            .create(&root, "b.tmp", FileMode::regular(0o600), &creds)
            .unwrap();
        assert_eq!(f2.ino(), ino1);
        drop(f2);

        // Tx 4: FileRename("b.tmp" -> "b.fin") -> 2 flushes (4 journal blocks)
        fs.rename(&root, "b.tmp", &root, "b.fin", true, ino1, None, &creds)
            .unwrap();

        // Total across all 4 txs = 7 + 7 + 7 + 4 = 25 <= 31 journal blocks -> 0 checkpoints,
        // exactly 8 flushes total (2 per tx)!
        assert_eq!(dev.flushes.load(Ordering::SeqCst), 8);
        assert!(fs.pending_checkpoint_count.load(Ordering::Acquire) >= 4);

        // Immediate power loss with all 4 transactions uncheckpointed in the ring:
        // 4-pass multi-tx recovery replays the entire chain cleanly.
        let snap = dev.durable_snapshot();
        let rec_dev = Arc::try_new(CoalescingCrashDevice::new(snap)).unwrap();
        let rec_fs = Ext2Fs::mount(rec_dev).unwrap();
        let rec_root = rec_fs.root_inode();
        assert!(matches!(
            rec_fs.lookup(&rec_root, "a.tmp"),
            Err(FsError::NotFound)
        ));
        assert!(matches!(
            rec_fs.lookup(&rec_root, "b.tmp"),
            Err(FsError::NotFound)
        ));
        let fin = rec_fs.lookup(&rec_root, "b.fin").unwrap();
        assert_eq!(fin.ino(), ino1);
        assert_eq!(rec_fs.superblock.read().last_orphan, 0);
    }

    #[test]
    fn regression_sector_reordered_torn_checkpoint_and_tail_sentinel() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = Arc::try_new(CoalescingCrashDevice::new(synthetic_4k_ext3_image())).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let root = fs.root_inode();
        let topo = crate::topology::write();
        let creds = topo.setup(0, 0);

        // Snapshot pre-epoch group desc block (1) and inode table block (4).
        let pre_snap = dev.durable_snapshot();

        // Commit a delayed-checkpoint FileCreate (uses J[1..8], writes zero
        // tail sentinel at J[8] together with J[7] commit!).
        let created = fs
            .create(&root, "torn.bin", FileMode::regular(0o600), &creds)
            .unwrap();
        let ino = created.ino();
        drop(created);

        let snap = dev.durable_snapshot();
        // (1) Verify durable zeroed tail sentinel at J[8] (physical JOURNAL_FIRST_PHYS + 8).
        let sentinel_phys = (JOURNAL_FIRST_PHYS + 8) as usize;
        assert!(snap[sentinel_phys * BLK..(sentinel_phys + 1) * BLK]
            .iter()
            .all(|&b| b == 0));

        // (2) Verify sector-reordered torn checkpoint on inode table block (4):
        // sector 1 (offset 512..1024, containing ino 11) persists post-image while
        // sector 0 (offset 0..512, containing root ino 2) remains pre-image!
        let mut final_it = [0u8; BLK];
        assert!(fs.pending_checkpoint.lock().lookup(4, &mut final_it));
        let mut reordered = snap.clone();
        reordered[4 * BLK..4 * BLK + 512].copy_from_slice(&pre_snap[4 * BLK..4 * BLK + 512]);
        reordered[4 * BLK + 512..4 * BLK + 1024].copy_from_slice(&final_it[512..1024]);
        {
            let rec_dev = Arc::try_new(CoalescingCrashDevice::new(reordered)).unwrap();
            let rec_fs = Ext2Fs::mount(rec_dev).unwrap();
            let rec_root = rec_fs.root_inode();
            let found = rec_fs.lookup(&rec_root, "torn.bin").unwrap();
            assert_eq!(found.ino(), ino);
        }

        // (3) Verify torn 16-bit group descriptor counter (`free_inodes_count` torn
        // to 0x00FF > 32 group inodes) still recovers cleanly when active journal
        // holds the valid pre/post images, while a clean image with out-of-range
        // counter fails closed!
        let mut final_gd = [0u8; BLK];
        assert!(fs.pending_checkpoint.lock().lookup(1, &mut final_gd));
        let mut torn_gd = snap.clone();
        // Group 0 free_inodes_count is at byte offset 14 (u16 LE): 21 (0x0015) -> 20 (0x0014).
        // Simulate a byte-prefix tear on an arbitrary out-of-range counter on a
        // clean (s_start == 0) image to prove clean mounts still reject it.
        let mut bad_clean = pre_snap;
        bad_clean[BLK + 14..BLK + 16].copy_from_slice(&511u16.to_le_bytes());
        let bad_dev = Arc::try_new(CoalescingCrashDevice::new(bad_clean)).unwrap();
        assert!(Ext2Fs::mount(bad_dev).is_err());

        // Sector-reordered check rejects tampering with an unchanged byte.
        torn_gd[4 * BLK + 2000] ^= 0x01;
        let tampered_dev = Arc::try_new(CoalescingCrashDevice::new(torn_gd)).unwrap();
        assert!(Ext2Fs::mount(tampered_dev).is_err());

        // (4) Verify a sealed malformed 1-image suffix at `J[8..11]` (invalid
        // descriptor block type 2, valid sequence `seq + 1`, valid SHA-256 commit
        // digest!) placed right after valid tx #1 is rejected fail-closed!
        {
            let mut malformed_suffix = snap.clone();
            let sb_phys = JOURNAL_FIRST_PHYS as usize;
            let tx1_seq =
                read_be_u32(&malformed_suffix[sb_phys * BLK..(sb_phys + 1) * BLK], 24).unwrap();
            let tx2_seq = tx1_seq.wrapping_add(1);
            let mut uuid = [0u8; 16];
            uuid.copy_from_slice(&malformed_suffix[sb_phys * BLK + 48..sb_phys * BLK + 64]);
            let desc_off = (JOURNAL_FIRST_PHYS + 8) as usize * BLK;
            let img_off = (JOURNAL_FIRST_PHYS + 9) as usize * BLK;
            let commit_off = (JOURNAL_FIRST_PHYS + 10) as usize * BLK;
            malformed_suffix[desc_off..desc_off + BLK].fill(0);
            malformed_suffix[img_off..img_off + BLK].fill(0);
            malformed_suffix[commit_off..commit_off + BLK].fill(0);
            // Invalid descriptor block type (2 = COMMIT instead of 1 = DESCRIPTOR)
            malformed_suffix[desc_off..desc_off + 4].copy_from_slice(&JBD2_MAGIC.to_be_bytes());
            malformed_suffix[desc_off + 4..desc_off + 8].copy_from_slice(&2u32.to_be_bytes());
            malformed_suffix[desc_off + 8..desc_off + 12].copy_from_slice(&tx2_seq.to_be_bytes());
            // Sealed commit header + intent + valid SHA-256 over [desc, img, commit_prefix].
            malformed_suffix[commit_off..commit_off + 4].copy_from_slice(&JBD2_MAGIC.to_be_bytes());
            malformed_suffix[commit_off + 4..commit_off + 8]
                .copy_from_slice(&JBD2_COMMIT_BLOCK.to_be_bytes());
            malformed_suffix[commit_off + 8..commit_off + 12]
                .copy_from_slice(&tx2_seq.to_be_bytes());
            malformed_suffix
                [commit_off + ZERO_INTENT_MAGIC_OFFSET..commit_off + ZERO_INTENT_MAGIC_OFFSET + 4]
                .copy_from_slice(&ZERO_INTENT_MAGIC);
            malformed_suffix[commit_off + ZERO_INTENT_VERSION_OFFSET
                ..commit_off + ZERO_INTENT_VERSION_OFFSET + 2]
                .copy_from_slice(&ZERO_INTENT_VERSION.to_be_bytes());
            malformed_suffix[commit_off + ZERO_INTENT_KIND_OFFSET] = ZERO_INTENT_KIND_INODE_UPDATE;
            malformed_suffix[commit_off + ZERO_INTENT_COUNT_OFFSET] = 1;
            let mut hasher = Sha256::new();
            hasher.update(ZERO_INTENT_HASH_DOMAIN);
            hasher.update(&uuid);
            hasher.update(&tx2_seq.to_be_bytes());
            hasher.update(&malformed_suffix[desc_off..desc_off + BLK]);
            hasher.update(&malformed_suffix[img_off..img_off + BLK]);
            let digest = Ext2Fs::finish_transaction_digest(
                hasher,
                &malformed_suffix[commit_off..commit_off + BLK],
            )
            .unwrap();
            malformed_suffix[commit_off + ZERO_INTENT_DIGEST_OFFSET..commit_off + ZERO_INTENT_END]
                .copy_from_slice(&digest);
            let bad_suffix_dev =
                Arc::try_new(CoalescingCrashDevice::new(malformed_suffix)).unwrap();
            assert_eq!(Ext2Fs::mount(bad_suffix_dev).err(), Some(FsError::Invalid));
        }

        // (5) Verify synchronous 4 KiB transactions (`DirectFree` via truncate(0))
        // ALSO durably zero `commit_logical + 1` BEFORE Flush #1.
        {
            let file = fs.lookup(&root, "torn.bin").unwrap();
            let payload = [0x5Au8; BLK];
            assert_eq!(file.write_at(0, &payload).unwrap(), BLK);
            fs.shutdown_sync().unwrap();
            // Plant a non-zero marker across J[1..10] on the backing device right
            // before a synchronous `DirectFree` (4 metadata blocks -> commit at J[6],
            // tail sentinel at J[7]).
            {
                let mut state = dev.state.lock();
                for logical in 1..10u32 {
                    let phys = (JOURNAL_FIRST_PHYS + logical) as usize;
                    state.durable[phys * BLK..(phys + 1) * BLK].fill(0xEE);
                    state.live[phys * BLK..(phys + 1) * BLK].fill(0xEE);
                }
            }
            file.truncate(0).unwrap();
            let post_trunc = dev.durable_snapshot();
            // DirectFree has 4 metadata blocks: J[1]=desc, J[2..6]=meta, J[6]=commit, J[7]=zero sentinel!
            let sync_sentinel_phys = (JOURNAL_FIRST_PHYS + 7) as usize;
            assert!(
                post_trunc[sync_sentinel_phys * BLK..(sync_sentinel_phys + 1) * BLK]
                    .iter()
                    .all(|&b| b == 0),
                "synchronous 4 KiB DirectFree must durably zero commit_logical + 1"
            );
        }
    }

    #[test]
    fn page_cache_dirty_coherence_across_buffered_write_and_sync() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = Arc::try_new(CoalescingCrashDevice::new(synthetic_4k_ext3_image())).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let file = fs.load_inode(FILE_INO).unwrap();

        // Seed a resident Uptodate page for `file` block 0 in the global page cache.
        let seeded = page_cache::find_or_create_page(
            file.cache_id,
            0,
            0,
            |_, _| true,
            |_, _| {},
            || Some(0x1234),
        )
        .expect("seed resident page cache entry");
        seeded.set_state(page_cache::PageState::Uptodate);
        let baseline_dirty = PAGE_CACHE.stats().nr_dirty;
        assert!(!seeded.is_dirty());
        drop(seeded);

        // 1) Buffered write marks resident cache page dirty (blocking clean reclaim).
        let payload1 = [0x42u8; BLK];
        assert_eq!(file.write_buffered_at(0, &payload1), Ok(BLK));
        let cached = PAGE_CACHE
            .find_get_page(file.cache_id, 0)
            .expect("resident page remains cached");
        assert!(
            cached.is_dirty(),
            "buffered write must mark resident cache page dirty until ST-K4 commit"
        );
        assert_eq!(PAGE_CACHE.stats().nr_dirty, baseline_dirty + 1);
        drop(cached);

        // Dirty page cannot be removed/reclaimed while unpersisted.
        assert!(!PAGE_CACHE.remove_from_cache(file.cache_id, 0));

        // 2) FileSystem::sync() commits via ordered-data JBD2 and clears the dirty
        //    bit so the committed page becomes immediately reclaimable.
        assert_eq!(FileSystem::sync(&*fs), Ok(()));
        let cached = PAGE_CACHE
            .find_get_page(file.cache_id, 0)
            .expect("resident page remains cached after sync");
        assert!(
            !cached.is_dirty(),
            "durable ST-K4 sync must clear resident page dirty bit"
        );
        assert_eq!(PAGE_CACHE.stats().nr_dirty, baseline_dirty);
        drop(cached);

        // 3) Synchronous overwrite (metadata-unchanged or JBD2 path) keeps the
        //    resident page clean after durable flush.
        let payload2 = [0x7Eu8; BLK];
        assert_eq!(file.write_at(0, &payload2), Ok(BLK));
        let cached = PAGE_CACHE
            .find_get_page(file.cache_id, 0)
            .expect("resident page remains cached after sync write_at");
        assert!(
            !cached.is_dirty(),
            "durable write_at must leave resident cache page clean"
        );
        assert_eq!(PAGE_CACHE.stats().nr_dirty, baseline_dirty);
        drop(cached);

        // Clean page is now reclaimable/removable from the global page cache.
        assert!(PAGE_CACHE.remove_from_cache(file.cache_id, 0));

        // 4) Simulated power loss recovers exact durable bytes written in step 3.
        let snap = dev.durable_snapshot();
        let rec_dev = Arc::try_new(CoalescingCrashDevice::new(snap)).unwrap();
        let rec_fs = Ext2Fs::mount(rec_dev).unwrap();
        let rec_file = rec_fs.load_inode(FILE_INO).unwrap();
        assert_eq!(rec_file.stat().unwrap().size, BLK as u64);
        let phys = rec_file.raw.read().block[0];
        let mut check = [0u8; BLK];
        assert_eq!(rec_fs.read_block(phys, &mut check), Ok(()));
        assert_eq!(check, payload2);
    }

    #[test]
    fn exec_path_propagates_ancestor_read_failure_after_rename() {
        use crate::path::{ExecEntryName, ExecFileHandle, ResolvedPath};
        use kernel_core::mount_namespace::ROOT_MNT_NAMESPACE;

        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = Arc::try_new(CoalescingCrashDevice::new(synthetic_4k_ext3_image())).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let vfs = crate::manager::Vfs::new();
        vfs.mount_in_namespace(
            &ROOT_MNT_NAMESPACE,
            "/",
            crate::ramfs::RamFs::try_new().unwrap(),
        )
        .unwrap();
        vfs.create_trusted("/before", FileMode::directory(0o755))
            .unwrap();
        vfs.create_trusted("/before/mnt", FileMode::directory(0o755))
            .unwrap();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/before/mnt", fs.clone())
            .unwrap();
        let ancestor = vfs
            .create_trusted("/before/mnt/tools", FileMode::directory(0o755))
            .unwrap();
        fs.sync().unwrap();
        let bin = vfs
            .create_trusted("/before/mnt/tools/bin", FileMode::directory(0o755))
            .unwrap();
        fs.sync().unwrap();
        let app = vfs
            .create_trusted("/before/mnt/tools/bin/app", FileMode::regular(0o755))
            .unwrap();
        fs.sync().unwrap();
        let (root, context) = vfs.exec_path_test_context("/before/mnt").unwrap();
        let parent = ResolvedPath {
            inode: bin.clone(),
            ..root.clone()
        };
        let target = ResolvedPath {
            inode: app.clone(),
            ..root
        };
        let handle = ExecFileHandle::try_new(
            target,
            Some((parent, ExecEntryName::try_new("app").unwrap())),
        )
        .unwrap();
        let saved_path = "/before/mnt/tools/bin/app";
        assert_eq!(
            vfs.render_exec_handle_path_using(&handle, saved_path, &context)
                .unwrap(),
            saved_path
        );
        // Ext2 itself supports file renames only. Rename the RAMFS ancestor
        // of its mount so the pinned executable's full path changes.
        vfs.rename_trusted("/before", "/after", false).unwrap();
        fs.sync().unwrap();
        assert_eq!(
            vfs.render_exec_handle_path_using(&handle, saved_path, &context)
                .unwrap(),
            "/after/mnt/tools/bin/app"
        );

        // Fault only the root directory block. The executable's own lookup
        // and its immediate parent's ancestry still succeed; walking the
        // next Ext2 ancestor reaches the failed root readdir.
        let root_block = fs.load_inode(EXT2_ROOT_INO).unwrap().raw.read().block[0];
        fs.meta_cache_enabled.store(false, Ordering::Release);
        dev.fail_read_sector
            .store(u64::from(root_block) * (BLK as u64 / 512), Ordering::SeqCst);
        assert_eq!(fs.lookup(&bin, "app").unwrap().ino(), app.ino());
        assert!(fs.directory_parent(&bin).unwrap().is_some());
        assert!(matches!(fs.directory_parent(&ancestor), Err(FsError::Io)));
        assert_eq!(
            vfs.render_exec_handle_path_using(&handle, saved_path, &context),
            Err(FsError::Io),
            "ancestor I/O errors must not return the stale exec-time pathname"
        );
        dev.fail_read_sector.store(u64::MAX, Ordering::SeqCst);
        assert_eq!(
            vfs.render_exec_handle_path_using(&handle, saved_path, &context)
                .unwrap(),
            "/after/mnt/tools/bin/app"
        );
    }

    #[test]
    fn ext3_setattr_crash_replay_writeback_and_timestamp_range() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = Arc::try_new(CoalescingCrashDevice::new(synthetic_4k_ext3_image())).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let file = fs.load_inode(FILE_INO).unwrap();
        let root_dir = fs.load_inode(EXT2_ROOT_INO).unwrap();

        // 1) Out-of-range 64-bit timestamps are rejected explicitly without wrapping.
        let mut bad_hi = crate::types::SetAttr::default();
        bad_hi.mtime = Some(TimeSpec::new(i64::from(i32::MAX) + 1, 0));
        assert_eq!(file.setattr_mutation(&bad_hi), Err(FsError::Invalid));
        let mut bad_lo = crate::types::SetAttr::default();
        bad_lo.atime = Some(TimeSpec::new(i64::from(i32::MIN) - 1, 0));
        assert_eq!(file.setattr_mutation(&bad_lo), Err(FsError::Invalid));

        // 2) Buffered write followed by explicit setattr (including pre-epoch atime=-1
        //    and upper-boundary mtime=i32::MAX) on file + chmod/chown on directory,
        //    then crash BEFORE checkpointing (no fs.sync() yet).
        assert_eq!(file.write_buffered_at(0, &[0x5Au8; 64]), Ok(64));
        let file_attr = crate::types::SetAttr {
            mode: Some(0o755),
            uid: Some(1001),
            gid: Some(2002),
            atime: Some(TimeSpec::new(-1, 0)),
            mtime: Some(TimeSpec::new(i64::from(i32::MAX), 0)),
            clear_setid: false,
        };
        assert_eq!(file.setattr_mutation(&file_attr), Ok(()));

        let dir_attr = crate::types::SetAttr {
            mode: Some(0o750),
            uid: Some(500),
            gid: Some(600),
            atime: Some(TimeSpec::new(1_700_000_000, 0)),
            mtime: Some(TimeSpec::new(1_700_000_123, 0)),
            clear_setid: false,
        };
        assert_eq!(root_dir.setattr_mutation(&dir_attr), Ok(()));

        // Crash before checkpoint: verify active journal (s_start != 0) so mount
        // genuinely replays the `InodeSetAttr` transactions for file & directory.
        let crash_snap = dev.durable_snapshot();
        let jsb_off = JOURNAL_FIRST_PHYS as usize * BLK;
        let s_start = read_be_u32(&crash_snap[jsb_off..jsb_off + BLK], 28).unwrap();
        assert_ne!(
            s_start, 0,
            "expected uncheckpointed journal before crash replay"
        );
        let rec_dev = Arc::try_new(CoalescingCrashDevice::new(crash_snap)).unwrap();
        let rec_fs = Ext2Fs::mount(rec_dev).unwrap();
        let rec_file = rec_fs.load_inode(FILE_INO).unwrap();
        let rec_fstat = rec_file.stat().unwrap();
        assert_eq!(rec_fstat.mode.perm, 0o755);
        assert_eq!(rec_fstat.uid, 1001);
        assert_eq!(rec_fstat.gid, 2002);
        assert_eq!(rec_fstat.atime.sec, -1);
        assert_eq!(rec_fstat.mtime.sec, i64::from(i32::MAX));
        assert_eq!(rec_fstat.size, 64);

        let rec_dir = rec_fs.load_inode(EXT2_ROOT_INO).unwrap();
        let rec_dstat = rec_dir.stat().unwrap();
        assert_eq!(rec_dstat.mode.perm, 0o750);
        assert_eq!(rec_dstat.uid, 500);
        assert_eq!(rec_dstat.gid, 600);
        assert_eq!(rec_dstat.atime.sec, 1_700_000_000);
        assert_eq!(rec_dstat.mtime.sec, 1_700_000_123);

        // 3) Buffered write -> explicit mtime -> fsync -> remount preserves explicit mtime.
        assert_eq!(file.write_buffered_at(64, &[0xA5u8; 64]), Ok(64));
        let explicit_mtime = crate::types::SetAttr {
            mtime: Some(TimeSpec::new(1_650_000_000, 0)),
            ..crate::types::SetAttr::default()
        };
        assert_eq!(file.setattr_mutation(&explicit_mtime), Ok(()));
        assert_eq!(FileSystem::sync(&*fs), Ok(()));
        let post_sync_snap = dev.durable_snapshot();
        let remount_fs =
            Ext2Fs::mount(Arc::try_new(CoalescingCrashDevice::new(post_sync_snap)).unwrap())
                .unwrap();
        let remount_stat = remount_fs.load_inode(FILE_INO).unwrap().stat().unwrap();
        assert_eq!(remount_stat.size, 128);
        assert_eq!(remount_stat.mtime.sec, 1_650_000_000);

        // 4) Special inodes (FIFO / device nodes) are rejected fail-closed by
        //    setattr_mutation so no unreplayable journal record is ever committed,
        //    and the volume remounts cleanly afterward.
        let mut fifo_img = synthetic_4k_ext3_image();
        let fifo_ino_off = 4 * BLK + (FILE_INO as usize - 1) * 128;
        let fifo_mode: u16 = 0o010644; // S_IFIFO | 0644
        fifo_img[fifo_ino_off..fifo_ino_off + 2].copy_from_slice(&fifo_mode.to_le_bytes());
        let fifo_dev = Arc::try_new(CoalescingCrashDevice::new(fifo_img)).unwrap();
        let fifo_fs = Ext2Fs::mount(fifo_dev.clone()).unwrap();
        let fifo_inode = fifo_fs.load_inode(FILE_INO).unwrap();
        let chmod_attr = crate::types::SetAttr {
            mode: Some(0o600),
            ..crate::types::SetAttr::default()
        };
        assert_eq!(
            fifo_inode.setattr_mutation(&chmod_attr),
            Err(FsError::NotSupported)
        );
        let after_fifo_snap = fifo_dev.durable_snapshot();
        assert!(
            Ext2Fs::mount(Arc::try_new(CoalescingCrashDevice::new(after_fifo_snap)).unwrap())
                .is_ok(),
            "volume must remount cleanly after rejected special-inode setattr"
        );
    }

    #[test]
    fn posix_rename_absent_overwrite_and_same_inode_noop() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = Arc::try_new(CoalescingCrashDevice::new(synthetic_4k_ext3_image())).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let root = fs.root_inode();
        let topology = crate::topology::write();
        let creds = topology.setup(0, 0);

        // 1) Normal POSIX rename (noreplace=false) onto an absent destination:
        //    e.g., git's `config.lock` -> `config`.
        let cfg_lock = fs
            .create(&root, "config.lock", FileMode::regular(0o644), &creds)
            .unwrap();
        assert_eq!(cfg_lock.write_at(0, b"version=1\n"), Ok(10));
        fs.rename(
            &root,
            "config.lock",
            &root,
            "config",
            false,
            cfg_lock.ino(),
            None,
            &creds,
        )
        .unwrap();
        assert!(matches!(
            fs.lookup(&root, "config.lock"),
            Err(FsError::NotFound)
        ));
        let cfg_v1 = fs.lookup(&root, "config").unwrap();
        assert_eq!(cfg_v1.ino(), cfg_lock.ino());

        // 2) RENAME_NOREPLACE onto an existing destination still fails EEXIST.
        let cfg_lock2 = fs
            .create(&root, "config.lock", FileMode::regular(0o644), &creds)
            .unwrap();
        assert_eq!(cfg_lock2.write_at(0, b"version=2\n"), Ok(10));
        assert_eq!(
            fs.rename(
                &root,
                "config.lock",
                &root,
                "config",
                true,
                cfg_lock2.ino(),
                Some(cfg_v1.ino()),
                &creds,
            ),
            Err(FsError::Exists)
        );

        // 3) POSIX overwrite rename (noreplace=false, dest exists) atomically
        //    replaces `config` in ONE single JBD2 RENAME_OVERWRITE transaction
        //    while an existing open reference (`cfg_v1`) continues reading the
        //    old contents until closed.
        fs.rename(
            &root,
            "config.lock",
            &root,
            "config",
            false,
            cfg_lock2.ino(),
            Some(cfg_v1.ino()),
            &creds,
        )
        .unwrap();
        assert!(matches!(
            fs.lookup(&root, "config.lock"),
            Err(FsError::NotFound)
        ));
        let cfg_v2 = fs.lookup(&root, "config").unwrap();
        assert_eq!(cfg_v2.ino(), cfg_lock2.ino());
        let cfg_v2_ext2 = cfg_v2.as_any().downcast_ref::<Ext2Inode>().unwrap();
        let cfg_v1_ext2 = cfg_v1.as_any().downcast_ref::<Ext2Inode>().unwrap();
        let mut blk = [0u8; BLK];
        let v2_phys = cfg_v2_ext2.raw.read().block[0];
        let v1_phys = cfg_v1_ext2.raw.read().block[0];
        assert_ne!(v2_phys, 0);
        assert_ne!(v1_phys, 0);
        assert_ne!(v2_phys, v1_phys);
        fs.read_block(v2_phys, &mut blk).unwrap();
        assert_eq!(&blk[..10], b"version=2\n");
        fs.read_block(v1_phys, &mut blk).unwrap();
        assert_eq!(&blk[..10], b"version=1\n");

        // 3b) Uncheckpointed crash-replay BEFORE sync must cleanly replay the
        //     single-transaction RENAME_OVERWRITE intent and recover `config` = v2.
        let uncheckpointed_snap = dev.durable_snapshot();
        let crash_remount =
            Ext2Fs::mount(Arc::try_new(CoalescingCrashDevice::new(uncheckpointed_snap)).unwrap())
                .unwrap();
        let croot = crash_remount.root_inode();
        assert!(matches!(
            crash_remount.lookup(&croot, "config.lock"),
            Err(FsError::NotFound)
        ));
        let ccfg = crash_remount.lookup(&croot, "config").unwrap();
        assert_eq!(ccfg.ino(), cfg_lock2.ino());
        drop((ccfg, croot, crash_remount));

        // 3c) Overwrite rename from a shorter source name ("t") onto a much
        //     longer existing destination name works because the destination
        //     dirent's inode is rewritten in-place.
        let long_dst = fs
            .create(
                &root,
                "very_long_existing_target_name",
                FileMode::regular(0o644),
                &creds,
            )
            .unwrap();
        assert_eq!(long_dst.write_at(0, b"old-long"), Ok(8));
        let short_src = fs
            .create(&root, "t", FileMode::regular(0o644), &creds)
            .unwrap();
        assert_eq!(short_src.write_at(0, b"new-short"), Ok(9));
        fs.rename(
            &root,
            "t",
            &root,
            "very_long_existing_target_name",
            false,
            short_src.ino(),
            Some(long_dst.ino()),
            &creds,
        )
        .unwrap();
        assert!(matches!(fs.lookup(&root, "t"), Err(FsError::NotFound)));
        assert_eq!(
            fs.lookup(&root, "very_long_existing_target_name")
                .unwrap()
                .ino(),
            short_src.ino()
        );
        drop((long_dst, short_src));

        // 3d) Dot / dotdot names are rejected directly with Invalid.
        assert_eq!(
            fs.rename(
                &root,
                ".",
                &root,
                "..",
                false,
                root.ino(),
                Some(root.ino()),
                &creds,
            ),
            Err(FsError::Invalid)
        );

        // 4) POSIX same-inode rename is a no-op.
        fs.rename(
            &root,
            "config",
            &root,
            "config",
            false,
            cfg_v2.ino(),
            Some(cfg_v2.ino()),
            &creds,
        )
        .unwrap();
        assert_eq!(fs.lookup(&root, "config").unwrap().ino(), cfg_v2.ino());

        // 5) Drop old handle, sync, and verify clean remount preserves v2 on disk.
        drop((cfg_lock, cfg_v1, cfg_lock2, cfg_v2));
        assert_eq!(FileSystem::sync(&*fs), Ok(()));
        let snap = dev.durable_snapshot();
        let remount =
            Ext2Fs::mount(Arc::try_new(CoalescingCrashDevice::new(snap)).unwrap()).unwrap();
        let rroot = remount.root_inode();
        let rcfg = remount.lookup(&rroot, "config").unwrap();
        assert_eq!(rcfg.stat().unwrap().size, 10);
        let rcfg_ext2 = rcfg.as_any().downcast_ref::<Ext2Inode>().unwrap();
        let rphys = rcfg_ext2.raw.read().block[0];
        remount.read_block(rphys, &mut blk).unwrap();
        assert_eq!(&blk[..10], b"version=2\n");
    }

    /// BlockDevice wrapper adding deferred async `submit_bio` (`complete_bio_async`)
    /// on top of `CoalescingCrashDevice` so hosted tests exercise the full
    /// `Ext2Inode` -> `BioChain` -> `SoftirqVec::Block` completion pipeline.
    struct AsyncBioCrashDevice {
        inner: CoalescingCrashDevice,
        bio_reads: AtomicUsize,
    }

    impl AsyncBioCrashDevice {
        fn new(bytes: Vec<u8>) -> Self {
            Self {
                inner: CoalescingCrashDevice::new(bytes),
                bio_reads: AtomicUsize::new(0),
            }
        }
    }

    impl BlockDevice for AsyncBioCrashDevice {
        fn name(&self) -> &str {
            self.inner.name()
        }

        fn sector_size(&self) -> u32 {
            self.inner.sector_size()
        }

        fn capacity_sectors(&self) -> u64 {
            self.inner.capacity_sectors()
        }

        fn submit_bio(&self, mut bio: block::Bio) -> Result<(), block::BlockError> {
            if bio.op != block::BioOp::Read {
                bio.complete(Err(block::BlockError::NotSupported));
                return Err(block::BlockError::NotSupported);
            }
            let total = bio.total_len();
            let mut sector = bio.sector;
            let sector_sz = self.sector_size() as u64;
            for idx in 0..bio.vectors().len() {
                let dst = bio.vector_mut(idx).unwrap();
                let n = match self.inner.read_sync(sector, dst) {
                    Ok(n) => n,
                    Err(e) => {
                        bio.complete(Err(e));
                        return Err(e);
                    }
                };
                if n != dst.len() {
                    bio.complete(Err(block::BlockError::Io));
                    return Err(block::BlockError::Io);
                }
                sector += (dst.len() as u64) / sector_sz;
            }
            // lint-fetch-add: allow (bounded unit-test BIO read counter)
            self.bio_reads.fetch_add(1, Ordering::AcqRel);
            block::complete_bio_async(bio, Ok(total));
            Ok(())
        }

        fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, block::BlockError> {
            self.inner.read_sync(sector, buf)
        }

        fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, block::BlockError> {
            self.inner.write_sync(sector, buf)
        }

        fn flush(&self) -> Result<(), block::BlockError> {
            self.inner.flush()
        }

        fn durability(&self) -> block::DurabilityGuarantee {
            self.inner.durability()
        }

        fn supports_coalesced_write(&self) -> bool {
            self.inner.supports_coalesced_write()
        }
    }

    #[test]
    fn ext2_odirect_bypass_alignment_and_buffered_coherence_via_bio_chain() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = Arc::try_new(AsyncBioCrashDevice::new(synthetic_4k_ext3_image())).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let file = fs.load_inode(FILE_INO).unwrap();
        assert_eq!(file.direct_io_align(), Some(512));

        // 1) Unaligned offset or length must fail with Invalid (EINVAL).
        let mut unaligned = [0u8; 513];
        assert_eq!(
            file.read_direct_at(0, &mut unaligned),
            Err(FsError::Invalid)
        );
        let mut aligned = [0u8; 512];
        assert_eq!(
            file.read_direct_at(128, &mut aligned),
            Err(FsError::Invalid)
        );
        assert_eq!(
            file.write_direct_at(128, &aligned, false),
            Err(FsError::Invalid)
        );
        assert_eq!(
            file.write_direct_at(0, &unaligned, false),
            Err(FsError::Invalid)
        );

        // 2) Buffered write followed by O_DIRECT read flushes dirty data and reads
        //    directly via async BioChain without inserting into PAGE_CACHE.
        let buffered_payload = [0x33u8; BLK];
        assert_eq!(file.write_buffered_at(0, &buffered_payload), Ok(BLK));
        assert!(!PAGE_CACHE.is_page_uptodate(file.cache_id, 0));

        let dio_reads_before = page_cache::readahead_direct_io_stats().direct_io_reads;
        let bio_reads_before = dev.bio_reads.load(Ordering::Acquire);
        let mut read_buf = [0u8; BLK];
        assert_eq!(file.read_direct_at(0, &mut read_buf), Ok(BLK));
        assert_eq!(read_buf, buffered_payload);
        assert!(dev.bio_reads.load(Ordering::Acquire) > bio_reads_before);
        assert_eq!(
            page_cache::readahead_direct_io_stats().direct_io_reads,
            dio_reads_before + 1
        );
        // O_DIRECT read MUST NOT pollute PAGE_CACHE.
        assert!(!PAGE_CACHE.is_page_uptodate(file.cache_id, 0));

        // 3) Seed a clean page in PAGE_CACHE; O_DIRECT write must invalidate it,
        //    persist directly to disk, and leave PAGE_CACHE empty.
        let seeded = page_cache::find_or_create_page(
            file.cache_id,
            0,
            0,
            |_, _| true,
            |_, _| {},
            || Some(0x6100),
        )
        .expect("seed page 0");
        seeded.set_state(page_cache::PageState::Uptodate);
        drop(seeded);
        assert!(PAGE_CACHE.is_page_uptodate(file.cache_id, 0));

        let dio_writes_before = page_cache::readahead_direct_io_stats().direct_io_writes;
        let direct_payload = [0x99u8; BLK];
        assert_eq!(file.write_direct_at(0, &direct_payload, true), Ok(BLK));
        assert_eq!(
            page_cache::readahead_direct_io_stats().direct_io_writes,
            dio_writes_before + 1
        );
        assert!(
            !PAGE_CACHE.is_page_uptodate(file.cache_id, 0),
            "O_DIRECT write must invalidate cached page"
        );
        let mut verify = [0u8; BLK];
        assert_eq!(file.read_direct_at(0, &mut verify), Ok(BLK));
        assert_eq!(verify, direct_payload);

        // 4) O_DIRECT | O_APPEND succeeds on aligned EOF and rejects unaligned EOF.
        let append_payload = [0xCCu8; BLK];
        assert_eq!(
            file.append_write_direct(&append_payload, false),
            Ok((BLK, 2 * BLK as u64))
        );
        // Write 7 bytes buffered so EOF becomes unaligned (2*BLK + 7), then O_DIRECT append fails.
        assert_eq!(file.write_buffered_at(2 * BLK as u64, b"unalign"), Ok(7));
        assert_eq!(
            file.append_write_direct(&append_payload, false),
            Err(FsError::Invalid)
        );
    }

    #[test]
    fn ext2_readahead_bio_chain_prefetch_marker_and_fadvise_dontneed_eviction() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = Arc::try_new(AsyncBioCrashDevice::new(synthetic_4k_ext3_image())).unwrap();
        let fs = Ext2Fs::mount(dev.clone()).unwrap();
        let file = fs.load_inode(FILE_INO).unwrap();

        // Populate 3 contiguous 4 KiB blocks durably on disk.
        let mut data = Vec::new();
        data.try_reserve_exact(3 * BLK).unwrap();
        data.resize(3 * BLK, 0);
        data[0..BLK].fill(0x11);
        data[BLK..2 * BLK].fill(0x22);
        data[2 * BLK..3 * BLK].fill(0x33);
        assert_eq!(file.write_at(0, &data), Ok(3 * BLK));

        // Coalesced async BioChain readahead prefetches pages 0..3 with PG_readahead on page 1.
        let mut next_pfn = 0x7100u64;
        let bio_before = dev.bio_reads.load(Ordering::Acquire);
        let ra_before = page_cache::readahead_direct_io_stats().pgreadahead_pages;
        let populated = file.readahead_pages_inner(0, 3, Some(1), 0, || {
            let pfn = next_pfn;
            next_pfn += 1;
            Some(pfn)
        });
        assert_eq!(populated, 3);
        assert_eq!(
            page_cache::readahead_direct_io_stats().pgreadahead_pages,
            ra_before + 3
        );
        // Contiguous physical blocks coalesce into a single async BIO read!
        assert!(dev.bio_reads.load(Ordering::Acquire) >= bio_before + 1);
        assert!(PAGE_CACHE.is_page_uptodate(file.cache_id, 0));
        assert!(PAGE_CACHE.is_page_uptodate(file.cache_id, 1));
        assert!(PAGE_CACHE.is_page_uptodate(file.cache_id, 2));

        // Marker sits on page 1 (not page 0), triggers once, then clears.
        assert!(!file.check_and_clear_readahead_marker(0, 0));
        assert!(file.check_and_clear_readahead_marker(1, 1));
        assert!(!file.check_and_clear_readahead_marker(1, 1));

        // POSIX_FADV_DONTNEED evicts the clean prefetched pages.
        assert_eq!(file.evict_cached_range(0, 2), 3);
        assert!(!PAGE_CACHE.is_page_uptodate(file.cache_id, 0));
        assert!(!PAGE_CACHE.is_page_uptodate(file.cache_id, 1));
        assert!(!PAGE_CACHE.is_page_uptodate(file.cache_id, 2));

        // Partial EOF page tail-zeroing prevents exposing on-disk padding beyond file_size.
        let src_dirty_tail = [0xABu8; PAGE_SIZE];
        let mut dst_page = [0xFFu8; PAGE_SIZE];
        Ext2Inode::copy_eof_zeroed_page(&src_dirty_tail, PAGE_SIZE as u64 + 77, 1, &mut dst_page);
        assert_eq!(&dst_page[..77], &[0xABu8; 77]);
        assert!(dst_page[77..].iter().all(|&b| b == 0));
    }
}
