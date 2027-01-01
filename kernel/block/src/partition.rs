//! GPT and MBR block device partition discovery and virtual partition devices.
//!
//! Scans newly registered whole-disk [`BlockDevice`] instances for:
//! 1. **GUID Partition Table (GPT)** — validates LBA 1 `"EFI PART"` header,
//!    header size, IEEE 802.3 CRC32 over both header and partition entry array,
//!    usable LBA window, and per-entry bounds.
//! 2. **Master Boot Record (MBR)** — validates sector-0 `0x55AA` signature,
//!    primary partitions (1–4), and extended boot record (EBR) logical
//!    partition chains (5+) with explicit cycle detection and container bounds.
//!
//! Each discovered partition is exposed as a [`PartitionBlockDevice`] wrapper
//! that translates every `submit_bio` / `read_sync` / `write_sync` /
//! `write_batch_sync` LBA into `[start_lba, start_lba + sector_count)` on the
//! parent device with strict overflow and out-of-bounds rejection.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::{Bio, BioOp, BlockDevice, BlockError, BlockGeometry, DurabilityGuarantee};

static PARTITION_LAST_HOLDER_RELEASED: AtomicUsize = AtomicUsize::new(0);
static PARTITION_INFLIGHT_DRAINED: AtomicUsize = AtomicUsize::new(0);

/// Register a callback invoked (outside all partition locks) whenever the last
/// open/mount/DM holder on a loop-backed [`PartitionBlockDevice`] is released.
pub fn register_partition_holder_released_hook(cb: fn(&str)) {
    PARTITION_LAST_HOLDER_RELEASED.store(cb as *const () as usize, Ordering::Release);
}

/// Register a non-blocking deferred-handoff callback invoked (outside all
/// partition locks) whenever the last in-flight partition I/O finishes after
/// having blocked retirement on a loop-backed [`PartitionBlockDevice`].
pub fn register_partition_inflight_drained_hook(cb: fn(&str)) {
    PARTITION_INFLIGHT_DRAINED.store(cb as *const () as usize, Ordering::Release);
}

/// Maximum partitions exposed per whole disk (matches standard Linux minor span).
pub const MAX_PARTITIONS_PER_DISK: usize = 16;

/// Maximum GPT partition entries inspected when verifying the entry array CRC32.
const MAX_GPT_ENTRIES: u32 = 1024;

/// Maximum GPT entry array byte size accepted (128 KiB, covers 1024 x 128 B).
const MAX_GPT_TABLE_BYTES: usize = 128 * 1024;

/// MBR boot signature at bytes `[510..512]`.
const MBR_SIGNATURE: [u8; 2] = [0x55, 0xAA];

/// MBR partition table offset and entry size.
const MBR_TABLE_OFFSET: usize = 446;
const MBR_ENTRY_SIZE: usize = 16;
const MBR_PRIMARY_COUNT: usize = 4;

/// MBR partition type codes for extended containers and GPT protective MBR.
const MBR_TYPE_EXTENDED_CHS: u8 = 0x05;
const MBR_TYPE_EXTENDED_LBA: u8 = 0x0F;
const MBR_TYPE_LINUX_EXTENDED: u8 = 0x85;
const MBR_TYPE_GPT_PROTECTIVE: u8 = 0xEE;

/// GPT header signature `"EFI PART"`.
const GPT_SIGNATURE: [u8; 8] = *b"EFI PART";
const GPT_HEADER_MIN_SIZE: usize = 92;
const GPT_ENTRY_MIN_SIZE: usize = 128;
const GPT_ENTRY_MAX_SIZE: usize = 512;

/// Partitioning scheme detected on a block device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartitionScheme {
    Mbr,
    Gpt,
}

/// Metadata describing one validated on-disk partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartitionDescriptor {
    /// 1-based Linux partition number (1–4 primary MBR, 5+ logical MBR, 1+ GPT).
    pub number: u32,
    /// Starting logical block address on the parent device.
    pub start_lba: u64,
    /// Partition length in logical sectors of the parent device.
    pub sector_count: u64,
    /// Partition table scheme.
    pub scheme: PartitionScheme,
    /// MBR partition type byte (`0` for GPT).
    pub mbr_type: u8,
    /// GPT partition type GUID (`[0; 16]` for MBR).
    pub gpt_type_guid: [u8; 16],
    /// GPT unique partition GUID (`[0; 16]` for MBR).
    pub gpt_unique_guid: [u8; 16],
}

/// Compute IEEE 802.3 CRC32 (reflected polynomial `0xEDB8_8320`), used by GPT.
pub fn crc32_ieee(data: &[u8]) -> u32 {
    crc32_ieee_update(0xFFFF_FFFF, data) ^ 0xFFFF_FFFF
}

/// Incremental IEEE 802.3 CRC32 step (initial state `0xFFFF_FFFF`, final XOR `0xFFFF_FFFF`).
fn crc32_ieee_update(mut crc: u32, data: &[u8]) -> u32 {
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    crc
}

/// Format a raw 16-byte UEFI/GPT mixed-endian GUID into canonical lowercase
/// RFC 4122 hyphenated form (`xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`).
pub fn format_gpt_guid(raw: &[u8; 16]) -> Result<String, BlockError> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::new();
    out.try_reserve_exact(36).map_err(|_| BlockError::NoMem)?;
    let order: [usize; 16] = [3, 2, 1, 0, 5, 4, 7, 6, 8, 9, 10, 11, 12, 13, 14, 15];
    for (pos, &idx) in order.iter().enumerate() {
        if matches!(pos, 4 | 6 | 8 | 10) {
            out.push('-');
        }
        let b = raw[idx];
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    Ok(out)
}

/// Parse a canonical hyphenated (or `{...}`-wrapped) GUID string into its raw
/// 16-byte UEFI/GPT mixed-endian representation.
pub fn parse_gpt_guid(s: &str) -> Option<[u8; 16]> {
    let trimmed = s.trim().trim_start_matches('{').trim_end_matches('}');
    let bytes = trimmed.as_bytes();
    if bytes.len() != 36
        || bytes[8] != b'-'
        || bytes[13] != b'-'
        || bytes[18] != b'-'
        || bytes[23] != b'-'
    {
        return None;
    }
    let hex_val = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    let mut parsed = [0u8; 16];
    let mut bi = 0usize;
    let mut out_idx = 0usize;
    while out_idx < 16 {
        if matches!(bi, 8 | 13 | 18 | 23) {
            bi += 1;
        }
        let hi = hex_val(bytes[bi])?;
        let lo = hex_val(bytes[bi + 1])?;
        parsed[out_idx] = (hi << 4) | lo;
        bi += 2;
        out_idx += 1;
    }
    // Convert RFC 4122 big-endian fields back into UEFI/GPT mixed-endian order.
    let order: [usize; 16] = [3, 2, 1, 0, 5, 4, 7, 6, 8, 9, 10, 11, 12, 13, 14, 15];
    let mut raw = [0u8; 16];
    for (pos, &idx) in order.iter().enumerate() {
        raw[idx] = parsed[pos];
    }
    Some(raw)
}

/// Format Linux-standard partition device name:
/// - Parent ending in an ASCII digit (e.g. `nvme0n1`, `loop0`) -> `<parent>p<N>` (`nvme0n1p1`)
/// - Otherwise (e.g. `vda`, `sda`) -> `<parent><N>` (`vda1`).
pub fn format_partition_name(parent: &str, part_num: u32) -> Result<String, BlockError> {
    let needs_p = parent.as_bytes().last().is_some_and(u8::is_ascii_digit);
    let mut digits = [0u8; 10];
    let mut pos = digits.len();
    let mut n = part_num;
    loop {
        pos -= 1;
        digits[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    let digit_bytes = &digits[pos..];
    let total_len = parent
        .len()
        .checked_add(usize::from(needs_p))
        .and_then(|v| v.checked_add(digit_bytes.len()))
        .ok_or(BlockError::Invalid)?;
    let mut name = String::new();
    name.try_reserve_exact(total_len)
        .map_err(|_| BlockError::NoMem)?;
    name.push_str(parent);
    if needs_p {
        name.push('p');
    }
    let digit_str = core::str::from_utf8(digit_bytes).map_err(|_| BlockError::Invalid)?;
    name.push_str(digit_str);
    Ok(name)
}

#[inline]
fn is_extended_mbr_type(part_type: u8) -> bool {
    matches!(
        part_type,
        MBR_TYPE_EXTENDED_CHS | MBR_TYPE_EXTENDED_LBA | MBR_TYPE_LINUX_EXTENDED
    )
}

#[inline]
fn read_le_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_le_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

/// Allocate a fallible zeroed sector buffer of length `len`.
fn try_alloc_zeroed_buf(len: usize) -> Result<Vec<u8>, BlockError> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|_| BlockError::NoMem)?;
    buf.resize(len, 0);
    Ok(buf)
}

/// Check whether LBA 0 contains a valid protective or hybrid MBR (`0x55AA` + `0xEE` entry).
#[inline]
fn has_protective_mbr(mbr_buf: &[u8]) -> bool {
    if mbr_buf.len() < 512 || mbr_buf[510..512] != MBR_SIGNATURE {
        return false;
    }
    for i in 0..MBR_PRIMARY_COUNT {
        let base = MBR_TABLE_OFFSET + i * MBR_ENTRY_SIZE;
        if mbr_buf[base + 4] == MBR_TYPE_GPT_PROTECTIVE {
            return true;
        }
    }
    false
}

/// Check whether candidate `[start_lba, start_lba + sector_count)` overlaps any
/// already-accepted partition descriptor.
#[inline]
fn overlaps_existing(existing: &[PartitionDescriptor], start_lba: u64, sector_count: u64) -> bool {
    let Some(end) = start_lba.checked_add(sector_count) else {
        return true;
    };
    existing.iter().any(|p| {
        let p_end = p.start_lba.saturating_add(p.sector_count);
        start_lba < p_end && p.start_lba < end
    })
}

/// Never parse a partial sector. In particular, the GPT and EBR loops
/// reuse buffers whose unread suffix still belongs to the previous LBA.
#[inline]
fn read_exact_sector(device: &dyn BlockDevice, lba: u64, buf: &mut [u8]) -> Result<(), BlockError> {
    if device.read_sync(lba, buf)? != buf.len() {
        return Err(BlockError::Io);
    }
    Ok(())
}

/// Try parsing a GPT partition table from LBA 1 of `device`.
///
/// Returns `Ok(Some(descriptors))` if a valid GPT header and entry array are
/// present, `Ok(None)` if LBA 1 does not contain a valid GPT (allowing fallback
/// to MBR), or `Err(BlockError::NoMem)` on allocation failure.
fn try_parse_gpt(
    device: &dyn BlockDevice,
    sector_size: usize,
    total_sectors: u64,
    strict_io: bool,
) -> Result<Option<Vec<PartitionDescriptor>>, BlockError> {
    if total_sectors < 4 {
        return Ok(None);
    }

    let mut hdr_buf = try_alloc_zeroed_buf(sector_size)?;
    if let Err(err) = read_exact_sector(device, 1, &mut hdr_buf) {
        return if strict_io { Err(err) } else { Ok(None) };
    }

    if hdr_buf.len() < GPT_HEADER_MIN_SIZE || hdr_buf[0..8] != GPT_SIGNATURE {
        return Ok(None);
    }

    let header_size = read_le_u32(&hdr_buf, 12) as usize;
    if header_size < GPT_HEADER_MIN_SIZE || header_size > sector_size {
        return Ok(None);
    }
    let expected_hdr_crc = read_le_u32(&hdr_buf, 16);

    // Stream header CRC32 with bytes [16..20] zeroed per UEFI spec (zero stack buffer).
    let mut hdr_crc_state = 0xFFFF_FFFFu32;
    hdr_crc_state = crc32_ieee_update(hdr_crc_state, &hdr_buf[..16]);
    hdr_crc_state = crc32_ieee_update(hdr_crc_state, &[0u8; 4]);
    hdr_crc_state = crc32_ieee_update(hdr_crc_state, &hdr_buf[20..header_size]);
    if (hdr_crc_state ^ 0xFFFF_FFFF) != expected_hdr_crc {
        return Ok(None);
    }

    let my_lba = read_le_u64(&hdr_buf, 24);
    let alternate_lba = read_le_u64(&hdr_buf, 32);
    let first_usable_lba = read_le_u64(&hdr_buf, 40);
    let last_usable_lba = read_le_u64(&hdr_buf, 48);
    let entries_lba = read_le_u64(&hdr_buf, 72);
    let num_entries = read_le_u32(&hdr_buf, 80);
    let entry_size = read_le_u32(&hdr_buf, 84) as usize;
    let expected_entries_crc = read_le_u32(&hdr_buf, 88);

    if my_lba != 1
        || alternate_lba <= last_usable_lba
        || alternate_lba >= total_sectors
        || first_usable_lba < 2
        || last_usable_lba < first_usable_lba
        || last_usable_lba >= total_sectors.saturating_sub(1)
        || num_entries == 0
        || num_entries > MAX_GPT_ENTRIES
        || entry_size < GPT_ENTRY_MIN_SIZE
        || entry_size > GPT_ENTRY_MAX_SIZE
        || !entry_size.is_power_of_two()
    {
        return Ok(None);
    }

    let Some(table_bytes) = (num_entries as usize)
        .checked_mul(entry_size)
        .filter(|&n| n <= MAX_GPT_TABLE_BYTES)
    else {
        return Ok(None);
    };
    let table_sectors = ((table_bytes + sector_size - 1) / sector_size) as u64;
    // UEFI §5.3.2: primary partition entry array must lie strictly between the
    // primary GPT header (LBA 1) and `first_usable_lba`, and the usable range
    // must end before the backup partition entry array + backup header.
    let Some(table_end) = entries_lba.checked_add(table_sectors) else {
        return Ok(None);
    };
    let backup_array_start = alternate_lba.saturating_sub(table_sectors);
    if entries_lba < 2 || table_end > first_usable_lba || last_usable_lba >= backup_array_start {
        return Ok(None);
    }

    // Stream partition entry array sector-by-sector so we verify the full CRC32
    // without requiring a contiguous multi-page allocation.
    let mut sector_buf = try_alloc_zeroed_buf(sector_size)?;
    let mut entry_buf = [0u8; GPT_ENTRY_MAX_SIZE];
    let mut entry_filled = 0usize;
    let mut entry_index: u32 = 0;
    let mut remaining_table_bytes = table_bytes;
    let mut crc_state: u32 = 0xFFFF_FFFF;

    let mut out = Vec::new();
    out.try_reserve_exact(MAX_PARTITIONS_PER_DISK)
        .map_err(|_| BlockError::NoMem)?;

    for s in 0..table_sectors {
        if let Err(err) = read_exact_sector(device, entries_lba + s, &mut sector_buf) {
            return if strict_io { Err(err) } else { Ok(None) };
        }
        let usable = remaining_table_bytes.min(sector_size);
        let chunk = &sector_buf[..usable];
        crc_state = crc32_ieee_update(crc_state, chunk);
        remaining_table_bytes -= usable;

        let mut off = 0usize;
        while off < chunk.len() && entry_index < num_entries {
            let need = entry_size - entry_filled;
            let take = need.min(chunk.len() - off);
            entry_buf[entry_filled..entry_filled + take].copy_from_slice(&chunk[off..off + take]);
            entry_filled += take;
            off += take;

            if entry_filled == entry_size {
                let mut type_guid = [0u8; 16];
                type_guid.copy_from_slice(&entry_buf[0..16]);
                let mut unique_guid = [0u8; 16];
                unique_guid.copy_from_slice(&entry_buf[16..32]);
                let start_lba = read_le_u64(&entry_buf, 32);
                let end_lba = read_le_u64(&entry_buf, 40);

                if type_guid != [0u8; 16] {
                    let valid_range = start_lba >= first_usable_lba
                        && end_lba >= start_lba
                        && end_lba <= last_usable_lba;
                    let sector_count = if valid_range {
                        end_lba
                            .checked_sub(start_lba)
                            .and_then(|d| d.checked_add(1))
                    } else {
                        None
                    };
                    if let Some(sector_count) = sector_count {
                        let duplicate_or_zero_guid = strict_io
                            && (unique_guid == [0u8; 16]
                                || out.iter().any(|p: &PartitionDescriptor| {
                                    p.gpt_unique_guid == unique_guid
                                }));
                        if !duplicate_or_zero_guid
                            && out.len() < MAX_PARTITIONS_PER_DISK
                            && !overlaps_existing(&out, start_lba, sector_count)
                        {
                            out.push(PartitionDescriptor {
                                number: entry_index + 1,
                                start_lba,
                                sector_count,
                                scheme: PartitionScheme::Gpt,
                                mbr_type: 0,
                                gpt_type_guid: type_guid,
                                gpt_unique_guid: unique_guid,
                            });
                        } else if strict_io {
                            return Err(BlockError::Invalid);
                        }
                    } else if strict_io {
                        return Err(BlockError::Invalid);
                    }
                }
                entry_filled = 0;
                entry_index += 1;
            }
        }
    }

    if (crc_state ^ 0xFFFF_FFFF) != expected_entries_crc {
        return Ok(None);
    }

    Ok(Some(out))
}

/// Parse an MBR partition table (primary entries 1–4 plus optional EBR logical
/// chain 5+) from already-read LBA 0 `mbr_buf`.
fn parse_mbr(
    device: &dyn BlockDevice,
    mbr_buf: &[u8],
    sector_size: usize,
    total_sectors: u64,
    strict_io: bool,
) -> Result<Vec<PartitionDescriptor>, BlockError> {
    let mut out = Vec::new();
    out.try_reserve_exact(MAX_PARTITIONS_PER_DISK)
        .map_err(|_| BlockError::NoMem)?;

    if mbr_buf.len() < 512 || mbr_buf[510..512] != MBR_SIGNATURE {
        return Ok(out);
    }

    let mut extended_container: Option<(u64, u64)> = None;

    for i in 0..MBR_PRIMARY_COUNT {
        let base = MBR_TABLE_OFFSET + i * MBR_ENTRY_SIZE;
        let part_type = mbr_buf[base + 4];
        let start_lba = read_le_u32(mbr_buf, base + 8) as u64;
        let sector_count = read_le_u32(mbr_buf, base + 12) as u64;

        if part_type == 0 || part_type == MBR_TYPE_GPT_PROTECTIVE {
            continue;
        }
        if start_lba == 0
            || sector_count == 0
            || start_lba
                .checked_add(sector_count)
                .is_none_or(|end| end > total_sectors)
        {
            continue;
        }
        if is_extended_mbr_type(part_type) {
            if extended_container.is_none() {
                extended_container = Some((start_lba, sector_count));
            }
            continue;
        }
        if out.len() < MAX_PARTITIONS_PER_DISK && !overlaps_existing(&out, start_lba, sector_count)
        {
            out.push(PartitionDescriptor {
                number: (i as u32) + 1,
                start_lba,
                sector_count,
                scheme: PartitionScheme::Mbr,
                mbr_type: part_type,
                gpt_type_guid: [0u8; 16],
                gpt_unique_guid: [0u8; 16],
            });
        }
    }

    // Walk extended boot record (EBR) chain if an extended container exists.
    if let Some((ext_base, ext_len)) = extended_container {
        let ext_end = ext_base.saturating_add(ext_len);
        let mut ebr_buf = try_alloc_zeroed_buf(sector_size)?;
        let mut visited = [0u64; MAX_PARTITIONS_PER_DISK];
        let mut visited_len = 0usize;
        let mut cur_ebr = ext_base;
        let mut logical_num: u32 = 5;

        while out.len() < MAX_PARTITIONS_PER_DISK && visited_len < visited.len() {
            if cur_ebr < ext_base || cur_ebr >= ext_end || visited[..visited_len].contains(&cur_ebr)
            {
                break;
            }
            visited[visited_len] = cur_ebr;
            visited_len += 1;

            if let Err(err) = read_exact_sector(device, cur_ebr, &mut ebr_buf) {
                if strict_io {
                    return Err(err);
                }
                break;
            }
            if ebr_buf[510..512] != MBR_SIGNATURE {
                break;
            }

            // Entry 0: logical partition relative to `cur_ebr`.
            let e0 = MBR_TABLE_OFFSET;
            let e0_type = ebr_buf[e0 + 4];
            let e0_rel = read_le_u32(&ebr_buf, e0 + 8) as u64;
            let e0_len = read_le_u32(&ebr_buf, e0 + 12) as u64;
            if e0_type != 0 && !is_extended_mbr_type(e0_type) && e0_rel > 0 && e0_len > 0 {
                if let Some(abs_start) = cur_ebr.checked_add(e0_rel) {
                    if let Some(abs_end) = abs_start.checked_add(e0_len) {
                        let hits_ebr = visited[..visited_len]
                            .iter()
                            .any(|&ebr_lba| ebr_lba >= abs_start && ebr_lba < abs_end);
                        if abs_start > cur_ebr
                            && abs_end <= ext_end
                            && abs_end <= total_sectors
                            && !hits_ebr
                            && !overlaps_existing(&out, abs_start, e0_len)
                        {
                            out.push(PartitionDescriptor {
                                number: logical_num,
                                start_lba: abs_start,
                                sector_count: e0_len,
                                scheme: PartitionScheme::Mbr,
                                mbr_type: e0_type,
                                gpt_type_guid: [0u8; 16],
                                gpt_unique_guid: [0u8; 16],
                            });
                            logical_num += 1;
                        }
                    }
                }
            }

            // Entry 1: link to next EBR relative to `ext_base`.
            let e1 = MBR_TABLE_OFFSET + MBR_ENTRY_SIZE;
            let e1_type = ebr_buf[e1 + 4];
            let e1_rel = read_le_u32(&ebr_buf, e1 + 8) as u64;
            if !is_extended_mbr_type(e1_type) || e1_rel == 0 {
                break;
            }
            match ext_base.checked_add(e1_rel) {
                Some(next_ebr)
                    if next_ebr >= ext_base
                        && next_ebr < ext_end
                        && !visited[..visited_len].contains(&next_ebr)
                        && !overlaps_existing(&out, next_ebr, 1) =>
                {
                    cur_ebr = next_ebr;
                }
                _ => break,
            }
        }
    }

    Ok(out)
}

/// Check whether LBA 1 or the backup GPT header at `total_sectors - 1` carries
/// the `"EFI PART"` signature. Propagates underlying I/O errors in strict scans.
fn has_gpt_signature_strict(
    device: &dyn BlockDevice,
    sector_size: usize,
    total_sectors: u64,
) -> Result<bool, BlockError> {
    if total_sectors < 4 {
        return Ok(false);
    }
    let mut buf = try_alloc_zeroed_buf(sector_size)?;
    read_exact_sector(device, 1, &mut buf)?;
    if buf.len() >= GPT_SIGNATURE.len() && buf[..GPT_SIGNATURE.len()] == GPT_SIGNATURE {
        return Ok(true);
    }
    read_exact_sector(device, total_sectors - 1, &mut buf)?;
    Ok(buf.len() >= GPT_SIGNATURE.len() && buf[..GPT_SIGNATURE.len()] == GPT_SIGNATURE)
}

/// Scan a whole-disk [`BlockDevice`] for GPT or MBR partitions.
///
/// Never scans partition devices recursively. Returns an empty `Vec` if no
/// valid partition table is found (e.g., raw ext2 superblock directly on disk).
fn scan_partitions_inner(
    device: &dyn BlockDevice,
    strict: bool,
) -> Result<Vec<PartitionDescriptor>, BlockError> {
    if device.parent_name().is_some() || device.dev_major() == crate::SR_DEV_MAJOR {
        return Ok(Vec::new());
    }
    let geom = device.geometry()?;
    let sector_size = geom.sector_size() as usize;
    let total_sectors = geom.capacity_sectors();
    if sector_size < 512
        || sector_size > 4096
        || !sector_size.is_power_of_two()
        || total_sectors < 2
    {
        return if strict {
            Err(BlockError::Invalid)
        } else {
            Ok(Vec::new())
        };
    }

    let mut mbr_buf = try_alloc_zeroed_buf(sector_size)?;
    if let Err(err) = read_exact_sector(device, 0, &mut mbr_buf) {
        return if strict { Err(err) } else { Ok(Vec::new()) };
    }

    // Prefer validated GPT only when LBA 0 carries a protective/hybrid MBR (0xEE)
    // and LBA 1 carries a valid CRC32-verified GPT header and entry array.
    // In strict mode, fail closed rather than falling back to MBR (which skips
    // 0xEE and would misclassify a corrupted or unsupported GPT as empty).
    if has_protective_mbr(&mbr_buf) {
        if let Some(gpt_parts) = try_parse_gpt(device, sector_size, total_sectors, strict)? {
            return Ok(gpt_parts);
        }
        if strict {
            return Err(BlockError::Invalid);
        }
    } else if strict && has_gpt_signature_strict(device, sector_size, total_sectors)? {
        return Err(BlockError::Invalid);
    }

    parse_mbr(device, &mbr_buf, sector_size, total_sectors, strict)
}

pub fn scan_partitions(device: &dyn BlockDevice) -> Result<Vec<PartitionDescriptor>, BlockError> {
    scan_partitions_inner(device, false)
}

/// Strict partition scanner for live `BLKRRPART` rescans.
///
/// Propagates underlying block read errors and fails closed on corrupted,
/// unsupported, or unlinked GPT headers instead of misclassifying them as
/// empty, while still returning an empty `Vec` for a readable blank disk or a
/// valid empty GPT.
pub fn scan_partitions_strict(
    device: &dyn BlockDevice,
) -> Result<Vec<PartitionDescriptor>, BlockError> {
    scan_partitions_inner(device, true)
}

/// Strictly verify that a whole-disk [`BlockDevice`] carries no GPT or MBR
/// partition table metadata (including valid empty GPTs, corrupted/unsupported
/// GPTs, backup GPT headers, or MBR entries such as empty extended containers).
pub fn is_unpartitioned_disk_strict(device: &dyn BlockDevice) -> Result<bool, BlockError> {
    if device.parent_name().is_some() || device.dev_major() == crate::SR_DEV_MAJOR {
        return Ok(false);
    }
    let geom = device.geometry()?;
    let sector_size = geom.sector_size() as usize;
    let total_sectors = geom.capacity_sectors();
    if sector_size < 512
        || sector_size > 4096
        || !sector_size.is_power_of_two()
        || total_sectors < 4
    {
        return Err(BlockError::Invalid);
    }

    let mut mbr_buf = try_alloc_zeroed_buf(sector_size)?;
    read_exact_sector(device, 0, &mut mbr_buf)?;

    if has_protective_mbr(&mbr_buf) || mbr_buf[MBR_TABLE_OFFSET..512].iter().any(|&b| b != 0) {
        return Ok(false);
    }
    if has_gpt_signature_strict(device, sector_size, total_sectors)? {
        return Ok(false);
    }
    Ok(true)
}

#[derive(Debug, Default)]
struct PartitionHolderGate {
    open_holders: u32,
    inflight_io: usize,
    notify_on_inflight_zero: bool,
    retired: bool,
}

#[derive(Debug)]
struct PartitionGateShared {
    parent_name: String,
    is_loop_parent: bool,
    state: spin::Mutex<PartitionHolderGate>,
}

impl PartitionGateShared {
    /// Guard every access to `state` with local IRQ masking on bare metal so
    /// asynchronous `Bio::complete()` -> `PartitionIoGuard::drop()` running in
    /// softirq or IRQ context can never self-deadlock on a same-CPU holder.
    #[inline]
    fn with_state_irq_saved<R>(&self, f: impl FnOnce(&mut PartitionHolderGate) -> R) -> R {
        #[cfg(target_os = "none")]
        {
            x86_64::instructions::interrupts::without_interrupts(|| {
                let mut guard = self.state.lock();
                f(&mut guard)
            })
        }
        #[cfg(not(target_os = "none"))]
        {
            let mut guard = self.state.lock();
            f(&mut guard)
        }
    }
}

/// Owned `'static + Send` RAII guard pinning one live in-flight partition I/O
/// against concurrent retirement/rebinding without holding `holder_gate` across
/// backing I/O (also embeddable inside [`Bio`] for asynchronous BIO completion).
#[derive(Debug)]
pub(crate) struct PartitionIoGuard {
    gate: Arc<PartitionGateShared>,
    released: bool,
}

impl PartitionIoGuard {
    /// Release the in-flight partition admission counter and invoke the
    /// IRQ/softirq-safe loop-autoclear drain hook without dropping or
    /// deallocating `self.gate`. Safe to call from hard-IRQ overflow paths
    /// immediately before `core::mem::forget(bio)`.
    pub(crate) fn release_without_drop(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        let notify_loop = self.gate.with_state_irq_saved(|g| {
            g.inflight_io = g.inflight_io.saturating_sub(1);
            if g.inflight_io == 0 && g.open_holders == 0 && !g.retired && g.notify_on_inflight_zero
            {
                g.notify_on_inflight_zero = false;
                self.gate.is_loop_parent
            } else {
                false
            }
        });
        if notify_loop {
            let raw = PARTITION_INFLIGHT_DRAINED.load(Ordering::Acquire);
            if raw != 0 {
                // SAFETY: Registered exclusively via
                // `register_partition_inflight_drained_hook(fn(&str))`.
                let cb: fn(&str) = unsafe { core::mem::transmute(raw) };
                cb(&self.gate.parent_name);
            }
        }
    }
}

impl Drop for PartitionIoGuard {
    fn drop(&mut self) {
        self.release_without_drop();
    }
}

/// Block device wrapper representing a bounded slice `[start_lba, start_lba + sector_count)`
/// of a parent whole-disk [`BlockDevice`].
pub struct PartitionBlockDevice {
    parent: Arc<dyn BlockDevice>,
    name: String,
    parent_name: String,
    number: u32,
    start_lba: u64,
    sector_count: u64,
    sector_size: u32,
    gpt_unique_guid: Option<[u8; 16]>,
    holder_gate: Arc<PartitionGateShared>,
}

impl PartitionBlockDevice {
    /// Construct a validated partition wrapper over `parent`.
    pub fn try_new(
        parent: Arc<dyn BlockDevice>,
        desc: PartitionDescriptor,
    ) -> Result<Self, BlockError> {
        Self::try_new_with_retired(parent, desc, false)
    }

    /// Construct a staged partition wrapper that starts closed (`retired = true`)
    /// to opens, mounts, and I/O until [`Self::publish`] commits the full rescan.
    pub fn try_new_staged(
        parent: Arc<dyn BlockDevice>,
        desc: PartitionDescriptor,
    ) -> Result<Self, BlockError> {
        let geom = parent.geometry()?;
        Self::try_new_with_geometry(parent, geom, desc, true)
    }

    /// Construct a staged partition wrapper validated against an explicit
    /// prospective [`BlockGeometry`] (used by transactional loop configuration
    /// before committing the new binding/geometry on the live parent device).
    pub fn try_new_staged_for_geometry(
        parent: Arc<dyn BlockDevice>,
        geom: BlockGeometry,
        desc: PartitionDescriptor,
    ) -> Result<Self, BlockError> {
        Self::try_new_with_geometry(parent, geom, desc, true)
    }

    fn try_new_with_retired(
        parent: Arc<dyn BlockDevice>,
        desc: PartitionDescriptor,
        initial_retired: bool,
    ) -> Result<Self, BlockError> {
        let geom = parent.geometry()?;
        Self::try_new_with_geometry(parent, geom, desc, initial_retired)
    }

    fn try_new_with_geometry(
        parent: Arc<dyn BlockDevice>,
        geom: BlockGeometry,
        desc: PartitionDescriptor,
        initial_retired: bool,
    ) -> Result<Self, BlockError> {
        // Enforce the whole-disk parent invariant across all public Rust
        // constructors: reject nested partitions (which would overwrite
        // `Bio::part_io_guard`) and DM-backed partition wrappers (which would
        // conceal lower DM dependencies from cycle, depth, and mounted-suspend
        // tracking).
        if parent.parent_name().is_some()
            || parent.as_partition_device().is_some()
            || parent.dev_major() == crate::dm::DM_DEV_MAJOR
            || parent.as_dm_device().is_some()
        {
            return Err(BlockError::Invalid);
        }
        let end = desc
            .start_lba
            .checked_add(desc.sector_count)
            .ok_or(BlockError::Invalid)?;
        if desc.sector_count == 0 || end > geom.capacity_sectors() {
            return Err(BlockError::Invalid);
        }
        let pname = parent.name();
        let name = format_partition_name(pname, desc.number)?;
        let mut parent_name = String::new();
        parent_name
            .try_reserve_exact(pname.len())
            .map_err(|_| BlockError::NoMem)?;
        parent_name.push_str(pname);

        let mut gate_parent = String::new();
        gate_parent
            .try_reserve_exact(parent_name.len())
            .map_err(|_| BlockError::NoMem)?;
        gate_parent.push_str(&parent_name);
        let is_loop_parent = parent.dev_major() == crate::LOOP_DEV_MAJOR;
        let holder_gate = Arc::try_new(PartitionGateShared {
            parent_name: gate_parent,
            is_loop_parent,
            state: spin::Mutex::new(PartitionHolderGate {
                open_holders: 0,
                inflight_io: 0,
                notify_on_inflight_zero: false,
                retired: initial_retired,
            }),
        })
        .map_err(|_| BlockError::NoMem)?;

        Ok(Self {
            parent,
            name,
            parent_name,
            number: desc.number,
            start_lba: desc.start_lba,
            sector_count: desc.sector_count,
            sector_size: geom.sector_size(),
            gpt_unique_guid: if desc.scheme == PartitionScheme::Gpt {
                Some(desc.gpt_unique_guid)
            } else {
                None
            },
            holder_gate,
        })
    }

    /// Return the underlying parent whole-disk [`BlockDevice`].
    pub fn parent(&self) -> &Arc<dyn BlockDevice> {
        &self.parent
    }

    /// Commit a staged partition device, opening admission for opens, mounts, and I/O.
    pub fn publish(&self) {
        self.holder_gate.with_state_irq_saved(|g| {
            g.retired = false;
        });
    }

    /// Atomically claim an open/mount holder reference, failing closed once
    /// retirement has started during a live partition rescan.
    pub fn inc_open_holders(&self) -> Result<(), BlockError> {
        self.holder_gate.with_state_irq_saved(|g| {
            if g.retired {
                return Err(BlockError::Offline);
            }
            g.open_holders = g.open_holders.checked_add(1).ok_or(BlockError::Busy)?;
            Ok(())
        })
    }

    /// Release a previously claimed open/mount/DM holder reference.
    /// When the last holder on a live loop-backed partition drops to zero,
    /// notifies the registered hook strictly outside `holder_gate` so deferred
    /// loop autoclear retries even after DM status-snapshot `PartitionLease`
    /// destruction. If in-flight partition I/O is still active, arms
    /// `notify_on_inflight_zero` so completion schedules deferred autoclear.
    pub fn dec_open_holders(&self) {
        let notify_loop = self.holder_gate.with_state_irq_saved(|g| {
            let was_nonzero = g.open_holders > 0;
            g.open_holders = g.open_holders.saturating_sub(1);
            if was_nonzero && g.open_holders == 0 && !g.retired && self.holder_gate.is_loop_parent {
                if g.inflight_io > 0 {
                    g.notify_on_inflight_zero = true;
                }
                true
            } else {
                false
            }
        });
        if notify_loop {
            let raw = PARTITION_LAST_HOLDER_RELEASED.load(Ordering::Acquire);
            if raw != 0 {
                // SAFETY: Registered exclusively via
                // `register_partition_holder_released_hook(fn(&str))`.
                let cb: fn(&str) = unsafe { core::mem::transmute(raw) };
                cb(&self.parent_name);
            }
        }
    }

    /// Atomically mark this partition as retired when zero open/mount holders
    /// and zero in-flight I/O requests exist, preventing subsequent opens,
    /// mounts, or I/O through stale handles.
    pub fn try_begin_retire(&self) -> Result<(), BlockError> {
        self.holder_gate.with_state_irq_saved(|g| {
            if g.retired || g.open_holders > 0 {
                return Err(BlockError::Busy);
            }
            if g.inflight_io > 0 {
                g.notify_on_inflight_zero = true;
                return Err(BlockError::Busy);
            }
            g.notify_on_inflight_zero = false;
            g.retired = true;
            Ok(())
        })
    }

    /// Undo `try_begin_retire` when a staged rescan rolls back on error.
    pub fn cancel_retire(&self) {
        self.holder_gate.with_state_irq_saved(|g| {
            g.retired = false;
        });
    }

    /// Return `true` iff this partition currently has at least one active open,
    /// mount, DM holder, or in-flight I/O reference (non-mutating eligibility
    /// probe; callers must still call [`Self::try_begin_retire`] before
    /// committing teardown).
    pub fn has_open_holders(&self) -> bool {
        self.holder_gate
            .with_state_irq_saved(|g| g.open_holders > 0 || g.inflight_io > 0)
    }

    /// Admit one in-flight I/O request against `holder_gate`, failing closed
    /// with `Offline` once retirement has begun and blocking retirement until
    /// the returned guard drops after I/O completes.
    fn try_begin_io(&self) -> Result<PartitionIoGuard, BlockError> {
        self.holder_gate.with_state_irq_saved(|g| {
            if g.retired {
                return Err(BlockError::Offline);
            }
            g.inflight_io = g.inflight_io.checked_add(1).ok_or(BlockError::Busy)?;
            Ok(PartitionIoGuard {
                gate: Arc::clone(&self.holder_gate),
                released: false,
            })
        })
    }

    /// Return `true` iff this partition has been retired by a live rescan.
    pub fn is_retired(&self) -> bool {
        self.holder_gate.with_state_irq_saved(|g| g.retired)
    }

    /// Return `true` iff this partition is live (not retired) and its full
    /// extent still fits within its parent device's current sector size and
    /// capacity.
    pub fn fits_parent_geometry(&self) -> bool {
        if self.is_retired() || self.parent.sector_size() != self.sector_size {
            return false;
        }
        self.start_lba
            .checked_add(self.sector_count)
            .is_some_and(|end| end <= self.parent.capacity_sectors())
    }

    /// Translate and bounds-check `[sector, sector + count)` within this partition,
    /// ensuring the parent device's logical sector size and capacity still cover
    /// the requested range.
    #[inline]
    fn translate_range(&self, sector: u64, count: u64) -> Result<u64, BlockError> {
        if self.is_retired() {
            return Err(BlockError::Offline);
        }
        if self.parent.sector_size() != self.sector_size {
            return Err(BlockError::Invalid);
        }
        let rel_end = sector.checked_add(count).ok_or(BlockError::Invalid)?;
        if rel_end > self.sector_count {
            return Err(BlockError::Invalid);
        }
        let phys_start = self
            .start_lba
            .checked_add(sector)
            .ok_or(BlockError::Invalid)?;
        let phys_end = phys_start.checked_add(count).ok_or(BlockError::Invalid)?;
        if phys_end > self.parent.capacity_sectors() {
            return Err(BlockError::Invalid);
        }
        Ok(phys_start)
    }
}

impl BlockDevice for PartitionBlockDevice {
    fn name(&self) -> &str {
        &self.name
    }

    fn sector_size(&self) -> u32 {
        self.sector_size
    }

    fn physical_block_size(&self) -> u32 {
        self.parent.physical_block_size()
    }

    fn max_sectors_per_bio(&self) -> u32 {
        self.parent.max_sectors_per_bio()
    }

    fn capacity_sectors(&self) -> u64 {
        self.sector_count
    }

    fn geometry(&self) -> Result<BlockGeometry, BlockError> {
        BlockGeometry::from_logical(self.sector_size, self.sector_count)
    }

    fn is_read_only(&self) -> bool {
        self.parent.is_read_only()
    }

    fn dev_major(&self) -> u32 {
        let pmaj = self.parent.dev_major();
        if pmaj == crate::LOOP_DEV_MAJOR {
            crate::BLOCK_EXT_MAJOR
        } else {
            pmaj
        }
    }

    fn as_partition_device(&self) -> Option<&PartitionBlockDevice> {
        Some(self)
    }

    fn parent_name(&self) -> Option<&str> {
        Some(&self.parent_name)
    }

    fn partition_number(&self) -> Option<u32> {
        Some(self.number)
    }

    fn partition_start_lba(&self) -> Option<u64> {
        Some(self.start_lba)
    }

    fn partition_uuid(&self) -> Option<[u8; 16]> {
        self.gpt_unique_guid
    }

    fn submit_bio(&self, mut bio: Bio) -> Result<(), BlockError> {
        let io_guard = match self.try_begin_io() {
            Ok(g) => g,
            Err(e) => {
                bio.complete(Err(e));
                return Err(e);
            }
        };
        // Transfer `io_guard` into `bio` so even an asynchronous parent driver
        // keeps partition retirement blocked until `Bio::complete()` executes
        // (or the BIO is dropped), with zero heap allocation.
        bio.part_io_guard = Some(io_guard);
        match bio.op {
            BioOp::Flush => self.parent.submit_bio(bio),
            BioOp::Read | BioOp::Write => {
                if bio.op == BioOp::Write && self.is_read_only() {
                    bio.complete(Err(BlockError::ReadOnly));
                    return Err(BlockError::ReadOnly);
                }
                let total_bytes = bio.total_len();
                let ss = self.sector_size as usize;
                if total_bytes == 0 || ss == 0 || (total_bytes % ss) != 0 {
                    bio.complete(Err(BlockError::Invalid));
                    return Err(BlockError::Invalid);
                }
                let n_sectors = (total_bytes / ss) as u64;
                let phys_sector = match self.translate_range(bio.sector, n_sectors) {
                    Ok(s) => s,
                    Err(e) => {
                        bio.complete(Err(e));
                        return Err(e);
                    }
                };
                bio.sector = phys_sector;
                self.parent.submit_bio(bio)
            }
            BioOp::Discard => {
                if self.is_read_only() {
                    bio.complete(Err(BlockError::ReadOnly));
                    return Err(BlockError::ReadOnly);
                }
                if bio.num_sectors == 0 {
                    bio.complete(Err(BlockError::Invalid));
                    return Err(BlockError::Invalid);
                }
                let phys_sector = match self.translate_range(bio.sector, bio.num_sectors) {
                    Ok(s) => s,
                    Err(e) => {
                        bio.complete(Err(e));
                        return Err(e);
                    }
                };
                bio.sector = phys_sector;
                self.parent.submit_bio(bio)
            }
        }
    }

    fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
        let _io_guard = self.try_begin_io()?;
        let ss = self.sector_size as usize;
        if buf.is_empty() || ss == 0 || (buf.len() % ss) != 0 {
            return Err(BlockError::Invalid);
        }
        let n_sectors = (buf.len() / ss) as u64;
        let phys_sector = self.translate_range(sector, n_sectors)?;
        self.parent.read_sync(phys_sector, buf)
    }

    fn read_sync_sleepable(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
        let _io_guard = self.try_begin_io()?;
        let ss = self.sector_size as usize;
        if buf.is_empty() || ss == 0 || (buf.len() % ss) != 0 {
            return Err(BlockError::Invalid);
        }
        let n_sectors = (buf.len() / ss) as u64;
        let phys_sector = self.translate_range(sector, n_sectors)?;
        self.parent.read_sync_sleepable(phys_sector, buf)
    }

    fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        let _io_guard = self.try_begin_io()?;
        if self.is_read_only() {
            return Err(BlockError::ReadOnly);
        }
        let ss = self.sector_size as usize;
        if buf.is_empty() || ss == 0 || (buf.len() % ss) != 0 {
            return Err(BlockError::Invalid);
        }
        let n_sectors = (buf.len() / ss) as u64;
        let phys_sector = self.translate_range(sector, n_sectors)?;
        self.parent.write_sync(phys_sector, buf)
    }

    fn write_sync_sleepable(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        let _io_guard = self.try_begin_io()?;
        if self.is_read_only() {
            return Err(BlockError::ReadOnly);
        }
        let ss = self.sector_size as usize;
        if buf.is_empty() || ss == 0 || (buf.len() % ss) != 0 {
            return Err(BlockError::Invalid);
        }
        let n_sectors = (buf.len() / ss) as u64;
        let phys_sector = self.translate_range(sector, n_sectors)?;
        self.parent.write_sync_sleepable(phys_sector, buf)
    }

    fn read_bytes_at(&self, offset: u64, buf: &mut [u8]) -> Option<Result<usize, BlockError>> {
        let _io_guard = match self.try_begin_io() {
            Ok(g) => g,
            Err(e) => return Some(Err(e)),
        };
        if self.parent.sector_size() != self.sector_size {
            return Some(Err(BlockError::Invalid));
        }
        let part_bytes = match self.geometry().map(|g| g.capacity_bytes()) {
            Ok(b) => b,
            Err(e) => return Some(Err(e)),
        };
        if self
            .start_lba
            .checked_add(self.sector_count)
            .is_none_or(|end| end > self.parent.capacity_sectors())
        {
            return Some(Err(BlockError::Invalid));
        }
        if offset >= part_bytes || buf.is_empty() {
            return Some(Ok(0));
        }
        let limit = usize::try_from(part_bytes - offset).unwrap_or(usize::MAX);
        let to_read = buf.len().min(limit);
        let part_base = match self.start_lba.checked_mul(u64::from(self.sector_size)) {
            Some(b) => b,
            None => return Some(Err(BlockError::Invalid)),
        };
        let parent_off = match part_base.checked_add(offset) {
            Some(off) => off,
            None => return Some(Err(BlockError::Invalid)),
        };
        self.parent.read_bytes_at(parent_off, &mut buf[..to_read])
    }

    fn write_bytes_at(&self, offset: u64, data: &[u8]) -> Option<Result<usize, BlockError>> {
        let _io_guard = match self.try_begin_io() {
            Ok(g) => g,
            Err(e) => return Some(Err(e)),
        };
        if self.is_read_only() {
            return Some(Err(BlockError::ReadOnly));
        }
        if self.parent.sector_size() != self.sector_size {
            return Some(Err(BlockError::Invalid));
        }
        let part_bytes = match self.geometry().map(|g| g.capacity_bytes()) {
            Ok(b) => b,
            Err(e) => return Some(Err(e)),
        };
        if self
            .start_lba
            .checked_add(self.sector_count)
            .is_none_or(|end| end > self.parent.capacity_sectors())
        {
            return Some(Err(BlockError::Invalid));
        }
        if offset >= part_bytes {
            return Some(Err(BlockError::TooLarge));
        }
        let limit = usize::try_from(part_bytes - offset).unwrap_or(usize::MAX);
        let to_write = data.len().min(limit);
        if to_write == 0 {
            return Some(Ok(0));
        }
        let part_base = match self.start_lba.checked_mul(u64::from(self.sector_size)) {
            Some(b) => b,
            None => return Some(Err(BlockError::Invalid)),
        };
        let parent_off = match part_base.checked_add(offset) {
            Some(off) => off,
            None => return Some(Err(BlockError::Invalid)),
        };
        self.parent.write_bytes_at(parent_off, &data[..to_write])
    }

    fn write_batch_sync(&self, writes: &[(u64, &[u8])]) -> Result<(), BlockError> {
        let _io_guard = self.try_begin_io()?;
        if self.is_read_only() {
            return Err(BlockError::ReadOnly);
        }
        let ss = self.sector_size as usize;
        if ss == 0 {
            return Err(BlockError::Invalid);
        }
        // Validate ALL requests BEFORE submitting any write so we preserve
        // atomic rejection semantics on out-of-bounds batches.
        let mut translated = Vec::new();
        translated
            .try_reserve_exact(writes.len())
            .map_err(|_| BlockError::NoMem)?;
        for &(sector, buf) in writes {
            if buf.is_empty() || (buf.len() % ss) != 0 {
                return Err(BlockError::Invalid);
            }
            let n_sectors = (buf.len() / ss) as u64;
            let phys = self.translate_range(sector, n_sectors)?;
            translated.push((phys, buf));
        }
        self.parent.write_batch_sync(&translated)
    }

    fn flush(&self) -> Result<(), BlockError> {
        let _io_guard = self.try_begin_io()?;
        self.parent.flush()
    }

    fn flush_sleepable(&self) -> Result<(), BlockError> {
        let _io_guard = self.try_begin_io()?;
        self.parent.flush_sleepable()
    }

    fn durability(&self) -> DurabilityGuarantee {
        self.parent.durability()
    }

    fn supports_coalesced_write(&self) -> bool {
        self.parent.supports_coalesced_write()
    }
}

/// Named list of staged `(partition_name, device)` pairs constructed during a
/// transactional partition rescan.
pub type StagedPartitionDevices = Vec<(String, Arc<dyn BlockDevice>)>;

/// Construct validated staged `(name, device)` pairs for `descs` without modifying
/// [`crate::BLOCK_REGISTRY`]. Each staged partition starts closed to opens, mounts,
/// and I/O until [`PartitionBlockDevice::publish`] is called after all registrations
/// succeed.
pub fn build_staged_partition_devices(
    parent: &Arc<dyn BlockDevice>,
    descs: Vec<PartitionDescriptor>,
) -> Result<StagedPartitionDevices, BlockError> {
    let geom = parent.geometry()?;
    build_staged_partition_devices_for_geometry(parent, geom, descs)
}

/// Variant of [`build_staged_partition_devices`] validating extents and
/// capturing logical sector size from an explicit prospective [`BlockGeometry`]
/// while binding the resulting partition handles to the live `parent` device.
pub fn build_staged_partition_devices_for_geometry(
    parent: &Arc<dyn BlockDevice>,
    geom: BlockGeometry,
    descs: Vec<PartitionDescriptor>,
) -> Result<StagedPartitionDevices, BlockError> {
    let mut built: StagedPartitionDevices = Vec::new();
    built
        .try_reserve_exact(descs.len())
        .map_err(|_| BlockError::NoMem)?;

    for desc in descs {
        let part_dev =
            PartitionBlockDevice::try_new_staged_for_geometry(Arc::clone(parent), geom, desc)?;
        let mut name = String::new();
        name.try_reserve_exact(part_dev.name().len())
            .map_err(|_| BlockError::NoMem)?;
        name.push_str(part_dev.name());
        let arc_dev: Arc<dyn BlockDevice> =
            Arc::try_new(part_dev).map_err(|_| BlockError::NoMem)?;
        // lint-fallible: PREALLOCATED(try_reserve_exact(descs.len()) above)
        built.push((name, arc_dev));
    }
    Ok(built)
}

/// Scan `parent` for GPT/MBR partitions, construct [`PartitionBlockDevice`]
/// wrappers, and register them in [`crate::BLOCK_REGISTRY`].
///
/// Returns the successfully registered `(name, device)` pairs so the caller can
/// also expose them in `/dev`.
pub fn discover_and_register_partitions(
    parent: &Arc<dyn BlockDevice>,
) -> Result<Vec<(String, Arc<dyn BlockDevice>)>, BlockError> {
    let descs = scan_partitions(parent.as_ref())?;
    let mut registered: Vec<(String, Arc<dyn BlockDevice>)> = Vec::new();
    registered
        .try_reserve_exact(descs.len())
        .map_err(|_| BlockError::NoMem)?;

    for desc in descs {
        let part_dev = match PartitionBlockDevice::try_new(Arc::clone(parent), desc) {
            Ok(d) => d,
            Err(BlockError::NoMem) => {
                for (reg_name, _) in &registered {
                    let _ = crate::unregister_device(reg_name);
                }
                return Err(BlockError::NoMem);
            }
            Err(_) => continue,
        };
        let mut name = String::new();
        if name.try_reserve_exact(part_dev.name().len()).is_err() {
            for (reg_name, _) in &registered {
                let _ = crate::unregister_device(reg_name);
            }
            return Err(BlockError::NoMem);
        }
        name.push_str(part_dev.name());
        let arc_dev: Arc<dyn BlockDevice> = match Arc::try_new(part_dev) {
            Ok(a) => a,
            Err(_) => {
                for (reg_name, _) in &registered {
                    let _ = crate::unregister_device(reg_name);
                }
                return Err(BlockError::NoMem);
            }
        };
        if crate::register_device(Arc::clone(&arc_dev)).is_ok() {
            registered.push((name, arc_dev));
        }
    }
    Ok(registered)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spin::Mutex;

    struct MemBlockDevice {
        name: String,
        short_lba: Mutex<Option<u64>>,
        sector_size: u32,
        data: Mutex<Vec<u8>>,
        read_only: bool,
    }

    impl MemBlockDevice {
        fn new(name: &str, sectors: u64) -> Arc<Self> {
            Arc::new(Self {
                name: String::from(name),
                short_lba: Mutex::new(None),
                sector_size: 512,
                data: Mutex::new(alloc::vec![0u8; (sectors as usize) * 512]),
                read_only: false,
            })
        }

        fn write_sector_raw(&self, lba: u64, sector: &[u8; 512]) {
            let mut data = self.data.lock();
            let off = (lba as usize) * 512;
            data[off..off + 512].copy_from_slice(sector);
        }
    }

    impl BlockDevice for MemBlockDevice {
        fn name(&self) -> &str {
            &self.name
        }

        fn sector_size(&self) -> u32 {
            self.sector_size
        }

        fn physical_block_size(&self) -> u32 {
            4096
        }

        fn capacity_sectors(&self) -> u64 {
            (self.data.lock().len() / self.sector_size as usize) as u64
        }

        fn is_read_only(&self) -> bool {
            self.read_only
        }

        fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
            bio.complete(Err(BlockError::NotSupported));
            Err(BlockError::NotSupported)
        }

        fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
            let data = self.data.lock();
            let off = (sector as usize) * 512;
            if off + buf.len() > data.len() {
                return Err(BlockError::Invalid);
            }
            let n = if *self.short_lba.lock() == Some(sector) {
                buf.len() / 2
            } else {
                buf.len()
            };
            buf[..n].copy_from_slice(&data[off..off + n]);
            Ok(n)
        }

        fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
            let mut data = self.data.lock();
            let off = (sector as usize) * 512;
            if off + buf.len() > data.len() {
                return Err(BlockError::Invalid);
            }
            data[off..off + buf.len()].copy_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&self) -> Result<(), BlockError> {
            Ok(())
        }
    }

    #[test]
    fn short_sector_reads_cannot_authorize_a_blank_disk_or_rescan() {
        let dev = MemBlockDevice::new("short", 16);
        for lba in [0, 1, 15] {
            *dev.short_lba.lock() = Some(lba);
            assert_eq!(
                is_unpartitioned_disk_strict(dev.as_ref()),
                Err(BlockError::Io)
            );
            assert_eq!(scan_partitions_strict(dev.as_ref()), Err(BlockError::Io));
        }
    }

    #[test]
    fn crc32_matches_ieee_standard_vector() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn partition_naming_matches_linux_convention() {
        assert_eq!(format_partition_name("vda", 1).unwrap(), "vda1");
        assert_eq!(format_partition_name("sda", 12).unwrap(), "sda12");
        assert_eq!(format_partition_name("nvme0n1", 1).unwrap(), "nvme0n1p1");
        assert_eq!(format_partition_name("loop0", 3).unwrap(), "loop0p3");
    }

    #[test]
    fn mbr_primary_extended_and_ebr_cycle_protection() {
        let dev = MemBlockDevice::new("vda", 2048);

        // Sector 0: primary partition 1 [100..300), extended container [400..1000).
        let mut mbr = [0u8; 512];
        mbr[510] = 0x55;
        mbr[511] = 0xAA;
        // Entry 0: Linux (0x83), start 100, count 200
        mbr[446 + 4] = 0x83;
        mbr[446 + 8..446 + 12].copy_from_slice(&100u32.to_le_bytes());
        mbr[446 + 12..446 + 16].copy_from_slice(&200u32.to_le_bytes());
        // Entry 1: Extended LBA (0x0F), start 400, count 600
        mbr[462 + 4] = 0x0F;
        mbr[462 + 8..462 + 12].copy_from_slice(&400u32.to_le_bytes());
        mbr[462 + 12..462 + 16].copy_from_slice(&600u32.to_le_bytes());
        dev.write_sector_raw(0, &mbr);

        // EBR 1 at LBA 400: logical #5 at +16 (416), len 100; next EBR at ext_base+200 (600).
        let mut ebr1 = [0u8; 512];
        ebr1[510] = 0x55;
        ebr1[511] = 0xAA;
        ebr1[446 + 4] = 0x83;
        ebr1[446 + 8..446 + 12].copy_from_slice(&16u32.to_le_bytes());
        ebr1[446 + 12..446 + 16].copy_from_slice(&100u32.to_le_bytes());
        ebr1[462 + 4] = 0x05;
        ebr1[462 + 8..462 + 12].copy_from_slice(&200u32.to_le_bytes());
        ebr1[462 + 12..462 + 16].copy_from_slice(&200u32.to_le_bytes());
        dev.write_sector_raw(400, &ebr1);

        // EBR 2 at LBA 600: logical #6 at +16 (616), len 80; malicious cycle back to EBR 2 (offset 200)!
        let mut ebr2 = [0u8; 512];
        ebr2[510] = 0x55;
        ebr2[511] = 0xAA;
        ebr2[446 + 4] = 0x83;
        ebr2[446 + 8..446 + 12].copy_from_slice(&16u32.to_le_bytes());
        ebr2[446 + 12..446 + 16].copy_from_slice(&80u32.to_le_bytes());
        ebr2[462 + 4] = 0x05;
        ebr2[462 + 8..462 + 12].copy_from_slice(&200u32.to_le_bytes()); // self-cycle back to LBA 600
        dev.write_sector_raw(600, &ebr2);

        // A short second EBR leaves the first EBR's signature and entries in
        // the reused tail. Best-effort discovery must not publish a phantom #6.
        *dev.short_lba.lock() = Some(600);
        assert_eq!(scan_partitions_strict(dev.as_ref()), Err(BlockError::Io));
        assert_eq!(scan_partitions(dev.as_ref()).unwrap().len(), 2);
        *dev.short_lba.lock() = None;

        let parts = scan_partitions(dev.as_ref()).expect("scan mbr");
        assert_eq!(parts.len(), 3);
        assert_eq!(
            (parts[0].number, parts[0].start_lba, parts[0].sector_count),
            (1, 100, 200)
        );
        assert_eq!(
            (parts[1].number, parts[1].start_lba, parts[1].sector_count),
            (5, 416, 100)
        );
        assert_eq!(
            (parts[2].number, parts[2].start_lba, parts[2].sector_count),
            (6, 616, 80)
        );

        // Verify PartitionBlockDevice I/O translation and bounds enforcement.
        let p1 = PartitionBlockDevice::try_new(dev.clone(), parts[0]).expect("wrap p1");
        assert_eq!(p1.name(), "vda1");
        assert_eq!(p1.sector_size(), 512);
        assert_eq!(p1.physical_block_size(), 4096);
        assert_eq!(p1.parent_name(), Some("vda"));
        assert_eq!(p1.partition_number(), Some(1));
        assert_eq!(p1.partition_start_lba(), Some(100));
        let mut payload = [0xA5u8; 512];
        payload[0..4].copy_from_slice(b"PART");
        p1.write_sync(5, &payload).expect("write within partition");

        let mut verify = [0u8; 512];
        dev.read_sync(105, &mut verify).expect("parent read at 105");
        assert_eq!(verify, payload);

        // Out-of-bounds read/write past partition end must fail with Invalid.
        assert_eq!(p1.read_sync(200, &mut verify), Err(BlockError::Invalid));
        assert_eq!(p1.write_sync(200, &payload), Err(BlockError::Invalid));
    }

    #[test]
    fn gpt_valid_crc_and_corruption_rejection() {
        let dev = MemBlockDevice::new("nvme0n1", 4096);

        // Protective MBR at LBA 0 (0xEE entry + 0x55AA signature).
        let mut pmbr = [0u8; 512];
        pmbr[446 + 4] = MBR_TYPE_GPT_PROTECTIVE;
        pmbr[446 + 8..446 + 12].copy_from_slice(&1u32.to_le_bytes());
        pmbr[446 + 12..446 + 16].copy_from_slice(&4095u32.to_le_bytes());
        pmbr[510] = 0x55;
        pmbr[511] = 0xAA;
        dev.write_sector_raw(0, &pmbr);

        // Build 4 GPT entries (512 bytes = 1 sector at LBA 2).
        let mut entries = [0u8; 512];
        // Entry 0: Linux filesystem GUID, LBA 64..563 (500 sectors).
        entries[0..16].copy_from_slice(&[
            0xAF, 0x3D, 0xC6, 0x0F, 0x83, 0x84, 0x72, 0x47, 0x8E, 0x79, 0x3D, 0x69, 0xD8, 0x47,
            0x7D, 0xE4,
        ]);
        entries[16..32].fill(0x11);
        entries[32..40].copy_from_slice(&64u64.to_le_bytes());
        entries[40..48].copy_from_slice(&563u64.to_le_bytes());

        // Entry 2 (index 2 => partition #3): LBA 1000..1999 (1000 sectors).
        let off = 2 * 128;
        entries[off..off + 16].fill(0x22);
        entries[off + 16..off + 32].fill(0x33);
        entries[off + 32..off + 40].copy_from_slice(&1000u64.to_le_bytes());
        entries[off + 40..off + 48].copy_from_slice(&1999u64.to_le_bytes());
        dev.write_sector_raw(2, &entries);

        let entries_crc = crc32_ieee(&entries);

        let mut hdr = [0u8; 512];
        hdr[0..8].copy_from_slice(&GPT_SIGNATURE);
        hdr[8..12].copy_from_slice(&0x0001_0000u32.to_le_bytes());
        hdr[12..16].copy_from_slice(&92u32.to_le_bytes());
        hdr[24..32].copy_from_slice(&1u64.to_le_bytes()); // my_lba
        hdr[32..40].copy_from_slice(&4095u64.to_le_bytes()); // alternate_lba
        hdr[40..48].copy_from_slice(&34u64.to_le_bytes()); // first_usable_lba
        hdr[48..56].copy_from_slice(&4062u64.to_le_bytes()); // last_usable_lba
        hdr[72..80].copy_from_slice(&2u64.to_le_bytes()); // entries_lba
        hdr[80..84].copy_from_slice(&4u32.to_le_bytes()); // num_entries
        hdr[84..88].copy_from_slice(&128u32.to_le_bytes()); // entry_size
        hdr[88..92].copy_from_slice(&entries_crc.to_le_bytes());
        let hdr_crc = crc32_ieee(&hdr[..92]);
        hdr[16..20].copy_from_slice(&hdr_crc.to_le_bytes());
        dev.write_sector_raw(1, &hdr);

        for lba in [1, 2] {
            *dev.short_lba.lock() = Some(lba);
            assert_eq!(scan_partitions_strict(dev.as_ref()), Err(BlockError::Io));
            assert!(scan_partitions(dev.as_ref()).unwrap().is_empty());
        }
        *dev.short_lba.lock() = None;
        let parts = scan_partitions(dev.as_ref()).expect("scan valid gpt");
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].scheme, PartitionScheme::Gpt);
        assert_eq!(
            (parts[0].number, parts[0].start_lba, parts[0].sector_count),
            (1, 64, 500)
        );
        assert_eq!(
            (parts[1].number, parts[1].start_lba, parts[1].sector_count),
            (3, 1000, 1000)
        );

        let p1 = PartitionBlockDevice::try_new(dev.clone(), parts[0]).expect("wrap nvme0n1p1");
        assert_eq!(p1.name(), "nvme0n1p1");
        assert_eq!(p1.partition_uuid(), Some([0x11; 16]));
        assert_eq!(
            scan_partitions_strict(dev.as_ref())
                .expect("strict valid gpt")
                .len(),
            2
        );
        assert_eq!(is_unpartitioned_disk_strict(dev.as_ref()), Ok(false));

        // Corrupt 1 byte in entry array -> CRC32 must reject GPT completely.
        // Strict scan must fail closed instead of returning an empty partition list.
        entries[50] ^= 0x01;
        dev.write_sector_raw(2, &entries);
        let rejected = scan_partitions(dev.as_ref()).expect("scan corrupted gpt");
        assert!(rejected.is_empty());
        assert_eq!(
            scan_partitions_strict(dev.as_ref()),
            Err(BlockError::Invalid)
        );
        assert_eq!(is_unpartitioned_disk_strict(dev.as_ref()), Ok(false));

        // Unsupported GPT (> MAX_GPT_ENTRIES) with valid header CRC must also
        // fail closed under strict scan and never look unpartitioned.
        let mut unsupported_hdr = hdr;
        unsupported_hdr[16..20].fill(0);
        unsupported_hdr[80..84].copy_from_slice(&(MAX_GPT_ENTRIES + 1).to_le_bytes());
        let unsupported_crc = crc32_ieee(&unsupported_hdr[..92]);
        unsupported_hdr[16..20].copy_from_slice(&unsupported_crc.to_le_bytes());
        dev.write_sector_raw(1, &unsupported_hdr);
        assert_eq!(
            scan_partitions_strict(dev.as_ref()),
            Err(BlockError::Invalid)
        );
        assert_eq!(is_unpartitioned_disk_strict(dev.as_ref()), Ok(false));

        // CRC-valid GPT with an out-of-bounds active entry must fail closed
        // under strict scan instead of dropping the entry and returning Ok.
        let mut oob_entries = [0u8; 512];
        oob_entries[0..16].fill(0x44);
        oob_entries[16..32].fill(0x55);
        oob_entries[32..40].copy_from_slice(&64u64.to_le_bytes());
        oob_entries[40..48].copy_from_slice(&4090u64.to_le_bytes()); // > last_usable_lba (4062)
        dev.write_sector_raw(2, &oob_entries);
        let mut oob_hdr = hdr;
        oob_hdr[16..20].fill(0);
        let oob_entries_crc = crc32_ieee(&oob_entries);
        oob_hdr[88..92].copy_from_slice(&oob_entries_crc.to_le_bytes());
        let oob_hdr_crc = crc32_ieee(&oob_hdr[..92]);
        oob_hdr[16..20].copy_from_slice(&oob_hdr_crc.to_le_bytes());
        dev.write_sector_raw(1, &oob_hdr);
        assert_eq!(
            scan_partitions_strict(dev.as_ref()),
            Err(BlockError::Invalid)
        );

        // CRC-valid GPT with overlapping active entries must also fail closed
        // under strict scan.
        let mut overlap_entries = [0u8; 512];
        overlap_entries[0..16].fill(0x44);
        overlap_entries[16..32].fill(0x55);
        overlap_entries[32..40].copy_from_slice(&100u64.to_le_bytes());
        overlap_entries[40..48].copy_from_slice(&300u64.to_le_bytes());
        overlap_entries[128..144].fill(0x66);
        overlap_entries[144..160].fill(0x77);
        overlap_entries[160..168].copy_from_slice(&200u64.to_le_bytes());
        overlap_entries[168..176].copy_from_slice(&400u64.to_le_bytes());
        dev.write_sector_raw(2, &overlap_entries);
        let mut overlap_hdr = hdr;
        overlap_hdr[16..20].fill(0);
        let overlap_entries_crc = crc32_ieee(&overlap_entries);
        overlap_hdr[88..92].copy_from_slice(&overlap_entries_crc.to_le_bytes());
        let overlap_hdr_crc = crc32_ieee(&overlap_hdr[..92]);
        overlap_hdr[16..20].copy_from_slice(&overlap_hdr_crc.to_le_bytes());
        dev.write_sector_raw(1, &overlap_hdr);
        assert_eq!(
            scan_partitions_strict(dev.as_ref()),
            Err(BlockError::Invalid)
        );

        // Valid empty GPT (0 active entries): strict rescan sees 0 partitions,
        // while unpartitioned check still refuses destructive scratch writes.
        let empty_entries = [0u8; 512];
        dev.write_sector_raw(2, &empty_entries);
        let mut empty_hdr = hdr;
        empty_hdr[16..20].fill(0);
        let empty_entries_crc = crc32_ieee(&empty_entries);
        empty_hdr[88..92].copy_from_slice(&empty_entries_crc.to_le_bytes());
        let empty_hdr_crc = crc32_ieee(&empty_hdr[..92]);
        empty_hdr[16..20].copy_from_slice(&empty_hdr_crc.to_le_bytes());
        dev.write_sector_raw(1, &empty_hdr);
        assert!(scan_partitions_strict(dev.as_ref())
            .expect("strict valid empty gpt")
            .is_empty());
        assert_eq!(is_unpartitioned_disk_strict(dev.as_ref()), Ok(false));

        // Unlinked GPT header at LBA 1 or backup LBA without protective MBR
        // must fail closed in strict scan and be rejected as partitioned.
        let zero_sector = [0u8; 512];
        dev.write_sector_raw(0, &zero_sector);
        assert_eq!(
            scan_partitions_strict(dev.as_ref()),
            Err(BlockError::Invalid)
        );
        assert_eq!(is_unpartitioned_disk_strict(dev.as_ref()), Ok(false));

        dev.write_sector_raw(1, &zero_sector);
        dev.write_sector_raw(4095, &empty_hdr);
        assert_eq!(
            scan_partitions_strict(dev.as_ref()),
            Err(BlockError::Invalid)
        );
        assert_eq!(is_unpartitioned_disk_strict(dev.as_ref()), Ok(false));

        // Clean blank disk passes both strict scan and unpartitioned check.
        dev.write_sector_raw(4095, &zero_sector);
        assert!(scan_partitions_strict(dev.as_ref())
            .expect("strict blank disk")
            .is_empty());
        assert_eq!(is_unpartitioned_disk_strict(dev.as_ref()), Ok(true));
    }

    #[test]
    fn gpt_guid_format_and_parse_roundtrip() {
        // EFI System Partition GUID: C12A7328-F81F-11D2-BA4B-00A0C93EC93B
        let raw: [u8; 16] = [
            0x28, 0x73, 0x2a, 0xc1, 0x1f, 0xf8, 0xd2, 0x11, 0xba, 0x4b, 0x00, 0xa0, 0xc9, 0x3e,
            0xc9, 0x3b,
        ];
        let formatted = format_gpt_guid(&raw).expect("format");
        assert_eq!(formatted, "c12a7328-f81f-11d2-ba4b-00a0c93ec93b");
        assert_eq!(parse_gpt_guid(&formatted), Some(raw));
        assert_eq!(
            parse_gpt_guid("{C12A7328-F81F-11D2-BA4B-00A0C93EC93B}"),
            Some(raw)
        );
        assert_eq!(parse_gpt_guid("not-a-guid"), None);
    }

    #[test]
    fn partition_rejects_nested_partition_and_dm_parents() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();
        let disk = MemBlockDevice::new("vdz", 256);
        let desc = PartitionDescriptor {
            scheme: PartitionScheme::Mbr,
            number: 1,
            start_lba: 16,
            sector_count: 128,
            mbr_type: 0x83,
            gpt_type_guid: [0u8; 16],
            gpt_unique_guid: [0u8; 16],
        };
        let p1: Arc<dyn BlockDevice> =
            Arc::new(PartitionBlockDevice::try_new(disk.clone(), desc).expect("p1"));
        let nested_desc = PartitionDescriptor {
            scheme: PartitionScheme::Mbr,
            number: 1,
            start_lba: 0,
            sector_count: 64,
            mbr_type: 0x83,
            gpt_type_guid: [0u8; 16],
            gpt_unique_guid: [0u8; 16],
        };
        assert!(matches!(
            PartitionBlockDevice::try_new(p1, nested_desc),
            Err(BlockError::Invalid)
        ));

        let dm: Arc<dyn BlockDevice> = crate::dm::DmDevice::try_new(
            "dm-part-parent-reject-test",
            512,
            false,
            alloc::vec![crate::dm::DmTableEntry {
                logical_start: 0,
                sector_count: 128,
                kind: crate::dm::DmTargetKind::Linear {
                    target: disk,
                    start_sector: 0,
                },
            }],
        )
        .expect("create dm");
        assert!(matches!(
            PartitionBlockDevice::try_new(dm, nested_desc),
            Err(BlockError::Invalid)
        ));
    }

    #[test]
    fn partition_async_submit_bio_blocks_retire_until_complete_or_irq_overflow_release() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();
        struct DeferredBioDisk {
            pending: spin::Mutex<Vec<Bio>>,
        }
        impl BlockDevice for DeferredBioDisk {
            fn name(&self) -> &str {
                "async0"
            }
            fn sector_size(&self) -> u32 {
                512
            }
            fn capacity_sectors(&self) -> u64 {
                256
            }
            fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
                self.pending.lock().push(bio);
                Ok(())
            }
            fn read_sync(&self, _sector: u64, _buf: &mut [u8]) -> Result<usize, BlockError> {
                Ok(512)
            }
            fn write_sync(&self, _sector: u64, _buf: &[u8]) -> Result<usize, BlockError> {
                Ok(512)
            }
            fn flush(&self) -> Result<(), BlockError> {
                Ok(())
            }
        }

        let parent = Arc::new(DeferredBioDisk {
            pending: spin::Mutex::new(Vec::new()),
        });
        let desc = PartitionDescriptor {
            scheme: PartitionScheme::Mbr,
            number: 1,
            start_lba: 16,
            sector_count: 128,
            mbr_type: 0x83,
            gpt_type_guid: [0u8; 16],
            gpt_unique_guid: [0u8; 16],
        };
        let part = Arc::new(PartitionBlockDevice::try_new(parent.clone(), desc).expect("part"));

        // 1. Ordinary async BIO: retirement stays blocked after `submit_bio`
        //    returns until `Bio::complete()` drops the embedded guard.
        let completed = Arc::new(core::sync::atomic::AtomicBool::new(false));
        let completed_cb = Arc::clone(&completed);
        let bio = Bio::new(crate::BioOp::Flush, 0)
            .expect("bio")
            .with_completion(alloc::boxed::Box::new(move |_res, _bio| {
                completed_cb.store(true, Ordering::Release);
            }));
        assert_eq!(part.submit_bio(bio), Ok(()));
        assert_eq!(part.try_begin_retire(), Err(BlockError::Busy));
        let deferred = parent.pending.lock().pop().expect("queued async bio");
        deferred.complete(Ok(0));
        assert!(completed.load(Ordering::Acquire));
        assert_eq!(part.try_begin_retire(), Ok(()));
        part.cancel_retire();

        // 2. Hard-IRQ double-ring overflow path (`release_without_drop` before
        //    `core::mem::forget`): submit two BIOs so we verify BOTH:
        //    (a) dropping `spilled2` after `release_without_drop()` is an
        //        idempotent no-op and NEVER double-decrements `bio3`'s pin, AND
        //    (b) `release_without_drop()` on `spilled3` unblocks retirement
        //        STRICTLY BEFORE `drop(spilled3)`.
        let bio2 = Bio::new(crate::BioOp::Flush, 0).expect("bio2");
        let bio3 = Bio::new(crate::BioOp::Flush, 0).expect("bio3");
        assert_eq!(part.submit_bio(bio2), Ok(()));
        assert_eq!(part.submit_bio(bio3), Ok(()));
        assert_eq!(part.try_begin_retire(), Err(BlockError::Busy));

        let mut spilled3 = parent.pending.lock().pop().expect("queued bio3");
        let mut spilled2 = parent.pending.lock().pop().expect("queued bio2");
        if let Some(guard) = spilled2.part_io_guard.as_mut() {
            guard.release_without_drop();
        }
        assert_eq!(part.try_begin_retire(), Err(BlockError::Busy));
        drop(spilled2);
        assert_eq!(
            part.try_begin_retire(),
            Err(BlockError::Busy),
            "dropping an already-released guard must not double-decrement bio3's inflight_io"
        );

        if let Some(guard) = spilled3.part_io_guard.as_mut() {
            guard.release_without_drop();
        }
        assert_eq!(
            part.try_begin_retire(),
            Ok(()),
            "release_without_drop must unblock retirement BEFORE BIO drop (mem::forget path)"
        );
        part.cancel_retire();
        drop(spilled3);
    }
}
