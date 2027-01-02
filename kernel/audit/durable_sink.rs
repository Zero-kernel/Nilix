//! Durable Audit Export Pipeline with Segment Rotation and Backpressure Control.
//!
//! Exports HMAC-SHA256 hash-chained [`AuditEvent`] records as deterministic 256-byte
//! binary frames (`magic = 0x5444_5541` `"AUDT"`) and authenticated gap markers
//! (`magic = 0x5041_4741` `"AGAP"`) to a pluggable durable backend
//! (block storage, serial console, or `NETLINK_AUDIT` consumer), preserving the
//! `R35-AUDIT-1` hash-chain linkage (`id`, `prev_hash`, `hash`) across segment
//! rotations without weakening audit linearizability.

extern crate alloc;

use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};
use spin::Mutex;

use crate::AuditEvent;

/// Magic header (`"AUDT"` in little-endian) identifying a durable audit wire frame.
pub const AUDIT_FRAME_MAGIC: u32 = 0x5444_5541;
/// Magic header (`"AGAP"` in little-endian) identifying an explicit ring-eviction
/// gap record emitted when events were overwritten before export (#431 `audit-8`).
pub const AUDIT_GAP_FRAME_MAGIC: u32 = 0x5041_4741;
/// Wire format version for durable audit frames (v3 carries all V2-hashed fields including `user_ns_id`).
pub const AUDIT_FRAME_VERSION: u16 = 3;
/// Fixed size in bytes of a serialized durable audit record frame.
///
/// Sized at 256 bytes so every field covered by the HMAC-SHA256 integrity chain
/// (`cap_id`, `arg_count`, `args[0..7]`, full `AuditObject`, `prev_hash`, `hash`)
/// is preserved verbatim for offline cryptographic verification.
pub const AUDIT_FRAME_SIZE: usize = 256;

/// Error returned by a durable audit backend or export pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditSinkError {
    /// Underlying storage or transport I/O failure.
    IoError,
    /// Sink buffer/quota is saturated and backpressure policy is fail-closed.
    Full,
    /// No durable sink backend is registered.
    NoSink,
}

/// Error returned when streaming bytes from a rotating durable audit sink.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditSinkReadError {
    /// The requested absolute stream offset has already been evicted by segment rotation.
    Evicted,
    /// The durable audit sink is not enabled.
    Disabled,
}

/// Action taken when the durable audit backend cannot accept another frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackpressurePolicy {
    /// Drop the oldest retained frame/segment to make room.
    DropOldest,
    /// Drop the incoming record and increment `dropped_backpressure`.
    DropNewest,
    /// Reject the write with [`AuditSinkError::Full`] (fail-closed).
    FailClosed,
}

/// Configuration for durable audit log rotation and backpressure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuditRotationConfig {
    /// Maximum bytes written to a single segment before rotating.
    pub max_segment_bytes: u64,
    /// Maximum number of rotated segments retained on the backend.
    pub max_retained_segments: usize,
    /// Behavior when backend capacity is exhausted.
    pub backpressure: BackpressurePolicy,
}

impl Default for AuditRotationConfig {
    fn default() -> Self {
        Self {
            max_segment_bytes: 1024 * 1024, // 1 MiB per segment
            max_retained_segments: 8,
            backpressure: BackpressurePolicy::FailClosed,
        }
    }
}

/// Telemetry counters for the durable audit export pipeline.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AuditSinkStats {
    pub records_exported: u64,
    pub bytes_written: u64,
    pub rotations: u64,
    pub dropped_backpressure: u64,
    pub sync_errors: u64,
    pub current_segment_id: u64,
    pub current_segment_bytes: u64,
    /// Number of explicit gap records emitted when ring events were evicted before export.
    pub gap_records: u64,
    /// Cumulative number of audit event IDs covered by explicit gap records.
    pub skipped_events: u64,
}

/// Pluggable backend receiving serialized audit frames (disk, serial, netlink).
pub trait AuditDurableBackend: Send + Sync {
    /// Human-readable backend identifier.
    fn name(&self) -> &'static str;

    /// Append and apply retention as one transaction. On error, leave all
    /// retained bytes and the stream offset unchanged. Return the number of
    /// segments dropped for space beyond normal rotation.
    fn write_frame(
        &self,
        segment_id: u64,
        frame: &[u8],
        config: &AuditRotationConfig,
    ) -> Result<usize, AuditSinkError>;

    /// Flush buffered frames to durable media.
    fn sync(&self) -> Result<(), AuditSinkError>;
}

/// Serialize an [`AuditEvent`] into a fixed 256-byte deterministic wire frame
/// carrying the full `R35-AUDIT-1` HMAC chain linkage (`prev_hash`, `hash`)
/// AND every HMAC-covered payload field (`cap_id`, `arg_count`, `args[0..7]`,
/// full `AuditObject`) so offline verifiers can recompute `hash` verbatim.
pub fn encode_audit_event_frame(event: &AuditEvent) -> [u8; AUDIT_FRAME_SIZE] {
    let mut buf = [0u8; AUDIT_FRAME_SIZE];
    buf[0..4].copy_from_slice(&AUDIT_FRAME_MAGIC.to_le_bytes());
    buf[4..6].copy_from_slice(&AUDIT_FRAME_VERSION.to_le_bytes());
    buf[6] = event.kind as u8;
    buf[7] = event.outcome as u8;
    buf[8..16].copy_from_slice(&event.id.to_le_bytes());
    buf[16..24].copy_from_slice(&event.timestamp.to_le_bytes());
    buf[24..28].copy_from_slice(&event.subject.pid.to_le_bytes());
    buf[28..32].copy_from_slice(&event.subject.uid.to_le_bytes());
    buf[32..36].copy_from_slice(&event.subject.gid.to_le_bytes());
    buf[36..40].copy_from_slice(&(event.errno as u32).to_le_bytes());
    buf[40..48].copy_from_slice(&event.dropped.to_le_bytes());
    buf[48..56].copy_from_slice(&event.subject.cap_id.unwrap_or(0).to_le_bytes());
    buf[56] = event.arg_count;
    // [57..64] reserved zero padding
    buf[64..96].copy_from_slice(&event.prev_hash);
    buf[96..128].copy_from_slice(&event.hash);
    // [128..184] all 7 arguments (7 * 8 = 56 bytes)
    for (i, &arg) in event.args.iter().enumerate() {
        let off = 128 + i * 8;
        buf[off..off + 8].copy_from_slice(&arg.to_le_bytes());
    }
    // [184..206] canonical AuditObject encoding (matches HMAC serializer)
    buf[184] = event.object.discriminant();
    match &event.object {
        crate::AuditObject::None => {}
        crate::AuditObject::Path {
            inode,
            mode,
            path_hash,
        } => {
            buf[185..193].copy_from_slice(&inode.to_le_bytes());
            buf[193..197].copy_from_slice(&mode.to_le_bytes());
            buf[197..205].copy_from_slice(&path_hash.to_le_bytes());
        }
        crate::AuditObject::Endpoint { id } => {
            buf[185..193].copy_from_slice(&id.to_le_bytes());
        }
        crate::AuditObject::Process { pid, signal } => {
            buf[185..189].copy_from_slice(&pid.to_le_bytes());
            buf[189..193].copy_from_slice(&signal.unwrap_or(0).to_le_bytes());
            buf[206] = u8::from(signal.is_some());
        }
        crate::AuditObject::Capability { cap_id } => {
            buf[185..193].copy_from_slice(&cap_id.to_le_bytes());
        }
        crate::AuditObject::Socket {
            proto,
            local_addr,
            local_port,
            remote_addr,
            remote_port,
        } => {
            buf[185] = *proto;
            buf[186..194].copy_from_slice(&local_addr.to_le_bytes());
            buf[194..196].copy_from_slice(&local_port.to_le_bytes());
            buf[196..204].copy_from_slice(&remote_addr.to_le_bytes());
            buf[204..206].copy_from_slice(&remote_port.to_le_bytes());
        }
        crate::AuditObject::Memory { vaddr, size, prot } => {
            buf[185..193].copy_from_slice(&vaddr.to_le_bytes());
            buf[193..201].copy_from_slice(&size.to_le_bytes());
            buf[201..205].copy_from_slice(&prot.to_le_bytes());
        }
        crate::AuditObject::Namespace {
            ns_id,
            ns_type,
            parent_id,
        } => {
            buf[185..193].copy_from_slice(&ns_id.to_le_bytes());
            buf[193..197].copy_from_slice(&ns_type.to_le_bytes());
            buf[197..205].copy_from_slice(&parent_id.to_le_bytes());
        }
    }
    // [207] whether subject.cap_id was Some(_) (distinguishes Some(0) from None)
    buf[207] = u8::from(event.subject.cap_id.is_some());
    // [208..216] subject user namespace ID (0 = root/initial user namespace)
    buf[208..216].copy_from_slice(&event.subject.user_ns_id.to_le_bytes());
    buf
}

const GAP_HMAC_DOMAIN: &[u8] = b"AUDIT-GAP-HMAC-SHA256-V3";
const GAP_SHA_DOMAIN: &[u8] = b"AUDIT-GAP-SHA256-V3";

fn serialize_gap_payload(
    prefix: &[u8],
    first_missing_id: u64,
    last_missing_id: u64,
    missing_count: u64,
) -> ([u8; 48], usize) {
    let mut buf = [0u8; 48];
    let n = prefix.len();
    buf[..n].copy_from_slice(prefix);
    buf[n..n + 8].copy_from_slice(&first_missing_id.to_le_bytes());
    buf[n + 8..n + 16].copy_from_slice(&last_missing_id.to_le_bytes());
    buf[n + 16..n + 24].copy_from_slice(&missing_count.to_le_bytes());
    (buf, n + 24)
}

/// Compute the 32-byte domain-separated authentication tag for an `AGAP` frame
/// using either a supplied HMAC-SHA256 key (`Some(key)`) or keyless SHA-256 (`None`).
/// Returns `None` if `last_missing_id < first_missing_id` or the inclusive span overflows `u64`.
pub fn compute_gap_frame_tag(
    first_missing_id: u64,
    last_missing_id: u64,
    key: Option<&[u8]>,
) -> Option<[u8; 32]> {
    let missing_count = last_missing_id
        .checked_sub(first_missing_id)?
        .checked_add(1)?;
    Some(match key {
        Some(k) => {
            let (payload, len) = serialize_gap_payload(
                GAP_HMAC_DOMAIN,
                first_missing_id,
                last_missing_id,
                missing_count,
            );
            crate::hmac_sha256(k, |hasher| {
                hasher.write_bytes(&payload[..len]);
            })
        }
        None => {
            let (payload, len) = serialize_gap_payload(
                GAP_SHA_DOMAIN,
                first_missing_id,
                last_missing_id,
                missing_count,
            );
            crate::Sha256::digest(&payload[..len])
        }
    })
}

/// Compute an `AGAP` authentication tag directly from precomputed RFC 2104
/// SHA-256 midstates (or keyless SHA-256 when `!is_hmac`) without copying keys.
pub(crate) fn compute_gap_frame_tag_from_midstates(
    first_missing_id: u64,
    last_missing_id: u64,
    is_hmac: bool,
    ipad_state: &[u32; 8],
    opad_state: &[u32; 8],
) -> Option<[u8; 32]> {
    let missing_count = last_missing_id
        .checked_sub(first_missing_id)?
        .checked_add(1)?;
    if is_hmac {
        let (payload, len) = serialize_gap_payload(
            GAP_HMAC_DOMAIN,
            first_missing_id,
            last_missing_id,
            missing_count,
        );
        Some(crate::Sha256::hmac_from_midstates(
            ipad_state,
            opad_state,
            &payload[..len],
        ))
    } else {
        let (payload, len) = serialize_gap_payload(
            GAP_SHA_DOMAIN,
            first_missing_id,
            last_missing_id,
            missing_count,
        );
        Some(crate::Sha256::digest(&payload[..len]))
    }
}

/// Encode an explicit authenticated 256-byte gap record covering missing audit
/// event IDs `first_missing_id..=last_missing_id` evicted from the ring before
/// export (#431 `audit-8`), storing its 32-byte domain-separated MAC/digest at
/// `buf[32..64]`. Returns `None` if `last_missing_id < first_missing_id` or
/// `missing_count` overflows `u64`.
pub fn encode_audit_gap_frame(
    first_missing_id: u64,
    last_missing_id: u64,
    auth_tag: [u8; 32],
) -> Option<[u8; AUDIT_FRAME_SIZE]> {
    let missing_count = last_missing_id
        .checked_sub(first_missing_id)?
        .checked_add(1)?;
    let mut buf = [0u8; AUDIT_FRAME_SIZE];
    buf[0..4].copy_from_slice(&AUDIT_GAP_FRAME_MAGIC.to_le_bytes());
    buf[4..6].copy_from_slice(&AUDIT_FRAME_VERSION.to_le_bytes());
    buf[8..16].copy_from_slice(&first_missing_id.to_le_bytes());
    buf[16..24].copy_from_slice(&last_missing_id.to_le_bytes());
    buf[24..32].copy_from_slice(&missing_count.to_le_bytes());
    buf[32..64].copy_from_slice(&auth_tag);
    Some(buf)
}

/// Decode an explicit 256-byte gap record, strictly validating canonical
/// `missing_count` and zero reserved/trailing bytes, returning
/// `(first_missing_id, last_missing_id, auth_tag)`.
pub fn decode_audit_gap_frame(frame: &[u8]) -> Option<(u64, u64, [u8; 32])> {
    if frame.len() != AUDIT_FRAME_SIZE {
        return None;
    }
    let magic = u32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
    let ver = u16::from_le_bytes([frame[4], frame[5]]);
    if magic != AUDIT_GAP_FRAME_MAGIC || ver != AUDIT_FRAME_VERSION {
        return None;
    }
    if frame[6] != 0 || frame[7] != 0 || frame[64..AUDIT_FRAME_SIZE].iter().any(|&b| b != 0) {
        return None;
    }
    let first = u64::from_le_bytes(frame[8..16].try_into().ok()?);
    let last = u64::from_le_bytes(frame[16..24].try_into().ok()?);
    let expected_missing = last.checked_sub(first)?.checked_add(1)?;
    let missing_count = u64::from_le_bytes(frame[24..32].try_into().ok()?);
    if missing_count != expected_missing {
        return None;
    }
    let mut tag = [0u8; 32];
    tag.copy_from_slice(&frame[32..64]);
    Some((first, last, tag))
}

/// Decode a full 256-byte v3 `AUDT` wire frame back into an [`AuditEvent`]
/// carrying every HMAC-covered field for offline or kernel-assisted chain
/// verification (#431 `audit-9`). Rejects non-canonical padding/presence bytes
/// so wire frames are strictly non-malleable.
pub fn decode_audit_event_frame(frame: &[u8]) -> Option<AuditEvent> {
    if frame.len() != AUDIT_FRAME_SIZE {
        return None;
    }
    let magic = u32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
    let ver = u16::from_le_bytes([frame[4], frame[5]]);
    if magic != AUDIT_FRAME_MAGIC || ver != AUDIT_FRAME_VERSION {
        return None;
    }
    let kind = crate::AuditKind::from_u8(frame[6])?;
    let outcome = crate::AuditOutcome::from_u8(frame[7])?;
    let id = u64::from_le_bytes(frame[8..16].try_into().ok()?);
    let timestamp = u64::from_le_bytes(frame[16..24].try_into().ok()?);
    let pid = u32::from_le_bytes(frame[24..28].try_into().ok()?);
    let uid = u32::from_le_bytes(frame[28..32].try_into().ok()?);
    let gid = u32::from_le_bytes(frame[32..36].try_into().ok()?);
    let errno = u32::from_le_bytes(frame[36..40].try_into().ok()?) as i32;
    let dropped = u64::from_le_bytes(frame[40..48].try_into().ok()?);
    let raw_cap_id = u64::from_le_bytes(frame[48..56].try_into().ok()?);
    let arg_count = frame[56];
    if (arg_count as usize) > crate::MAX_ARGS {
        return None;
    }
    if frame[57..64].iter().any(|&b| b != 0) || frame[216..AUDIT_FRAME_SIZE].iter().any(|&b| b != 0)
    {
        return None;
    }
    let cap_id = match frame[207] {
        0 => {
            if raw_cap_id != 0 {
                return None;
            }
            None
        }
        1 => Some(raw_cap_id),
        _ => return None,
    };
    let user_ns_id = u64::from_le_bytes(frame[208..216].try_into().ok()?);

    let mut prev_hash = [0u8; 32];
    let mut hash = [0u8; 32];
    prev_hash.copy_from_slice(&frame[64..96]);
    hash.copy_from_slice(&frame[96..128]);

    let mut args = [0u64; crate::MAX_ARGS];
    for (i, slot) in args.iter_mut().enumerate() {
        let off = 128 + i * 8;
        let val = u64::from_le_bytes(frame[off..off + 8].try_into().ok()?);
        if i >= arg_count as usize && val != 0 {
            return None;
        }
        *slot = val;
    }

    let object = match frame[184] {
        0 => {
            if frame[185..207].iter().any(|&b| b != 0) {
                return None;
            }
            crate::AuditObject::None
        }
        1 => {
            if frame[205] != 0 || frame[206] != 0 {
                return None;
            }
            crate::AuditObject::Path {
                inode: u64::from_le_bytes(frame[185..193].try_into().ok()?),
                mode: u32::from_le_bytes(frame[193..197].try_into().ok()?),
                path_hash: u64::from_le_bytes(frame[197..205].try_into().ok()?),
            }
        }
        2 => {
            if frame[193..207].iter().any(|&b| b != 0) {
                return None;
            }
            crate::AuditObject::Endpoint {
                id: u64::from_le_bytes(frame[185..193].try_into().ok()?),
            }
        }
        3 => {
            if frame[193..206].iter().any(|&b| b != 0) {
                return None;
            }
            let target_pid = u32::from_le_bytes(frame[185..189].try_into().ok()?);
            let raw_sig = u32::from_le_bytes(frame[189..193].try_into().ok()?);
            let signal = match frame[206] {
                0 => {
                    if raw_sig != 0 {
                        return None;
                    }
                    None
                }
                1 => Some(raw_sig),
                _ => return None,
            };
            crate::AuditObject::Process {
                pid: target_pid,
                signal,
            }
        }
        4 => {
            if frame[193..207].iter().any(|&b| b != 0) {
                return None;
            }
            crate::AuditObject::Capability {
                cap_id: u64::from_le_bytes(frame[185..193].try_into().ok()?),
            }
        }
        5 => {
            if frame[206] != 0 {
                return None;
            }
            crate::AuditObject::Socket {
                proto: frame[185],
                local_addr: u64::from_le_bytes(frame[186..194].try_into().ok()?),
                local_port: u16::from_le_bytes(frame[194..196].try_into().ok()?),
                remote_addr: u64::from_le_bytes(frame[196..204].try_into().ok()?),
                remote_port: u16::from_le_bytes(frame[204..206].try_into().ok()?),
            }
        }
        6 => {
            if frame[205] != 0 || frame[206] != 0 {
                return None;
            }
            crate::AuditObject::Memory {
                vaddr: u64::from_le_bytes(frame[185..193].try_into().ok()?),
                size: u64::from_le_bytes(frame[193..201].try_into().ok()?),
                prot: u32::from_le_bytes(frame[201..205].try_into().ok()?),
            }
        }
        7 => {
            if frame[205] != 0 || frame[206] != 0 {
                return None;
            }
            crate::AuditObject::Namespace {
                ns_id: u64::from_le_bytes(frame[185..193].try_into().ok()?),
                ns_type: u32::from_le_bytes(frame[193..197].try_into().ok()?),
                parent_id: u64::from_le_bytes(frame[197..205].try_into().ok()?),
            }
        }
        _ => return None,
    };

    Some(AuditEvent {
        id,
        timestamp,
        kind,
        outcome,
        subject: crate::AuditSubject::new_in_user_ns(pid, uid, gid, cap_id, user_ns_id),
        object,
        args,
        arg_count,
        errno,
        dropped,
        prev_hash,
        hash,
    })
}

/// Summary of a verified exported 256-byte wire-frame stream (`AUDT` + `AGAP`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VerifiedFrameSummary {
    /// Number of cryptographically verified `AUDT` event frames.
    pub verified_events: usize,
    /// Number of explicit `AGAP` gap frames encountered.
    pub gap_frames: usize,
    /// Cumulative missing event IDs declared by `AGAP` frames.
    pub skipped_events: u64,
}

/// Failure reason returned when verifying an exported wire-frame stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditVerifyError {
    /// Input byte slice length is not a multiple of [`AUDIT_FRAME_SIZE`].
    TruncatedFrame,
    /// Frame header magic/version/payload failed decoding.
    MalformedFrame,
    /// An event's or gap frame's recomputed SHA-256 / HMAC-SHA256 digest did not match.
    HashMismatch,
    /// Consecutive events/gaps had broken `prev_hash`, ID overflow, or non-contiguous IDs.
    ChainBroken,
}

/// Verify a stream of concatenated 256-byte `AUDT` and `AGAP` wire frames using
/// either a supplied HMAC key (`Some(key)`) or keyless SHA-256 (`None`) (#431 `audit-9`).
pub fn verify_exported_frames_with_key(
    frames: &[u8],
    key: Option<&[u8]>,
) -> Result<VerifiedFrameSummary, AuditVerifyError> {
    verify_exported_frames_with_hasher(
        frames,
        |ev| crate::hash_event_prefixed(ev.prev_hash, ev, key),
        |first, last| compute_gap_frame_tag(first, last, key),
    )
}

pub(crate) fn verify_exported_frames_with_hasher<F, G>(
    frames: &[u8],
    mut compute_hash: F,
    mut compute_gap_tag: G,
) -> Result<VerifiedFrameSummary, AuditVerifyError>
where
    F: FnMut(&AuditEvent) -> [u8; 32],
    G: FnMut(u64, u64) -> Option<[u8; 32]>,
{
    if !frames.len().is_multiple_of(AUDIT_FRAME_SIZE) {
        return Err(AuditVerifyError::TruncatedFrame);
    }
    let mut summary = VerifiedFrameSummary::default();
    let mut last_event: Option<(u64, [u8; 32])> = None;
    let mut pending_gap_end: Option<u64> = None;

    for chunk in frames.chunks_exact(AUDIT_FRAME_SIZE) {
        let magic = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if magic == AUDIT_GAP_FRAME_MAGIC {
            let Some((first_missing, last_missing, tag)) = decode_audit_gap_frame(chunk) else {
                return Err(AuditVerifyError::MalformedFrame);
            };
            let Some(expected_tag) = compute_gap_tag(first_missing, last_missing) else {
                return Err(AuditVerifyError::MalformedFrame);
            };
            if !kernel_crypto::ct_eq(&tag, &expected_tag) {
                return Err(AuditVerifyError::HashMismatch);
            }
            if let Some(prev_end) = pending_gap_end.or_else(|| last_event.map(|(id, _)| id)) {
                let Some(expected_first) = prev_end.checked_add(1) else {
                    return Err(AuditVerifyError::ChainBroken);
                };
                if first_missing != expected_first {
                    return Err(AuditVerifyError::ChainBroken);
                }
            }
            summary.gap_frames += 1;
            let gap_span = last_missing
                .checked_sub(first_missing)
                .and_then(|d| d.checked_add(1))
                .ok_or(AuditVerifyError::MalformedFrame)?;
            summary.skipped_events = summary
                .skipped_events
                .checked_add(gap_span)
                .ok_or(AuditVerifyError::ChainBroken)?;
            pending_gap_end = Some(last_missing);
            continue;
        }

        let Some(event) = decode_audit_event_frame(chunk) else {
            return Err(AuditVerifyError::MalformedFrame);
        };
        let expected_hash = compute_hash(&event);
        if !kernel_crypto::ct_eq(&event.hash, &expected_hash) {
            return Err(AuditVerifyError::HashMismatch);
        }

        if let Some(gap_end) = pending_gap_end.take() {
            let Some(expected_id) = gap_end.checked_add(1) else {
                return Err(AuditVerifyError::ChainBroken);
            };
            if event.id != expected_id {
                return Err(AuditVerifyError::ChainBroken);
            }
        } else if let Some((prev_id, prev_hash)) = last_event {
            let Some(expected_id) = prev_id.checked_add(1) else {
                return Err(AuditVerifyError::ChainBroken);
            };
            let id_ok = event.id == expected_id;
            let link_ok = kernel_crypto::ct_eq(&event.prev_hash, &prev_hash);
            if !(id_ok && link_ok) {
                return Err(AuditVerifyError::ChainBroken);
            }
        }

        last_event = Some((event.id, event.hash));
        summary.verified_events += 1;
    }

    Ok(summary)
}

/// Verify magic/version and extract `(id, prev_hash, hash)` from a serialized wire frame.
pub fn decode_audit_frame_chain(frame: &[u8]) -> Option<(u64, [u8; 32], [u8; 32])> {
    if frame.len() != AUDIT_FRAME_SIZE {
        return None;
    }
    let magic = u32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
    let ver = u16::from_le_bytes([frame[4], frame[5]]);
    if magic != AUDIT_FRAME_MAGIC || ver != AUDIT_FRAME_VERSION {
        return None;
    }
    let id = u64::from_le_bytes(frame[8..16].try_into().ok()?);
    let mut prev_hash = [0u8; 32];
    let mut hash = [0u8; 32];
    prev_hash.copy_from_slice(&frame[64..96]);
    hash.copy_from_slice(&frame[96..128]);
    Some((id, prev_hash, hash))
}

/// Durable audit export pipeline with segment rotation and backpressure tracking.
pub struct AuditSinkPipeline<B: AuditDurableBackend> {
    backend: B,
    config: AuditRotationConfig,
    stats: Mutex<AuditSinkStats>,
}

impl<B: AuditDurableBackend> AuditSinkPipeline<B> {
    /// Create a new durable audit export pipeline.
    pub fn new(backend: B, config: AuditRotationConfig) -> Self {
        Self {
            backend,
            config,
            stats: Mutex::new(AuditSinkStats {
                current_segment_id: 1,
                ..AuditSinkStats::default()
            }),
        }
    }

    /// Export a single HMAC-chained [`AuditEvent`] through the pipeline.
    pub fn export_event(&self, event: &AuditEvent) -> Result<(), AuditSinkError> {
        let frame = encode_audit_event_frame(event);
        self.write_encoded_frame(&frame, None)
    }

    /// Record an explicit authenticated gap covering missing event IDs
    /// `first_missing_id..=last_missing_id` evicted from the ring before export
    /// (#431 `audit-8`).
    pub fn record_gap(
        &self,
        first_missing_id: u64,
        last_missing_id: u64,
        auth_tag: [u8; 32],
    ) -> Result<(), AuditSinkError> {
        if last_missing_id < first_missing_id {
            return Ok(());
        }
        let Some(missing) = last_missing_id
            .checked_sub(first_missing_id)
            .and_then(|d| d.checked_add(1))
        else {
            return Err(AuditSinkError::IoError);
        };
        let Some(frame) = encode_audit_gap_frame(first_missing_id, last_missing_id, auth_tag)
        else {
            return Err(AuditSinkError::IoError);
        };
        self.write_encoded_frame(&frame, Some(missing))
    }

    fn write_encoded_frame(
        &self,
        frame: &[u8; AUDIT_FRAME_SIZE],
        gap_missing_count: Option<u64>,
    ) -> Result<(), AuditSinkError> {
        let mut stats = self.stats.lock();

        let rotate = self.config.max_segment_bytes > 0
            && stats.current_segment_bytes > 0
            && stats
                .current_segment_bytes
                .saturating_add(frame.len() as u64)
                > self.config.max_segment_bytes;
        let segment_id = if rotate {
            stats
                .current_segment_id
                .checked_add(1)
                .ok_or(AuditSinkError::Full)?
        } else {
            stats.current_segment_id
        };

        match self.backend.write_frame(segment_id, frame, &self.config) {
            Ok(dropped) => {
                stats.dropped_backpressure =
                    stats.dropped_backpressure.saturating_add(dropped as u64);
            }
            Err(AuditSinkError::Full) => {
                stats.dropped_backpressure = stats.dropped_backpressure.saturating_add(1);
                return if self.config.backpressure == BackpressurePolicy::DropNewest {
                    Ok(())
                } else {
                    Err(AuditSinkError::Full)
                };
            }
            Err(e) => return Err(e),
        }

        if rotate {
            stats.current_segment_id = segment_id;
            stats.current_segment_bytes = 0;
            stats.rotations = stats.rotations.saturating_add(1);
        }
        if let Some(missing) = gap_missing_count {
            stats.gap_records = stats.gap_records.saturating_add(1);
            stats.skipped_events = stats.skipped_events.saturating_add(missing);
        } else {
            stats.records_exported = stats.records_exported.saturating_add(1);
        }
        stats.bytes_written = stats.bytes_written.saturating_add(frame.len() as u64);
        stats.current_segment_bytes = stats
            .current_segment_bytes
            .saturating_add(frame.len() as u64);
        Ok(())
    }

    /// Flush the underlying durable backend.
    pub fn sync(&self) -> Result<(), AuditSinkError> {
        match self.backend.sync() {
            Ok(()) => Ok(()),
            Err(e) => {
                let mut stats = self.stats.lock();
                stats.sync_errors = stats.sync_errors.saturating_add(1);
                Err(e)
            }
        }
    }

    /// Snapshot pipeline statistics.
    pub fn stats(&self) -> AuditSinkStats {
        *self.stats.lock()
    }

    /// Access the underlying backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }
}

struct MemorySegmentState {
    segments: VecDeque<(u64, Vec<u8>)>,
    total_bytes: usize,
    /// Monotonic cumulative byte offset of the first retained byte across all
    /// rotations/evictions so multi-chunk readers detect rotation instead of
    /// silently skipping frames.
    base_offset: u64,
}

/// Bounded in-memory segmented sink backend (used for staged buffering, QEMU, and tests).
pub struct MemorySegmentSink {
    max_total_bytes: usize,
    state: Mutex<MemorySegmentState>,
    sync_count: Mutex<u64>,
    #[cfg(test)]
    fail_next_write: AtomicBool,
}

impl MemorySegmentSink {
    /// Create a bounded segmented memory sink with zero upfront heap allocation.
    pub fn new(max_total_bytes: usize) -> Self {
        Self {
            max_total_bytes,
            state: Mutex::new(MemorySegmentState {
                segments: VecDeque::new(),
                total_bytes: 0,
                base_offset: 0,
            }),
            sync_count: Mutex::new(0),
            #[cfg(test)]
            fail_next_write: AtomicBool::new(false),
        }
    }

    /// Snapshot all retained `(segment_id, bytes)` segments in chronological order
    /// using fallible heap reservations so OOM never panics under lock.
    pub fn snapshot_segments(&self) -> Vec<(u64, Vec<u8>)> {
        let st = self.state.lock();
        let mut out = Vec::new();
        if out.try_reserve_exact(st.segments.len()).is_err() {
            return out;
        }
        for (id, bytes) in st.segments.iter() {
            let mut copy = Vec::new();
            if copy.try_reserve_exact(bytes.len()).is_err() {
                break;
            }
            copy.extend_from_slice(bytes);
            out.push((*id, copy));
        }
        out
    }

    /// Return the monotonic absolute byte offset of the oldest retained byte.
    pub fn base_offset(&self) -> u64 {
        self.state.lock().base_offset
    }

    /// Copy retained chronological segment bytes starting at monotonic absolute
    /// stream offset `abs_offset` into `dst` without heap allocation (#431 `audit-8`).
    ///
    /// Returns `Err(AuditSinkReadError::Evicted)` if `abs_offset` precedes the
    /// oldest still-retained byte after segment rotation/eviction.
    pub fn read_at(&self, abs_offset: u64, dst: &mut [u8]) -> Result<usize, AuditSinkReadError> {
        let st = self.state.lock();
        if abs_offset < st.base_offset {
            return Err(AuditSinkReadError::Evicted);
        }
        if dst.is_empty() {
            return Ok(0);
        }
        let mut remaining_skip = abs_offset - st.base_offset;
        let mut written = 0usize;
        for (_, bytes) in st.segments.iter() {
            let seg_len = bytes.len() as u64;
            if remaining_skip >= seg_len {
                remaining_skip -= seg_len;
                continue;
            }
            let start = remaining_skip as usize;
            remaining_skip = 0;
            let avail = bytes.len() - start;
            let take = avail.min(dst.len() - written);
            dst[written..written + take].copy_from_slice(&bytes[start..start + take]);
            written += take;
            if written == dst.len() {
                break;
            }
        }
        Ok(written)
    }

    /// Number of successful `sync()` calls observed.
    pub fn sync_count(&self) -> u64 {
        *self.sync_count.lock()
    }
}

impl AuditDurableBackend for MemorySegmentSink {
    fn name(&self) -> &'static str {
        "memory-segment-sink"
    }

    fn write_frame(
        &self,
        segment_id: u64,
        frame: &[u8],
        config: &AuditRotationConfig,
    ) -> Result<usize, AuditSinkError> {
        let available = self
            .max_total_bytes
            .checked_sub(frame.len())
            .ok_or(AuditSinkError::Full)?;
        let mut st = self.state.lock();
        let new_segment = st.segments.back().is_none_or(|(id, _)| *id != segment_id);
        // Plan normal rotation first, then any extra evictions needed for
        // DropOldest. Credit reclaimable bytes without releasing them yet.
        let trim = (st.segments.len() + usize::from(new_segment))
            .saturating_sub(config.max_retained_segments.max(1));
        let mut retained = st.total_bytes;
        let mut evict = 0;
        for (_, bytes) in &st.segments {
            if evict >= trim {
                if retained <= available {
                    break;
                }
                if config.backpressure != BackpressurePolicy::DropOldest {
                    return Err(AuditSinkError::Full);
                }
            }
            retained -= bytes.len();
            evict += 1;
        }

        #[cfg(test)]
        if self.fail_next_write.swap(false, Ordering::Relaxed) {
            return Err(AuditSinkError::IoError);
        }

        // Complete all fallible reservations and append before pruning, even
        // when pressure replaces the sole segment with the same segment ID.
        if new_segment || evict == st.segments.len() {
            let mut buf = Vec::new();
            buf.try_reserve(frame.len())
                .map_err(|_| AuditSinkError::IoError)?;
            buf.extend_from_slice(frame);
            st.segments
                .try_reserve(1)
                .map_err(|_| AuditSinkError::IoError)?;
            st.segments.push_back((segment_id, buf));
        } else {
            let (_, buf) = st.segments.back_mut().ok_or(AuditSinkError::IoError)?;
            buf.try_reserve(frame.len())
                .map_err(|_| AuditSinkError::IoError)?;
            buf.extend_from_slice(frame);
        }
        for _ in 0..evict {
            st.segments.pop_front();
        }
        st.base_offset = st
            .base_offset
            .saturating_add((st.total_bytes - retained) as u64);
        st.total_bytes = retained + frame.len();
        Ok(evict - trim)
    }

    fn sync(&self) -> Result<(), AuditSinkError> {
        let mut cnt = self.sync_count.lock();
        *cnt = cnt.saturating_add(1);
        Ok(())
    }
}

// ============================================================================
// Global Kernel Durable Audit Sink Pipeline
// ============================================================================

static DURABLE_SINK_ENABLED: AtomicBool = AtomicBool::new(false);
static GLOBAL_DURABLE_SINK: Mutex<Option<AuditSinkPipeline<MemorySegmentSink>>> = Mutex::new(None);

/// Enable the global durable audit sink pipeline backed by a bounded 256 KiB
/// rotating `MemorySegmentSink` (with `DropOldest` backpressure so audit producers
/// never block).
pub fn enable_default_durable_sink() {
    let mut guard = GLOBAL_DURABLE_SINK.lock();
    if guard.is_none() {
        let backend = MemorySegmentSink::new(256 * 1024);
        let cfg = AuditRotationConfig {
            max_segment_bytes: 64 * 1024,
            max_retained_segments: 4,
            backpressure: BackpressurePolicy::DropOldest,
        };
        *guard = Some(AuditSinkPipeline::new(backend, cfg));
    }
    DURABLE_SINK_ENABLED.store(true, Ordering::Release);
    crate::request_durable_export_drain();
}

/// Return whether the global durable audit sink pipeline has been enabled.
#[inline]
pub fn is_durable_sink_enabled() -> bool {
    DURABLE_SINK_ENABLED.load(Ordering::Acquire)
}

/// Lock-free check whether `GLOBAL_DURABLE_SINK` is currently held.
#[inline]
pub(crate) fn is_global_sink_locked() -> bool {
    GLOBAL_DURABLE_SINK.is_locked()
}

/// Outcome of attempting to export one finalized audit event to the global durable sink.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DurableExportOutcome {
    /// Event was durably written into the sink.
    Exported,
    /// Sink lock was transiently contended; caller should retry later without advancing cursor.
    Contended,
    /// A transient I/O or allocation failure left the frame uncommitted.
    IoError,
    /// Durable sink is disabled or rejected the write permanently.
    Failed,
}

impl DurableExportOutcome {
    fn from_write(result: Result<(), AuditSinkError>) -> Self {
        match result {
            Ok(()) => Self::Exported,
            Err(AuditSinkError::IoError) => Self::IoError,
            Err(AuditSinkError::Full | AuditSinkError::NoSink) => Self::Failed,
        }
    }
}

/// Export one finalized `AuditEvent` into the global durable sink, distinguishing
/// transient lock contention and I/O errors from permanent failures.
#[inline]
pub fn export_event_if_enabled(event: &AuditEvent) -> DurableExportOutcome {
    if !DURABLE_SINK_ENABLED.load(Ordering::Acquire) {
        return DurableExportOutcome::Failed;
    }
    let Some(guard) = GLOBAL_DURABLE_SINK.try_lock() else {
        return DurableExportOutcome::Contended;
    };
    if let Some(ref pipeline) = *guard {
        return DurableExportOutcome::from_write(pipeline.export_event(event));
    }
    DurableExportOutcome::Failed
}

/// Record an explicit authenticated gap (`first_missing_id..=last_missing_id`)
/// in the global durable sink when ring events were overwritten or drained
/// before export (#431 `audit-8`).
#[inline]
pub fn record_gap_if_enabled(
    first_missing_id: u64,
    last_missing_id: u64,
    auth_tag: [u8; 32],
) -> DurableExportOutcome {
    if !DURABLE_SINK_ENABLED.load(Ordering::Acquire) {
        return DurableExportOutcome::Failed;
    }
    let Some(guard) = GLOBAL_DURABLE_SINK.try_lock() else {
        return DurableExportOutcome::Contended;
    };
    if let Some(ref pipeline) = *guard {
        return DurableExportOutcome::from_write(pipeline.record_gap(
            first_missing_id,
            last_missing_id,
            auth_tag,
        ));
    }
    DurableExportOutcome::Failed
}

/// Snapshot the monotonic starting byte offset of the global durable sink's
/// oldest retained segment (used to anchor per-open readers of
/// `/sys/kernel/audit_sink_log`).
pub fn global_durable_sink_base_offset() -> Option<u64> {
    if !DURABLE_SINK_ENABLED.load(Ordering::Acquire) {
        return None;
    }
    GLOBAL_DURABLE_SINK
        .lock()
        .as_ref()
        .map(|p| p.backend().base_offset())
}

/// Read retained 256-byte `AUDT`/`AGAP` wire frames from the global durable
/// audit sink starting at monotonic stream offset `abs_offset` (#431 `audit-8`).
///
/// Callers must enforce initial-user-namespace root + `CAP_AUDIT_READ` +
/// `CAP_AUDIT_CONTROL` (matching `unredacted_args`) before exposing the
/// returned bytes to user space.
pub fn read_global_durable_sink(
    abs_offset: u64,
    dst: &mut [u8],
) -> Result<usize, AuditSinkReadError> {
    if !DURABLE_SINK_ENABLED.load(Ordering::Acquire) {
        return Err(AuditSinkReadError::Disabled);
    }
    let res = match GLOBAL_DURABLE_SINK.lock().as_ref() {
        Some(p) => p.backend().read_at(abs_offset, dst),
        None => Err(AuditSinkReadError::Disabled),
    };
    crate::wake_deferred_durable_export();
    res
}

/// Snapshot global durable audit sink statistics (if enabled).
pub fn global_durable_sink_stats() -> Option<AuditSinkStats> {
    if !DURABLE_SINK_ENABLED.load(Ordering::Acquire) {
        return None;
    }
    let stats = GLOBAL_DURABLE_SINK.lock().as_ref().map(|p| p.stats());
    crate::wake_deferred_durable_export();
    stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AuditKind, AuditObject, AuditOutcome, AuditSubject};

    fn make_chained_event(id: u64, prev_hash: [u8; 32]) -> AuditEvent {
        let mut ev = AuditEvent::new(
            id * 10,
            AuditKind::Syscall,
            AuditOutcome::Success,
            AuditSubject::new(100, 0, 0, None),
            AuditObject::None,
            &[59, 0],
            0,
        );
        ev.id = id;
        ev.prev_hash = prev_hash;
        ev.hash = crate::crypto::sha256_digest(&prev_hash);
        ev
    }

    #[test]
    fn failed_frame_preserves_segment_and_offset_until_successful_retry() {
        let first = make_chained_event(1, [0; 32]);
        let second = make_chained_event(2, first.hash);
        for (rotate, policy) in [
            (true, BackpressurePolicy::FailClosed),
            (false, BackpressurePolicy::DropOldest),
        ] {
            let pipe = AuditSinkPipeline::new(
                MemorySegmentSink::new(AUDIT_FRAME_SIZE),
                AuditRotationConfig {
                    max_segment_bytes: if rotate { AUDIT_FRAME_SIZE as u64 } else { 0 },
                    max_retained_segments: 1,
                    backpressure: policy,
                },
            );
            pipe.export_event(&first).unwrap();
            let before = pipe.stats();
            let sink = pipe.backend();
            let segments = sink.snapshot_segments();
            sink.fail_next_write.store(true, Ordering::Relaxed);
            assert_eq!(pipe.export_event(&second), Err(AuditSinkError::IoError));
            assert_eq!(sink.snapshot_segments(), segments);
            assert_eq!(sink.base_offset(), 0);
            assert_eq!(pipe.stats(), before);

            pipe.export_event(&second).unwrap();
            assert_eq!(sink.base_offset(), AUDIT_FRAME_SIZE as u64);
            let segments = sink.snapshot_segments();
            assert_eq!(segments.len(), 1);
            assert_eq!(segments[0].0, 1 + u64::from(rotate));
            assert_eq!(segments[0].1, encode_audit_event_frame(&second));
            assert_eq!(pipe.stats().rotations, u64::from(rotate));
            assert_eq!(pipe.stats().dropped_backpressure, u64::from(!rotate));
        }
    }

    #[test]
    fn full_or_dropped_frame_does_not_start_an_empty_segment() {
        for policy in [
            BackpressurePolicy::FailClosed,
            BackpressurePolicy::DropNewest,
        ] {
            let pipe = AuditSinkPipeline::new(
                MemorySegmentSink::new(AUDIT_FRAME_SIZE),
                AuditRotationConfig {
                    max_segment_bytes: AUDIT_FRAME_SIZE as u64,
                    max_retained_segments: 2,
                    backpressure: policy,
                },
            );
            pipe.export_event(&make_chained_event(1, [0; 32])).unwrap();
            let before = pipe.backend().snapshot_segments();
            let result = pipe.export_event(&make_chained_event(2, [0; 32]));
            assert_eq!(result.is_ok(), policy == BackpressurePolicy::DropNewest);
            assert_eq!(pipe.backend().snapshot_segments(), before);
            assert_eq!(pipe.backend().base_offset(), 0);
            let stats = pipe.stats();
            assert_eq!((stats.current_segment_id, stats.rotations), (1, 0));
            assert_eq!((stats.records_exported, stats.dropped_backpressure), (1, 1));
        }
    }

    #[test]
    fn transient_io_error_rearms_background_export_for_events_and_gaps() {
        let _guard = crate::tests::PER_CPU_TEST_LOCK.lock();
        for gap in [false, true] {
            let latest = crate::LATEST_FINALIZED_AUDIT_ID.load(Ordering::Acquire);
            let mut ring = crate::AuditRing::with_capacity(8).unwrap();
            ring.set_key(&[0x52; 32]).unwrap();
            ring.push(make_chained_event(1, [0; 32]));
            if gap {
                ring.drain_into(&mut Vec::with_capacity(1)).unwrap();
            }
            let sink = MemorySegmentSink::new(2 * AUDIT_FRAME_SIZE);
            sink.fail_next_write.store(true, Ordering::Relaxed);
            let pipe = AuditSinkPipeline::new(sink, AuditRotationConfig::default());
            let old_ring = crate::AUDIT_RING.lock().replace(ring);
            let old_sink = GLOBAL_DURABLE_SINK.lock().replace(pipe);
            let enabled = DURABLE_SINK_ENABLED.swap(true, Ordering::AcqRel);
            let active = crate::AUDIT_ACTIVE.swap(true, Ordering::AcqRel);
            let cursor = crate::NEXT_UNEXPORTED_AUDIT_ID.swap(0, Ordering::AcqRel);
            let retries = crate::DURABLE_FLUSH_CONTEND_RETRIES.swap(0, Ordering::AcqRel);
            let requested = crate::BACKGROUND_DRAIN_REQUESTED.swap(false, Ordering::AcqRel);
            let deferred = crate::DURABLE_EXPORT_DEFERRED.swap(false, Ordering::AcqRel);

            crate::flush_new_events_to_durable_sink();
            let after_failure = crate::NEXT_UNEXPORTED_AUDIT_ID.load(Ordering::Acquire);
            let scheduled = crate::has_background_drain_requested();
            let retry_count = crate::DURABLE_FLUSH_CONTEND_RETRIES.load(Ordering::Acquire);
            if scheduled {
                // No producer or explicit wake after the failure.
                crate::try_background_drain();
            }
            let after_retry = crate::NEXT_UNEXPORTED_AUDIT_ID.swap(cursor, Ordering::AcqRel);
            let stats = global_durable_sink_stats().unwrap();
            DURABLE_SINK_ENABLED.store(enabled, Ordering::Release);
            crate::AUDIT_ACTIVE.store(active, Ordering::Release);
            crate::LATEST_FINALIZED_AUDIT_ID.store(latest, Ordering::Release);
            crate::DURABLE_FLUSH_CONTEND_RETRIES.store(retries, Ordering::Release);
            crate::BACKGROUND_DRAIN_REQUESTED.store(requested, Ordering::Release);
            crate::DURABLE_EXPORT_DEFERRED.store(deferred, Ordering::Release);
            *GLOBAL_DURABLE_SINK.lock() = old_sink;
            *crate::AUDIT_RING.lock() = old_ring;

            assert_eq!(after_failure, 0);
            assert!(scheduled);
            assert_eq!(retry_count, 1);
            assert_eq!(after_retry, 1);
            assert_eq!(stats.records_exported, u64::from(!gap));
            assert_eq!(stats.gap_records, u64::from(gap));
            assert_eq!(stats.bytes_written, AUDIT_FRAME_SIZE as u64);
        }
    }

    #[test]
    fn sustained_io_error_parks_in_backoff_without_idle_livelock() {
        let _guard = crate::tests::PER_CPU_TEST_LOCK.lock();
        let latest = crate::LATEST_FINALIZED_AUDIT_ID.load(Ordering::Acquire);
        let mut ring = crate::AuditRing::with_capacity(8).unwrap();
        ring.set_key(&[0x53; 32]).unwrap();
        ring.push(make_chained_event(1, [0; 32]));
        let sink = MemorySegmentSink::new(2 * AUDIT_FRAME_SIZE);
        let pipe = AuditSinkPipeline::new(sink, AuditRotationConfig::default());
        let old_ring = crate::AUDIT_RING.lock().replace(ring);
        let old_sink = GLOBAL_DURABLE_SINK.lock().replace(pipe);
        let enabled = DURABLE_SINK_ENABLED.swap(true, Ordering::AcqRel);
        let active = crate::AUDIT_ACTIVE.swap(true, Ordering::AcqRel);
        let cursor = crate::NEXT_UNEXPORTED_AUDIT_ID.swap(0, Ordering::AcqRel);
        let retries = crate::DURABLE_FLUSH_CONTEND_RETRIES.swap(0, Ordering::AcqRel);
        let requested = crate::BACKGROUND_DRAIN_REQUESTED.swap(false, Ordering::AcqRel);
        let deferred = crate::DURABLE_EXPORT_DEFERRED.swap(false, Ordering::AcqRel);
        let backoff = crate::DURABLE_EXPORT_IO_BACKOFF.swap(false, Ordering::AcqRel);

        // Exhaust the immediate retry budget with consecutive I/O failures.
        for _ in 0..=16 {
            GLOBAL_DURABLE_SINK
                .lock()
                .as_mut()
                .unwrap()
                .backend()
                .fail_next_write
                .store(true, Ordering::Relaxed);
            crate::BACKGROUND_DRAIN_REQUESTED.store(false, Ordering::Release);
            crate::flush_new_events_to_durable_sink();
        }
        // After exceeding MAX_CONTEND_RETRIES on unlocked IoError, idle loops
        // MUST observe `has_background_drain_requested() == false` so CPUs can
        // execute `hlt` instead of spinning at 100%.
        let idle_spin = crate::has_background_drain_requested();
        let in_backoff = crate::DURABLE_EXPORT_IO_BACKOFF.load(Ordering::Acquire);

        // Explicit wake clears backoff and exports the pending event cleanly.
        crate::wake_deferred_durable_export();
        let rearmed = crate::has_background_drain_requested();
        crate::try_background_drain();
        let exported_cursor = crate::NEXT_UNEXPORTED_AUDIT_ID.swap(cursor, Ordering::AcqRel);

        DURABLE_SINK_ENABLED.store(enabled, Ordering::Release);
        crate::AUDIT_ACTIVE.store(active, Ordering::Release);
        crate::LATEST_FINALIZED_AUDIT_ID.store(latest, Ordering::Release);
        crate::DURABLE_FLUSH_CONTEND_RETRIES.store(retries, Ordering::Release);
        crate::BACKGROUND_DRAIN_REQUESTED.store(requested, Ordering::Release);
        crate::DURABLE_EXPORT_DEFERRED.store(deferred, Ordering::Release);
        crate::DURABLE_EXPORT_IO_BACKOFF.store(backoff, Ordering::Release);
        *GLOBAL_DURABLE_SINK.lock() = old_sink;
        *crate::AUDIT_RING.lock() = old_ring;

        assert!(!idle_spin, "sustained IoError must not spin idle CPUs");
        assert!(in_backoff, "sustained IoError must enter backoff state");
        assert!(rearmed, "wake_deferred_durable_export must re-arm drain");
        assert_eq!(exported_cursor, 1);
    }

    #[test]
    fn durable_audit_sink_rotation_hash_chain_and_backpressure() {
        // Each frame is 256 bytes; rotate every 2 frames/segment, keep 2 segments (4 frames total).
        let sink = MemorySegmentSink::new(4 * AUDIT_FRAME_SIZE);
        let cfg = AuditRotationConfig {
            max_segment_bytes: 2 * AUDIT_FRAME_SIZE as u64,
            max_retained_segments: 2,
            backpressure: BackpressurePolicy::FailClosed,
        };
        let pipeline = AuditSinkPipeline::new(sink, cfg);

        let mut prev = [0u8; 32];
        let mut hashes = Vec::new();
        for id in 1..=6u64 {
            let ev = make_chained_event(id, prev);
            prev = ev.hash;
            hashes.push(ev.hash);
            pipeline.export_event(&ev).expect("export must succeed");
        }
        pipeline.sync().unwrap();

        let stats = pipeline.stats();
        assert_eq!(stats.records_exported, 6);
        assert_eq!(stats.bytes_written, 6 * AUDIT_FRAME_SIZE as u64);
        assert_eq!(stats.rotations, 2); // seg 1 -> seg 2 -> seg 3
        assert_eq!(stats.current_segment_id, 3);
        assert_eq!(pipeline.backend().sync_count(), 1);

        // Only the last 2 segments (seg 2 and seg 3, ids 3..=6) are retained,
        // and their HMAC chain links seamlessly across the rotation boundary.
        let segs = pipeline.backend().snapshot_segments();
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].0, 2);
        assert_eq!(segs[1].0, 3);

        let mut prev_id = 2u64;
        let mut expected_prev_hash = hashes[1]; // hash of event 2
        for (_, bytes) in &segs {
            for chunk in bytes.chunks_exact(AUDIT_FRAME_SIZE) {
                let (id, p_hash, h) = decode_audit_frame_chain(chunk).expect("valid frame");
                assert_eq!(id, prev_id + 1);
                assert_eq!(p_hash, expected_prev_hash);
                prev_id = id;
                expected_prev_hash = h;
            }
        }
        assert_eq!(prev_id, 6);

        // Verify v3 wire frame preserves cap_id, user_ns_id, arg_count, args[0..7], and AuditObject,
        // and rejects legacy v2 frame headers.
        let mut rich = make_chained_event(99, prev);
        rich.subject.cap_id = Some(0xdead_beef_cafe_1234);
        rich.subject.user_ns_id = 0x42;
        rich.arg_count = 5;
        rich.args[4] = 0x1122_3344_5566_7788;
        rich.object = crate::AuditObject::Capability { cap_id: 0x9999 };
        let frame = encode_audit_event_frame(&rich);
        assert_eq!(u16::from_le_bytes([frame[4], frame[5]]), 3);
        let mut legacy_v2 = frame;
        legacy_v2[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert!(decode_audit_frame_chain(&legacy_v2).is_none());
        assert_eq!(
            u64::from_le_bytes(frame[48..56].try_into().unwrap()),
            0xdead_beef_cafe_1234
        );
        assert_eq!(
            u64::from_le_bytes(frame[208..216].try_into().unwrap()),
            0x42
        );
        assert_eq!(frame[56], 5);
        assert_eq!(
            u64::from_le_bytes(frame[128 + 4 * 8..128 + 5 * 8].try_into().unwrap()),
            0x1122_3344_5566_7788
        );
        assert_eq!(frame[184], 4); // AuditObject::Capability tag
        assert_eq!(
            u64::from_le_bytes(frame[185..193].try_into().unwrap()),
            0x9999
        );

        // Saturate a small FailClosed sink to verify backpressure rejects without silent drop.
        let tight = MemorySegmentSink::new(AUDIT_FRAME_SIZE);
        let tight_pipe = AuditSinkPipeline::new(
            tight,
            AuditRotationConfig {
                max_segment_bytes: 4096,
                max_retained_segments: 1,
                backpressure: BackpressurePolicy::FailClosed,
            },
        );
        let ev1 = make_chained_event(1, [0u8; 32]);
        let ev2 = make_chained_event(2, ev1.hash);
        assert!(tight_pipe.export_event(&ev1).is_ok());
        assert_eq!(tight_pipe.export_event(&ev2), Err(AuditSinkError::Full));
        assert_eq!(tight_pipe.stats().dropped_backpressure, 1);

        // DropOldest evicts oldest segment/records instead of wedging export.
        let drop_oldest = MemorySegmentSink::new(AUDIT_FRAME_SIZE);
        let drop_pipe = AuditSinkPipeline::new(
            drop_oldest,
            AuditRotationConfig {
                max_segment_bytes: 4096,
                max_retained_segments: 2,
                backpressure: BackpressurePolicy::DropOldest,
            },
        );
        assert!(drop_pipe.export_event(&ev1).is_ok());
        assert!(drop_pipe.export_event(&ev2).is_ok());
        assert_eq!(drop_pipe.stats().dropped_backpressure, 1);
        assert_eq!(drop_pipe.stats().records_exported, 2);
    }
}
