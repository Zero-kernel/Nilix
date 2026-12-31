//! Durable Audit Export Pipeline with Segment Rotation and Backpressure Control.
//!
//! Exports HMAC-SHA256 hash-chained [`AuditEvent`] records as deterministic 128-byte
//! binary frames (`magic = 0x4155_4454` `"AUDT"`) to a pluggable durable backend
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

    /// Append one serialized frame to `segment_id`.
    fn write_frame(&self, segment_id: u64, frame: &[u8]) -> Result<(), AuditSinkError>;

    /// Notify backend of segment rotation; backend should prune segments beyond
    /// `max_retained` if bounded.
    fn rotate(&self, new_segment_id: u64, max_retained: usize) -> Result<(), AuditSinkError>;

    /// Flush buffered frames to durable media.
    fn sync(&self) -> Result<(), AuditSinkError>;

    /// Evict the oldest retained segment to reclaim space under
    /// [`BackpressurePolicy::DropOldest`]. Returns `Ok(true)` if space was
    /// reclaimed, `Ok(false)` if eviction is unsupported or nothing remains.
    fn evict_oldest(&self) -> Result<bool, AuditSinkError> {
        Ok(false)
    }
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

/// Encode an explicit 256-byte gap record covering missing audit event IDs
/// `first_missing_id..=last_missing_id` evicted from the ring before export
/// (#431 `audit-8`).
pub fn encode_audit_gap_frame(
    first_missing_id: u64,
    last_missing_id: u64,
) -> [u8; AUDIT_FRAME_SIZE] {
    let mut buf = [0u8; AUDIT_FRAME_SIZE];
    let missing_count = last_missing_id
        .saturating_sub(first_missing_id)
        .saturating_add(1);
    buf[0..4].copy_from_slice(&AUDIT_GAP_FRAME_MAGIC.to_le_bytes());
    buf[4..6].copy_from_slice(&AUDIT_FRAME_VERSION.to_le_bytes());
    buf[8..16].copy_from_slice(&first_missing_id.to_le_bytes());
    buf[16..24].copy_from_slice(&last_missing_id.to_le_bytes());
    buf[24..32].copy_from_slice(&missing_count.to_le_bytes());
    buf
}

/// Decode an explicit 256-byte gap record, returning `(first_missing_id, last_missing_id)`.
pub fn decode_audit_gap_frame(frame: &[u8]) -> Option<(u64, u64)> {
    if frame.len() != AUDIT_FRAME_SIZE {
        return None;
    }
    let magic = u32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
    let ver = u16::from_le_bytes([frame[4], frame[5]]);
    if magic != AUDIT_GAP_FRAME_MAGIC || ver != AUDIT_FRAME_VERSION {
        return None;
    }
    let first = u64::from_le_bytes(frame[8..16].try_into().ok()?);
    let last = u64::from_le_bytes(frame[16..24].try_into().ok()?);
    if last < first {
        return None;
    }
    Some((first, last))
}

/// Decode a full 256-byte v3 `AUDT` wire frame back into an [`AuditEvent`]
/// carrying every HMAC-covered field for offline or kernel-assisted chain
/// verification (#431 `audit-9`).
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
    let cap_id = if frame[207] != 0 || raw_cap_id != 0 {
        Some(raw_cap_id)
    } else {
        None
    };
    let user_ns_id = u64::from_le_bytes(frame[208..216].try_into().ok()?);

    let mut prev_hash = [0u8; 32];
    let mut hash = [0u8; 32];
    prev_hash.copy_from_slice(&frame[64..96]);
    hash.copy_from_slice(&frame[96..128]);

    let mut args = [0u64; crate::MAX_ARGS];
    for (i, slot) in args.iter_mut().enumerate() {
        let off = 128 + i * 8;
        *slot = u64::from_le_bytes(frame[off..off + 8].try_into().ok()?);
    }

    let object = match frame[184] {
        0 => crate::AuditObject::None,
        1 => crate::AuditObject::Path {
            inode: u64::from_le_bytes(frame[185..193].try_into().ok()?),
            mode: u32::from_le_bytes(frame[193..197].try_into().ok()?),
            path_hash: u64::from_le_bytes(frame[197..205].try_into().ok()?),
        },
        2 => crate::AuditObject::Endpoint {
            id: u64::from_le_bytes(frame[185..193].try_into().ok()?),
        },
        3 => {
            let target_pid = u32::from_le_bytes(frame[185..189].try_into().ok()?);
            let raw_sig = u32::from_le_bytes(frame[189..193].try_into().ok()?);
            let signal = if frame[206] != 0 || raw_sig != 0 {
                Some(raw_sig)
            } else {
                None
            };
            crate::AuditObject::Process {
                pid: target_pid,
                signal,
            }
        }
        4 => crate::AuditObject::Capability {
            cap_id: u64::from_le_bytes(frame[185..193].try_into().ok()?),
        },
        5 => crate::AuditObject::Socket {
            proto: frame[185],
            local_addr: u64::from_le_bytes(frame[186..194].try_into().ok()?),
            local_port: u16::from_le_bytes(frame[194..196].try_into().ok()?),
            remote_addr: u64::from_le_bytes(frame[196..204].try_into().ok()?),
            remote_port: u16::from_le_bytes(frame[204..206].try_into().ok()?),
        },
        6 => crate::AuditObject::Memory {
            vaddr: u64::from_le_bytes(frame[185..193].try_into().ok()?),
            size: u64::from_le_bytes(frame[193..201].try_into().ok()?),
            prot: u32::from_le_bytes(frame[201..205].try_into().ok()?),
        },
        7 => crate::AuditObject::Namespace {
            ns_id: u64::from_le_bytes(frame[185..193].try_into().ok()?),
            ns_type: u32::from_le_bytes(frame[193..197].try_into().ok()?),
            parent_id: u64::from_le_bytes(frame[197..205].try_into().ok()?),
        },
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
    /// An event's recomputed SHA-256 / HMAC-SHA256 digest did not match.
    HashMismatch,
    /// Consecutive events had broken `prev_hash` or non-contiguous IDs without an `AGAP` frame.
    ChainBroken,
}

/// Verify a stream of concatenated 256-byte `AUDT` and `AGAP` wire frames using
/// either a supplied HMAC key (`Some(key)`) or keyless SHA-256 (`None`) (#431 `audit-9`).
pub fn verify_exported_frames_with_key(
    frames: &[u8],
    key: Option<&[u8]>,
) -> Result<VerifiedFrameSummary, AuditVerifyError> {
    verify_exported_frames_with_hasher(frames, |ev| {
        crate::hash_event_prefixed(ev.prev_hash, ev, key)
    })
}

pub(crate) fn verify_exported_frames_with_hasher<F>(
    frames: &[u8],
    mut compute_hash: F,
) -> Result<VerifiedFrameSummary, AuditVerifyError>
where
    F: FnMut(&AuditEvent) -> [u8; 32],
{
    if !frames.len().is_multiple_of(AUDIT_FRAME_SIZE) {
        return Err(AuditVerifyError::TruncatedFrame);
    }
    let mut summary = VerifiedFrameSummary::default();
    let mut last_event: Option<(u64, [u8; 32])> = None;
    let mut pending_gap_end: Option<u64> = None;

    for chunk in frames.chunks_exact(AUDIT_FRAME_SIZE) {
        if let Some((first_missing, last_missing)) = decode_audit_gap_frame(chunk) {
            if let Some((prev_id, _)) = last_event {
                let expected_first = pending_gap_end.unwrap_or(prev_id).saturating_add(1);
                if first_missing != expected_first {
                    return Err(AuditVerifyError::ChainBroken);
                }
            }
            summary.gap_frames += 1;
            summary.skipped_events = summary
                .skipped_events
                .saturating_add(last_missing.saturating_sub(first_missing).saturating_add(1));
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
            if event.id != gap_end.saturating_add(1) {
                return Err(AuditVerifyError::ChainBroken);
            }
        } else if let Some((prev_id, prev_hash)) = last_event {
            let id_ok = event.id == prev_id.saturating_add(1);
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

    /// Record an explicit gap covering missing event IDs
    /// `first_missing_id..=last_missing_id` evicted from the ring before export
    /// (#431 `audit-8`).
    pub fn record_gap(
        &self,
        first_missing_id: u64,
        last_missing_id: u64,
    ) -> Result<(), AuditSinkError> {
        if last_missing_id < first_missing_id {
            return Ok(());
        }
        let frame = encode_audit_gap_frame(first_missing_id, last_missing_id);
        let missing = last_missing_id
            .saturating_sub(first_missing_id)
            .saturating_add(1);
        self.write_encoded_frame(&frame, Some(missing))
    }

    fn write_encoded_frame(
        &self,
        frame: &[u8; AUDIT_FRAME_SIZE],
        gap_missing_count: Option<u64>,
    ) -> Result<(), AuditSinkError> {
        let mut stats = self.stats.lock();

        if self.config.max_segment_bytes > 0
            && stats
                .current_segment_bytes
                .saturating_add(frame.len() as u64)
                > self.config.max_segment_bytes
            && stats.current_segment_bytes > 0
        {
            let next_seg = stats.current_segment_id.saturating_add(1);
            self.backend
                .rotate(next_seg, self.config.max_retained_segments)?;
            stats.current_segment_id = next_seg;
            stats.current_segment_bytes = 0;
            stats.rotations = stats.rotations.saturating_add(1);
        }

        loop {
            match self.backend.write_frame(stats.current_segment_id, frame) {
                Ok(()) => {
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
                    return Ok(());
                }
                Err(AuditSinkError::Full) => match self.config.backpressure {
                    BackpressurePolicy::DropNewest => {
                        stats.dropped_backpressure = stats.dropped_backpressure.saturating_add(1);
                        return Ok(());
                    }
                    BackpressurePolicy::DropOldest => {
                        stats.dropped_backpressure = stats.dropped_backpressure.saturating_add(1);
                        if self.backend.evict_oldest()? {
                            continue;
                        }
                        return Err(AuditSinkError::Full);
                    }
                    BackpressurePolicy::FailClosed => {
                        stats.dropped_backpressure = stats.dropped_backpressure.saturating_add(1);
                        return Err(AuditSinkError::Full);
                    }
                },
                Err(e) => return Err(e),
            }
        }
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

/// Bounded in-memory segmented sink backend (used for staged buffering, QEMU, and tests).
pub struct MemorySegmentSink {
    max_total_bytes: usize,
    segments: Mutex<VecDeque<(u64, Vec<u8>)>>,
    total_bytes: Mutex<usize>,
    sync_count: Mutex<u64>,
}

impl MemorySegmentSink {
    /// Create a bounded segmented memory sink.
    pub fn new(max_total_bytes: usize) -> Self {
        let mut segments = VecDeque::new();
        segments.push_back((1, Vec::new()));
        Self {
            max_total_bytes,
            segments: Mutex::new(segments),
            total_bytes: Mutex::new(0),
            sync_count: Mutex::new(0),
        }
    }

    /// Snapshot all retained `(segment_id, bytes)` segments in chronological order
    /// using fallible heap reservations so OOM never panics under lock.
    pub fn snapshot_segments(&self) -> Vec<(u64, Vec<u8>)> {
        let segs = self.segments.lock();
        let mut out = Vec::new();
        if out.try_reserve_exact(segs.len()).is_err() {
            return out;
        }
        for (id, bytes) in segs.iter() {
            let mut copy = Vec::new();
            if copy.try_reserve_exact(bytes.len()).is_err() {
                break;
            }
            copy.extend_from_slice(bytes);
            out.push((*id, copy));
        }
        out
    }

    /// Copy retained chronological segment bytes starting at byte `offset` into
    /// `dst` without heap allocation (#431 `audit-8`).
    pub fn read_at(&self, offset: u64, dst: &mut [u8]) -> usize {
        if dst.is_empty() {
            return 0;
        }
        let segs = self.segments.lock();
        let mut remaining_skip = offset;
        let mut written = 0usize;
        for (_, bytes) in segs.iter() {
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
        written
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

    fn write_frame(&self, segment_id: u64, frame: &[u8]) -> Result<(), AuditSinkError> {
        let mut total = self.total_bytes.lock();
        if total.saturating_add(frame.len()) > self.max_total_bytes {
            return Err(AuditSinkError::Full);
        }
        let mut segs = self.segments.lock();
        if let Some((last_id, buf)) = segs.back_mut() {
            if *last_id == segment_id {
                buf.try_reserve(frame.len())
                    .map_err(|_| AuditSinkError::IoError)?;
                buf.extend_from_slice(frame);
                *total += frame.len();
                return Ok(());
            }
        }
        let mut buf = Vec::new();
        buf.try_reserve(frame.len())
            .map_err(|_| AuditSinkError::IoError)?;
        buf.extend_from_slice(frame);
        segs.try_reserve(1).map_err(|_| AuditSinkError::IoError)?;
        segs.push_back((segment_id, buf));
        *total += frame.len();
        Ok(())
    }

    fn rotate(&self, new_segment_id: u64, max_retained: usize) -> Result<(), AuditSinkError> {
        let mut total = self.total_bytes.lock();
        let mut segs = self.segments.lock();
        segs.try_reserve(1).map_err(|_| AuditSinkError::IoError)?;
        segs.push_back((new_segment_id, Vec::new()));
        let keep = max_retained.max(1);
        while segs.len() > keep {
            if let Some((_, evicted)) = segs.pop_front() {
                *total = total.saturating_sub(evicted.len());
            }
        }
        Ok(())
    }

    fn evict_oldest(&self) -> Result<bool, AuditSinkError> {
        let mut total = self.total_bytes.lock();
        let mut segs = self.segments.lock();
        if segs.len() > 1 {
            if let Some((_, evicted)) = segs.pop_front() {
                *total = total.saturating_sub(evicted.len());
                return Ok(!evicted.is_empty() || !segs.is_empty());
            }
        } else if let Some((_, only)) = segs.front_mut() {
            if !only.is_empty() {
                let freed = only.len();
                only.clear();
                *total = total.saturating_sub(freed);
                return Ok(true);
            }
        }
        Ok(false)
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
    /// Durable sink is disabled or returned a backend write error.
    Failed,
}

/// Export one finalized `AuditEvent` into the global durable sink, distinguishing
/// transient lock contention from permanent backend failure.
#[inline]
pub fn export_event_if_enabled(event: &AuditEvent) -> DurableExportOutcome {
    if !DURABLE_SINK_ENABLED.load(Ordering::Acquire) {
        return DurableExportOutcome::Failed;
    }
    let Some(guard) = GLOBAL_DURABLE_SINK.try_lock() else {
        return DurableExportOutcome::Contended;
    };
    if let Some(ref pipeline) = *guard {
        if pipeline.export_event(event).is_ok() {
            return DurableExportOutcome::Exported;
        }
    }
    DurableExportOutcome::Failed
}

/// Record an explicit gap (`first_missing_id..=last_missing_id`) in the global
/// durable sink when ring events were overwritten before export (#431 `audit-8`).
#[inline]
pub fn record_gap_if_enabled(first_missing_id: u64, last_missing_id: u64) -> DurableExportOutcome {
    if !DURABLE_SINK_ENABLED.load(Ordering::Acquire) {
        return DurableExportOutcome::Failed;
    }
    let Some(guard) = GLOBAL_DURABLE_SINK.try_lock() else {
        return DurableExportOutcome::Contended;
    };
    if let Some(ref pipeline) = *guard {
        if pipeline
            .record_gap(first_missing_id, last_missing_id)
            .is_ok()
        {
            return DurableExportOutcome::Exported;
        }
    }
    DurableExportOutcome::Failed
}

/// Read retained 256-byte `AUDT`/`AGAP` wire frames from the global durable
/// audit sink starting at byte `offset` (#431 `audit-8`).
///
/// Callers must enforce `CAP_AUDIT_READ` in the initial user namespace before
/// exposing the returned bytes to user space.
pub fn read_global_durable_sink(offset: u64, dst: &mut [u8]) -> Option<usize> {
    if !DURABLE_SINK_ENABLED.load(Ordering::Acquire) {
        return None;
    }
    let n = GLOBAL_DURABLE_SINK
        .lock()
        .as_ref()
        .map(|p| p.backend().read_at(offset, dst));
    crate::wake_deferred_durable_export();
    n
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
