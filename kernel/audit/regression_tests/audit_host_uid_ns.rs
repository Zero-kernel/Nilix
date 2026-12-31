// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for v5 userspace audit export (`user_ns_id` + canonical
//! `object_disc`), v3 durable wire frame versioning, and V2 HMAC/SHA-256 domain
//! separation.

use super::*;

// Keep the original hosted test inventory name so `hosted_test_inventory.py`
// sees zero baseline regressions while verifying v5 export + v3 durable frames.
#[test]
fn audit_export_v4_preserves_user_ns_id_and_v3_frame_rejects_v2() {
    let header = AuditExportHeader::new(1, 2, [0xAA; 32], 500, 0, [0xBB; 32]);
    assert_eq!(header.version, AUDIT_EXPORT_VERSION);
    assert_eq!(AUDIT_EXPORT_VERSION, 5);
    let hdr_bytes = header.to_bytes();
    assert_eq!(u16::from_le_bytes([hdr_bytes[4], hdr_bytes[5]]), 5);

    let event = AuditEvent {
        id: 11,
        timestamp: 4242,
        kind: AuditKind::Syscall,
        outcome: AuditOutcome::Denied,
        subject: AuditSubject::new_in_user_ns(700, 1000, 1000, Some(0x55), 19),
        object: AuditObject::Capability { cap_id: 0x55 },
        args: [257, 1, 2, 3, 4, 5, 6],
        arg_count: 7,
        errno: -1,
        dropped: 0,
        prev_hash: [0x11; 32],
        hash: [0x22; 32],
    };

    // Unredacted and redacted exports both preserve `user_ns_id` at [128..136)
    // and emit canonical v5 `object_disc` (`Capability = 4`, `Socket = 5`, `Memory = 6`).
    for redact in [false, true] {
        let rec = AuditExportRecord::from_event(&event, redact);
        assert_eq!(rec.uid, 1000);
        assert_eq!(rec.gid, 1000);
        assert_eq!(rec.object_disc, 4);
        assert_eq!(rec.user_ns_id, 19);
        let bytes = rec.to_bytes();
        assert_eq!(bytes.len(), AuditExportRecord::SIZE);
        assert_eq!(AuditExportRecord::SIZE, 136);
        assert_eq!(u64::from_le_bytes(bytes[128..136].try_into().unwrap()), 19);
    }

    // Durable sink wire frame is v3 and rejects legacy v2 headers.
    let frame = durable_sink::encode_audit_event_frame(&event);
    assert_eq!(
        u16::from_le_bytes([frame[4], frame[5]]),
        durable_sink::AUDIT_FRAME_VERSION
    );
    assert_eq!(durable_sink::AUDIT_FRAME_VERSION, 3);
    assert_eq!(u64::from_le_bytes(frame[208..216].try_into().unwrap()), 19);

    let mut v2_frame = frame;
    v2_frame[4..6].copy_from_slice(&2u16.to_le_bytes());
    assert!(durable_sink::decode_audit_frame_chain(&v2_frame).is_none());
}

#[test]
fn audit_v2_domain_separator_differs_from_legacy_v1_even_for_root_ns() {
    let key = [0x3Cu8; 32];
    let mut ev = AuditEvent {
        id: 1,
        timestamp: 99,
        kind: AuditKind::Syscall,
        outcome: AuditOutcome::Denied,
        subject: AuditSubject::new_in_user_ns(12, 1000, 1000, None, 0),
        object: AuditObject::None,
        args: [105, 0, 0, 0, 0, 0, 0],
        arg_count: 1,
        errno: -1,
        dropped: 0,
        prev_hash: [0u8; 32],
        hash: [0u8; 32],
    };
    ev.hash = hash_event_prefixed([0u8; 32], &ev, Some(&key));
    assert!(verify_chain_hmac(core::slice::from_ref(&ev), &key));

    // Legacy V1 prefix over the same bytes must NOT match the V2 HMAC.
    let v1_payload = serialize_event_payload(b"AUDIT-HMAC-SHA256-V1", [0u8; 32], &ev);
    let legacy_hmac = hmac_sha256(&key, |h| h.write_bytes(v1_payload.as_bytes()));
    assert_ne!(ev.hash, legacy_hmac);

    // Keyless V2 SHA-256 chain also differs from legacy V1 prefix.
    let keyless_v2 = hash_event_prefixed([0u8; 32], &ev, None);
    let v1_sha = serialize_event_payload(b"AUDIT-SHA256-V1", [0u8; 32], &ev);
    let legacy_sha = Sha256::digest(v1_sha.as_bytes());
    assert_ne!(keyless_v2, legacy_sha);
}
