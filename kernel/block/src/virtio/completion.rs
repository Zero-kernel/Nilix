//! Request completion owns payloads; no caller address survives in-flight I/O.

use super::{blk_status, BlockError};

pub(super) enum RequestKind<B> {
    Read { data_dma: B, data_len: usize },
    Write { data_dma: B, data_len: usize },
    Flush,
}

pub(super) enum CompletedIo<B> {
    Read { data_dma: B, data_len: usize },
    Write(usize),
}

pub(super) enum RequestCompletion<B> {
    Io(Result<CompletedIo<B>, BlockError>),
    Flush(Result<(), BlockError>),
}

fn status_result(status: u8) -> Result<(), BlockError> {
    match status {
        blk_status::VIRTIO_BLK_S_OK => Ok(()),
        blk_status::VIRTIO_BLK_S_UNSUPP => {
            // A device-side rejection must be attributable in release
            // serial logs; `kprintln!` diagnostics are compiled out there.
            klog!(Error, "[virtio-blk] device rejected request status=UNSUPP");
            Err(BlockError::NotSupported)
        }
        _ => {
            klog!(
                Error,
                "[virtio-blk] device reported request failure status={}",
                status
            );
            Err(BlockError::Io)
        }
    }
}

/// Validate VirtIO `used.len` against the device-writable byte span of `kind`.
///
/// Returns `(effective_status, quarantine_queue)`:
/// - `used_len > max_writable`: device violated descriptor length contract;
///   overrides status to `VIRTIO_BLK_S_IOERR` and requests queue quarantine.
/// - `status == OK && used_len < min_ok`: truncated completion (e.g. a Read
///   claiming OK while writing 0 data bytes); overrides status to
///   `VIRTIO_BLK_S_IOERR` so stale/zeroed bounce memory is never returned.
pub(super) fn validate_used_len<B>(kind: &RequestKind<B>, status: u8, used_len: u32) -> (u8, bool) {
    let expected_writable = match kind {
        RequestKind::Read { data_len, .. } => data_len.saturating_add(1),
        RequestKind::Write { .. } | RequestKind::Flush => 1,
    };
    let observed = used_len as usize;
    if observed > expected_writable {
        return (blk_status::VIRTIO_BLK_S_IOERR, true);
    }
    if status == blk_status::VIRTIO_BLK_S_OK && observed < expected_writable {
        return (blk_status::VIRTIO_BLK_S_IOERR, false);
    }
    (status, false)
}

/// Used only after the device has completed this descriptor chain. Abandoned
/// requests are reclaimed without producing caller-visible data or completion.
pub(super) fn finish_request<B>(
    kind: RequestKind<B>,
    status: u8,
    abandoned: bool,
) -> Option<RequestCompletion<B>> {
    finish_request_with_recycle(kind, status, abandoned, drop)
}

pub(super) fn finish_request_with_recycle<B>(
    kind: RequestKind<B>,
    status: u8,
    abandoned: bool,
    mut recycle_write: impl FnMut(B),
) -> Option<RequestCompletion<B>> {
    if abandoned {
        return None;
    }
    Some(match kind {
        RequestKind::Read { data_dma, data_len } => RequestCompletion::Io(
            status_result(status).map(|()| CompletedIo::Read { data_dma, data_len }),
        ),
        RequestKind::Write { data_dma, data_len } => {
            let res = status_result(status).map(|()| CompletedIo::Write(data_len));
            if res.is_ok() {
                recycle_write(data_dma);
            } else {
                drop(data_dma);
            }
            RequestCompletion::Io(res)
        }
        RequestKind::Flush => RequestCompletion::Flush(status_result(status)),
    })
}

/// Copy only from owned completed storage into a currently borrowed destination.
pub(super) fn copy_read_result(destination: &mut [u8], data: &[u8]) -> Result<usize, BlockError> {
    if destination.len() != data.len() {
        return Err(BlockError::Io);
    }
    destination.copy_from_slice(data);
    Ok(data.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{sync::Arc, vec, vec::Vec};
    use core::sync::atomic::{AtomicUsize, Ordering};

    struct OwnedPayload {
        bytes: Vec<u8>,
        drops: Arc<AtomicUsize>,
    }

    impl Drop for OwnedPayload {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn delayed_abandoned_completion_reclaims_without_returning_data() {
        let drops = Arc::new(AtomicUsize::new(0));
        let pending = RequestKind::Read {
            data_dma: OwnedPayload {
                bytes: vec![7; 512],
                drops: drops.clone(),
            },
            data_len: 512,
        };
        // The earlier caller's buffer is gone; metadata has no address for it.
        let reused_destination = [0xa5; 512];
        assert!(finish_request(pending, blk_status::VIRTIO_BLK_S_OK, true).is_none());
        assert_eq!(reused_destination, [0xa5; 512]);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn used_len_validation_rejects_short_read_and_quarantines_oversized_write() {
        let drops = Arc::new(AtomicUsize::new(0));
        let read = RequestKind::Read {
            data_dma: OwnedPayload {
                bytes: vec![0; 4096],
                drops: drops.clone(),
            },
            data_len: 4096,
        };
        assert_eq!(
            validate_used_len(&read, blk_status::VIRTIO_BLK_S_OK, 4097),
            (blk_status::VIRTIO_BLK_S_OK, false)
        );
        // Short read (only status byte written) must fail closed with IOERR.
        assert_eq!(
            validate_used_len(&read, blk_status::VIRTIO_BLK_S_OK, 1),
            (blk_status::VIRTIO_BLK_S_IOERR, false)
        );
        // Oversized used.len must quarantine the queue.
        assert_eq!(
            validate_used_len(&read, blk_status::VIRTIO_BLK_S_OK, 8192),
            (blk_status::VIRTIO_BLK_S_IOERR, true)
        );
        let flush: RequestKind<OwnedPayload> = RequestKind::Flush;
        assert_eq!(
            validate_used_len(&flush, blk_status::VIRTIO_BLK_S_OK, 0),
            (blk_status::VIRTIO_BLK_S_IOERR, false)
        );
        assert_eq!(
            validate_used_len(&flush, blk_status::VIRTIO_BLK_S_OK, 1),
            (blk_status::VIRTIO_BLK_S_OK, false)
        );
        assert_eq!(
            validate_used_len(&flush, blk_status::VIRTIO_BLK_S_OK, 2),
            (blk_status::VIRTIO_BLK_S_IOERR, true)
        );
    }

    #[test]
    fn failed_read_reclaims_payload_without_copying_to_caller() {
        for status in [
            blk_status::VIRTIO_BLK_S_IOERR,
            blk_status::VIRTIO_BLK_S_UNSUPP,
            0xff,
        ] {
            let drops = Arc::new(AtomicUsize::new(0));
            let kind = RequestKind::Read {
                data_dma: OwnedPayload {
                    bytes: vec![7; 512],
                    drops: drops.clone(),
                },
                data_len: 512,
            };
            assert!(matches!(
                finish_request(kind, status, false),
                Some(RequestCompletion::Io(Err(_)))
            ));
            assert_eq!(drops.load(Ordering::SeqCst), 1);
        }
    }

    #[test]
    fn successful_read_transfers_ownership_through_live_destination() {
        let drops = Arc::new(AtomicUsize::new(0));
        let kind = RequestKind::Read {
            data_dma: OwnedPayload {
                bytes: vec![7; 512],
                drops: drops.clone(),
            },
            data_len: 512,
        };
        let Some(RequestCompletion::Io(Ok(CompletedIo::Read { data_dma, data_len }))) =
            finish_request(kind, blk_status::VIRTIO_BLK_S_OK, false)
        else {
            panic!("successful read lost its owner")
        };
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        let mut wrong_length = [0xa5; 511];
        assert_eq!(
            copy_read_result(&mut wrong_length, &data_dma.bytes[..data_len]),
            Err(BlockError::Io)
        );
        assert_eq!(wrong_length, [0xa5; 511]);
        let mut destination = [0xa5; 512];
        assert_eq!(
            copy_read_result(&mut destination, &data_dma.bytes[..data_len]),
            Ok(512)
        );
        assert_eq!(destination, [7; 512]);
        drop(data_dma);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn write_recycle_runs_only_on_clean_non_abandoned_completion() {
        // 1. Clean non-abandoned write invokes recycle callback without dropping.
        let drops = Arc::new(AtomicUsize::new(0));
        let mut recycled: Option<OwnedPayload> = None;
        let ok_write = RequestKind::Write {
            data_dma: OwnedPayload {
                bytes: vec![0x5a; 512],
                drops: drops.clone(),
            },
            data_len: 512,
        };
        assert!(matches!(
            finish_request_with_recycle(ok_write, blk_status::VIRTIO_BLK_S_OK, false, |b| {
                recycled = Some(b);
            }),
            Some(RequestCompletion::Io(Ok(CompletedIo::Write(512))))
        ));
        assert!(recycled.is_some());
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(recycled);
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        // 2. Failed write drops payload immediately without recycling.
        let drops = Arc::new(AtomicUsize::new(0));
        let mut recycled_count = 0usize;
        let err_write = RequestKind::Write {
            data_dma: OwnedPayload {
                bytes: vec![0x5a; 512],
                drops: drops.clone(),
            },
            data_len: 512,
        };
        assert!(matches!(
            finish_request_with_recycle(err_write, blk_status::VIRTIO_BLK_S_IOERR, false, |_| {
                recycled_count += 1;
            }),
            Some(RequestCompletion::Io(Err(BlockError::Io)))
        ));
        assert_eq!(recycled_count, 0);
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        // 3. Abandoned write never invokes recycle callback and drops cleanly.
        let drops = Arc::new(AtomicUsize::new(0));
        let abandoned_write = RequestKind::Write {
            data_dma: OwnedPayload {
                bytes: vec![0x5a; 512],
                drops: drops.clone(),
            },
            data_len: 512,
        };
        assert!(finish_request_with_recycle(
            abandoned_write,
            blk_status::VIRTIO_BLK_S_OK,
            true,
            |_| recycled_count += 1,
        )
        .is_none());
        assert_eq!(recycled_count, 0);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }
}
