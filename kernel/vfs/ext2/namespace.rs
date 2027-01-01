//! Journaled namespace edits and durable orphan reclamation.
//!
//! Namespace changes never free storage while a live inode can still use it.
//! Every namespace intent has an exact, reversible set of metadata edits; the
//! existing digest, checkpoint and whole-filesystem ownership proofs still apply.

use super::*;
use core::mem::size_of_val;

pub(super) const UNLINK: u8 = 11;
pub(super) const INODE_FREE: u8 = 12;
pub(super) const ORPHAN_ALLOC: u8 = 13;
pub(super) const PUBLISH: u8 = 14;
/// Single-transaction unlink + inode free for unreferenced, zero-block
/// non-directory inodes (`links_count == 1`, `blocks_lo == 0`, no open handles),
/// bypassing the orphan chain and eliminating the separate `INODE_FREE` tx.
pub(super) const UNLINK_FREE: u8 = 19;
/// POSIX overwrite rename within or across directories. One reversible
/// transaction replaces the destination entry in place, removes the source
/// entry, updates parent timestamps and orphans the victim on its last link.
pub(super) const RENAME_OVERWRITE: u8 = 22;
/// Single-transaction journaled hard-link creation: inserts a new directory
/// entry pointing to an existing non-directory inode, increments its
/// `links_count`, and updates parent/child timestamps.
pub(super) const HARD_LINK: u8 = 23;
/// Single-transaction journaled directory rename onto an absent destination:
/// removes `old_name` from `old_parent`, inserts `new_name` in `new_parent`
/// (same or different directory), and when moving across directories updates
/// the moved directory's `..` entry and both parents' `links_count` in one
/// reversible JBD2 metadata transaction.
pub(super) const RENAME_DIR: u8 = 25;
const RENAME_OVERWRITE_EXTRA_LEN: usize = 34;
const RENAME_DIR_EXTRA_LEN: usize = 29;
const CHILD_OFFSET: usize = ZERO_INTENT_FILE_RENAME_END;
const HEAD_OFFSET: usize = CHILD_OFFSET + size_of::<Ext2InodeRaw>();
const PREDECESSOR_OFFSET: usize = HEAD_OFFSET + 4;
const PREVIOUS_OFFSET: usize = PREDECESSOR_OFFSET + 4;
const PREVIOUS_LENGTH_OFFSET: usize = PREVIOUS_OFFSET + 4;
const TYPE_OFFSET: usize = PREVIOUS_LENGTH_OFFSET + 2;
const TAIL_OFFSET: usize = TYPE_OFFSET + 1;
pub(super) const INTENT_END: usize = TAIL_OFFSET + 128;
/// Only runtime orphans live here. Before publication, mount validates
/// the complete journal view and drains its chain from the head. All later
/// changes run under `orphan_lock` and mirror committed intent only.
#[derive(Clone, Copy)]
struct OrphanLink {
    prev: u32,
    next: u32,
}

pub(super) struct OrphanIndex {
    links: mm::AdmittedMap<u32, OrphanLink>,
}

struct OrphanHeadReservation {
    ino: u32,
    old: u32,
    prepared: Option<mm::PreparedAdmittedMapCapacity<u32, OrphanLink>>,
}
impl OrphanIndex {
    pub(super) fn new() -> Self {
        Self {
            links: mm::AdmittedMap::new(HeapClass::FilesystemIo),
        }
    }

    #[cfg(test)]
    pub(super) fn check_growth_and_splice() {
        let mut orphans = Self::new();
        let mut head = 0;
        for ino in 12..12 + 8193 {
            let res = orphans.reserve_head(ino, head).unwrap();
            orphans.push_head(res);
            head = ino;
        }
        assert_eq!(orphans.links.len(), 8193);
        assert!(orphans.reserve_head(head, head).is_err());

        // Aborting a reservation at a growth boundary must not expand the
        // shared map or leak the caller UID's HeapCharge.
        struct OwnerReset;
        impl Drop for OwnerReset {
            fn drop(&mut self) {
                mm::heap_admission::set_current_owner(None);
            }
        }
        {
            let _reset = OwnerReset;
            let owner_a = mm::heap_admission::HeapOwner::try_new_for_uid(52515).unwrap();
            let owner_b = mm::heap_admission::HeapOwner::try_new_for_uid(52516).unwrap();
            let mut probe = Self::new();
            let mut probe_head = 0u32;
            let mut next_ino = 12u32;
            mm::heap_admission::set_current_owner(Some(owner_a));
            loop {
                let res = probe.reserve_head(next_ino, probe_head).unwrap();
                probe.push_head(res);
                probe_head = next_ino;
                next_ino += 1;
                if probe.links.len() == probe.links.capacity() {
                    break;
                }
            }
            let cap_before = probe.links.capacity();
            mm::heap_admission::set_current_owner(Some(owner_b.clone()));
            let uid_before = owner_b.uid_snapshot().unwrap();
            let aborted = probe.reserve_head(next_ino, probe_head).unwrap();
            assert!(aborted.prepared.is_some());
            assert_eq!(probe.links.capacity(), cap_before);
            drop(aborted);
            assert_eq!(probe.links.capacity(), cap_before);
            assert_eq!(owner_b.uid_snapshot().unwrap(), uid_before);
            let committed = probe.reserve_head(next_ino, probe_head).unwrap();
            let retired = probe.push_head_deferred(committed);
            assert!(retired.is_some());
            assert_eq!(probe.links.len(), cap_before + 1);
            // Removing the temporary head orphan and restoring retired capacity
            // (as in create_namespace PUBLISH or post-reap rollback) returns
            // the caller UID's HeapCharge to baseline even with other orphans live.
            probe.remove(next_ino);
            if let Some(retired) = retired {
                probe.restore_retired(retired);
            }
            assert_eq!(probe.links.len(), cap_before);
            assert_eq!(probe.links.capacity(), cap_before);
            assert_eq!(owner_b.uid_snapshot().unwrap(), uid_before);
            drop(probe);
        }
        orphans.remove(4120);
        assert_eq!(orphans.links.get(&4121).unwrap().next, 4119);
        assert_eq!(orphans.links.get(&4119).unwrap().prev, 4121);
        orphans.remove(head);
        assert_eq!(orphans.links.get(&(head - 1)).unwrap().prev, 0);
        orphans.remove(12);
        assert_eq!(orphans.links.get(&13).unwrap().next, 0);
    }

    /// Prepare detached capacity before journal submission so publication
    /// cannot allocate and aborted transactions release caller UID charges.
    fn reserve_head(&self, ino: u32, old: u32) -> Result<OrphanHeadReservation, FsError> {
        if ino == 0
            || self.links.contains_key(&ino)
            || (old == 0 && !self.links.is_empty())
            || (old != 0 && self.links.get(&old).is_none_or(|link| link.prev != 0))
        {
            return Err(FsError::Invalid);
        }
        let prepared = self
            .links
            .prepare_capacity_for(1)
            .map_err(|_| FsError::NoMem)?;
        Ok(OrphanHeadReservation { ino, old, prepared })
    }

    fn push_head(&mut self, reservation: OrphanHeadReservation) {
        drop(self.push_head_deferred(reservation));
    }

    fn push_head_deferred(
        &mut self,
        reservation: OrphanHeadReservation,
    ) -> Option<mm::RetiredAdmittedMapCapacity<u32, OrphanLink>> {
        // The same exclusive guard spans reserve, commit and publication.
        let retired = reservation.prepared.map(|prepared| {
            self.links
                .install_prepared_deferred(prepared)
                .unwrap_or_else(|_| unreachable!("prepared orphan map capacity"))
        });
        self.links
            .insert_unique_reserved(
                reservation.ino,
                OrphanLink {
                    prev: 0,
                    next: reservation.old,
                },
            )
            .unwrap_or_else(|_| unreachable!("reserved orphan row"));
        if reservation.old != 0 {
            self.links
                .get_mut(&reservation.old)
                .expect("reserved old head")
                .prev = reservation.ino;
        }
        retired
    }

    fn restore_retired(&mut self, retired: mm::RetiredAdmittedMapCapacity<u32, OrphanLink>) {
        if self.links.is_empty() {
            self.links.reclaim_empty_capacity();
            drop(retired);
            return;
        }
        match self.links.restore_retired_deferred(retired) {
            Ok(displaced) => drop(displaced),
            Err(retired) => drop(retired),
        }
    }

    fn remove(&mut self, ino: u32) {
        let link = self.links.remove(&ino).expect("validated runtime orphan");
        if link.prev != 0 {
            self.links
                .get_mut(&link.prev)
                .expect("orphan predecessor")
                .next = link.next;
        }
        if link.next != 0 {
            self.links
                .get_mut(&link.next)
                .expect("orphan successor")
                .prev = link.prev;
        }
    }
}

/// Final release can happen under VFS topology, cache or descriptor locks.
/// Record only the mount identity and inode number here. The durable orphan
/// chain remains authoritative if this bounded queue or the worker is busy.
const RELEASE_CAPACITY: usize = 128;
const OVERFLOW_MOUNT_CAPACITY: usize = 16;
struct ReleasedOrphans {
    entries: [Option<(Weak<Ext2Fs>, u32)>; RELEASE_CAPACITY],
    first: usize,
    len: usize,
    overflow_mounts: [Option<Weak<Ext2Fs>>; OVERFLOW_MOUNT_CAPACITY],
    overflow_first: usize,
    overflow_len: usize,
}

static RELEASED: Mutex<ReleasedOrphans> = Mutex::new(ReleasedOrphans {
    entries: [const { None }; RELEASE_CAPACITY],
    first: 0,
    len: 0,
    overflow_mounts: [const { None }; OVERFLOW_MOUNT_CAPACITY],
    overflow_first: 0,
    overflow_len: 0,
});
static RELEASED_NONEMPTY: AtomicBool = AtomicBool::new(false);
static WORKER_QUEUED: AtomicBool = AtomicBool::new(false);

enum ReleasedWork {
    Inode(Weak<Ext2Fs>, u32),
    OverflowMount(Weak<Ext2Fs>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OrphanScan {
    Found {
        ino: u32,
        epoch: u64,
        end_of_pass: bool,
    },
    Incomplete,
    Contended,
    PassDone(u64),
}

/// Packed atomic state layout for `Ext2Fs::orphan_retry_state`:
/// - bit 0: a follow-up orphan sweep is pending.
/// - bit 1: a retryable failure occurred during the active overflow sweep
///   (preserving `PENDING` across `PassDone` without resetting the resumable
///   cursor mid-sweep or spinning the worker under persistent OOM).
/// - bits 2..63: monotonic 62-bit epoch bumped on every new retry publication.
const ORPHAN_RETRY_PENDING: u64 = 1 << 0;
const ORPHAN_RETRY_PASS_FAILED: u64 = 1 << 1;
const ORPHAN_RETRY_EPOCH_MASK: u64 = !(ORPHAN_RETRY_PENDING | ORPHAN_RETRY_PASS_FAILED);
const ORPHAN_RETRY_EPOCH_STEP: u64 = 1 << 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OrphanRetryPassOutcome {
    /// Clean pass matched `done_epoch` with no pass failures; `PENDING` cleared.
    Cleared,
    /// A retryable failure occurred during `done_epoch`; `PENDING` kept and
    /// epoch advanced for a future trigger without immediate worker re-queue.
    DeferredAfterPassFailure,
    /// A newer epoch was published concurrently; `PENDING` stays set and
    /// callers that popped an overflow registration must re-record the mount.
    NewEpochPending,
    /// `PENDING` was already cleared by another sweep.
    AlreadyCleared,
}

impl ReleasedOrphans {
    fn sync_nonempty(&self) {
        RELEASED_NONEMPTY.store(self.len != 0 || self.overflow_len != 0, Ordering::SeqCst);
    }

    fn record_overflow_mount(&mut self, fs: &Arc<Ext2Fs>) {
        self.record_overflow_mount_inner(fs, true);
    }

    fn record_overflow_mount_inner(&mut self, fs: &Arc<Ext2Fs>, sync_global: bool) {
        let probe = Arc::downgrade(fs);
        for offset in 0..self.overflow_len {
            let idx = (self.overflow_first + offset) % OVERFLOW_MOUNT_CAPACITY;
            if let Some(existing) = &self.overflow_mounts[idx] {
                if Weak::ptr_eq(existing, &probe) {
                    if sync_global {
                        self.sync_nonempty();
                    }
                    return;
                }
            }
        }
        if self.overflow_len == OVERFLOW_MOUNT_CAPACITY {
            let mut kept = 0usize;
            for offset in 0..self.overflow_len {
                let idx = (self.overflow_first + offset) % OVERFLOW_MOUNT_CAPACITY;
                if let Some(existing) = self.overflow_mounts[idx].take() {
                    if existing.strong_count() != 0 {
                        let dst = (self.overflow_first + kept) % OVERFLOW_MOUNT_CAPACITY;
                        self.overflow_mounts[dst] = Some(existing);
                        kept += 1;
                    }
                }
            }
            self.overflow_len = kept;
            if self.overflow_len == OVERFLOW_MOUNT_CAPACITY {
                if sync_global {
                    self.sync_nonempty();
                }
                return;
            }
        }
        let tail = (self.overflow_first + self.overflow_len) % OVERFLOW_MOUNT_CAPACITY;
        self.overflow_mounts[tail] = Some(probe);
        self.overflow_len += 1;
        if sync_global {
            self.sync_nonempty();
        }
    }

    fn enqueue(&mut self, fs: &Arc<Ext2Fs>, ino: u32) -> bool {
        self.enqueue_inner(fs, ino, true)
    }

    fn enqueue_inner(&mut self, fs: &Arc<Ext2Fs>, ino: u32, sync_global: bool) -> bool {
        let probe = Arc::downgrade(fs);
        // Deduplicate by weak pointer identity (never upgrade/drop Arc under lock).
        for offset in 0..self.len {
            let idx = (self.first + offset) % RELEASE_CAPACITY;
            if let Some((owner, queued_ino)) = &self.entries[idx] {
                if *queued_ino == ino && Weak::ptr_eq(owner, &probe) {
                    if sync_global {
                        self.sync_nonempty();
                    }
                    return true;
                }
            }
        }
        if self.len == RELEASE_CAPACITY {
            // Reclaim any slots owned by already-unmounted filesystems before
            // declaring the queue full.
            let mut kept = 0usize;
            for offset in 0..self.len {
                let idx = (self.first + offset) % RELEASE_CAPACITY;
                let entry = self.entries[idx].take();
                if let Some((owner, queued_ino)) = entry {
                    if owner.strong_count() != 0 {
                        let dst = (self.first + kept) % RELEASE_CAPACITY;
                        self.entries[dst] = Some((owner, queued_ino));
                        kept += 1;
                    }
                }
            }
            self.len = kept;
            if self.len == RELEASE_CAPACITY {
                // Publish retry state before exposing the overflow registration
                // so a worker popping it cannot observe `PENDING == 0` and
                // discard the mount.
                fs.mark_orphan_retry();
                self.record_overflow_mount_inner(fs, sync_global);
                return false;
            }
        }
        let tail = (self.first + self.len) % RELEASE_CAPACITY;
        self.entries[tail] = Some((probe, ino));
        self.len += 1;
        if sync_global {
            self.sync_nonempty();
        }
        true
    }

    fn pop_work(&mut self) -> Option<ReleasedWork> {
        self.pop_work_inner(true)
    }

    fn pop_work_inner(&mut self, sync_global: bool) -> Option<ReleasedWork> {
        if self.len != 0 {
            let entry = self.entries[self.first].take();
            self.first = (self.first + 1) % RELEASE_CAPACITY;
            self.len -= 1;
            if sync_global {
                self.sync_nonempty();
            }
            return entry.map(|(owner, ino)| ReleasedWork::Inode(owner, ino));
        }
        if self.overflow_len != 0 {
            let mount = self.overflow_mounts[self.overflow_first].take();
            self.overflow_first = (self.overflow_first + 1) % OVERFLOW_MOUNT_CAPACITY;
            self.overflow_len -= 1;
            if sync_global {
                self.sync_nonempty();
            }
            return mount.map(ReleasedWork::OverflowMount);
        }
        if sync_global {
            self.sync_nonempty();
        }
        None
    }
}

/// Process-context callback. Never start a kthread inside an inode destructor
/// and never issue disk I/O from the deferred progress callback itself.
pub fn dispatch_released_orphans() {
    if !RELEASED_NONEMPTY.load(Ordering::SeqCst) {
        return;
    }
    {
        let queue = RELEASED.lock();
        if queue.len == 0 && queue.overflow_len == 0 {
            queue.sync_nonempty();
            return;
        }
    }
    if WORKER_QUEUED.swap(true, Ordering::SeqCst) {
        return;
    }
    if kernel_core::workqueue::schedule_work(reap_one, 0).is_err() {
        // Leave RELEASED_NONEMPTY true and clear WORKER_QUEUED so the next
        // periodic tick or drop retries dispatch without holding any Arc here.
        WORKER_QUEUED.store(false, Ordering::SeqCst);
    }
}

fn reap_one(_: usize) {
    let work = RELEASED.lock().pop_work();
    match work {
        Some(ReleasedWork::Inode(owner, ino)) => {
            if let Some(fs) = owner.upgrade() {
                fs.reap_released_orphan(ino);
            }
        }
        Some(ReleasedWork::OverflowMount(owner)) => {
            if let Some(fs) = owner.upgrade() {
                if !fs.io_faulted.load(Ordering::Acquire) && fs.orphan_retry_pending() {
                    match fs.find_reclaimable_orphan() {
                        OrphanScan::Found {
                            ino,
                            epoch,
                            end_of_pass,
                        } => {
                            let _ = fs.reap_released_orphan_status(ino, false);
                            // Keep draining remaining links in this sweep even
                            // if one inode hit an error, as long as the mount
                            // itself is not poisoned; when this was the final
                            // chain entry, run pass completion directly so
                            // clean sweeps clear PENDING and failed sweeps
                            // defer cleanly without spinning.
                            if !fs.io_faulted.load(Ordering::Acquire) {
                                if end_of_pass {
                                    if fs.complete_orphan_retry_pass(epoch)
                                        == OrphanRetryPassOutcome::NewEpochPending
                                    {
                                        RELEASED.lock().record_overflow_mount(&fs);
                                    }
                                } else {
                                    RELEASED.lock().record_overflow_mount(&fs);
                                }
                            }
                        }
                        OrphanScan::Incomplete => {
                            RELEASED.lock().record_overflow_mount(&fs);
                        }
                        OrphanScan::Contended => {
                            // Preserve PENDING without immediately re-queueing
                            // so persistent orphan_lock contention cannot spin
                            // the worker indefinitely.
                            fs.mark_orphan_retry_pass_failed();
                        }
                        OrphanScan::PassDone(done_epoch) => {
                            if fs.complete_orphan_retry_pass(done_epoch)
                                == OrphanRetryPassOutcome::NewEpochPending
                                && !fs.io_faulted.load(Ordering::Acquire)
                            {
                                RELEASED.lock().record_overflow_mount(&fs);
                            }
                        }
                    }
                }
            }
        }
        None => {}
    }
    WORKER_QUEUED.store(false, Ordering::SeqCst);
    if RELEASED_NONEMPTY.load(Ordering::SeqCst) {
        kernel_core::scheduler_hook::request_orphan_dispatch();
    }
}

#[derive(Clone, Copy)]
enum Reap {
    Recovery,
    Sync(u32),
    Released(u32),
}

const NO_PREVIOUS: u32 = u32::MAX;
const _: () = assert!(INTENT_END <= 1024);

pub(super) const fn is_kind(kind: u8) -> bool {
    matches!(
        kind,
        UNLINK
            | INODE_FREE
            | ORPHAN_ALLOC
            | PUBLISH
            | UNLINK_FREE
            | RENAME_OVERWRITE
            | HARD_LINK
            | RENAME_DIR
    )
}

/// Replay checks the original target against the pre-image. Only the
/// mount-time proof may certify all targets in the final namespace.
enum LinkScan<'a> {
    Replay { target: u32, expected: u16 },
    Mount(&'a mut MountLinkTally),
}

#[derive(Clone, Copy)]
struct RenameOverwriteExtra {
    src_ino: u32,
    dest_dir_block: u32,
    dest_dir_off: u32,
    old_dest_ft: u8,
    new_dest_ft: u8,
    /// `0` for same-directory overwrite; non-zero (`!= parent_ino`) for
    /// a cross-directory overwrite. Only directory moves edit `..`.
    new_parent_ino: u32,
    dotdot_block: u32,
    dotdot_off: u32,
    old_new_parent_mtime: u32,
    old_new_parent_ctime: u32,
}

#[derive(Clone, Copy)]
struct RenameDirExtra {
    new_parent_ino: u32,
    dest_dir_block: u32,
    dest_dir_off: u32,
    dest_rec_len: u16,
    dest_prev_off: u32,
    dest_prev_len: u16,
    dest_file_type: u8,
    dotdot_block: u32,
    dotdot_off: u32,
}

fn encode_rename_overwrite_tail(ro: RenameOverwriteExtra) -> [u8; 128] {
    let mut tail = [0u8; 128];
    tail[0..4].copy_from_slice(&ro.src_ino.to_le_bytes());
    tail[4..8].copy_from_slice(&ro.dest_dir_block.to_le_bytes());
    tail[8..12].copy_from_slice(&ro.dest_dir_off.to_le_bytes());
    tail[12] = ro.old_dest_ft;
    tail[13] = ro.new_dest_ft;
    tail[14..18].copy_from_slice(&ro.new_parent_ino.to_le_bytes());
    tail[18..22].copy_from_slice(&ro.dotdot_block.to_le_bytes());
    tail[22..26].copy_from_slice(&ro.dotdot_off.to_le_bytes());
    tail[26..30].copy_from_slice(&ro.old_new_parent_mtime.to_le_bytes());
    tail[30..34].copy_from_slice(&ro.old_new_parent_ctime.to_le_bytes());
    tail
}

fn decode_rename_overwrite(extra: &NamespaceExtra) -> Result<RenameOverwriteExtra, FsError> {
    if extra.old_tail[RENAME_OVERWRITE_EXTRA_LEN..]
        .iter()
        .any(|&b| b != 0)
    {
        return Err(FsError::Invalid);
    }
    let ro = RenameOverwriteExtra {
        src_ino: u32::from_le_bytes(
            extra.old_tail[0..4]
                .try_into()
                .map_err(|_| FsError::Invalid)?,
        ),
        dest_dir_block: u32::from_le_bytes(
            extra.old_tail[4..8]
                .try_into()
                .map_err(|_| FsError::Invalid)?,
        ),
        dest_dir_off: u32::from_le_bytes(
            extra.old_tail[8..12]
                .try_into()
                .map_err(|_| FsError::Invalid)?,
        ),
        old_dest_ft: extra.old_tail[12],
        new_dest_ft: extra.old_tail[13],
        new_parent_ino: u32::from_le_bytes(
            extra.old_tail[14..18]
                .try_into()
                .map_err(|_| FsError::Invalid)?,
        ),
        dotdot_block: u32::from_le_bytes(
            extra.old_tail[18..22]
                .try_into()
                .map_err(|_| FsError::Invalid)?,
        ),
        dotdot_off: u32::from_le_bytes(
            extra.old_tail[22..26]
                .try_into()
                .map_err(|_| FsError::Invalid)?,
        ),
        old_new_parent_mtime: u32::from_le_bytes(
            extra.old_tail[26..30]
                .try_into()
                .map_err(|_| FsError::Invalid)?,
        ),
        old_new_parent_ctime: u32::from_le_bytes(
            extra.old_tail[30..34]
                .try_into()
                .map_err(|_| FsError::Invalid)?,
        ),
    };
    if ro.new_parent_ino == 0
        && (ro.dotdot_block != 0
            || ro.dotdot_off != 0
            || ro.old_new_parent_mtime != 0
            || ro.old_new_parent_ctime != 0)
    {
        return Err(FsError::Invalid);
    }
    Ok(ro)
}

fn encode_rename_dir_tail(rd: RenameDirExtra) -> [u8; 128] {
    let mut tail = [0u8; 128];
    tail[0..4].copy_from_slice(&rd.new_parent_ino.to_le_bytes());
    tail[4..8].copy_from_slice(&rd.dest_dir_block.to_le_bytes());
    tail[8..12].copy_from_slice(&rd.dest_dir_off.to_le_bytes());
    tail[12..14].copy_from_slice(&rd.dest_rec_len.to_le_bytes());
    tail[14..18].copy_from_slice(&rd.dest_prev_off.to_le_bytes());
    tail[18..20].copy_from_slice(&rd.dest_prev_len.to_le_bytes());
    tail[20] = rd.dest_file_type;
    tail[21..25].copy_from_slice(&rd.dotdot_block.to_le_bytes());
    tail[25..29].copy_from_slice(&rd.dotdot_off.to_le_bytes());
    tail
}

fn decode_rename_dir(extra: &NamespaceExtra) -> Result<RenameDirExtra, FsError> {
    if extra.old_tail[RENAME_DIR_EXTRA_LEN..]
        .iter()
        .any(|&b| b != 0)
    {
        return Err(FsError::Invalid);
    }
    Ok(RenameDirExtra {
        new_parent_ino: u32::from_le_bytes(
            extra.old_tail[0..4]
                .try_into()
                .map_err(|_| FsError::Invalid)?,
        ),
        dest_dir_block: u32::from_le_bytes(
            extra.old_tail[4..8]
                .try_into()
                .map_err(|_| FsError::Invalid)?,
        ),
        dest_dir_off: u32::from_le_bytes(
            extra.old_tail[8..12]
                .try_into()
                .map_err(|_| FsError::Invalid)?,
        ),
        dest_rec_len: u16::from_le_bytes(
            extra.old_tail[12..14]
                .try_into()
                .map_err(|_| FsError::Invalid)?,
        ),
        dest_prev_off: u32::from_le_bytes(
            extra.old_tail[14..18]
                .try_into()
                .map_err(|_| FsError::Invalid)?,
        ),
        dest_prev_len: u16::from_le_bytes(
            extra.old_tail[18..20]
                .try_into()
                .map_err(|_| FsError::Invalid)?,
        ),
        dest_file_type: extra.old_tail[20],
        dotdot_block: u32::from_le_bytes(
            extra.old_tail[21..25]
                .try_into()
                .map_err(|_| FsError::Invalid)?,
        ),
        dotdot_off: u32::from_le_bytes(
            extra.old_tail[25..29]
                .try_into()
                .map_err(|_| FsError::Invalid)?,
        ),
    })
}

pub(super) fn is_extra_dir_home(intent: &JournalCommitIntent, home: u32) -> bool {
    if home == 0 {
        return false;
    }
    match intent.kind {
        RENAME_OVERWRITE => {
            let dest = intent.namespace.old_tail[4..8]
                .try_into()
                .ok()
                .map(u32::from_le_bytes);
            let dotdot = intent.namespace.old_tail[18..22]
                .try_into()
                .ok()
                .map(u32::from_le_bytes);
            dest == Some(home) || dotdot == Some(home)
        }
        RENAME_DIR => {
            let dest = intent.namespace.old_tail[4..8]
                .try_into()
                .ok()
                .map(u32::from_le_bytes);
            let dotdot = intent.namespace.old_tail[21..25]
                .try_into()
                .ok()
                .map(u32::from_le_bytes);
            dest == Some(home) || dotdot == Some(home)
        }
        _ => false,
    }
}

#[derive(Clone, Copy)]
pub(super) struct NamespaceExtra {
    pub old_child: Ext2InodeRaw,
    pub old_head: u32,
    pub predecessor: u32,
    pub previous_offset: u32,
    pub previous_length: u16,
    pub file_type: u8,
    pub old_tail: [u8; 128],
}

impl Default for NamespaceExtra {
    fn default() -> Self {
        Self {
            old_child: Ext2InodeRaw::default(),
            old_head: 0,
            predecessor: 0,
            previous_offset: 0,
            previous_length: 0,
            file_type: 0,
            old_tail: [0; 128],
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct NamespacePlan {
    pub intent: JournalCommitIntent,
    new_child: Ext2InodeRaw,
    new_parent: Ext2InodeRaw,
    old_group_free: u16,
    old_used_dirs: u16,
    old_super_free: u32,
    homes: [u32; JOURNAL_MAX_METADATA_BLOCKS],
    rename_new_name_len: u8,
    rename_new_name: [u8; 255],
}

pub(super) fn inode_from(bytes: &[u8], offset: usize) -> Result<Ext2InodeRaw, FsError> {
    let end = offset
        .checked_add(size_of::<Ext2InodeRaw>())
        .ok_or(FsError::Invalid)?;
    let bytes = bytes.get(offset..end).ok_or(FsError::Invalid)?;
    // SAFETY: the checked slice contains exactly the integer-only on-disk inode;
    // read_unaligned does not require Vec<u8> to have the inode's alignment.
    Ok(unsafe { core::ptr::read_unaligned(bytes.as_ptr().cast::<Ext2InodeRaw>()) })
}

fn change(
    bytes: &mut [u8],
    offset: usize,
    before: &[u8],
    after: &[u8],
    forward: bool,
) -> Result<(), FsError> {
    if before.len() != after.len() {
        return Err(FsError::Invalid);
    }
    let end = offset.checked_add(before.len()).ok_or(FsError::Invalid)?;
    let slot = bytes.get_mut(offset..end).ok_or(FsError::Invalid)?;
    let (expected, replacement) = if forward {
        (before, after)
    } else {
        (after, before)
    };
    if slot != expected {
        return Err(FsError::Invalid);
    }
    slot.copy_from_slice(replacement);
    Ok(())
}

pub(super) fn decode_extra(bytes: &[u8]) -> Result<NamespaceExtra, FsError> {
    if bytes.len() < INTENT_END || bytes[INTENT_END..].iter().any(|b| *b != 0) {
        return Err(FsError::Invalid);
    }
    Ok(NamespaceExtra {
        old_child: inode_from(bytes, CHILD_OFFSET)?,
        old_head: read_be_u32(bytes, HEAD_OFFSET)?,
        predecessor: read_be_u32(bytes, PREDECESSOR_OFFSET)?,
        previous_offset: read_be_u32(bytes, PREVIOUS_OFFSET)?,
        previous_length: read_be_u16(bytes, PREVIOUS_LENGTH_OFFSET)?,
        file_type: bytes[TYPE_OFFSET],
        old_tail: bytes[TAIL_OFFSET..INTENT_END]
            .try_into()
            .map_err(|_| FsError::Invalid)?,
    })
}

pub(super) fn encode_extra(bytes: &mut [u8], intent: &JournalCommitIntent) -> Result<(), FsError> {
    if bytes.len() < INTENT_END {
        return Err(FsError::Invalid);
    }
    let extra = intent.namespace;
    bytes[CHILD_OFFSET..HEAD_OFFSET].copy_from_slice(Ext2Fs::inode_bytes(&extra.old_child));
    write_be_u32(bytes, HEAD_OFFSET, extra.old_head)?;
    write_be_u32(bytes, PREDECESSOR_OFFSET, extra.predecessor)?;
    write_be_u32(bytes, PREVIOUS_OFFSET, extra.previous_offset)?;
    write_be_u16(bytes, PREVIOUS_LENGTH_OFFSET, extra.previous_length)?;
    bytes[TYPE_OFFSET] = extra.file_type;
    bytes[TAIL_OFFSET..INTENT_END].copy_from_slice(&extra.old_tail);
    bytes[INTENT_END..].fill(0);
    Ok(())
}

impl NamespacePlan {
    fn new(intent: JournalCommitIntent, new_child: Ext2InodeRaw, new_parent: Ext2InodeRaw) -> Self {
        Self {
            intent,
            new_child,
            new_parent,
            old_group_free: 0,
            old_used_dirs: 0,
            old_super_free: 0,
            homes: [0; JOURNAL_MAX_METADATA_BLOCKS],
            rename_new_name_len: 0,
            rename_new_name: [0; 255],
        }
    }

    fn new_rename_dir(
        intent: JournalCommitIntent,
        new_child: Ext2InodeRaw,
        new_parent: Ext2InodeRaw,
        new_name: &str,
    ) -> Self {
        let mut buf = [0u8; 255];
        buf[..new_name.len()].copy_from_slice(new_name.as_bytes());
        Self {
            intent,
            new_child,
            new_parent,
            old_group_free: 0,
            old_used_dirs: 0,
            old_super_free: 0,
            homes: [0; JOURNAL_MAX_METADATA_BLOCKS],
            rename_new_name_len: new_name.len() as u8,
            rename_new_name: buf,
        }
    }

    fn inode_delta(&self) -> i32 {
        match self.intent.kind {
            INODE_FREE | UNLINK_FREE => 1,
            ORPHAN_ALLOC => -1,
            _ => 0,
        }
    }

    fn directory_delta(&self) -> i32 {
        let raw = if self.intent.kind == ORPHAN_ALLOC {
            self.new_child
        } else {
            self.intent.namespace.old_child
        };
        if raw.mode & EXT2_S_IFMT == EXT2_S_IFDIR {
            -self.inode_delta()
        } else {
            0
        }
    }

    fn new_head(&self) -> u32 {
        let extra = self.intent.namespace;
        match self.intent.kind {
            ORPHAN_ALLOC => self.intent.new_ino,
            UNLINK | RENAME_OVERWRITE if self.new_child.links_count == 0 => self.intent.new_ino,
            INODE_FREE | PUBLISH if extra.predecessor == 0 => extra.old_child.dtime,
            _ => extra.old_head,
        }
    }

    fn calculate_homes(&mut self, fs: &Ext2Fs) -> Result<(), FsError> {
        let mut count = 0usize;
        let mut add = |home: u32| -> Result<(), FsError> {
            if self.homes[..count].contains(&home) {
                return Ok(());
            }
            *self.homes.get_mut(count).ok_or(FsError::NotSupported)? = home;
            count += 1;
            Ok(())
        };
        let i = &self.intent;
        if matches!(i.kind, INODE_FREE | ORPHAN_ALLOC | UNLINK_FREE) {
            let group = fs.inode_group_index(i.new_ino).ok_or(FsError::Invalid)?.0;
            add(fs
                .group_descs
                .read()
                .get(group)
                .ok_or(FsError::Invalid)?
                .inode_bitmap)?;
            add(fs.group_desc_write_target(group)?.block)?;
        }
        add(fs.superblock_home_target().0)?;
        if i.kind == RENAME_DIR {
            let rd = decode_rename_dir(&i.namespace)?;
            add(fs.inode_write_target(i.parent_ino)?.block)?;
            if rd.new_parent_ino != i.parent_ino {
                add(fs.inode_write_target(rd.new_parent_ino)?.block)?;
            }
            add(i.physical)?;
            add(rd.dest_dir_block)?;
            if rd.dotdot_block != 0 {
                add(rd.dotdot_block)?;
            }
        } else {
            add(fs.inode_write_target(i.new_ino)?.block)?;
            if i.parent_ino != 0 {
                add(fs.inode_write_target(i.parent_ino)?.block)?;
            }
            if i.physical != 0 {
                add(i.physical)?;
            }
            if i.kind == RENAME_OVERWRITE {
                let ro = decode_rename_overwrite(&i.namespace)?;
                if ro.new_parent_ino != 0 {
                    add(fs.inode_write_target(ro.new_parent_ino)?.block)?;
                }
                if ro.dest_dir_block != 0 {
                    add(ro.dest_dir_block)?;
                }
                if ro.dotdot_block != 0 {
                    add(ro.dotdot_block)?;
                }
            }
            if i.namespace.predecessor != 0 {
                add(fs.inode_write_target(i.namespace.predecessor)?.block)?;
            }
        }
        self.intent.metadata_count = u8::try_from(count).map_err(|_| FsError::Invalid)?;
        Ok(())
    }

    pub(super) fn home(&self, index: usize) -> Result<u32, FsError> {
        if index >= usize::from(self.intent.metadata_count) {
            return Err(FsError::Invalid);
        }
        self.homes.get(index).copied().ok_or(FsError::Invalid)
    }

    fn validate(&self, fs: &Ext2Fs) -> Result<(), FsError> {
        let i = &self.intent;
        let x = &i.namespace;
        let sb = fs.superblock.read();
        let has_resize = sb.feature_compat & EXT2_FEATURE_COMPAT_RESIZE_INODE != 0;
        if !is_kind(i.kind)
            || i.file_block != u32::MAX
            || i.new_ino < sb.first_ino
            || i.new_ino > sb.inodes_count
            || i.new_ino == sb.journal_inum
            || (has_resize && i.new_ino == 7)
            || i.new_ino == i.parent_ino
            || i.parent_ino > sb.inodes_count
            || i.parent_ino == sb.journal_inum
            || (has_resize && i.parent_ino == 7)
            || x.old_head > sb.inodes_count
            || x.predecessor == i.new_ino
            || x.predecessor > sb.inodes_count
            || i.inode_number
                != if i.parent_ino == 0 {
                    i.new_ino
                } else {
                    i.parent_ino
                }
            || i.rename_old_name[usize::from(i.rename_old_name_len)..]
                .iter()
                .any(|b| *b != 0)
        {
            return Err(FsError::Invalid);
        }
        drop(sb);
        let tail_len = fs.namespace_tail_len()?;
        let zero = Ext2InodeRaw::default();
        if i.kind == RENAME_DIR {
            let rd = decode_rename_dir(x)?;
            let same_dir = rd.new_parent_ino == i.parent_ino;
            let sb = fs.superblock.read();
            let has_resize = sb.feature_compat & EXT2_FEATURE_COMPAT_RESIZE_INODE != 0;
            if i.parent_ino == 0
                || i.physical == 0
                || x.predecessor != 0
                || i.rename_old_name_len == 0
                || rd.new_parent_ino == 0
                || rd.new_parent_ino > sb.inodes_count
                || rd.new_parent_ino == sb.journal_inum
                || (has_resize && rd.new_parent_ino == 7)
                || rd.new_parent_ino == i.new_ino
                || rd.dest_dir_block == 0
            {
                return Err(FsError::Invalid);
            }
            drop(sb);
            if fs.is_structural_metadata_block(i.physical)?
                || fs.is_structural_metadata_block(rd.dest_dir_block)?
            {
                return Err(FsError::Invalid);
            }
            let old_name = &i.rename_old_name[..usize::from(i.rename_old_name_len)];
            if old_name == b"."
                || old_name == b".."
                || old_name.iter().any(|b| *b == 0 || *b == b'/')
            {
                return Err(FsError::Invalid);
            }
            let expected_dir_ft = fs.disk_dirent_type(EXT2_FT_DIR);
            if rd.dest_file_type != expected_dir_ft
                || (x.file_type != expected_dir_ft && x.file_type != 0)
            {
                return Err(FsError::Invalid);
            }
            fs.check_directory_shape(&i.old_inode)?;
            if i.old_inode.flags
                & (EXT2_IMMUTABLE_FL
                    | EXT2_APPEND_FL
                    | EXT2_INDEX_FL
                    | EXT2_UNSUPPORTED_WRITE_LAYOUT_FL)
                != 0
                || i.old_inode.links_count < if same_dir { 2 } else { 3 }
            {
                return Err(FsError::Invalid);
            }
            let mut expected_old_parent = i.old_inode;
            if !same_dir {
                expected_old_parent.links_count = expected_old_parent
                    .links_count
                    .checked_sub(1)
                    .ok_or(FsError::Invalid)?;
            }
            expected_old_parent.mtime = self.new_parent.mtime;
            expected_old_parent.ctime = expected_old_parent.mtime;
            if Ext2Fs::inode_bytes(&expected_old_parent) != Ext2Fs::inode_bytes(&self.new_parent) {
                return Err(FsError::Invalid);
            }
            if same_dir {
                if rd.dotdot_block != 0
                    || rd.dotdot_off != 0
                    || Ext2Fs::inode_bytes(&x.old_child) != Ext2Fs::inode_bytes(&zero)
                    || Ext2Fs::inode_bytes(&self.new_child) != Ext2Fs::inode_bytes(&zero)
                {
                    return Err(FsError::Invalid);
                }
            } else {
                if rd.dotdot_block == 0
                    || rd.dotdot_block == i.physical
                    || rd.dotdot_block == rd.dest_dir_block
                    || rd.dotdot_off % 4 != 0
                    || (rd.dotdot_off as usize)
                        .checked_add(12)
                        .is_none_or(|e| e > fs.block_size as usize)
                    || fs.is_structural_metadata_block(rd.dotdot_block)?
                {
                    return Err(FsError::Invalid);
                }
                fs.check_directory_shape(&x.old_child)?;
                if x.old_child.flags
                    & (EXT2_IMMUTABLE_FL | EXT2_INDEX_FL | EXT2_UNSUPPORTED_WRITE_LAYOUT_FL)
                    != 0
                    || x.old_child.links_count < 2
                    || x.old_child.links_count >= 32000
                {
                    return Err(FsError::Invalid);
                }
                let mut expected_new_parent = x.old_child;
                expected_new_parent.links_count = expected_new_parent
                    .links_count
                    .checked_add(1)
                    .ok_or(FsError::NoSpace)?;
                expected_new_parent.mtime = self.new_parent.mtime;
                expected_new_parent.ctime = expected_new_parent.mtime;
                if Ext2Fs::inode_bytes(&expected_new_parent) != Ext2Fs::inode_bytes(&self.new_child)
                {
                    return Err(FsError::Invalid);
                }
            }
            // Validate source removal slot geometry.
            let off = i.rename_dir_off as usize;
            let len = usize::from(i.rename_rec_len);
            if off % 4 != 0
                || len % 4 != 0
                || len < 8 + old_name.len()
                || off
                    .checked_add(len)
                    .is_none_or(|end| end > fs.block_size as usize)
            {
                return Err(FsError::Invalid);
            }
            if x.previous_offset == NO_PREVIOUS {
                if x.previous_length != 0 {
                    return Err(FsError::Invalid);
                }
            } else {
                let previous = x.previous_offset as usize;
                let previous_len = usize::from(x.previous_length);
                if previous % 4 != 0
                    || previous_len < 8
                    || previous_len % 4 != 0
                    || previous >= off
                    || previous.checked_add(previous_len) != Some(off)
                {
                    return Err(FsError::Invalid);
                }
            }
            // Validate destination insertion slot geometry.
            let d_off = rd.dest_dir_off as usize;
            let d_len = usize::from(rd.dest_rec_len);
            if d_off % 4 != 0
                || d_len % 4 != 0
                || d_len < 12
                || d_off
                    .checked_add(d_len)
                    .is_none_or(|end| end > fs.block_size as usize)
            {
                return Err(FsError::Invalid);
            }
            if rd.dest_prev_off == NO_PREVIOUS {
                if rd.dest_prev_len != 0 {
                    return Err(FsError::Invalid);
                }
            } else {
                let d_prev = rd.dest_prev_off as usize;
                let d_prev_len = usize::from(rd.dest_prev_len);
                if d_prev % 4 != 0
                    || d_prev_len < 8
                    || d_prev_len % 4 != 0
                    || d_prev >= d_off
                    || d_prev.checked_add(d_prev_len) != d_off.checked_add(d_len)
                {
                    return Err(FsError::Invalid);
                }
            }
            if rd.dest_dir_block == i.physical {
                if !same_dir
                    || rd.dest_dir_off == i.rename_dir_off
                    || rd.dest_dir_off == x.previous_offset
                    || rd.dest_prev_off == i.rename_dir_off
                    || (rd.dest_prev_off != NO_PREVIOUS && rd.dest_prev_off == x.previous_offset)
                {
                    return Err(FsError::Invalid);
                }
            }
            if self.rename_new_name_len > 0 {
                let new_name = &self.rename_new_name[..usize::from(self.rename_new_name_len)];
                if d_len < 8 + new_name.len()
                    || new_name == b"."
                    || new_name == b".."
                    || new_name.iter().any(|b| *b == 0 || *b == b'/')
                    || (same_dir && new_name == old_name)
                {
                    return Err(FsError::Invalid);
                }
            }
            return Ok(());
        }
        if i.kind == RENAME_OVERWRITE {
            let ro = decode_rename_overwrite(x)?;
            let sb = fs.superblock.read();
            let has_resize = sb.feature_compat & EXT2_FEATURE_COMPAT_RESIZE_INODE != 0;
            if ro.src_ino < sb.first_ino
                || ro.src_ino > sb.inodes_count
                || ro.src_ino == sb.journal_inum
                || (has_resize && ro.src_ino == 7)
                || ro.src_ino == i.new_ino
                || ro.src_ino == i.parent_ino
                || ro.dest_dir_block == 0
                || ro.dest_dir_off % 4 != 0
                || (ro.dest_dir_off as usize)
                    .checked_add(8)
                    .is_none_or(|e| e > fs.block_size as usize)
                || (ro.dest_dir_block == i.physical && ro.dest_dir_off == i.rename_dir_off)
            {
                return Err(FsError::Invalid);
            }
            let dest_is_dir = (x.old_child.mode & EXT2_S_IFMT) == EXT2_S_IFDIR;
            if ro.new_parent_ino != 0 {
                if ro.new_parent_ino > sb.inodes_count
                    || ro.new_parent_ino == sb.journal_inum
                    || (has_resize && ro.new_parent_ino == 7)
                    || ro.new_parent_ino == i.parent_ino
                    || ro.new_parent_ino == ro.src_ino
                    || ro.new_parent_ino == i.new_ino
                    || ro.dest_dir_block == i.physical
                {
                    return Err(FsError::Invalid);
                }
                if dest_is_dir {
                    if ro.dotdot_block == 0
                        || ro.dotdot_block == i.physical
                        || ro.dotdot_block == ro.dest_dir_block
                        || ro.dotdot_off % 4 != 0
                        || (ro.dotdot_off as usize)
                            .checked_add(12)
                            .is_none_or(|e| e > fs.block_size as usize)
                    {
                        return Err(FsError::Invalid);
                    }
                } else if ro.dotdot_block != 0 || ro.dotdot_off != 0 {
                    return Err(FsError::Invalid);
                }
            }
            drop(sb);
            if fs.is_structural_metadata_block(ro.dest_dir_block)?
                || (ro.dotdot_block != 0 && fs.is_structural_metadata_block(ro.dotdot_block)?)
            {
                return Err(FsError::Invalid);
            }
            let expected_dest_ft = fs.disk_dirent_type(match x.old_child.mode & EXT2_S_IFMT {
                EXT2_S_IFREG => EXT2_FT_REG_FILE,
                EXT2_S_IFLNK => EXT2_FT_SYMLINK,
                EXT2_S_IFSOCK => EXT2_FT_SOCK,
                EXT2_S_IFDIR => EXT2_FT_DIR,
                _ => return Err(FsError::Invalid),
            });
            let valid_src_ft = if dest_is_dir {
                ro.new_dest_ft == fs.disk_dirent_type(EXT2_FT_DIR)
            } else {
                ro.new_dest_ft == fs.disk_dirent_type(EXT2_FT_REG_FILE)
                    || ro.new_dest_ft == fs.disk_dirent_type(EXT2_FT_SYMLINK)
                    || ro.new_dest_ft == fs.disk_dirent_type(EXT2_FT_SOCK)
            };
            if !valid_src_ft || (ro.old_dest_ft != expected_dest_ft && ro.old_dest_ft != 0) {
                return Err(FsError::Invalid);
            }
        } else if x.old_tail[tail_len..].iter().any(|b| *b != 0)
            || (!matches!(i.kind, ORPHAN_ALLOC | INODE_FREE | UNLINK_FREE)
                && x.old_tail.iter().any(|b| *b != 0))
        {
            return Err(FsError::Invalid);
        }
        if matches!(i.kind, ORPHAN_ALLOC | INODE_FREE) {
            if i.parent_ino != 0
                || i.physical != 0
                || i.rename_dir_off != 0
                || i.rename_rec_len != 0
                || i.rename_old_name_len != 0
                || x.previous_offset != 0
                || x.previous_length != 0
                || x.file_type != 0
                || Ext2Fs::inode_bytes(&i.old_inode) != Ext2Fs::inode_bytes(&zero)
            {
                return Err(FsError::Invalid);
            }
            if i.kind == ORPHAN_ALLOC {
                if x.predecessor != 0 {
                    return Err(FsError::Invalid);
                }
                fs.check_reclaim_layout(&self.new_child)?;
                let n = &self.new_child;
                let mut expected = zero;
                expected.mode = n.mode;
                let (uid, gid) = n.owner_ids(fs.superblock.read().creator_os);
                expected.set_owner_ids(fs.superblock.read().creator_os, uid, gid)?;
                expected.dtime = x.old_head;
                expected.atime = n.atime;
                expected.mtime = n.atime;
                expected.ctime = n.atime;
                if n.mode & EXT2_S_IFMT == EXT2_S_IFLNK {
                    if n.size_lo as usize >= size_of_val(&n.block) {
                        return Err(FsError::Invalid);
                    }
                    expected.size_lo = n.size_lo;
                    expected.block = n.block;
                    let data = inline_bytes(n);
                    if data[..n.size_lo as usize].contains(&0)
                        || data[n.size_lo as usize..].iter().any(|b| *b != 0)
                    {
                        return Err(FsError::Invalid);
                    }
                } else if (n.flags & EXT4_EXTENTS_FL) != 0
                    && n.mode & EXT2_S_IFMT == EXT2_S_IFREG
                    && fs.superblock.read().has_extents()
                {
                    expected.flags = EXT4_EXTENTS_FL;
                    expected.block = extents::empty_root_block_words();
                }
                if Ext2Fs::inode_bytes(&expected) != Ext2Fs::inode_bytes(n) {
                    return Err(FsError::Invalid);
                }
            } else {
                fs.check_reclaim_layout(&x.old_child)?;
                let inline = is_inline(&x.old_child);
                if x.old_child.links_count != 0
                    || x.old_child.blocks_lo != 0
                    || (!inline
                        && (x.old_child.size_lo != 0
                            || !extents::is_empty_extent_root(&x.old_child)))
                    || (x.predecessor == 0 && x.old_head != i.new_ino)
                    || Ext2Fs::inode_bytes(&self.new_child) != Ext2Fs::inode_bytes(&zero)
                {
                    return Err(FsError::Invalid);
                }
            }
            return Ok(());
        }
        let removing = matches!(i.kind, UNLINK | UNLINK_FREE | RENAME_OVERWRITE);
        fs.check_reclaim_layout(&x.old_child)?;
        if i.parent_ino == 0
            || i.physical == 0
            || x.predecessor != 0
            || fs.check_directory_shape(&i.old_inode).is_err()
            || i.old_inode.flags
                & (EXT2_IMMUTABLE_FL
                    | EXT2_INDEX_FL
                    | EXT2_UNSUPPORTED_WRITE_LAYOUT_FL
                    | if removing { EXT2_APPEND_FL } else { 0 })
                != 0
            || x.old_child.flags & (EXT2_IMMUTABLE_FL | EXT2_APPEND_FL) != 0
            || fs.is_structural_metadata_block(i.physical)?
            || i.rename_old_name_len == 0
        {
            return Err(FsError::Invalid);
        }
        let name = &i.rename_old_name[..usize::from(i.rename_old_name_len)];
        if name == b"." || name == b".." || name.iter().any(|b| *b == 0 || *b == b'/') {
            return Err(FsError::Invalid);
        }
        let dir = x.old_child.mode & EXT2_S_IFMT == EXT2_S_IFDIR;
        let expected_type = fs.disk_dirent_type(match x.old_child.mode & EXT2_S_IFMT {
            EXT2_S_IFREG => EXT2_FT_REG_FILE,
            EXT2_S_IFDIR => EXT2_FT_DIR,
            EXT2_S_IFLNK => EXT2_FT_SYMLINK,
            EXT2_S_IFSOCK => EXT2_FT_SOCK,
            _ => return Err(FsError::Invalid),
        });
        if i.kind == RENAME_OVERWRITE {
            let ro = decode_rename_overwrite(x)?;
            if x.file_type != ro.new_dest_ft && x.file_type != 0 {
                return Err(FsError::Invalid);
            }
        } else if x.file_type != expected_type && !(removing && x.file_type == 0) {
            return Err(FsError::Invalid);
        }
        let mut child = x.old_child;
        let mut parent = i.old_inode;
        if i.kind == UNLINK_FREE {
            let inline = is_inline(&child);
            if dir
                || child.links_count != 1
                || child.dtime != 0
                || child.blocks_lo != 0
                || (!inline
                    && (child.size_lo != 0
                        || child.size_high_or_dir_acl != 0
                        || !extents::is_empty_extent_root(&child)))
                || Ext2Fs::inode_bytes(&self.new_child) != Ext2Fs::inode_bytes(&zero)
            {
                return Err(FsError::Invalid);
            }
            parent.mtime = self.new_parent.mtime;
            parent.ctime = parent.mtime;
            if Ext2Fs::inode_bytes(&parent) != Ext2Fs::inode_bytes(&self.new_parent) {
                return Err(FsError::Invalid);
            }
        } else {
            if matches!(i.kind, UNLINK | RENAME_OVERWRITE) {
                if (i.kind == RENAME_OVERWRITE
                    && !matches!(
                        x.old_child.mode & EXT2_S_IFMT,
                        EXT2_S_IFREG | EXT2_S_IFLNK | EXT2_S_IFSOCK | EXT2_S_IFDIR
                    ))
                    || child.links_count == 0
                    || child.dtime != 0
                    || (dir && child.links_count != 2)
                {
                    return Err(FsError::Invalid);
                }
                child.links_count = if dir { 0 } else { child.links_count - 1 };
                child.dtime = if child.links_count == 0 {
                    x.old_head
                } else {
                    0
                };
                if dir {
                    parent.links_count =
                        parent.links_count.checked_sub(1).ok_or(FsError::Invalid)?;
                }
            } else if i.kind == HARD_LINK {
                if dir || child.links_count == 0 || child.links_count >= 32000 || child.dtime != 0 {
                    return Err(FsError::Invalid);
                }
                child.links_count += 1;
            } else {
                if child.links_count != 0 || x.old_head != i.new_ino {
                    return Err(FsError::Invalid);
                }
                child.links_count = if dir { 2 } else { 1 };
                child.dtime = 0;
                if dir {
                    if child.size_lo != fs.block_size
                        || child.blocks_lo != fs.block_size / 512
                        || child.block[0] == 0
                        || child.block[1..].iter().any(|b| *b != 0)
                    {
                        return Err(FsError::Invalid);
                    }
                    parent.links_count =
                        parent.links_count.checked_add(1).ok_or(FsError::NoSpace)?;
                }
            }
            child.ctime = self.new_child.ctime;
            parent.mtime = self.new_parent.mtime;
            parent.ctime = parent.mtime;
            if child.ctime != parent.ctime
                || Ext2Fs::inode_bytes(&child) != Ext2Fs::inode_bytes(&self.new_child)
                || Ext2Fs::inode_bytes(&parent) != Ext2Fs::inode_bytes(&self.new_parent)
            {
                return Err(FsError::Invalid);
            }
        }
        let off = i.rename_dir_off as usize;
        let len = usize::from(i.rename_rec_len);
        if off % 4 != 0
            || len % 4 != 0
            || len < 8 + name.len()
            || off
                .checked_add(len)
                .is_none_or(|end| end > fs.block_size as usize)
        {
            return Err(FsError::Invalid);
        }
        if x.previous_offset == NO_PREVIOUS {
            if x.previous_length != 0 {
                return Err(FsError::Invalid);
            }
        } else {
            let previous = x.previous_offset as usize;
            let previous_len = usize::from(x.previous_length);
            if previous % 4 != 0
                || previous_len < 8
                || previous_len % 4 != 0
                || previous >= off
                || (removing && previous.checked_add(previous_len) != Some(off))
                || (matches!(i.kind, PUBLISH | HARD_LINK)
                    && previous.checked_add(previous_len) != off.checked_add(len))
            {
                return Err(FsError::Invalid);
            }
        }
        Ok(())
    }

    fn rewrite(
        &self,
        fs: &Ext2Fs,
        home: u32,
        bytes: &mut [u8],
        forward: bool,
    ) -> Result<(), FsError> {
        let i = &self.intent;
        let x = i.namespace;
        let removing = matches!(i.kind, UNLINK | UNLINK_FREE | RENAME_OVERWRITE | RENAME_DIR);
        let ro_dest = if i.kind == RENAME_OVERWRITE {
            Some(decode_rename_overwrite(&x)?)
        } else {
            None
        };
        let rd_extra = if i.kind == RENAME_DIR {
            Some(decode_rename_dir(&x)?)
        } else {
            None
        };
        let directory_home =
            (removing || matches!(i.kind, PUBLISH | HARD_LINK)) && home == i.physical;
        let dest_dir_home = ro_dest.is_some_and(|ro| home == ro.dest_dir_block);
        let ro_dotdot_home =
            ro_dest.is_some_and(|ro| ro.dotdot_block != 0 && home == ro.dotdot_block);
        let rd_dest_home = rd_extra.is_some_and(|rd| home == rd.dest_dir_block);
        let rd_dotdot_home =
            rd_extra.is_some_and(|rd| rd.dotdot_block != 0 && home == rd.dotdot_block);
        if directory_home {
            validate_dir_edit(self, bytes, !forward)?;
        }
        if let Some(ro) = ro_dest {
            if dest_dir_home {
                validate_rename_overwrite_dest(self, ro, bytes, !forward)?;
            }
            if ro_dotdot_home {
                validate_dotdot_entry(
                    bytes,
                    ro.dotdot_off,
                    if !forward {
                        ro.new_parent_ino
                    } else {
                        i.parent_ino
                    },
                )?;
            }
        }
        if let Some(rd) = rd_extra {
            if rd_dest_home {
                validate_rename_dir_dest(self, rd, bytes, !forward)?;
            }
            if rd_dotdot_home {
                validate_rename_dir_dotdot(self, rd, bytes, !forward)?;
            }
        }
        if let Some(rd) = rd_extra {
            if rd.new_parent_ino != i.parent_ino {
                let target = fs.inode_write_target(rd.new_parent_ino)?;
                if home == target.block {
                    change(
                        bytes,
                        target.start,
                        Ext2Fs::inode_bytes(&x.old_child),
                        Ext2Fs::inode_bytes(&self.new_child),
                        forward,
                    )?;
                }
            }
        } else {
            let target = fs.inode_write_target(i.new_ino)?;
            if home == target.block {
                change(
                    bytes,
                    target.start,
                    Ext2Fs::inode_bytes(&x.old_child),
                    Ext2Fs::inode_bytes(&self.new_child),
                    forward,
                )?;
            }
            if matches!(i.kind, INODE_FREE | ORPHAN_ALLOC | UNLINK_FREE) && home == target.block {
                let tail_len = fs.namespace_tail_len()?;
                let new_tail = if i.kind == ORPHAN_ALLOC {
                    fs.new_inode_tail()?
                } else {
                    [0; 128]
                };
                change(
                    bytes,
                    target.start + size_of::<Ext2InodeRaw>(),
                    &x.old_tail[..tail_len],
                    &new_tail[..tail_len],
                    forward,
                )?;
            }
        }
        if i.parent_ino != 0 {
            let target = fs.inode_write_target(i.parent_ino)?;
            if home == target.block {
                change(
                    bytes,
                    target.start,
                    Ext2Fs::inode_bytes(&i.old_inode),
                    Ext2Fs::inode_bytes(&self.new_parent),
                    forward,
                )?;
            }
        }
        if x.predecessor != 0 {
            let target = fs.inode_write_target(x.predecessor)?;
            if home == target.block {
                change(
                    bytes,
                    target.start + core::mem::offset_of!(Ext2InodeRaw, dtime),
                    &i.new_ino.to_le_bytes(),
                    &x.old_child.dtime.to_le_bytes(),
                    forward,
                )?;
            }
        }
        let (super_home, super_offset) = fs.superblock_home_target();
        let delta = self.inode_delta();
        if home == super_home {
            change(
                bytes,
                super_offset + core::mem::offset_of!(Ext2Superblock, last_orphan),
                &x.old_head.to_le_bytes(),
                &self.new_head().to_le_bytes(),
                forward,
            )?;
            if delta != 0 {
                change(
                    bytes,
                    super_offset + core::mem::offset_of!(Ext2Superblock, free_inodes_count),
                    &self.old_super_free.to_le_bytes(),
                    &adjust(self.old_super_free, delta)?.to_le_bytes(),
                    forward,
                )?;
            }
        }
        if delta != 0 {
            let (group, index) = fs.inode_group_index(i.new_ino).ok_or(FsError::Invalid)?;
            let bitmap = fs
                .group_descs
                .read()
                .get(group)
                .ok_or(FsError::Invalid)?
                .inode_bitmap;
            if home == bitmap {
                let byte = bytes.get_mut(index / 8).ok_or(FsError::Invalid)?;
                let mask = 1u8 << (index % 8);
                if (*byte & mask != 0) != (forward == (delta > 0)) {
                    return Err(FsError::Invalid);
                }
                *byte ^= mask;
            }
            let target = fs.group_desc_write_target(group)?;
            if home == target.block {
                change(
                    bytes,
                    target.offset + core::mem::offset_of!(Ext2GroupDesc, free_inodes_count),
                    &self.old_group_free.to_le_bytes(),
                    &adjust16(self.old_group_free, delta)?.to_le_bytes(),
                    forward,
                )?;
                change(
                    bytes,
                    target.offset + core::mem::offset_of!(Ext2GroupDesc, used_dirs_count),
                    &self.old_used_dirs.to_le_bytes(),
                    &adjust16(self.old_used_dirs, self.directory_delta())?.to_le_bytes(),
                    forward,
                )?;
            }
        }
        if let Some(ro) = ro_dest {
            if ro.new_parent_ino != 0 {
                let target = fs.inode_write_target(ro.new_parent_ino)?;
                if home == target.block {
                    let now_bytes = self.new_parent.mtime.to_le_bytes();
                    change(
                        bytes,
                        target.start + core::mem::offset_of!(Ext2InodeRaw, ctime),
                        &ro.old_new_parent_ctime.to_le_bytes(),
                        &now_bytes,
                        forward,
                    )?;
                    change(
                        bytes,
                        target.start + core::mem::offset_of!(Ext2InodeRaw, mtime),
                        &ro.old_new_parent_mtime.to_le_bytes(),
                        &now_bytes,
                        forward,
                    )?;
                }
            }
            if dest_dir_home {
                let off = ro.dest_dir_off as usize;
                change(
                    bytes,
                    off,
                    &i.new_ino.to_le_bytes(),
                    &ro.src_ino.to_le_bytes(),
                    forward,
                )?;
                change(
                    bytes,
                    off + 7,
                    &[ro.old_dest_ft],
                    &[ro.new_dest_ft],
                    forward,
                )?;
            }
            if ro_dotdot_home {
                change(
                    bytes,
                    ro.dotdot_off as usize,
                    &i.parent_ino.to_le_bytes(),
                    &ro.new_parent_ino.to_le_bytes(),
                    forward,
                )?;
            }
        }
        if directory_home {
            let off = i.rename_dir_off as usize;
            let dirent_ino = ro_dest.map_or(i.new_ino, |ro| ro.src_ino);
            let mut present = [0u8; 263];
            let len = 8 + usize::from(i.rename_old_name_len);
            present[..4].copy_from_slice(&dirent_ino.to_le_bytes());
            present[4..6].copy_from_slice(&i.rename_rec_len.to_le_bytes());
            present[6] = i.rename_old_name_len;
            present[7] = x.file_type;
            present[8..len].copy_from_slice(&i.rename_old_name[..len - 8]);
            let mut empty = [0u8; 263];
            if x.previous_offset == NO_PREVIOUS {
                empty[4..6].copy_from_slice(&i.rename_rec_len.to_le_bytes());
            }
            change(
                bytes,
                off,
                &present[..len],
                &empty[..len],
                forward == removing,
            )?;
            if x.previous_offset != NO_PREVIOUS {
                let next = if removing {
                    x.previous_length.checked_add(i.rename_rec_len)
                } else {
                    u16::try_from(i.rename_dir_off - x.previous_offset).ok()
                }
                .ok_or(FsError::Invalid)?;
                change(
                    bytes,
                    x.previous_offset as usize + 4,
                    &x.previous_length.to_le_bytes(),
                    &next.to_le_bytes(),
                    forward,
                )?;
            }
        }
        if let Some(rd) = rd_extra {
            if rd_dest_home {
                let off = rd.dest_dir_off as usize;
                let (name_len, name_buf) = if forward {
                    (usize::from(self.rename_new_name_len), self.rename_new_name)
                } else {
                    let nl = usize::from(*bytes.get(off + 6).ok_or(FsError::Invalid)?);
                    if nl == 0 || 8 + nl > usize::from(rd.dest_rec_len) {
                        return Err(FsError::Invalid);
                    }
                    let mut buf = [0u8; 255];
                    buf[..nl]
                        .copy_from_slice(bytes.get(off + 8..off + 8 + nl).ok_or(FsError::Invalid)?);
                    (nl, buf)
                };
                let len = 8 + name_len;
                let mut present = [0u8; 263];
                present[..4].copy_from_slice(&i.new_ino.to_le_bytes());
                present[4..6].copy_from_slice(&rd.dest_rec_len.to_le_bytes());
                present[6] = name_len as u8;
                present[7] = rd.dest_file_type;
                present[8..len].copy_from_slice(&name_buf[..name_len]);
                let mut empty = [0u8; 263];
                if rd.dest_prev_off == NO_PREVIOUS {
                    empty[4..6].copy_from_slice(&rd.dest_rec_len.to_le_bytes());
                }
                change(bytes, off, &empty[..len], &present[..len], forward)?;
                if rd.dest_prev_off != NO_PREVIOUS {
                    let next = u16::try_from(rd.dest_dir_off - rd.dest_prev_off)
                        .map_err(|_| FsError::Invalid)?;
                    change(
                        bytes,
                        rd.dest_prev_off as usize + 4,
                        &rd.dest_prev_len.to_le_bytes(),
                        &next.to_le_bytes(),
                        forward,
                    )?;
                }
            }
            if rd_dotdot_home {
                change(
                    bytes,
                    rd.dotdot_off as usize,
                    &i.parent_ino.to_le_bytes(),
                    &rd.new_parent_ino.to_le_bytes(),
                    forward,
                )?;
            }
        }
        if directory_home {
            validate_dir_edit(self, bytes, forward)?;
        }
        if let Some(ro) = ro_dest {
            if dest_dir_home {
                validate_rename_overwrite_dest(self, ro, bytes, forward)?;
            }
            if ro_dotdot_home {
                validate_dotdot_entry(
                    bytes,
                    ro.dotdot_off,
                    if forward {
                        ro.new_parent_ino
                    } else {
                        i.parent_ino
                    },
                )?;
            }
        }
        if let Some(rd) = rd_extra {
            if rd_dest_home {
                validate_rename_dir_dest(self, rd, bytes, forward)?;
            }
            if rd_dotdot_home {
                validate_rename_dir_dotdot(self, rd, bytes, forward)?;
            }
        }
        Ok(())
    }

    fn prepare(
        &mut self,
        fs: &Ext2Fs,
        journal: &Ext2Journal,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        if matches!(self.intent.kind, INODE_FREE | ORPHAN_ALLOC | UNLINK_FREE) {
            let target = fs.inode_write_target(self.intent.new_ino)?;
            fs.read_physical_block(target.block, scratch.block_mut())?;
            let len = fs.namespace_tail_len()?;
            self.intent.namespace.old_tail[..len].copy_from_slice(
                &scratch.block()[target.start + size_of::<Ext2InodeRaw>()
                    ..target.start + size_of::<Ext2InodeRaw>() + len],
            );
        }
        self.validate(fs)?;
        self.calculate_homes(fs)?;
        if self.inode_delta() != 0 {
            let group = fs
                .inode_group_index(self.intent.new_ino)
                .ok_or(FsError::Invalid)?
                .0;
            let desc = fs.group_descs.read()[group];
            self.old_group_free = desc.free_inodes_count;
            self.old_used_dirs = desc.used_dirs_count;
            self.old_super_free = fs.superblock.read().free_inodes_count;
        }
        if journal
            .first
            .checked_add(u32::from(self.intent.metadata_count) + 2)
            .is_none_or(|end| end > journal.max_len)
        {
            return Err(FsError::NotSupported);
        }
        for index in 0..usize::from(self.intent.metadata_count) {
            let home = self.home(index)?;
            if journal.contains_physical(home) {
                return Err(FsError::Invalid);
            }
            fs.read_physical_block(home, scratch.block_mut())?;
            self.intent.preimage_hashes[index] = Sha256::digest(scratch.block());
            self.rewrite(fs, home, scratch.block_mut(), true)?;
        }
        Ok(())
    }

    fn publish_counts(&self, fs: &Ext2Fs) -> Result<(), FsError> {
        let mut sb = fs.superblock.write();
        sb.last_orphan = self.new_head();
        if self.inode_delta() != 0 {
            let group = fs
                .inode_group_index(self.intent.new_ino)
                .ok_or(FsError::Invalid)?
                .0;
            sb.free_inodes_count = adjust(self.old_super_free, self.inode_delta())?;
            let mut descs = fs.group_descs.write();
            descs[group].free_inodes_count = adjust16(self.old_group_free, self.inode_delta())?;
            descs[group].used_dirs_count = adjust16(self.old_used_dirs, self.directory_delta())?;
        }
        Ok(())
    }

    pub(super) fn build(
        &self,
        fs: &Ext2Fs,
        index: usize,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<u32, FsError> {
        let home = self.home(index)?;
        fs.read_physical_block(home, scratch.block_mut())?;
        if Sha256::digest(scratch.block()) != self.intent.preimage_hashes[index] {
            return Err(FsError::Invalid);
        }
        self.rewrite(fs, home, scratch.block_mut(), true)?;
        Ok(home)
    }
}

fn validate_dir_edit(plan: &NamespacePlan, bytes: &[u8], post: bool) -> Result<(), FsError> {
    let i = &plan.intent;
    let x = &i.namespace;
    let present = post == matches!(i.kind, PUBLISH | HARD_LINK);
    let mut offset = 0usize;
    let mut previous = NO_PREVIOUS;
    let mut previous_length = 0u16;
    let mut matched = false;
    while offset < bytes.len() {
        let head = bytes.get(offset..offset + 8).ok_or(FsError::Invalid)?;
        let ino = u32::from_le_bytes(head[..4].try_into().map_err(|_| FsError::Invalid)?);
        let length = u16::from_le_bytes(head[4..6].try_into().map_err(|_| FsError::Invalid)?);
        let name_end = offset
            .checked_add(8 + usize::from(head[6]))
            .ok_or(FsError::Invalid)?;
        let end = offset
            .checked_add(usize::from(length))
            .ok_or(FsError::Invalid)?;
        if length < 8 || length % 4 != 0 || end > bytes.len() || name_end > end {
            return Err(FsError::Invalid);
        }
        if present && offset == i.rename_dir_off as usize {
            let expected_ino = if i.kind == RENAME_OVERWRITE {
                decode_rename_overwrite(x)?.src_ino
            } else {
                i.new_ino
            };
            if ino != expected_ino
                || length != i.rename_rec_len
                || head[6] != i.rename_old_name_len
                || head[7] != x.file_type
                || &bytes[offset + 8..name_end]
                    != &i.rename_old_name[..usize::from(i.rename_old_name_len)]
            {
                return Err(FsError::Invalid);
            }
            if matches!(i.kind, UNLINK | UNLINK_FREE | RENAME_OVERWRITE | RENAME_DIR)
                && (previous != x.previous_offset || previous_length != x.previous_length)
            {
                return Err(FsError::Invalid);
            }
            matched = true;
        } else if !present
            && x.previous_offset == NO_PREVIOUS
            && offset == i.rename_dir_off as usize
        {
            if ino != 0 || head[6] != 0 || length != i.rename_rec_len {
                return Err(FsError::Invalid);
            }
            matched = true;
        } else if !present && offset == x.previous_offset as usize {
            let minimum = (8 + usize::from(head[6]) + 3) & !3;
            if offset + minimum > i.rename_dir_off as usize
                || end != i.rename_dir_off as usize + usize::from(i.rename_rec_len)
            {
                return Err(FsError::Invalid);
            }
            matched = true;
        } else if ino != 0
            && &bytes[offset + 8..name_end]
                == &i.rename_old_name[..usize::from(i.rename_old_name_len)]
        {
            return Err(FsError::Invalid);
        }
        previous = offset as u32;
        previous_length = length;
        offset = end;
    }
    if !matched {
        return Err(FsError::Invalid);
    }
    Ok(())
}

fn validate_rename_overwrite_dest(
    plan: &NamespacePlan,
    ro: RenameOverwriteExtra,
    bytes: &[u8],
    post: bool,
) -> Result<(), FsError> {
    let i = &plan.intent;
    let expected_ino = if post { ro.src_ino } else { i.new_ino };
    let expected_ft = if post { ro.new_dest_ft } else { ro.old_dest_ft };
    let old_name = &i.rename_old_name[..usize::from(i.rename_old_name_len)];
    let mut offset = 0usize;
    let mut matched = false;
    while offset < bytes.len() {
        let head = bytes.get(offset..offset + 8).ok_or(FsError::Invalid)?;
        let ino = u32::from_le_bytes(head[..4].try_into().map_err(|_| FsError::Invalid)?);
        let length = u16::from_le_bytes(head[4..6].try_into().map_err(|_| FsError::Invalid)?);
        let name_end = offset
            .checked_add(8 + usize::from(head[6]))
            .ok_or(FsError::Invalid)?;
        let end = offset
            .checked_add(usize::from(length))
            .ok_or(FsError::Invalid)?;
        if length < 8 || length % 4 != 0 || end > bytes.len() || name_end > end {
            return Err(FsError::Invalid);
        }
        if offset == ro.dest_dir_off as usize {
            let name = &bytes[offset + 8..name_end];
            if ino != expected_ino
                || head[6] == 0
                || head[7] != expected_ft
                || name == b"."
                || name == b".."
                || (ro.new_parent_ino == 0 && name == old_name)
            {
                return Err(FsError::Invalid);
            }
            matched = true;
        }
        offset = end;
    }
    if !matched {
        return Err(FsError::Invalid);
    }
    Ok(())
}

fn validate_rename_dir_dest(
    plan: &NamespacePlan,
    rd: RenameDirExtra,
    bytes: &[u8],
    post: bool,
) -> Result<(), FsError> {
    let i = &plan.intent;
    let same_dir = rd.new_parent_ino == i.parent_ino;
    let old_name = &i.rename_old_name[..usize::from(i.rename_old_name_len)];
    let mut offset = 0usize;
    let mut previous = NO_PREVIOUS;
    let mut previous_length = 0u16;
    let mut matched = false;
    while offset < bytes.len() {
        let head = bytes.get(offset..offset + 8).ok_or(FsError::Invalid)?;
        let ino = u32::from_le_bytes(head[..4].try_into().map_err(|_| FsError::Invalid)?);
        let length = u16::from_le_bytes(head[4..6].try_into().map_err(|_| FsError::Invalid)?);
        let name_end = offset
            .checked_add(8 + usize::from(head[6]))
            .ok_or(FsError::Invalid)?;
        let end = offset
            .checked_add(usize::from(length))
            .ok_or(FsError::Invalid)?;
        if length < 8 || length % 4 != 0 || end > bytes.len() || name_end > end {
            return Err(FsError::Invalid);
        }
        if post && offset == rd.dest_dir_off as usize {
            let name = &bytes[offset + 8..name_end];
            if ino != i.new_ino
                || length != rd.dest_rec_len
                || head[6] == 0
                || head[7] != rd.dest_file_type
                || name == b"."
                || name == b".."
                || name.iter().any(|b| *b == 0 || *b == b'/')
                || (same_dir && name == old_name)
            {
                return Err(FsError::Invalid);
            }
            if rd.dest_prev_off != NO_PREVIOUS {
                let expected_prev_len = u16::try_from(rd.dest_dir_off - rd.dest_prev_off)
                    .map_err(|_| FsError::Invalid)?;
                if previous != rd.dest_prev_off || previous_length != expected_prev_len {
                    return Err(FsError::Invalid);
                }
            }
            matched = true;
        } else if !post && rd.dest_prev_off == NO_PREVIOUS && offset == rd.dest_dir_off as usize {
            if ino != 0 || head[6] != 0 || length != rd.dest_rec_len {
                return Err(FsError::Invalid);
            }
            matched = true;
        } else if !post && offset == rd.dest_prev_off as usize {
            let minimum = (8 + usize::from(head[6]) + 3) & !3;
            if length != rd.dest_prev_len
                || offset + minimum > rd.dest_dir_off as usize
                || end != rd.dest_dir_off as usize + usize::from(rd.dest_rec_len)
            {
                return Err(FsError::Invalid);
            }
            matched = true;
        }
        previous = offset as u32;
        previous_length = length;
        offset = end;
    }
    if !matched {
        return Err(FsError::Invalid);
    }
    Ok(())
}

fn validate_dotdot_entry(bytes: &[u8], dotdot_off: u32, expected_ino: u32) -> Result<(), FsError> {
    let mut offset = 0usize;
    let mut matched = false;
    while offset < bytes.len() {
        let head = bytes.get(offset..offset + 8).ok_or(FsError::Invalid)?;
        let ino = u32::from_le_bytes(head[..4].try_into().map_err(|_| FsError::Invalid)?);
        let length = u16::from_le_bytes(head[4..6].try_into().map_err(|_| FsError::Invalid)?);
        let name_end = offset
            .checked_add(8 + usize::from(head[6]))
            .ok_or(FsError::Invalid)?;
        let end = offset
            .checked_add(usize::from(length))
            .ok_or(FsError::Invalid)?;
        if length < 8 || length % 4 != 0 || end > bytes.len() || name_end > end {
            return Err(FsError::Invalid);
        }
        if offset == dotdot_off as usize {
            if head[6] != 2 || &bytes[offset + 8..name_end] != b".." || ino != expected_ino {
                return Err(FsError::Invalid);
            }
            matched = true;
        }
        offset = end;
    }
    if !matched {
        return Err(FsError::Invalid);
    }
    Ok(())
}

fn validate_rename_dir_dotdot(
    plan: &NamespacePlan,
    rd: RenameDirExtra,
    bytes: &[u8],
    post: bool,
) -> Result<(), FsError> {
    let i = &plan.intent;
    let expected_ino = if post {
        rd.new_parent_ino
    } else {
        i.parent_ino
    };
    validate_dotdot_entry(bytes, rd.dotdot_off, expected_ino)
}

fn adjust(value: u32, delta: i32) -> Result<u32, FsError> {
    u32::try_from(i64::from(value) + i64::from(delta)).map_err(|_| FsError::Invalid)
}

fn adjust16(value: u16, delta: i32) -> Result<u16, FsError> {
    u16::try_from(i32::from(value) + delta).map_err(|_| FsError::Invalid)
}

fn is_inline(raw: &Ext2InodeRaw) -> bool {
    raw.mode & EXT2_S_IFMT == EXT2_S_IFLNK
        && raw.blocks_lo == 0
        && (raw.size_lo as usize) < size_of_val(&raw.block)
}

fn inline_bytes(raw: &Ext2InodeRaw) -> &[u8] {
    // SAFETY: [u32; 15] is a contiguous initialized 60-byte integer array.
    unsafe { core::slice::from_raw_parts(raw.block.as_ptr().cast::<u8>(), size_of_val(&raw.block)) }
}

impl Ext2Fs {
    fn namespace_tail_len(&self) -> Result<usize, FsError> {
        usize::from(self.inode_size)
            .checked_sub(size_of::<Ext2InodeRaw>())
            .filter(|len| *len <= 128)
            .ok_or(FsError::NotSupported)
    }

    pub(super) fn check_reclaim_layout(&self, raw: &Ext2InodeRaw) -> Result<(), FsError> {
        if raw.mode & EXT2_S_IFMT == EXT2_S_IFLNK && raw.size_lo >= self.block_size {
            return Err(FsError::Invalid);
        }

        if !matches!(
            raw.mode & EXT2_S_IFMT,
            EXT2_S_IFREG | EXT2_S_IFDIR | EXT2_S_IFLNK | EXT2_S_IFSOCK
        ) || raw.file_acl != 0
            || raw.faddr != 0
            || raw.flags & EXT2_UNSUPPORTED_WRITE_LAYOUT_FL != 0
        {
            return Err(FsError::NotSupported);
        }
        if raw.mode & EXT2_S_IFMT == EXT2_S_IFSOCK
            && (raw.size_lo != 0
                || raw.size_high_or_dir_acl != 0
                || raw.blocks_lo != 0
                || (raw.flags & EXT4_EXTENTS_FL) != 0
                || raw.block.iter().any(|&b| b != 0))
        {
            return Err(FsError::Invalid);
        }
        let inline = raw.mode & EXT2_S_IFMT == EXT2_S_IFLNK
            && raw.blocks_lo == 0
            && (raw.size_lo as usize) < size_of_val(&raw.block);
        if raw.mode & EXT2_S_IFMT == EXT2_S_IFDIR && raw.flags & EXT2_INDEX_FL != 0 {
            return Err(FsError::NotSupported);
        }
        if !inline {
            self.check_tree_size(
                raw,
                (u64::from(raw.size_high_or_dir_acl) << 32) | u64::from(raw.size_lo),
            )?;
        }
        Ok(())
    }

    /// Reject publishing a durable orphan whose extent-tree reclamation cannot
    /// fit inside the mounted journal's single-transaction metadata capacity.
    pub(super) fn check_reclaim_journal_capacity(
        &self,
        raw: &Ext2InodeRaw,
        journal: &Ext2Journal,
    ) -> Result<(), FsError> {
        if self.nojournal {
            return Ok(());
        }
        let homes = extents::extent_reclaim_min_homes(raw)?;
        if homes == 0 {
            return Ok(());
        }
        let needed = u32::try_from(homes)
            .ok()
            .and_then(|count| count.checked_add(2))
            .and_then(|blocks| journal.first.checked_add(blocks));
        if needed.is_none_or(|end| end > journal.max_len) {
            return Err(FsError::NotSupported);
        }
        Ok(())
    }

    pub(super) fn validate_namespace_grammar(
        &self,
        intent: &JournalCommitIntent,
        overlay: &[JournalOverlayEntry],
        post_images: &[u8],
    ) -> Result<Vec<u8>, FsError> {
        let inode_image = |ino| -> Result<Ext2InodeRaw, FsError> {
            let target = self.inode_write_target(ino)?;
            let entry = overlay
                .iter()
                .find(|entry| entry.home == target.block)
                .ok_or(FsError::Invalid)?;
            inode_from(
                self.frozen_overlay_image(post_images, *entry)?,
                target.start,
            )
        };
        let (child, parent) = if intent.kind == RENAME_DIR {
            let rd = decode_rename_dir(&intent.namespace)?;
            let parent = inode_image(intent.parent_ino)?;
            let child = if rd.new_parent_ino != intent.parent_ino {
                inode_image(rd.new_parent_ino)?
            } else {
                Ext2InodeRaw::default()
            };
            (child, parent)
        } else {
            let child = inode_image(intent.new_ino)?;
            let parent = if intent.parent_ino == 0 {
                Ext2InodeRaw::default()
            } else {
                inode_image(intent.parent_ino)?
            };
            (child, parent)
        };
        let mut plan = NamespacePlan::new(*intent, child, parent);
        plan.validate(self)?;
        plan.calculate_homes(self)?;
        if plan.intent.metadata_count != intent.metadata_count {
            return Err(FsError::Invalid);
        }
        if plan.inode_delta() != 0 {
            let group = self
                .inode_group_index(intent.new_ino)
                .ok_or(FsError::Invalid)?
                .0;
            let target = self.group_desc_write_target(group)?;
            let entry = overlay
                .iter()
                .find(|entry| entry.home == target.block)
                .ok_or(FsError::Invalid)?;
            let bytes = self.frozen_overlay_image(post_images, *entry)?;
            let read16 = |offset| -> Result<u16, FsError> {
                Ok(u16::from_le_bytes(
                    bytes
                        .get(offset..offset + 2)
                        .ok_or(FsError::Invalid)?
                        .try_into()
                        .map_err(|_| FsError::Invalid)?,
                ))
            };
            plan.old_group_free = adjust16(
                read16(target.offset + core::mem::offset_of!(Ext2GroupDesc, free_inodes_count))?,
                -plan.inode_delta(),
            )?;
            plan.old_used_dirs = adjust16(
                read16(target.offset + core::mem::offset_of!(Ext2GroupDesc, used_dirs_count))?,
                -plan.directory_delta(),
            )?;
            let (home, offset) = self.superblock_home_target();
            let entry = overlay
                .iter()
                .find(|entry| entry.home == home)
                .ok_or(FsError::Invalid)?;
            let bytes = self.frozen_overlay_image(post_images, *entry)?;
            plan.old_super_free = adjust(
                read_u32_le(
                    bytes.get(offset..).ok_or(FsError::Invalid)?,
                    core::mem::offset_of!(Ext2Superblock, free_inodes_count) / 4,
                )?,
                -plan.inode_delta(),
            )?;
        }
        let mut pre = Vec::new();
        pre.try_reserve_exact(post_images.len())
            .map_err(|_| FsError::NoMem)?;
        pre.extend_from_slice(post_images);
        for entry in overlay {
            let order = entry.order as usize;
            if plan.home(order)? != entry.home {
                return Err(FsError::Invalid);
            }
            let image = pre
                .get_mut(entry.image_offset..entry.image_offset + self.block_size as usize)
                .ok_or(FsError::Invalid)?;
            plan.rewrite(self, entry.home, image, false)?;
            if Sha256::digest(image) != intent.preimage_hashes[order] {
                return Err(FsError::Invalid);
            }
        }
        Ok(pre)
    }
}

#[derive(Clone, Copy)]
pub(super) struct DirectorySlot {
    pub(super) block_index: u32,
    home: u32,
    offset: u32,
    previous: u32,
    previous_length: u16,
    inode: u32,
    length: u16,
    file_type: u8,
}

pub(super) fn valid_name(name: &str) -> Result<(), FsError> {
    if name.len() > 255 {
        return Err(FsError::NameTooLong);
    }
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.as_bytes().iter().any(|b| *b == 0 || *b == b'/')
    {
        return Err(FsError::Invalid);
    }
    Ok(())
}

impl Ext2Fs {
    /// Old directory records have a 16-bit name length and no type byte.
    pub(super) fn disk_dirent_type(&self, kind: u8) -> u8 {
        if self.superblock.read().feature_incompat & EXT2_FEATURE_INCOMPAT_FILETYPE != 0 {
            kind
        } else {
            0
        }
    }

    fn walk_namespace_directory<F>(
        &self,
        raw: &Ext2InodeRaw,
        scratch: &mut Ext2MutationScratch,
        mut visit: F,
    ) -> Result<(), FsError>
    where
        F: FnMut(DirectorySlot, &[u8], &[u8]) -> Result<(), FsError>,
    {
        self.walk_namespace_directory_range(raw, 0, u32::MAX, scratch, |slot, name, block| {
            visit(slot, name, block)?;
            Ok(false)
        })
    }

    fn walk_namespace_directory_range<F>(
        &self,
        raw: &Ext2InodeRaw,
        start_block: u32,
        end_block: u32,
        scratch: &mut Ext2MutationScratch,
        mut visit: F,
    ) -> Result<(), FsError>
    where
        F: FnMut(DirectorySlot, &[u8], &[u8]) -> Result<bool, FsError>,
    {
        if raw.mode & EXT2_S_IFMT != EXT2_S_IFDIR {
            return Err(FsError::NotDir);
        }
        let blocks = u64::from(raw.size_lo) / u64::from(self.block_size);
        if raw.size_high_or_dir_acl != 0
            || raw.size_lo == 0
            || raw.size_lo % self.block_size != 0
            || blocks > MAX_OWNERSHIP_REFERENCES as u64
            || raw.flags & EXT2_INDEX_FL != 0
        {
            return Err(FsError::NotSupported);
        }
        let inodes_count = self.superblock.read().inodes_count;
        let stop_block = (blocks as u32).min(end_block);
        for index in start_block..stop_block {
            let home = self
                .map_file_block_with_scratch(raw, index, scratch)?
                .ok_or(FsError::Invalid)?;
            if self.is_structural_metadata_block(home)? {
                return Err(FsError::Invalid);
            }
            self.read_block(home, scratch.block_mut())?;
            let bytes = scratch.block();
            let mut offset = 0usize;
            let mut previous = NO_PREVIOUS;
            let mut previous_length = 0u16;
            let mut stop_after_block = false;
            while offset < bytes.len() {
                let head = bytes.get(offset..offset + 8).ok_or(FsError::Invalid)?;
                let inode = u32::from_le_bytes(head[..4].try_into().map_err(|_| FsError::Invalid)?);
                let length =
                    u16::from_le_bytes(head[4..6].try_into().map_err(|_| FsError::Invalid)?);
                let end = offset
                    .checked_add(usize::from(length))
                    .ok_or(FsError::Invalid)?;
                let name_end = offset
                    .checked_add(8 + usize::from(head[6]))
                    .ok_or(FsError::Invalid)?;
                if length < 8
                    || length % 4 != 0
                    || end > bytes.len()
                    || name_end > end
                    || inode > inodes_count
                {
                    return Err(FsError::Invalid);
                }
                if visit(
                    DirectorySlot {
                        block_index: index,
                        home,
                        offset: offset as u32,
                        previous,
                        previous_length,
                        inode,
                        length,
                        file_type: head[7],
                    },
                    &bytes[offset + 8..name_end],
                    bytes,
                )? {
                    stop_after_block = true;
                }
                previous = offset as u32;
                previous_length = length;
                offset = end;
            }
            if stop_after_block {
                break;
            }
        }
        Ok(())
    }

    pub(super) fn find_namespace_entry(
        &self,
        raw: &Ext2InodeRaw,
        name: &str,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<DirectorySlot, FsError> {
        let stop_on_match = self.namespace_links_verified.load(Ordering::Acquire);
        let mut found = None;
        self.walk_namespace_directory_range(raw, 0, u32::MAX, scratch, |slot, bytes, _block| {
            if slot.inode != 0 && bytes == name.as_bytes() {
                if found.is_some() {
                    return Err(FsError::Invalid);
                }
                found = Some(slot);
                return Ok(stop_on_match);
            }
            Ok(false)
        })?;
        found.ok_or(FsError::NotFound)
    }

    pub(super) fn require_absent_name(
        &self,
        raw: &Ext2InodeRaw,
        name: &str,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        match self.find_namespace_entry(raw, name, scratch) {
            Ok(_) => Err(FsError::Exists),
            Err(FsError::NotFound) => Ok(()),
            Err(error) => Err(error),
        }
    }

    fn require_empty_directory(
        &self,
        ino: u32,
        parent: u32,
        raw: &Ext2InodeRaw,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        let mut dot = false;
        let mut dotdot = false;
        self.walk_namespace_directory(raw, scratch, |slot, name, _block| {
            if slot.inode == 0 {
                return Ok(());
            }
            if name == b"." && slot.inode == ino && !dot {
                dot = true;
            } else if name == b".." && slot.inode == parent && !dotdot {
                dotdot = true;
            } else {
                return Err(FsError::NotEmpty);
            }
            Ok(())
        })?;
        if !dot || !dotdot {
            return Err(FsError::Invalid);
        }
        Ok(())
    }

    pub(super) fn read_orphan_chain(
        &self,
        journal: &Ext2Journal,
        overlay: &[JournalOverlayEntry],
        images: &[u8],
        scratch: &mut Ext2MutationScratch,
    ) -> Result<mm::AdmittedVec<u32>, FsError> {
        let sb = self.read_virtual_superblock(journal, overlay, images, scratch)?;
        let mut chain = mm::AdmittedVec::new(HeapClass::FilesystemIo);
        let mut ino = sb.last_orphan;
        if ino == 0 {
            return Ok(chain);
        }
        // Each inode can appear once. The paged bitmap rejects cycles in
        // constant work per step. Use zero-based bits for one-based inodes.
        let mut seen = OwnershipWork::try_new(0, sb.inodes_count)?;
        while ino != 0 {
            if chain.len() >= sb.inodes_count as usize
                || ino < sb.first_ino
                || ino > sb.inodes_count
                || ino == sb.journal_inum
            {
                return Err(FsError::Invalid);
            }
            seen.push_owner(ino - 1)?;
            let (group, index) = self.inode_group_index(ino).ok_or(FsError::Invalid)?;
            let bitmap = self
                .group_descs
                .read()
                .get(group)
                .ok_or(FsError::Invalid)?
                .inode_bitmap;
            self.read_virtual_block(journal, overlay, images, bitmap, scratch)?;
            if scratch
                .block()
                .get(index / 8)
                .copied()
                .ok_or(FsError::Invalid)?
                & (1u8 << (index % 8))
                == 0
            {
                return Err(FsError::Invalid);
            }
            let target = self.inode_write_target(ino)?;
            self.read_virtual_block(journal, overlay, images, target.block, scratch)?;
            let raw = inode_from(scratch.block(), target.start)?;
            if raw.links_count != 0 {
                return Err(FsError::Invalid);
            }
            self.check_reclaim_layout(&raw)?;
            chain.try_push(ino).map_err(|_| FsError::NoMem)?;
            ino = raw.dtime;
        }
        chain.as_mut_slice().sort_unstable();
        Ok(chain)
    }

    /// Mutations preserve the proof under meta_lock. If a mount had any
    /// inconsistent counts, refuse to drop links until the image is repaired
    /// and remounted. A single-target scan cannot certify the entire mount.
    pub(super) fn require_verified_links(&self) -> Result<(), FsError> {
        if self.namespace_links_verified.load(Ordering::Acquire) {
            Ok(())
        } else {
            Err(FsError::Invalid)
        }
    }

    pub(super) fn finish_mount_link_check(
        &self,
        journal: &Ext2Journal,
        overlay: &[JournalOverlayEntry],
        images: &[u8],
        sb: &Ext2Superblock,
        tally: &mut MountLinkTally,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<bool, FsError> {
        // Only the first window was counted during the ownership walk.
        // Keep using its virtual post-image for every subsequent window.
        loop {
            if !tally.window_matches(sb) {
                return Ok(false);
            }
            if !tally.advance() {
                return Ok(true);
            }
            self.scan_namespace_links(journal, overlay, images, LinkScan::Mount(tally), scratch)?;
        }
    }

    fn scan_namespace_links(
        &self,
        journal: &Ext2Journal,
        overlay: &[JournalOverlayEntry],
        images: &[u8],
        mut scan: LinkScan<'_>,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        let sb = self.read_virtual_superblock(journal, overlay, images, scratch)?;
        if sb.inodes_count > MAX_OWNERSHIP_INODES {
            return Err(FsError::NotSupported);
        }
        let mut bitmap = Ext2MutationScratch::try_new(self.block_size)?;
        let mut table = Ext2MutationScratch::try_new(self.block_size)?;
        let mut references = 0u32;
        let mut last_table = None;
        for group in 0..self.group_descs.read().len() {
            let desc = self.group_descs.read()[group];
            self.read_virtual_block(journal, overlay, images, desc.inode_bitmap, &mut bitmap)?;
            let first = (group as u32)
                .checked_mul(self.inodes_per_group)
                .ok_or(FsError::Invalid)?;
            let count = self
                .inodes_per_group
                .min(sb.inodes_count.saturating_sub(first));
            let mut byte_idx = 0usize;
            while (byte_idx as u32) * 8 < count {
                let bits = bitmap.block()[byte_idx];
                if bits == 0 {
                    byte_idx += 1;
                    continue;
                }
                let base_local = (byte_idx as u32) * 8;
                for bit in 0..8u32 {
                    let local = base_local + bit;
                    if local >= count {
                        break;
                    }
                    if bits & (1 << bit) == 0 {
                        continue;
                    }
                    let ino = first + local + 1;
                    let location = self.inode_write_target(ino)?;
                    if last_table != Some(location.block) {
                        self.read_virtual_block(
                            journal,
                            overlay,
                            images,
                            location.block,
                            &mut table,
                        )?;
                        last_table = Some(location.block);
                    }
                    let raw = inode_from(table.block(), location.start)?;
                    if let LinkScan::Mount(tally) = &mut scan {
                        tally.record_expected(ino, raw.links_count);
                    }
                    if raw.mode & EXT2_S_IFMT != EXT2_S_IFDIR || raw.links_count == 0 {
                        continue;
                    }
                    if raw.size_lo % self.block_size != 0 || raw.size_high_or_dir_acl != 0 {
                        return Err(FsError::Invalid);
                    }
                    let blocks = raw.size_lo / self.block_size;
                    if blocks > MAX_OWNERSHIP_REFERENCES as u32 {
                        return Err(FsError::NotSupported);
                    }
                    for index in 0..blocks {
                        let physical = self
                            .map_tree_block(&raw, index, overlay, images, scratch)?
                            .ok_or(FsError::Invalid)?;
                        self.read_virtual_block(journal, overlay, images, physical, scratch)?;
                        let bytes = scratch.block();
                        let mut off = 0;
                        while off < bytes.len() {
                            let head = bytes.get(off..off + 8).ok_or(FsError::Invalid)?;
                            let child = u32::from_le_bytes(
                                head[..4].try_into().map_err(|_| FsError::Invalid)?,
                            );
                            let len = usize::from(u16::from_le_bytes(
                                head[4..6].try_into().map_err(|_| FsError::Invalid)?,
                            ));
                            if len < 8
                                || len % 4 != 0
                                || off.checked_add(len).is_none_or(|end| end > bytes.len())
                                || usize::from(head[6]) + 8 > len
                                || (self.disk_dirent_type(EXT2_FT_DIR) == 0 && head[7] != 0)
                            {
                                return Err(FsError::Invalid);
                            }
                            match &mut scan {
                                LinkScan::Mount(tally) if child != 0 => {
                                    tally.record_reference(child)
                                }
                                LinkScan::Replay { target, .. } if child == *target => {
                                    references =
                                        references.checked_add(1).ok_or(FsError::Invalid)?;
                                }
                                _ => {}
                            }
                            off += len;
                        }
                    }
                }
                byte_idx += 1;
            }
        }
        if let LinkScan::Replay { expected, .. } = scan {
            if references != u32::from(expected) {
                return Err(FsError::Invalid);
            }
        }
        Ok(())
    }

    pub(super) fn validate_orphan_directory_references(
        &self,
        journal: &Ext2Journal,
        overlay: &[JournalOverlayEntry],
        images: &[u8],
        ino: u32,
        raw: &Ext2InodeRaw,
        orphans: &[u32],
        mut link_tally: Option<&mut MountLinkTally>,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        if raw.mode & EXT2_S_IFMT != EXT2_S_IFDIR {
            return Ok(());
        }
        let is_orphan = orphans.binary_search(&ino).is_ok();
        let count_links = !is_orphan && raw.links_count > 0;
        if count_links && (raw.size_lo % self.block_size != 0 || raw.size_high_or_dir_acl != 0) {
            if let Some(tally) = link_tally.as_deref_mut() {
                tally.invalidate();
            }
        }
        let inode_count = self
            .read_virtual_superblock(journal, overlay, images, scratch)?
            .inodes_count;
        let mut bitmap = Ext2MutationScratch::try_new(self.block_size)?;
        let mut bitmap_home = None;
        if is_orphan && raw.size_lo == 0 {
            return Ok(());
        }
        let count = u64::from(raw.size_lo).div_ceil(u64::from(self.block_size));
        if count > MAX_OWNERSHIP_REFERENCES as u64 {
            return Err(FsError::NotSupported);
        }
        // Track 64-bit name hashes across ALL blocks of this directory so
        // `namespace_links_verified == true` provably certifies unique names
        // across blocks (making `find_namespace_entry`'s early-stop sound for
        // JBD2 crash recovery). Any duplicate name, hash collision, or OOM
        // conservatively invalidates `link_tally`.
        let mut track_unique_names = count_links && link_tally.is_some();
        let mut seen_name_hashes: mm::AdmittedSet<u64> = mm::AdmittedSet::new(HeapClass::Vfs);
        for index in 0..count {
            // Directory trees are immutable to the existing writer except for
            // namespace data homes. Map the accepted inode, then read the overlay.
            let physical = self
                .map_tree_block(raw, index as u32, overlay, images, scratch)?
                .ok_or(FsError::Invalid)?;
            self.read_virtual_block(journal, overlay, images, physical, scratch)?;
            let bytes = scratch.block();
            let mut offset = 0usize;
            while offset < bytes.len() {
                let head = bytes.get(offset..offset + 8).ok_or(FsError::Invalid)?;
                let child = u32::from_le_bytes(head[..4].try_into().map_err(|_| FsError::Invalid)?);
                let len = usize::from(u16::from_le_bytes(
                    head[4..6].try_into().map_err(|_| FsError::Invalid)?,
                ));
                let end = offset.checked_add(len).ok_or(FsError::Invalid)?;
                let name_end = offset
                    .checked_add(8 + usize::from(head[6]))
                    .ok_or(FsError::Invalid)?;
                if len < 8 || len % 4 != 0 || end > bytes.len() || name_end > end {
                    return Err(FsError::Invalid);
                }
                let name = &bytes[offset + 8..name_end];
                if count_links && self.disk_dirent_type(EXT2_FT_DIR) == 0 && head[7] != 0 {
                    // `scan_namespace_links` rejects nonzero `head[7]`
                    // on deleted (`child == 0`) slots too when FILETYPE is clear,
                    // so keep `namespace_links_verified` strictly conservative.
                    if let Some(tally) = link_tally.as_deref_mut() {
                        tally.invalidate();
                    }
                }
                if child != 0 {
                    if self.disk_dirent_type(EXT2_FT_DIR) == 0 && head[7] != 0 {
                        return Err(FsError::Invalid);
                    }
                    if !is_orphan {
                        if child > inode_count {
                            return Err(FsError::Invalid);
                        }
                        let (group, bit) = self.inode_group_index(child).ok_or(FsError::Invalid)?;
                        let home = self
                            .group_descs
                            .read()
                            .get(group)
                            .ok_or(FsError::Invalid)?
                            .inode_bitmap;
                        if bitmap_home != Some(home) {
                            self.read_virtual_block(journal, overlay, images, home, &mut bitmap)?;
                            bitmap_home = Some(home);
                        }
                        if bitmap
                            .block()
                            .get(bit / 8)
                            .copied()
                            .ok_or(FsError::Invalid)?
                            & (1 << (bit % 8))
                            == 0
                        {
                            return Err(FsError::Invalid);
                        }
                    }
                    if orphans.binary_search(&child).is_ok()
                        && !(is_orphan && ((child == ino && name == b".") || name == b".."))
                    {
                        return Err(FsError::Invalid);
                    }
                    if is_orphan && name != b"." && name != b".." {
                        return Err(FsError::Invalid);
                    }
                    if count_links {
                        if let Some(tally) = link_tally.as_deref_mut() {
                            tally.record_reference(child);
                            if track_unique_names {
                                // 64-bit FNV-1a hash: any duplicate name, hash
                                // collision, or OOM conservatively invalidates
                                // `link_tally` so `namespace_links_verified`
                                // never over-claims cross-block uniqueness.
                                let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
                                for &b in name {
                                    hash ^= u64::from(b);
                                    hash = hash.wrapping_mul(0x0100_0000_01b3);
                                }
                                if seen_name_hashes.try_insert(hash) != Ok(true) {
                                    tally.invalidate();
                                    track_unique_names = false;
                                }
                            }
                        }
                    }
                }
                offset = end;
            }
        }
        Ok(())
    }

    pub(super) fn unlink_namespace(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        expected_ino: u64,
        must_be_dir: Option<bool>,
        context: Option<&crate::topology::MutationContext<'_>>,
        committed_out: Option<&AtomicBool>,
    ) -> Result<(), FsError> {
        valid_name(name)?;
        self.ensure_io_healthy()?;
        if self.dev.is_read_only() {
            return Err(FsError::ReadOnly);
        }
        let parent = parent
            .as_any()
            .downcast_ref::<Ext2Inode>()
            .ok_or(FsError::Invalid)?;
        if parent.fs_id != self.fs_id {
            return Err(FsError::CrossDev);
        }
        let ino = u32::try_from(expected_ino).map_err(|_| FsError::Invalid)?;
        let sb = *self.superblock.read();
        let has_resize = sb.feature_compat & EXT2_FEATURE_COMPAT_RESIZE_INODE != 0;
        if ino == parent.ino
            || ino < sb.first_ino
            || ino == sb.journal_inum
            || (has_resize && ino == 7)
        {
            return Err(FsError::PermDenied);
        }
        let fs = parent.fs.upgrade().ok_or(FsError::Invalid)?;
        let child = fs.load_inode(ino)?;
        let mut orphans = fs.orphan_lock.lock();
        let mut scratch = Ext2MutationScratch::try_new(self.block_size)?;
        let _parent_write = parent.write_lock.lock();
        let mut parent_raw = parent.raw.write();
        let _child_write = child.write_lock.lock();
        let mut child_raw = child.raw.write();
        let _meta = self.meta_lock.lock();
        self.ensure_io_healthy()?;
        if parent_raw.links_count == 0 || child_raw.links_count == 0 {
            return Err(FsError::NotFound);
        }
        self.check_directory_shape(&parent_raw)?;
        if (parent_raw.flags | child_raw.flags) & (EXT2_IMMUTABLE_FL | EXT2_APPEND_FL) != 0 {
            return Err(FsError::PermDenied);
        }
        let slot = self.find_namespace_entry(&parent_raw, name, &mut scratch)?;
        if slot.inode != ino {
            return Err(FsError::Again);
        }
        let directory = child_raw.mode & EXT2_S_IFMT == EXT2_S_IFDIR;
        match must_be_dir {
            Some(true) if !directory => return Err(FsError::NotDir),
            Some(false) if directory => return Err(FsError::IsDir),
            _ => {}
        }
        if directory {
            self.require_empty_directory(ino, parent.ino, &child_raw, &mut scratch)?;
        }
        self.check_reclaim_layout(&child_raw)?;
        self.namespace_tail_len()?;
        let mut journal = self.journal.lock();
        let journal = journal.as_mut().ok_or(FsError::ReadOnly)?;
        self.require_verified_links()?;
        // Fast path: when removing the final link of an unreferenced, zero-block
        // non-directory inode (e.g. a newly created / buffered-only file or inline
        // symlink with no open descriptors), atomically claim it against
        // concurrent `flush_all_dirty_inodes()` snapshots and emit a single
        // `UNLINK_FREE` transaction that removes the dirent and frees the inode,
        // bypassing the orphan chain and eliminating the second `INODE_FREE` tx.
        // When inotify/fanotify watches are active, route through the orphan
        // path so `Ext2Inode::drop` fires `notify_inode_destroyed` strictly
        // BEFORE the on-disk inode bitmap bit is freed and reusable.
        let unlink_free_candidate = !directory
            && child_raw.links_count == 1
            && child_raw.dtime == 0
            && child_raw.blocks_lo == 0
            && !kernel_core::fs_notify::has_active_watches()
            && (is_inline(&child_raw)
                || (child_raw.size_lo == 0
                    && child_raw.size_high_or_dir_acl == 0
                    && extents::is_empty_extent_root(&child_raw)));
        let use_unlink_free = unlink_free_candidate && self.try_claim_for_unlink_free(&child);
        let old_head = self.superblock.read().last_orphan;
        let now = super::ext2_now_timestamp();
        let next_child = if use_unlink_free {
            Ext2InodeRaw::default()
        } else {
            let mut next = *child_raw;
            next.links_count = if directory {
                0
            } else {
                next.links_count.checked_sub(1).ok_or(FsError::Invalid)?
            };
            next.dtime = if next.links_count == 0 { old_head } else { 0 };
            next.ctime = now;
            next
        };
        let mut next_parent = *parent_raw;
        next_parent.mtime = now;
        next_parent.ctime = now;
        if directory {
            next_parent.links_count = next_parent
                .links_count
                .checked_sub(1)
                .ok_or(FsError::Invalid)?;
        }
        let mut old_name = [0u8; 255];
        old_name[..name.len()].copy_from_slice(name.as_bytes());
        let intent = JournalCommitIntent {
            kind: if use_unlink_free { UNLINK_FREE } else { UNLINK },
            metadata_count: 0,
            inode_number: parent.ino,
            file_block: u32::MAX,
            physical: slot.home,
            preimage_hashes: [[0; 32]; JOURNAL_MAX_METADATA_BLOCKS],
            old_inode: *parent_raw,
            new_ino: ino,
            parent_ino: parent.ino,
            rename_dir_off: slot.offset,
            rename_rec_len: slot.length,
            rename_old_name_len: name.len() as u8,
            rename_old_name: old_name,
            tree_level: 0,
            batch_first_logical: 0,
            namespace: NamespaceExtra {
                old_child: *child_raw,
                old_head,
                predecessor: 0,
                previous_offset: slot.previous,
                previous_length: slot.previous_length,
                file_type: slot.file_type,
                ..NamespaceExtra::default()
            },
        };
        let orphan_reservation = if !use_unlink_free && next_child.links_count == 0 {
            self.check_reclaim_journal_capacity(&child_raw, journal)?;
            Some(orphans.reserve_head(ino, old_head)?)
        } else {
            None
        };
        let mut plan = NamespacePlan::new(intent, next_child, next_parent);
        if let Err(error) = plan.prepare(self, journal, &mut scratch) {
            if use_unlink_free {
                self.release_unlink_free_claim(child.cache_id);
            }
            return Err(error);
        }
        let result = self.commit_metadata_transaction(
            journal,
            JournalMetadataPlan::Namespace(&plan),
            &mut scratch,
        );
        if let Err(failure) = result {
            if failure.poison {
                self.io_faulted.store(true, Ordering::Release);
            }
            if !failure.committed {
                if use_unlink_free {
                    self.release_unlink_free_claim(child.cache_id);
                }
                return Err(failure.error);
            }
        }
        if let Some(ctx) = context {
            ctx.mark_target_removed();
        }
        if let Some(committed) = committed_out {
            committed.store(true, Ordering::Release);
        }
        *parent_raw = next_parent;
        parent
            .dir_free_hint
            .fetch_min(slot.block_index, Ordering::AcqRel);
        *child_raw = next_child;
        if use_unlink_free {
            child.unlinked.store(true, Ordering::Release);
            self.invalidate_exported_inode_handle(child.ino);
            child.size.store(0, Ordering::Release);
            plan.publish_counts(self)?;
            self.unregister_dirty_inode(child.cache_id);
            child.discard_dirty_locked(self);
            self.inode_cache.entries.write().remove(&child.ino);
        } else {
            let became_orphan = next_child.links_count == 0;
            child.unlinked.store(became_orphan, Ordering::Release);
            if became_orphan {
                self.invalidate_exported_inode_handle(child.ino);
            }
            self.superblock.write().last_orphan = plan.new_head();
            if let Some(orphan_reservation) = orphan_reservation {
                orphans.push_head(orphan_reservation);
                self.unregister_dirty_inode(child.cache_id);
                // If no open file descriptor still pins this unlinked inode, drop
                // its buffered dirty pages immediately so final Drop + reap_orphans
                // do not perform disk writeback/truncation for discarded data.
                // Open-while-unlinked handles retain their dirty pages until Drop
                // and advance their pending timestamp to match the unlink ctime.
                if Arc::strong_count(&child) == 1 {
                    child.discard_dirty_locked(self);
                } else {
                    child.sync_dirty_ts_after_metadata_change(next_child.ctime);
                }
            } else {
                child.sync_dirty_ts_after_metadata_change(next_child.ctime);
            }
        }
        match result {
            Ok(()) => Ok(()),
            Err(failure) => Err(failure.error),
        }
    }

    /// Atomic overwrite within one directory or between directories for non-directories.
    /// Rewrites `new_name`'s dirent inode in-place from `dest_ino` to `source_ino`,
    /// removes `old_name`'s dirent, decrements `dest_ino`'s `links_count` (linking
    /// onto `sb.last_orphan` if it drops to 0), and updates parent/dest timestamps
    /// in one JBD2 journal commit with zero unlocked window.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rename_overwrite_namespace(
        &self,
        parent: &Ext2Inode,
        old_name: &str,
        new_parent: &Ext2Inode,
        new_name: &str,
        source_ino: u32,
        dest_ino: u32,
        context: &crate::topology::MutationContext<'_>,
    ) -> Result<(), FsError> {
        valid_name(old_name)?;
        valid_name(new_name)?;
        let cross_dir = parent.ino != new_parent.ino;
        if (!cross_dir && old_name == new_name) || source_ino == dest_ino {
            return Err(FsError::Invalid);
        }
        self.ensure_io_healthy()?;
        if self.dev.is_read_only() {
            return Err(FsError::ReadOnly);
        }
        if parent.fs_id != self.fs_id || new_parent.fs_id != self.fs_id {
            return Err(FsError::CrossDev);
        }
        let first_ino = self.superblock.read().first_ino;
        if source_ino == parent.ino
            || source_ino == new_parent.ino
            || dest_ino == parent.ino
            || dest_ino == new_parent.ino
            || source_ino < first_ino
            || dest_ino < first_ino
        {
            return Err(FsError::PermDenied);
        }
        let fs = parent.fs.upgrade().ok_or(FsError::Invalid)?;
        let src_inode = fs.load_inode(source_ino)?;
        let dest_inode = fs.load_inode(dest_ino)?;

        let mut orphans = fs.orphan_lock.lock();
        let mut scratch = Ext2MutationScratch::try_new(self.block_size)?;
        // Lock each parent once, in inode order for both lock classes.
        let (first, second) = if parent.ino <= new_parent.ino {
            (parent, cross_dir.then_some(new_parent))
        } else {
            (new_parent, Some(parent))
        };
        let _first_parent = first.write_lock.lock();
        let _second_parent = second.map(|p| p.write_lock.lock());
        let (mut parent_raw, mut new_parent_raw) = if parent.ino <= new_parent.ino {
            (parent.raw.write(), second.map(|p| p.raw.write()))
        } else {
            let np = new_parent.raw.write();
            (parent.raw.write(), Some(np))
        };
        // Acquire child inode locks in ascending inode-number order to prevent
        // AB-BA lock inversion between concurrent operations on hard-linked pairs.
        let (_first_write, _second_write) = if source_ino < dest_ino {
            (src_inode.write_lock.lock(), dest_inode.write_lock.lock())
        } else {
            (dest_inode.write_lock.lock(), src_inode.write_lock.lock())
        };
        let (src_raw, mut dest_raw) = if source_ino < dest_ino {
            let sr = src_inode.raw.read();
            let dr = dest_inode.raw.write();
            (sr, dr)
        } else {
            let dr = dest_inode.raw.write();
            let sr = src_inode.raw.read();
            (sr, dr)
        };
        let _meta = self.meta_lock.lock();
        self.ensure_io_healthy()?;
        let dest_parent_raw = new_parent_raw.as_deref().unwrap_or(&parent_raw);
        if parent_raw.links_count == 0
            || dest_parent_raw.links_count == 0
            || src_raw.links_count == 0
            || src_raw.dtime != 0
            || dest_raw.links_count == 0
            || dest_raw.dtime != 0
        {
            return Err(FsError::NotFound);
        }
        self.check_directory_shape(&parent_raw)?;
        if cross_dir {
            self.check_directory_shape(dest_parent_raw)?;
        }
        let parent_flags = parent_raw.flags | dest_parent_raw.flags;
        if (parent_flags | src_raw.flags | dest_raw.flags) & (EXT2_IMMUTABLE_FL | EXT2_APPEND_FL)
            != 0
        {
            return Err(FsError::PermDenied);
        }
        if parent_flags & (EXT2_INDEX_FL | EXT2_UNSUPPORTED_WRITE_LAYOUT_FL) != 0 {
            return Err(FsError::NotSupported);
        }
        let src_type = src_raw.mode & EXT2_S_IFMT;
        let dest_type = dest_raw.mode & EXT2_S_IFMT;
        if src_type != EXT2_S_IFDIR && dest_type == EXT2_S_IFDIR {
            return Err(FsError::IsDir);
        }
        if src_type == EXT2_S_IFDIR && dest_type != EXT2_S_IFDIR {
            return Err(FsError::NotDir);
        }
        let dir_overwrite = src_type == EXT2_S_IFDIR && dest_type == EXT2_S_IFDIR;
        if !dir_overwrite
            && (!matches!(src_type, EXT2_S_IFREG | EXT2_S_IFLNK | EXT2_S_IFSOCK)
                || !matches!(dest_type, EXT2_S_IFREG | EXT2_S_IFLNK | EXT2_S_IFSOCK))
        {
            return Err(FsError::NotSupported);
        }
        if dir_overwrite {
            // Cross-directory directory moves must also update `..`.
            if cross_dir {
                return Err(FsError::Invalid);
            }
            self.require_empty_directory(dest_ino, parent.ino, &dest_raw, &mut scratch)?;
            if src_raw.links_count < 2 || dest_raw.links_count != 2 || parent_raw.links_count < 3 {
                return Err(FsError::Invalid);
            }
            self.check_directory_shape(&src_raw)?;
        }
        self.check_reclaim_layout(&dest_raw)?;
        self.namespace_tail_len()?;

        let old_slot = self.find_namespace_entry(&parent_raw, old_name, &mut scratch)?;
        let dest_slot = self.find_namespace_entry(dest_parent_raw, new_name, &mut scratch)?;
        if old_slot.inode != source_ino || dest_slot.inode != dest_ino {
            return Err(FsError::Again);
        }
        if old_slot.home == dest_slot.home && old_slot.offset == dest_slot.offset {
            return Err(FsError::Invalid);
        }

        let mut journal = self.journal.lock();
        let journal = journal.as_mut().ok_or(FsError::ReadOnly)?;
        let sb_guard = *self.superblock.read();
        let has_resize = sb_guard.feature_compat & EXT2_FEATURE_COMPAT_RESIZE_INODE != 0;
        if parent.ino == sb_guard.journal_inum
            || new_parent.ino == sb_guard.journal_inum
            || source_ino == sb_guard.journal_inum
            || dest_ino == sb_guard.journal_inum
            || (has_resize
                && (parent.ino == 7 || new_parent.ino == 7 || source_ino == 7 || dest_ino == 7))
        {
            return Err(FsError::PermDenied);
        }
        self.require_verified_links()?;

        let old_head = self.superblock.read().last_orphan;
        let now = super::ext2_now_timestamp();
        let mut next_dest = *dest_raw;
        next_dest.links_count = if dir_overwrite {
            0
        } else {
            next_dest
                .links_count
                .checked_sub(1)
                .ok_or(FsError::Invalid)?
        };
        next_dest.dtime = if next_dest.links_count == 0 {
            old_head
        } else {
            0
        };
        next_dest.ctime = now;
        let orphan_reservation = if next_dest.links_count == 0 {
            self.check_reclaim_journal_capacity(&dest_raw, journal)?;
            Some(orphans.reserve_head(dest_ino, old_head)?)
        } else {
            None
        };

        let mut next_parent = *parent_raw;
        if dir_overwrite {
            next_parent.links_count = next_parent
                .links_count
                .checked_sub(1)
                .ok_or(FsError::Invalid)?;
        }
        next_parent.mtime = now;
        next_parent.ctime = now;

        let mut old_name_buf = [0u8; 255];
        old_name_buf[..old_name.len()].copy_from_slice(old_name.as_bytes());
        let expected_src_ft = self.disk_dirent_type(match src_type {
            EXT2_S_IFREG => EXT2_FT_REG_FILE,
            EXT2_S_IFLNK => EXT2_FT_SYMLINK,
            EXT2_S_IFSOCK => EXT2_FT_SOCK,
            EXT2_S_IFDIR => EXT2_FT_DIR,
            _ => return Err(FsError::NotSupported),
        });
        let ro_extra = RenameOverwriteExtra {
            src_ino: source_ino,
            dest_dir_block: dest_slot.home,
            dest_dir_off: dest_slot.offset,
            old_dest_ft: dest_slot.file_type,
            new_dest_ft: expected_src_ft,
            new_parent_ino: if cross_dir { new_parent.ino } else { 0 },
            dotdot_block: 0,
            dotdot_off: 0,
            old_new_parent_mtime: new_parent_raw.as_ref().map_or(0, |np| np.mtime),
            old_new_parent_ctime: new_parent_raw.as_ref().map_or(0, |np| np.ctime),
        };
        let intent = JournalCommitIntent {
            kind: RENAME_OVERWRITE,
            metadata_count: 0,
            inode_number: parent.ino,
            file_block: u32::MAX,
            physical: old_slot.home,
            preimage_hashes: [[0; 32]; JOURNAL_MAX_METADATA_BLOCKS],
            old_inode: *parent_raw,
            new_ino: dest_ino,
            parent_ino: parent.ino,
            rename_dir_off: old_slot.offset,
            rename_rec_len: old_slot.length,
            rename_old_name_len: old_name.len() as u8,
            rename_old_name: old_name_buf,
            tree_level: 0,
            batch_first_logical: 0,
            namespace: NamespaceExtra {
                old_child: *dest_raw,
                old_head,
                predecessor: 0,
                previous_offset: old_slot.previous,
                previous_length: old_slot.previous_length,
                file_type: old_slot.file_type,
                old_tail: encode_rename_overwrite_tail(ro_extra),
            },
        };
        let mut plan = NamespacePlan::new(intent, next_dest, next_parent);
        plan.prepare(self, journal, &mut scratch)?;
        let result = self.commit_metadata_transaction(
            journal,
            JournalMetadataPlan::Namespace(&plan),
            &mut scratch,
        );
        if let Err(failure) = result {
            if failure.poison {
                self.io_faulted.store(true, Ordering::Release);
            }
            if !failure.committed {
                return Err(failure.error);
            }
        }
        context.mark_target_removed();
        context.mark_rename_committed();
        *parent_raw = next_parent;
        parent
            .dir_free_hint
            .fetch_min(old_slot.block_index, Ordering::AcqRel);
        if let Some(np) = new_parent_raw.as_mut() {
            np.mtime = now;
            np.ctime = now;
        }
        *dest_raw = next_dest;
        let became_orphan = next_dest.links_count == 0;
        dest_inode.unlinked.store(became_orphan, Ordering::Release);
        if became_orphan {
            self.invalidate_exported_inode_handle(dest_inode.ino);
        }
        self.superblock.write().last_orphan = plan.new_head();
        if let Some(orphan_reservation) = orphan_reservation {
            orphans.push_head(orphan_reservation);
            self.unregister_dirty_inode(dest_inode.cache_id);
            if Arc::strong_count(&dest_inode) == 1 {
                dest_inode.discard_dirty_locked(self);
            } else {
                dest_inode.sync_dirty_ts_after_metadata_change(next_dest.ctime);
            }
        } else {
            dest_inode.sync_dirty_ts_after_metadata_change(next_dest.ctime);
        }
        drop(src_raw);
        match result {
            Ok(()) => Ok(()),
            Err(failure) => Err(failure.error),
        }
    }

    /// Verify that `ancestor_ino` is neither `start_ino` nor an ancestor of
    /// `start_ino` by walking `..` up to `EXT2_ROOT_INO`. Callers MUST hold
    /// `fs.orphan_lock` (and no conflicting inode locks) so directory `..`
    /// pointers cannot race concurrently.
    fn check_not_descendant(
        &self,
        fs: &Arc<Ext2Fs>,
        start_ino: u32,
        ancestor_ino: u32,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        let max_steps = self.superblock.read().inodes_count.min(4096) as usize;
        let mut cur_ino = start_ino;
        for _ in 0..=max_steps {
            if cur_ino == ancestor_ino {
                return Err(FsError::Invalid);
            }
            if cur_ino == EXT2_ROOT_INO {
                return Ok(());
            }
            let cur_inode = fs.load_inode(cur_ino)?;
            let cur_raw = *cur_inode.raw.read();
            if cur_raw.mode & EXT2_S_IFMT != EXT2_S_IFDIR || cur_raw.links_count == 0 {
                return Err(FsError::Invalid);
            }
            let dotdot = self.find_namespace_entry(&cur_raw, "..", scratch)?;
            if dotdot.inode == 0 || dotdot.inode == cur_ino {
                return Err(FsError::Invalid);
            }
            cur_ino = dotdot.inode;
        }
        Err(FsError::Invalid)
    }

    /// Single-transaction journaled directory rename onto an absent destination
    /// (`same_dir` with long target name / dirty slack, or cross-directory move
    /// updating `..` and both parents' `links_count`).
    pub(super) fn rename_dir_namespace(
        &self,
        old_parent: &Arc<dyn Inode>,
        old_name: &str,
        new_parent: &Arc<dyn Inode>,
        new_name: &str,
        source_ino: u32,
        context: Option<&crate::topology::MutationContext<'_>>,
    ) -> Result<(), FsError> {
        valid_name(old_name)?;
        valid_name(new_name)?;
        self.ensure_io_healthy()?;
        if self.dev.is_read_only() {
            return Err(FsError::ReadOnly);
        }
        let old_parent = old_parent
            .as_any()
            .downcast_ref::<Ext2Inode>()
            .ok_or(FsError::Invalid)?;
        let new_parent = new_parent
            .as_any()
            .downcast_ref::<Ext2Inode>()
            .ok_or(FsError::Invalid)?;
        if old_parent.fs_id != self.fs_id || new_parent.fs_id != self.fs_id {
            return Err(FsError::CrossDev);
        }
        let same_dir = old_parent.ino == new_parent.ino;
        if same_dir && old_name == new_name {
            return Err(FsError::Invalid);
        }
        let sb_snap = *self.superblock.read();
        let has_resize = sb_snap.feature_compat & EXT2_FEATURE_COMPAT_RESIZE_INODE != 0;
        if source_ino == old_parent.ino
            || source_ino == new_parent.ino
            || source_ino < sb_snap.first_ino
            || source_ino > sb_snap.inodes_count
            || source_ino == sb_snap.journal_inum
            || old_parent.ino == sb_snap.journal_inum
            || new_parent.ino == sb_snap.journal_inum
            || (has_resize && (source_ino == 7 || old_parent.ino == 7 || new_parent.ino == 7))
        {
            return Err(FsError::PermDenied);
        }
        let fs = old_parent.fs.upgrade().ok_or(FsError::Invalid)?;
        let quota = Ext2AllocationQuota::capture_for(&fs);
        let src_inode = fs.load_inode(source_ino)?;

        let _orphan = fs.orphan_lock.lock();
        let mut scratch = Ext2MutationScratch::try_new(self.block_size)?;
        if !same_dir {
            self.check_not_descendant(&fs, new_parent.ino, source_ino, &mut scratch)?;
        }

        if same_dir {
            let _parent_write = old_parent.write_lock.lock();
            let mut parent_raw = old_parent.raw.write();
            let _src_write = src_inode.write_lock.lock();
            let src_raw = src_inode.raw.read();
            let _meta = self.meta_lock.lock();
            self.ensure_io_healthy()?;
            if parent_raw.links_count == 0 || src_raw.links_count < 2 || src_raw.dtime != 0 {
                return Err(FsError::NotFound);
            }
            if src_raw.mode & EXT2_S_IFMT != EXT2_S_IFDIR {
                return Err(FsError::NotDir);
            }
            self.check_directory_shape(&parent_raw)?;
            self.check_directory_shape(&src_raw)?;
            if (parent_raw.flags | src_raw.flags) & (EXT2_IMMUTABLE_FL | EXT2_APPEND_FL) != 0 {
                return Err(FsError::PermDenied);
            }
            if parent_raw.flags & (EXT2_INDEX_FL | EXT2_UNSUPPORTED_WRITE_LAYOUT_FL) != 0 {
                return Err(FsError::NotSupported);
            }
            self.namespace_tail_len()?;

            let old_slot = self.find_namespace_entry(&parent_raw, old_name, &mut scratch)?;
            if old_slot.inode != source_ino {
                return Err(FsError::Again);
            }

            let mut journal = self.journal.lock();
            let journal = journal.as_mut().ok_or(FsError::ReadOnly)?;
            let exclude = Some((old_slot.home, old_slot.offset, old_slot.previous));
            let dest_slot = match self.insertion_slot_excluding_for_dir(
                old_parent,
                &parent_raw,
                new_name,
                exclude,
                &mut scratch,
            ) {
                Ok(slot) => slot,
                Err(FsError::NoSpace) => {
                    // Preflight journal capacity for both `grow_directory`
                    // (5 metadata blocks when growing a non-extent directory
                    // into an indirect block or growing an extent directory
                    // with an external tree, 4 for direct/inline growth) and
                    // the post-growth same-dir `RENAME_DIR` transaction
                    // (4 metadata blocks), plus descriptor and commit, so we
                    // never mutate the parent if the move cannot fit.
                    let next_logical = parent_raw.size_lo / self.block_size;
                    let needs_five_meta = if (parent_raw.flags & EXT4_EXTENTS_FL) == 0 {
                        next_logical >= EXT2_NDIR_BLOCKS as u32
                    } else {
                        let root = extents::root_bytes(&parent_raw);
                        let hdr = extents::decode_header(&root)?;
                        hdr.depth > 0
                    };
                    let needed_meta: u32 = if needs_five_meta { 5 } else { 4 };
                    if journal
                        .first
                        .checked_add(needed_meta + 2)
                        .is_none_or(|end| end > journal.max_len)
                    {
                        return Err(FsError::NotSupported);
                    }
                    self.grow_directory(old_parent, &mut parent_raw, journal, quota, &mut scratch)?;
                    self.insertion_slot_excluding_for_dir(
                        old_parent,
                        &parent_raw,
                        new_name,
                        exclude,
                        &mut scratch,
                    )?
                }
                Err(err) => return Err(err),
            };

            let old_head = self.superblock.read().last_orphan;
            let now = super::ext2_now_timestamp();
            let mut next_parent = *parent_raw;
            next_parent.mtime = now;
            next_parent.ctime = now;

            let mut old_name_buf = [0u8; 255];
            old_name_buf[..old_name.len()].copy_from_slice(old_name.as_bytes());
            let rd = RenameDirExtra {
                new_parent_ino: old_parent.ino,
                dest_dir_block: dest_slot.home,
                dest_dir_off: dest_slot.offset,
                dest_rec_len: dest_slot.length,
                dest_prev_off: dest_slot.previous,
                dest_prev_len: dest_slot.previous_length,
                dest_file_type: self.disk_dirent_type(EXT2_FT_DIR),
                dotdot_block: 0,
                dotdot_off: 0,
            };
            let intent = JournalCommitIntent {
                kind: RENAME_DIR,
                metadata_count: 0,
                inode_number: old_parent.ino,
                file_block: u32::MAX,
                physical: old_slot.home,
                preimage_hashes: [[0; 32]; JOURNAL_MAX_METADATA_BLOCKS],
                old_inode: *parent_raw,
                new_ino: source_ino,
                parent_ino: old_parent.ino,
                rename_dir_off: old_slot.offset,
                rename_rec_len: old_slot.length,
                rename_old_name_len: old_name.len() as u8,
                rename_old_name: old_name_buf,
                tree_level: 0,
                batch_first_logical: 0,
                namespace: NamespaceExtra {
                    old_child: Ext2InodeRaw::default(),
                    old_head,
                    predecessor: 0,
                    previous_offset: old_slot.previous,
                    previous_length: old_slot.previous_length,
                    file_type: old_slot.file_type,
                    old_tail: encode_rename_dir_tail(rd),
                },
            };
            let mut plan = NamespacePlan::new_rename_dir(
                intent,
                Ext2InodeRaw::default(),
                next_parent,
                new_name,
            );
            plan.prepare(self, journal, &mut scratch)?;
            let result = self.commit_metadata_transaction(
                journal,
                JournalMetadataPlan::Namespace(&plan),
                &mut scratch,
            );
            if let Err(failure) = result {
                if failure.poison {
                    self.io_faulted.store(true, Ordering::Release);
                }
                if !failure.committed {
                    return Err(failure.error);
                }
            }
            if let Some(ctx) = context {
                ctx.mark_rename_committed();
            }
            *parent_raw = next_parent;
            old_parent
                .dir_free_hint
                .fetch_min(old_slot.block_index, Ordering::AcqRel);
            drop(src_raw);
            return match result {
                Ok(()) => Ok(()),
                Err(failure) => Err(failure.error),
            };
        }

        // Cross-directory directory move: acquire all three distinct inode locks
        // in strictly ascending inode-number order to prevent AB-BA deadlocks.
        let mut order: [(&Ext2Inode, u8); 3] = [(old_parent, 0), (new_parent, 1), (&src_inode, 2)];
        if order[0].0.ino > order[1].0.ino {
            order.swap(0, 1);
        }
        if order[1].0.ino > order[2].0.ino {
            order.swap(1, 2);
        }
        if order[0].0.ino > order[1].0.ino {
            order.swap(0, 1);
        }
        let _w0 = order[0].0.write_lock.lock();
        let _w1 = order[1].0.write_lock.lock();
        let _w2 = order[2].0.write_lock.lock();
        let (mut old_parent_raw, mut new_parent_raw, src_raw) =
            match (order[0].1, order[1].1, order[2].1) {
                (0, 1, 2) => {
                    let a = old_parent.raw.write();
                    let b = new_parent.raw.write();
                    let c = src_inode.raw.read();
                    (a, b, c)
                }
                (0, 2, 1) => {
                    let a = old_parent.raw.write();
                    let c = src_inode.raw.read();
                    let b = new_parent.raw.write();
                    (a, b, c)
                }
                (1, 0, 2) => {
                    let b = new_parent.raw.write();
                    let a = old_parent.raw.write();
                    let c = src_inode.raw.read();
                    (a, b, c)
                }
                (1, 2, 0) => {
                    let b = new_parent.raw.write();
                    let c = src_inode.raw.read();
                    let a = old_parent.raw.write();
                    (a, b, c)
                }
                (2, 0, 1) => {
                    let c = src_inode.raw.read();
                    let a = old_parent.raw.write();
                    let b = new_parent.raw.write();
                    (a, b, c)
                }
                _ => {
                    let c = src_inode.raw.read();
                    let b = new_parent.raw.write();
                    let a = old_parent.raw.write();
                    (a, b, c)
                }
            };
        let _meta = self.meta_lock.lock();
        self.ensure_io_healthy()?;
        if old_parent_raw.links_count == 0
            || new_parent_raw.links_count == 0
            || src_raw.links_count < 2
            || src_raw.dtime != 0
        {
            return Err(FsError::NotFound);
        }
        if src_raw.mode & EXT2_S_IFMT != EXT2_S_IFDIR {
            return Err(FsError::NotDir);
        }
        if old_parent_raw.links_count < 3 {
            return Err(FsError::Invalid);
        }
        if new_parent_raw.links_count < 2 {
            return Err(FsError::Invalid);
        }
        if new_parent_raw.links_count >= 32000 {
            return Err(FsError::NoSpace);
        }
        self.check_directory_shape(&old_parent_raw)?;
        self.check_directory_shape(&new_parent_raw)?;
        self.check_directory_shape(&src_raw)?;
        if (old_parent_raw.flags | src_raw.flags) & (EXT2_IMMUTABLE_FL | EXT2_APPEND_FL) != 0
            || new_parent_raw.flags & EXT2_IMMUTABLE_FL != 0
        {
            return Err(FsError::PermDenied);
        }
        if (old_parent_raw.flags | new_parent_raw.flags | src_raw.flags)
            & (EXT2_INDEX_FL | EXT2_UNSUPPORTED_WRITE_LAYOUT_FL)
            != 0
        {
            return Err(FsError::NotSupported);
        }
        self.namespace_tail_len()?;

        let old_slot = self.find_namespace_entry(&old_parent_raw, old_name, &mut scratch)?;
        if old_slot.inode != source_ino {
            return Err(FsError::Again);
        }
        let dotdot_slot = self.find_namespace_entry(&src_raw, "..", &mut scratch)?;
        if dotdot_slot.inode != old_parent.ino {
            return Err(FsError::Invalid);
        }

        let mut journal = self.journal.lock();
        let journal = journal.as_mut().ok_or(FsError::ReadOnly)?;
        let dest_slot = match self.insertion_slot_for_dir(
            new_parent,
            &new_parent_raw,
            new_name,
            &mut scratch,
        ) {
            Ok(slot) => slot,
            Err(FsError::NoSpace) => {
                // Preflight journal capacity for the post-growth cross-dir
                // `RENAME_DIR` transaction (superblock + old_parent inode +
                // optional distinct new_parent inode + old_dir_block + newly
                // allocated dest_dir_block + dotdot_block = 5 or 6 metadata
                // blocks, plus descriptor and commit) before mutating
                // `new_parent` with `grow_directory`.
                let old_p_blk = self.inode_write_target(old_parent.ino)?.block;
                let new_p_blk = self.inode_write_target(new_parent.ino)?.block;
                let needed_meta: u32 = if old_p_blk == new_p_blk { 5 } else { 6 };
                if journal
                    .first
                    .checked_add(needed_meta + 2)
                    .is_none_or(|end| end > journal.max_len)
                {
                    return Err(FsError::NotSupported);
                }
                self.grow_directory(
                    new_parent,
                    &mut new_parent_raw,
                    journal,
                    quota,
                    &mut scratch,
                )?;
                self.insertion_slot_for_dir(new_parent, &new_parent_raw, new_name, &mut scratch)?
            }
            Err(err) => return Err(err),
        };

        let old_head = self.superblock.read().last_orphan;
        let now = super::ext2_now_timestamp();
        let mut next_old_parent = *old_parent_raw;
        next_old_parent.links_count = next_old_parent
            .links_count
            .checked_sub(1)
            .ok_or(FsError::Invalid)?;
        next_old_parent.mtime = now;
        next_old_parent.ctime = now;

        let mut next_new_parent = *new_parent_raw;
        next_new_parent.links_count = next_new_parent
            .links_count
            .checked_add(1)
            .ok_or(FsError::NoSpace)?;
        next_new_parent.mtime = now;
        next_new_parent.ctime = now;

        let mut old_name_buf = [0u8; 255];
        old_name_buf[..old_name.len()].copy_from_slice(old_name.as_bytes());
        let rd = RenameDirExtra {
            new_parent_ino: new_parent.ino,
            dest_dir_block: dest_slot.home,
            dest_dir_off: dest_slot.offset,
            dest_rec_len: dest_slot.length,
            dest_prev_off: dest_slot.previous,
            dest_prev_len: dest_slot.previous_length,
            dest_file_type: self.disk_dirent_type(EXT2_FT_DIR),
            dotdot_block: dotdot_slot.home,
            dotdot_off: dotdot_slot.offset,
        };
        let intent = JournalCommitIntent {
            kind: RENAME_DIR,
            metadata_count: 0,
            inode_number: old_parent.ino,
            file_block: u32::MAX,
            physical: old_slot.home,
            preimage_hashes: [[0; 32]; JOURNAL_MAX_METADATA_BLOCKS],
            old_inode: *old_parent_raw,
            new_ino: source_ino,
            parent_ino: old_parent.ino,
            rename_dir_off: old_slot.offset,
            rename_rec_len: old_slot.length,
            rename_old_name_len: old_name.len() as u8,
            rename_old_name: old_name_buf,
            tree_level: 0,
            batch_first_logical: 0,
            namespace: NamespaceExtra {
                old_child: *new_parent_raw,
                old_head,
                predecessor: 0,
                previous_offset: old_slot.previous,
                previous_length: old_slot.previous_length,
                file_type: old_slot.file_type,
                old_tail: encode_rename_dir_tail(rd),
            },
        };
        let mut plan =
            NamespacePlan::new_rename_dir(intent, next_new_parent, next_old_parent, new_name);
        plan.prepare(self, journal, &mut scratch)?;
        let result = self.commit_metadata_transaction(
            journal,
            JournalMetadataPlan::Namespace(&plan),
            &mut scratch,
        );
        if let Err(failure) = result {
            if failure.poison {
                self.io_faulted.store(true, Ordering::Release);
            }
            if !failure.committed {
                return Err(failure.error);
            }
        }
        if let Some(ctx) = context {
            ctx.mark_rename_committed();
        }
        *old_parent_raw = next_old_parent;
        old_parent
            .dir_free_hint
            .fetch_min(old_slot.block_index, Ordering::AcqRel);
        *new_parent_raw = next_new_parent;
        drop(src_raw);
        match result {
            Ok(()) => Ok(()),
            Err(failure) => Err(failure.error),
        }
    }

    /// Single-transaction atomic cross-directory POSIX directory overwrite of
    /// an existing empty directory: rewrites `new_name`'s dirent inode in
    /// `new_parent` from `dest_ino` to `source_ino`, removes `old_name` from
    /// `old_parent`, updates `source_ino`'s `..` from `old_parent.ino` to
    /// `new_parent.ino`, decrements `old_parent.links_count`, chains `dest_ino`
    /// onto `sb.last_orphan`, and updates timestamps in ONE JBD2 commit.
    /// Rejects layouts exceeding the 6-block metadata budget or journal capacity
    /// before mutating either directory entry.
    pub(super) fn rename_dir_overwrite_cross_namespace(
        &self,
        old_parent: &Arc<dyn Inode>,
        old_name: &str,
        new_parent: &Arc<dyn Inode>,
        new_name: &str,
        source_ino: u32,
        dest_ino: u32,
        context: &crate::topology::MutationContext<'_>,
    ) -> Result<(), FsError> {
        valid_name(old_name)?;
        valid_name(new_name)?;
        self.ensure_io_healthy()?;
        if self.dev.is_read_only() {
            return Err(FsError::ReadOnly);
        }
        let old_p = old_parent
            .as_any()
            .downcast_ref::<Ext2Inode>()
            .ok_or(FsError::Invalid)?;
        let new_p = new_parent
            .as_any()
            .downcast_ref::<Ext2Inode>()
            .ok_or(FsError::Invalid)?;
        if old_p.fs_id != self.fs_id || new_p.fs_id != self.fs_id {
            return Err(FsError::CrossDev);
        }
        if old_p.ino == new_p.ino || source_ino == dest_ino {
            return Err(FsError::Invalid);
        }
        if dest_ino == old_p.ino {
            return Err(FsError::NotEmpty);
        }
        if source_ino == old_p.ino || source_ino == new_p.ino {
            return Err(FsError::Invalid);
        }
        let sb_snap = *self.superblock.read();
        let has_resize = sb_snap.feature_compat & EXT2_FEATURE_COMPAT_RESIZE_INODE != 0;
        if source_ino < sb_snap.first_ino
            || dest_ino < sb_snap.first_ino
            || dest_ino == new_p.ino
            || source_ino == sb_snap.journal_inum
            || dest_ino == sb_snap.journal_inum
            || old_p.ino == sb_snap.journal_inum
            || new_p.ino == sb_snap.journal_inum
            || (has_resize
                && (source_ino == 7 || dest_ino == 7 || old_p.ino == 7 || new_p.ino == 7))
        {
            return Err(FsError::PermDenied);
        }
        let fs = old_p.fs.upgrade().ok_or(FsError::Invalid)?;
        let src_inode = fs.load_inode(source_ino)?;
        let dest_inode = fs.load_inode(dest_ino)?;

        let mut orphans = fs.orphan_lock.lock();
        let mut scratch = Ext2MutationScratch::try_new(self.block_size)?;
        self.check_not_descendant(&fs, new_p.ino, source_ino, &mut scratch)?;

        // Acquire all four distinct inode locks in strictly ascending inode-number
        // order to prevent AB-BA lock inversion.
        let mut order: [(&Ext2Inode, u8); 4] =
            [(old_p, 0), (new_p, 1), (&src_inode, 2), (&dest_inode, 3)];
        for idx in 1..4 {
            let mut j = idx;
            while j > 0 && order[j - 1].0.ino > order[j].0.ino {
                order.swap(j - 1, j);
                j -= 1;
            }
        }
        let _w0 = order[0].0.write_lock.lock();
        let _w1 = order[1].0.write_lock.lock();
        let _w2 = order[2].0.write_lock.lock();
        let _w3 = order[3].0.write_lock.lock();
        let mut old_p_raw = None;
        let mut new_p_raw = None;
        let mut src_raw = None;
        let mut dest_raw = None;
        for &(inode, tag) in &order {
            match tag {
                0 => old_p_raw = Some(inode.raw.write()),
                1 => new_p_raw = Some(inode.raw.write()),
                2 => src_raw = Some(inode.raw.read()),
                _ => dest_raw = Some(inode.raw.write()),
            }
        }
        let mut old_p_raw = old_p_raw.ok_or(FsError::Invalid)?;
        let mut new_p_raw = new_p_raw.ok_or(FsError::Invalid)?;
        let src_raw = src_raw.ok_or(FsError::Invalid)?;
        let mut dest_raw = dest_raw.ok_or(FsError::Invalid)?;
        let _meta = self.meta_lock.lock();
        self.ensure_io_healthy()?;
        if old_p_raw.links_count == 0
            || new_p_raw.links_count == 0
            || src_raw.links_count == 0
            || src_raw.dtime != 0
            || dest_raw.links_count == 0
            || dest_raw.dtime != 0
        {
            return Err(FsError::NotFound);
        }
        if src_raw.mode & EXT2_S_IFMT != EXT2_S_IFDIR || dest_raw.mode & EXT2_S_IFMT != EXT2_S_IFDIR
        {
            return Err(FsError::NotDir);
        }
        if (old_p_raw.flags | new_p_raw.flags | src_raw.flags | dest_raw.flags)
            & (EXT2_IMMUTABLE_FL | EXT2_APPEND_FL)
            != 0
        {
            return Err(FsError::PermDenied);
        }
        if (old_p_raw.flags | new_p_raw.flags | src_raw.flags)
            & (EXT2_INDEX_FL | EXT2_UNSUPPORTED_WRITE_LAYOUT_FL)
            != 0
        {
            return Err(FsError::NotSupported);
        }
        self.check_directory_shape(&old_p_raw)?;
        self.check_directory_shape(&new_p_raw)?;
        self.check_reclaim_layout(&dest_raw)?;
        self.namespace_tail_len()?;
        self.require_empty_directory(dest_ino, new_p.ino, &dest_raw, &mut scratch)?;
        if src_raw.links_count < 2
            || old_p_raw.links_count < 3
            || new_p_raw.links_count < 3
            || dest_raw.links_count != 2
        {
            return Err(FsError::Invalid);
        }
        self.check_directory_shape(&src_raw)?;

        let old_slot = self.find_namespace_entry(&old_p_raw, old_name, &mut scratch)?;
        if old_slot.inode != source_ino {
            return Err(FsError::Again);
        }
        let dest_slot = self.find_namespace_entry(&new_p_raw, new_name, &mut scratch)?;
        if dest_slot.inode != dest_ino {
            return Err(FsError::Again);
        }
        let dotdot_slot = self.find_namespace_entry(&src_raw, "..", &mut scratch)?;
        if dotdot_slot.inode != old_p.ino {
            return Err(FsError::Invalid);
        }

        let mut journal = self.journal.lock();
        let journal = journal.as_mut().ok_or(FsError::ReadOnly)?;
        self.require_verified_links()?;

        let old_head = self.superblock.read().last_orphan;
        let now = super::ext2_now_timestamp();
        let mut next_dest = *dest_raw;
        next_dest.links_count = 0;
        next_dest.dtime = old_head;
        next_dest.ctime = now;
        self.check_reclaim_journal_capacity(&dest_raw, journal)?;
        let orphan_reservation = orphans.reserve_head(dest_ino, old_head)?;

        let mut next_old_parent = *old_p_raw;
        next_old_parent.links_count = next_old_parent
            .links_count
            .checked_sub(1)
            .ok_or(FsError::Invalid)?;
        next_old_parent.mtime = now;
        next_old_parent.ctime = now;

        let mut old_name_buf = [0u8; 255];
        old_name_buf[..old_name.len()].copy_from_slice(old_name.as_bytes());
        let ro_extra = RenameOverwriteExtra {
            src_ino: source_ino,
            dest_dir_block: dest_slot.home,
            dest_dir_off: dest_slot.offset,
            old_dest_ft: dest_slot.file_type,
            new_dest_ft: self.disk_dirent_type(EXT2_FT_DIR),
            new_parent_ino: new_p.ino,
            dotdot_block: dotdot_slot.home,
            dotdot_off: dotdot_slot.offset,
            old_new_parent_mtime: new_p_raw.mtime,
            old_new_parent_ctime: new_p_raw.ctime,
        };
        let intent = JournalCommitIntent {
            kind: RENAME_OVERWRITE,
            metadata_count: 0,
            inode_number: old_p.ino,
            file_block: u32::MAX,
            physical: old_slot.home,
            preimage_hashes: [[0; 32]; JOURNAL_MAX_METADATA_BLOCKS],
            old_inode: *old_p_raw,
            new_ino: dest_ino,
            parent_ino: old_p.ino,
            rename_dir_off: old_slot.offset,
            rename_rec_len: old_slot.length,
            rename_old_name_len: old_name.len() as u8,
            rename_old_name: old_name_buf,
            tree_level: 0,
            batch_first_logical: 0,
            namespace: NamespaceExtra {
                old_child: *dest_raw,
                old_head,
                predecessor: 0,
                previous_offset: old_slot.previous,
                previous_length: old_slot.previous_length,
                file_type: old_slot.file_type,
                old_tail: encode_rename_overwrite_tail(ro_extra),
            },
        };
        let mut plan = NamespacePlan::new(intent, next_dest, next_old_parent);
        plan.prepare(self, journal, &mut scratch)?;
        let result = self.commit_metadata_transaction(
            journal,
            JournalMetadataPlan::Namespace(&plan),
            &mut scratch,
        );
        if let Err(failure) = result {
            if failure.poison {
                self.io_faulted.store(true, Ordering::Release);
            }
            if !failure.committed {
                return Err(failure.error);
            }
        }
        context.mark_target_removed();
        context.mark_rename_committed();
        *old_p_raw = next_old_parent;
        old_p
            .dir_free_hint
            .fetch_min(old_slot.block_index, Ordering::AcqRel);
        new_p_raw.mtime = now;
        new_p_raw.ctime = now;
        *dest_raw = next_dest;
        dest_inode.unlinked.store(true, Ordering::Release);
        self.invalidate_exported_inode_handle(dest_inode.ino);
        self.superblock.write().last_orphan = plan.new_head();
        orphans.push_head(orphan_reservation);
        self.unregister_dirty_inode(dest_inode.cache_id);
        if Arc::strong_count(&dest_inode) == 1 {
            dest_inode.discard_dirty_locked(self);
        } else {
            dest_inode.sync_dirty_ts_after_metadata_change(next_dest.ctime);
        }
        drop(src_raw);
        match result {
            Ok(()) => Ok(()),
            Err(failure) => Err(failure.error),
        }
    }

    /// Single-transaction journaled hard-link creation (`link(2)` / `linkat(2)`):
    /// inserts `name` in `parent` pointing to existing non-directory `target`,
    /// increments `target.links_count`, and updates parent/target timestamps.
    pub(super) fn link_namespace(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        target: &Arc<dyn Inode>,
        committed_out: Option<&AtomicBool>,
    ) -> Result<(), FsError> {
        valid_name(name)?;
        self.ensure_io_healthy()?;
        if self.dev.is_read_only() {
            return Err(FsError::ReadOnly);
        }
        let parent = parent
            .as_any()
            .downcast_ref::<Ext2Inode>()
            .ok_or(FsError::Invalid)?;
        let target = target
            .as_any()
            .downcast_ref::<Ext2Inode>()
            .ok_or(FsError::Invalid)?;
        if parent.fs_id != self.fs_id || target.fs_id != self.fs_id {
            return Err(FsError::CrossDev);
        }
        let quota = Ext2AllocationQuota::capture_for(self);
        let sb_snap = *self.superblock.read();
        let has_resize = sb_snap.feature_compat & EXT2_FEATURE_COMPAT_RESIZE_INODE != 0;
        if target.ino == parent.ino
            || target.ino < sb_snap.first_ino
            || target.ino == sb_snap.journal_inum
            || parent.ino == sb_snap.journal_inum
            || (has_resize && (target.ino == 7 || parent.ino == 7))
        {
            return Err(FsError::PermDenied);
        }
        let fs = parent.fs.upgrade().ok_or(FsError::Invalid)?;
        let _orphan = fs.orphan_lock.lock();
        let mut scratch = Ext2MutationScratch::try_new(self.block_size)?;
        let _parent_write = parent.write_lock.lock();
        let mut parent_raw = parent.raw.write();
        if parent_raw.mode & EXT2_S_IFMT != EXT2_S_IFDIR {
            return Err(FsError::NotDir);
        }
        let _child_write = target.write_lock.lock();
        let mut child_raw = target.raw.write();
        let _meta = self.meta_lock.lock();
        self.ensure_io_healthy()?;
        if parent_raw.links_count == 0 || child_raw.links_count == 0 || child_raw.dtime != 0 {
            return Err(FsError::NotFound);
        }
        let child_type = child_raw.mode & EXT2_S_IFMT;
        if child_type == EXT2_S_IFDIR {
            return Err(FsError::PermDenied);
        }
        let dirent_ft = match child_type {
            EXT2_S_IFREG => EXT2_FT_REG_FILE,
            EXT2_S_IFLNK => EXT2_FT_SYMLINK,
            EXT2_S_IFSOCK => EXT2_FT_SOCK,
            _ => return Err(FsError::NotSupported),
        };
        self.check_directory_shape(&parent_raw)?;
        if parent_raw.flags & EXT2_IMMUTABLE_FL != 0
            || child_raw.flags & (EXT2_IMMUTABLE_FL | EXT2_APPEND_FL) != 0
        {
            return Err(FsError::PermDenied);
        }
        if parent_raw.flags & (EXT2_INDEX_FL | EXT2_UNSUPPORTED_WRITE_LAYOUT_FL) != 0 {
            return Err(FsError::NotSupported);
        }
        if child_raw.links_count >= 32000 {
            return Err(FsError::NoSpace);
        }
        self.check_reclaim_layout(&child_raw)?;
        self.namespace_tail_len()?;

        let mut journal = self.journal.lock();
        let journal = journal.as_mut().ok_or(FsError::ReadOnly)?;
        let slot = match self.insertion_slot_for_dir(parent, &parent_raw, name, &mut scratch) {
            Ok(slot) => slot,
            Err(FsError::NoSpace) => {
                self.grow_directory(parent, &mut parent_raw, journal, quota, &mut scratch)?;
                self.insertion_slot_for_dir(parent, &parent_raw, name, &mut scratch)?
            }
            Err(error) => return Err(error),
        };

        let old_head = self.superblock.read().last_orphan;
        let now = super::ext2_now_timestamp();
        let mut next_child = *child_raw;
        next_child.links_count = next_child
            .links_count
            .checked_add(1)
            .ok_or(FsError::NoSpace)?;
        next_child.ctime = now;
        let mut next_parent = *parent_raw;
        next_parent.mtime = now;
        next_parent.ctime = now;

        let mut name_bytes = [0u8; 255];
        name_bytes[..name.len()].copy_from_slice(name.as_bytes());
        let intent = JournalCommitIntent {
            kind: HARD_LINK,
            metadata_count: 0,
            inode_number: parent.ino,
            file_block: u32::MAX,
            physical: slot.home,
            preimage_hashes: [[0; 32]; JOURNAL_MAX_METADATA_BLOCKS],
            old_inode: *parent_raw,
            new_ino: target.ino,
            parent_ino: parent.ino,
            rename_dir_off: slot.offset,
            rename_rec_len: slot.length,
            rename_old_name_len: name.len() as u8,
            rename_old_name: name_bytes,
            tree_level: 0,
            batch_first_logical: 0,
            namespace: NamespaceExtra {
                old_child: *child_raw,
                old_head,
                predecessor: 0,
                previous_offset: slot.previous,
                previous_length: slot.previous_length,
                file_type: self.disk_dirent_type(dirent_ft),
                ..NamespaceExtra::default()
            },
        };
        let mut plan = NamespacePlan::new(intent, next_child, next_parent);
        plan.prepare(self, journal, &mut scratch)?;
        let result = self.commit_metadata_transaction(
            journal,
            JournalMetadataPlan::Namespace(&plan),
            &mut scratch,
        );
        if let Err(failure) = result {
            if failure.poison {
                self.io_faulted.store(true, Ordering::Release);
            }
            if !failure.committed {
                return Err(failure.error);
            }
        }
        *parent_raw = next_parent;
        *child_raw = next_child;
        target.sync_dirty_ts_after_metadata_change(next_child.ctime);
        if let Some(flag) = committed_out {
            flag.store(true, Ordering::Release);
        }
        match result {
            Ok(()) => Ok(()),
            Err(failure) => Err(failure.error),
        }
    }
}

impl Ext2Fs {
    /// No inode handles have escaped the mount. Recovery drains the
    /// authenticated chain in disk order, always removing its current head.
    pub(super) fn reap_recovered_orphans(self: &Arc<Self>) -> Result<(), FsError> {
        self.reap_chain(Reap::Recovery, &mut ReclaimSlice::new())
    }

    pub(super) fn orphan_retry_pending(&self) -> bool {
        (self.orphan_retry_state.load(Ordering::Acquire) & ORPHAN_RETRY_PENDING) != 0
    }

    pub(super) fn orphan_retry_epoch(&self) -> u64 {
        self.orphan_retry_state.load(Ordering::Acquire) & ORPHAN_RETRY_EPOCH_MASK
    }

    pub(super) fn mark_orphan_retry(&self) {
        let _ =
            self.orphan_retry_state
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |state| {
                    let next_epoch =
                        (state & ORPHAN_RETRY_EPOCH_MASK).wrapping_add(ORPHAN_RETRY_EPOCH_STEP);
                    Some(next_epoch | ORPHAN_RETRY_PENDING)
                });
    }

    pub(super) fn mark_orphan_retry_pass_failed(&self) {
        let _ =
            self.orphan_retry_state
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |state| {
                    Some(state | ORPHAN_RETRY_PENDING | ORPHAN_RETRY_PASS_FAILED)
                });
    }

    /// Atomically complete a scan pass for `done_epoch`.
    ///
    /// Encoding epoch, pending flag, and pass-failure flag in one atomic word
    /// guarantees `PENDING` is cleared only when `epoch == done_epoch` with no
    /// pass failure — eliminating both two-atomic StoreLoad reordering and any
    /// transient `false` clear/re-arm window.
    pub(super) fn complete_orphan_retry_pass(&self, done_epoch: u64) -> OrphanRetryPassOutcome {
        let expected_clean = done_epoch | ORPHAN_RETRY_PENDING;
        match self.orphan_retry_state.compare_exchange(
            expected_clean,
            done_epoch,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => OrphanRetryPassOutcome::Cleared,
            Err(mut cur) => {
                let expected_failed = done_epoch | ORPHAN_RETRY_PENDING | ORPHAN_RETRY_PASS_FAILED;
                if cur == expected_failed {
                    let next_state =
                        done_epoch.wrapping_add(ORPHAN_RETRY_EPOCH_STEP) | ORPHAN_RETRY_PENDING;
                    match self.orphan_retry_state.compare_exchange(
                        expected_failed,
                        next_state,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => return OrphanRetryPassOutcome::DeferredAfterPassFailure,
                        Err(newer) => cur = newer,
                    }
                }
                if (cur & ORPHAN_RETRY_PENDING) == 0 {
                    OrphanRetryPassOutcome::AlreadyCleared
                } else if (cur & ORPHAN_RETRY_EPOCH_MASK) != done_epoch {
                    OrphanRetryPassOutcome::NewEpochPending
                } else {
                    OrphanRetryPassOutcome::DeferredAfterPassFailure
                }
            }
        }
    }

    /// Snapshot retry state at synchronous `reap_orphans` entry.
    ///
    /// If `PASS_FAILED` is already set, atomically claim a fresh clean-pending
    /// epoch (`PASS_FAILED == 0`) so any NEW retryable pass failure occurring
    /// during the sync flips `PASS_FAILED` `0 -> 1` and prevents the completion
    /// CAS from clearing `PENDING`.
    pub(super) fn begin_orphan_sync_pass(&self) -> u64 {
        let mut cur = self.orphan_retry_state.load(Ordering::Acquire);
        loop {
            if (cur & ORPHAN_RETRY_PASS_FAILED) == 0 {
                return cur;
            }
            let next = (cur & ORPHAN_RETRY_EPOCH_MASK).wrapping_add(ORPHAN_RETRY_EPOCH_STEP)
                | ORPHAN_RETRY_PENDING;
            match self.orphan_retry_state.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return next,
                Err(observed) => cur = observed,
            }
        }
    }

    pub(super) fn complete_orphan_sync_pass(&self, start_state: u64) -> bool {
        if (start_state & ORPHAN_RETRY_PENDING) == 0 {
            return true;
        }
        let start_epoch = start_state & ORPHAN_RETRY_EPOCH_MASK;
        self.orphan_retry_state
            .compare_exchange(
                start_state,
                start_epoch,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    /// Find one orphan inode with zero live strong handles using only in-memory
    /// metadata (zero disk I/O). Uses an epoch-scoped resumable cursor so an
    /// arbitrary number of open head orphans terminates after one full sweep
    /// while never missing a concurrent release.
    pub(super) fn find_reclaimable_orphan(&self) -> OrphanScan {
        let Some(orphans) = self.orphan_lock.try_lock() else {
            return OrphanScan::Contended;
        };
        let target_epoch = self.orphan_retry_epoch();
        if orphans.links.is_empty() {
            self.orphan_scan_cursor.store(0, Ordering::Release);
            self.orphan_scan_epoch
                .store(target_epoch, Ordering::Release);
            return OrphanScan::PassDone(target_epoch);
        }
        let cache = self.inode_cache.entries.read();
        let head = self.superblock.read().last_orphan;
        let active_epoch = self.orphan_scan_epoch.load(Ordering::Acquire);
        let saved = self.orphan_scan_cursor.load(Ordering::Acquire);
        let mut cursor =
            if active_epoch != target_epoch || saved == 0 || !orphans.links.contains_key(&saved) {
                self.orphan_scan_epoch
                    .store(target_epoch, Ordering::Release);
                head
            } else {
                saved
            };
        let mut budget = 1024usize;
        while cursor != 0 && budget != 0 {
            budget -= 1;
            let next = orphans.links.get(&cursor).map_or(0, |link| link.next);
            let is_live = cache
                .get(&cursor)
                .is_some_and(|weak| weak.strong_count() != 0);
            if !is_live {
                self.orphan_scan_cursor.store(next, Ordering::Release);
                return OrphanScan::Found {
                    ino: cursor,
                    epoch: target_epoch,
                    end_of_pass: next == 0,
                };
            }
            cursor = next;
        }
        if cursor == 0 {
            self.orphan_scan_cursor.store(0, Ordering::Release);
            OrphanScan::PassDone(target_epoch)
        } else {
            self.orphan_scan_cursor.store(cursor, Ordering::Release);
            OrphanScan::Incomplete
        }
    }

    pub(super) fn defer_released_orphan(self: &Arc<Self>, ino: u32) {
        if kernel_core::workqueue::system_wq().is_none() {
            self.mark_orphan_retry();
            return;
        }
        let _ = RELEASED.lock().enqueue(self, ino);
        // Always poke dispatch even when RELEASED is full so a prior failed
        // schedule_work attempt is retried instead of wedging the full queue.
        kernel_core::scheduler_hook::request_orphan_dispatch();
    }

    fn reap_released_orphan_status(self: &Arc<Self>, ino: u32, bump_epoch: bool) -> bool {
        if self.io_faulted.load(Ordering::Acquire) {
            return false;
        }
        let mut slice = ReclaimSlice::new();
        match self.reap_chain(Reap::Released(ino), &mut slice) {
            Ok(()) => {
                if slice.restart {
                    // Stack unwinding above dropped all guards, including orphan_lock.
                    self.defer_released_orphan(ino);
                }
                true
            }
            Err(err) => {
                // Only retry transient failures; permanent errors (poisoned I/O,
                // read-only, invalid/unsupported layout) must not spin the worker.
                let retryable = !self.io_faulted.load(Ordering::Acquire)
                    && matches!(err, FsError::Again | FsError::Busy | FsError::NoMem);
                if retryable {
                    if bump_epoch {
                        self.mark_orphan_retry();
                    } else {
                        self.mark_orphan_retry_pass_failed();
                    }
                }
                retryable
            }
        }
    }

    pub(super) fn reap_released_orphan(self: &Arc<Self>, ino: u32) {
        let _ = self.reap_released_orphan_status(ino, true);
    }

    pub(super) fn reap_orphans(self: &Arc<Self>, may_schedule: bool) -> Result<(), FsError> {
        // Walk only the chain present on entry. A busy worker may splice a
        // link while no guard is held. Revalidate before every slice and let
        // later releases or syncs collect any concurrent additions.
        let start_state = self.begin_orphan_sync_pass();
        let mut completed_cleanly = true;
        let (mut cursor, mut remaining) = {
            let sb = self.superblock.read();
            (sb.last_orphan, sb.inodes_count)
        };
        let mut relocations = 4;
        while cursor != 0 && remaining != 0 {
            let next = self
                .orphan_lock
                .lock()
                .links
                .get(&cursor)
                .map(|link| link.next);
            let Some(next) = next else {
                // A concurrent worker removed this link. Resume at the current
                // head without ever following a stale predecessor. Bound the
                // total rescans under a continuous stream of concurrent unlinks.
                if relocations == 0 {
                    completed_cleanly = false;
                    self.mark_orphan_retry();
                    if kernel_core::workqueue::system_wq().is_some() {
                        RELEASED.lock().record_overflow_mount(self);
                        kernel_core::scheduler_hook::request_orphan_dispatch();
                    }
                    break;
                }
                relocations -= 1;
                let sb = self.superblock.read();
                cursor = sb.last_orphan;
                remaining = sb.inodes_count;
                continue;
            };
            let mut slice = ReclaimSlice::new();
            if let Err(error) = self.reap_chain(Reap::Sync(cursor), &mut slice) {
                self.mark_orphan_retry();
                if !self.io_faulted.load(Ordering::Acquire)
                    && kernel_core::workqueue::system_wq().is_some()
                {
                    RELEASED.lock().record_overflow_mount(self);
                    kernel_core::scheduler_hook::request_orphan_dispatch();
                }
                return Err(error);
            }
            if !slice.restart {
                cursor = next;
                remaining -= 1;
            }
            if may_schedule && cursor != 0 {
                kernel_core::reschedule_if_needed();
            }
        }
        if completed_cleanly {
            let _ = self.complete_orphan_sync_pass(start_state);
        }
        Ok(())
    }

    fn reap_chain(self: &Arc<Self>, mode: Reap, slice: &mut ReclaimSlice) -> Result<(), FsError> {
        if self.superblock.read().last_orphan == 0 {
            return Ok(());
        }
        self.ensure_io_healthy()?;
        let mut orphans = if matches!(mode, Reap::Released(_)) {
            let Some(guard) = self.orphan_lock.try_lock() else {
                // Report Busy so `reap_released_orphan_status` marks retry
                // without immediately re-enqueueing into a tight spin loop
                // while `orphan_lock` remains contended.
                return Err(FsError::Busy);
            };
            guard
        } else {
            self.orphan_lock.lock()
        };
        let mut cursor = match mode {
            Reap::Released(ino) | Reap::Sync(ino) => {
                if !orphans.links.contains_key(&ino) {
                    return Ok(());
                }
                ino
            }
            Reap::Recovery => self.superblock.read().last_orphan,
        };
        if cursor == 0 {
            return Ok(());
        }
        let mut remaining = self.superblock.read().inodes_count;
        let mut scratch = Ext2MutationScratch::try_new(self.block_size)?;
        while cursor != 0 {
            remaining = remaining.checked_sub(1).ok_or(FsError::Invalid)?;
            let ino = cursor;
            let (child, predecessor) = {
                let _meta = self.meta_lock.lock();
                self.ensure_io_healthy()?;
                let link = match mode {
                    Reap::Recovery => None,
                    _ => Some(*orphans.links.get(&ino).ok_or(FsError::Invalid)?),
                };
                // Cache identity is serialized by the allocation gate. Skip
                // live handles without reading their bitmap or inode blocks.
                if self
                    .inode_cache
                    .entries
                    .read()
                    .get(&ino)
                    .is_some_and(|weak| weak.strong_count() != 0)
                {
                    return if link.is_some() {
                        Ok(())
                    } else {
                        Err(FsError::Invalid)
                    };
                }
                let raw = self.read_inode_raw(ino)?;
                let predecessor = link.map_or(0, |link| link.prev);
                if raw.links_count != 0
                    || (predecessor == 0 && self.superblock.read().last_orphan != ino)
                    || link.is_some_and(|link| link.next != raw.dtime)
                {
                    return Err(FsError::Invalid);
                }
                cursor = if !matches!(mode, Reap::Recovery) {
                    0
                } else {
                    raw.dtime
                };
                // The orphan lane excludes other reapers and load_inode
                // rejects links_count == 0 under the metadata gate. Keep the
                // temporary wrapper private so dropping it on error or restart
                // cannot enqueue another release or notify observers twice.
                let child = self.wrap_inode(ino, raw, false)?;
                (child, predecessor)
            };
            let raw = *child.raw.read();
            let inline = raw.mode & EXT2_S_IFMT == EXT2_S_IFLNK
                && raw.blocks_lo == 0
                && (raw.size_lo as usize) < size_of_val(&raw.block);
            if !inline && (raw.size_lo != 0 || raw.blocks_lo != 0) {
                if !matches!(mode, Reap::Recovery) {
                    child.truncate_slice(0, true, false, slice)?;
                    if slice.restart {
                        return Ok(());
                    }
                } else {
                    child.truncate_mutation_inner(0, true, false)?;
                }
            }
            // Only the final chain splice needs to lock the predecessor.
            let previous = if predecessor == 0 {
                None
            } else {
                let _meta = self.meta_lock.lock();
                Some(match self.inode_cache.get(predecessor) {
                    Some(live) => live,
                    None => {
                        self.wrap_inode(predecessor, self.read_inode_raw(predecessor)?, false)?
                    }
                })
            };
            let _previous_write = previous.as_ref().map(|inode| inode.write_lock.lock());
            let mut previous_raw = previous.as_ref().map(|inode| inode.raw.write());
            let _write = child.write_lock.lock();
            let mut raw = child.raw.write();
            let _meta = self.meta_lock.lock();
            self.ensure_io_healthy()?;
            if previous_raw
                .as_ref()
                .is_some_and(|raw| raw.dtime != child.ino || raw.links_count != 0)
            {
                return Err(FsError::Invalid);
            }
            let intent = JournalCommitIntent {
                kind: INODE_FREE,
                metadata_count: 0,
                inode_number: child.ino,
                file_block: u32::MAX,
                physical: 0,
                preimage_hashes: [[0; 32]; JOURNAL_MAX_METADATA_BLOCKS],
                old_inode: Ext2InodeRaw::default(),
                new_ino: child.ino,
                parent_ino: 0,
                rename_dir_off: 0,
                rename_rec_len: 0,
                rename_old_name_len: 0,
                rename_old_name: [0; 255],
                tree_level: 0,
                batch_first_logical: 0,
                namespace: NamespaceExtra {
                    old_child: *raw,
                    old_head: self.superblock.read().last_orphan,
                    predecessor,
                    ..NamespaceExtra::default()
                },
            };
            let group = self.inode_group_index(child.ino).ok_or(FsError::Invalid)?.0;
            let desc = self.group_descs.read()[group];
            let mut plan =
                NamespacePlan::new(intent, Ext2InodeRaw::default(), Ext2InodeRaw::default());
            plan.old_group_free = desc.free_inodes_count;
            plan.old_used_dirs = desc.used_dirs_count;
            plan.old_super_free = self.superblock.read().free_inodes_count;
            let mut journal = self.journal.lock();
            let journal = journal.as_mut().ok_or(FsError::ReadOnly)?;
            plan.prepare(self, journal, &mut scratch)?;
            let result = self.commit_metadata_transaction(
                journal,
                JournalMetadataPlan::Namespace(&plan),
                &mut scratch,
            );
            if let Err(failure) = result {
                if failure.poison {
                    self.io_faulted.store(true, Ordering::Release);
                }
                if !failure.committed {
                    return Err(failure.error);
                }
            }
            {
                let mut sb = self.superblock.write();
                sb.last_orphan = plan.new_head();
                sb.free_inodes_count = plan.old_super_free + 1;
                let mut descs = self.group_descs.write();
                descs[group].free_inodes_count = plan.old_group_free + 1;
                if raw.mode & EXT2_S_IFMT == EXT2_S_IFDIR {
                    descs[group].used_dirs_count = plan.old_used_dirs - 1;
                }
            }
            if let Some(previous) = previous_raw.as_mut() {
                previous.dtime = raw.dtime;
            }
            if !matches!(mode, Reap::Recovery) {
                orphans.remove(child.ino);
            }
            *raw = Ext2InodeRaw::default();
            self.invalidate_exported_inode_handle(child.ino);
            child.size.store(0, Ordering::Release);
            self.inode_cache.entries.write().remove(&child.ino);
            if let Err(failure) = result {
                return Err(failure.error);
            }
        }
        Ok(())
    }
}

impl Ext2Fs {
    fn insertion_slot_for_dir(
        &self,
        parent_inode: &Ext2Inode,
        parent: &Ext2InodeRaw,
        name: &str,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<DirectorySlot, FsError> {
        self.insertion_slot_excluding_for_dir(parent_inode, parent, name, None, scratch)
    }

    fn insertion_slot_excluding_for_dir(
        &self,
        parent_inode: &Ext2Inode,
        parent: &Ext2InodeRaw,
        name: &str,
        exclude: Option<(u32, u32, u32)>,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<DirectorySlot, FsError> {
        let blocks = parent.size_lo / self.block_size;
        let hint = parent_inode
            .dir_free_hint
            .load(Ordering::Acquire)
            .min(blocks.saturating_sub(1));
        let needed = (8 + name.len() + 3) & !3;
        let try_carve = |slot: DirectorySlot,
                         bytes: &[u8],
                         block: &[u8]|
         -> Result<Option<DirectorySlot>, FsError> {
            if let Some((ex_home, ex_off, ex_prev)) = exclude {
                if slot.home == ex_home
                    && (slot.offset == ex_off || (ex_prev != NO_PREVIOUS && slot.offset == ex_prev))
                {
                    return Ok(None);
                }
            }
            let minimum = (8 + bytes.len() + 3) & !3;
            let candidate =
                if slot.inode == 0 && bytes.is_empty() && usize::from(slot.length) >= needed {
                    Some(DirectorySlot {
                        previous: NO_PREVIOUS,
                        previous_length: 0,
                        ..slot
                    })
                } else if slot.inode != 0 && usize::from(slot.length) >= minimum + needed {
                    Some(DirectorySlot {
                        block_index: slot.block_index,
                        home: slot.home,
                        offset: slot.offset + minimum as u32,
                        previous: slot.offset,
                        previous_length: slot.length,
                        inode: 0,
                        length: slot.length - minimum as u16,
                        file_type: 0,
                    })
                } else {
                    None
                };
            if let Some(candidate) = candidate {
                // Dirty slack is valid Ext2 data. Skip it rather than erasing it
                // outside a transaction or inventing an unreconstructible preimage.
                let mut expected = [0u8; 263];
                if candidate.previous == NO_PREVIOUS {
                    expected[4..6].copy_from_slice(&candidate.length.to_le_bytes());
                }
                let off = candidate.offset as usize;
                if block
                    .get(off..off + 8 + name.len())
                    .ok_or(FsError::Invalid)?
                    == &expected[..8 + name.len()]
                {
                    return Ok(Some(candidate));
                }
            }
            Ok(None)
        };

        let mut selected: Option<DirectorySlot> = None;
        let mut fallback_before_hint: Option<DirectorySlot> = None;
        self.walk_namespace_directory_range(parent, 0, u32::MAX, scratch, |slot, bytes, block| {
            if slot.inode != 0 && bytes == name.as_bytes() {
                return Err(FsError::Exists);
            }
            if selected.is_some() {
                return Ok(false);
            }
            if slot.block_index < hint {
                if fallback_before_hint.is_none() {
                    if let Some(candidate) = try_carve(slot, bytes, block)? {
                        fallback_before_hint = Some(candidate);
                    }
                }
                return Ok(false);
            }
            if let Some(candidate) = try_carve(slot, bytes, block)? {
                selected = Some(candidate);
            }
            Ok(false)
        })?;
        if let Some(slot) = selected.or(fallback_before_hint) {
            parent_inode
                .dir_free_hint
                .store(slot.block_index, Ordering::Release);
            Ok(slot)
        } else {
            Err(FsError::NoSpace)
        }
    }

    fn vacant_namespace_inode(
        &self,
        parent: u32,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(u32, Ext2InodeRaw), FsError> {
        let sb = *self.superblock.read();
        let groups = self.group_descs.read().len();
        let first = self.inode_group_index(parent).ok_or(FsError::Invalid)?.0;
        for step in 0..groups {
            let group = (first + step) % groups;
            let desc = self.group_descs.read()[group];
            if desc.free_inodes_count == 0 {
                continue;
            }
            self.read_block(desc.inode_bitmap, scratch.block_mut())?;
            for index in 0..self.inodes_per_group {
                let ino = (group as u32)
                    .checked_mul(self.inodes_per_group)
                    .and_then(|base| base.checked_add(index + 1))
                    .ok_or(FsError::Invalid)?;
                if ino > sb.inodes_count {
                    break;
                }
                if !sb.can_create_inode(ino) {
                    continue;
                }
                if scratch.block()[index as usize / 8] & (1u8 << (index % 8)) != 0 {
                    continue;
                }
                let target = self.inode_write_target(ino)?;
                self.read_block(target.block, scratch.block_mut())?;
                self.namespace_tail_len()?;
                return Ok((ino, inode_from(scratch.block(), target.start)?));
            }
        }
        Err(FsError::NoSpace)
    }

    pub(super) fn create_namespace(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        mode: FileMode,
        target: Option<&str>,
        context: &crate::topology::MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        valid_name(name)?;
        let parent = parent
            .as_any()
            .downcast_ref::<Ext2Inode>()
            .ok_or(FsError::Invalid)?;
        if parent.fs_id != self.fs_id {
            return Err(FsError::CrossDev);
        }
        let fs = parent.fs.upgrade().ok_or(FsError::Invalid)?;
        // After a full queue, find one actually-closed durable orphan (using a
        // resumable scan cursor) and schedule it in the worker. Never drain a
        // mount-wide chain under topology.
        if fs.orphan_retry_pending() && !fs.io_faulted.load(Ordering::Acquire) {
            match fs.find_reclaimable_orphan() {
                OrphanScan::Found { ino, .. } => fs.defer_released_orphan(ino),
                OrphanScan::Incomplete => {
                    if kernel_core::workqueue::system_wq().is_some() {
                        RELEASED.lock().record_overflow_mount(&fs);
                        kernel_core::scheduler_hook::request_orphan_dispatch();
                    }
                }
                OrphanScan::Contended => {
                    fs.mark_orphan_retry_pass_failed();
                }
                OrphanScan::PassDone(done_epoch) => {
                    let _ = fs.complete_orphan_retry_pass(done_epoch);
                }
            }
        }
        let mut retired_orphan_capacity = None;
        let result = fs.create_namespace_locked(
            parent,
            name,
            mode,
            target,
            context,
            &mut retired_orphan_capacity,
        );
        if let Some(retired) = retired_orphan_capacity {
            fs.orphan_lock.lock().restore_retired(retired);
        }
        result
    }

    fn create_namespace_locked(
        self: &Arc<Self>,
        parent: &Ext2Inode,
        name: &str,
        mode: FileMode,
        target: Option<&str>,
        context: &crate::topology::MutationContext<'_>,
        retired_orphan_capacity: &mut Option<mm::RetiredAdmittedMapCapacity<u32, OrphanLink>>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        self.ensure_io_healthy()?;
        if self.dev.is_read_only() {
            return Err(FsError::ReadOnly);
        }
        let directory = mode.is_dir();
        let socket = mode.is_socket();
        if !directory && !mode.is_symlink() && !mode.is_file() && !socket {
            return Err(FsError::NotSupported);
        }
        if let Some(target) = target {
            if !mode.is_symlink() || target.is_empty() || target.as_bytes().contains(&0) {
                return Err(FsError::Invalid);
            }
            if target.len() >= self.block_size as usize || target.len() >= 4096 {
                return Err(FsError::NameTooLong);
            }
        } else if !directory && !mode.is_file() && !socket {
            return Err(FsError::Invalid);
        }
        // A tiny volume can run out of free inodes before the worker
        // gets a turn. Help with at most one bounded slice of a closed orphan
        // (even if the chain head is still open).
        let under_pressure = {
            let sb = self.superblock.read();
            let needs_block = directory || target.is_some_and(|value| value.len() >= 60);
            sb.last_orphan != 0
                && (sb.free_inodes_count == 0
                    || (needs_block && sb.free_blocks_count <= sb.r_blocks_count))
        };
        if under_pressure {
            if let OrphanScan::Found { ino, .. } = self.find_reclaimable_orphan() {
                self.reap_released_orphan(ino);
                self.ensure_io_healthy()?;
            }
        }
        let quota = Ext2AllocationQuota::capture_for(self);
        let mut scratch = Ext2MutationScratch::try_new(self.block_size)?;
        let mut orphans = self.orphan_lock.lock();
        let _parent_write = parent.write_lock.lock();
        let mut parent_raw = parent.raw.write();
        if parent_raw.mode & EXT2_S_IFMT != EXT2_S_IFDIR {
            return Err(FsError::NotDir);
        }
        if parent_raw.links_count == 0 {
            return Err(FsError::NotFound);
        }
        self.check_directory_shape(&parent_raw)?;
        if parent_raw.flags & EXT2_IMMUTABLE_FL != 0 {
            return Err(FsError::PermDenied);
        }
        if parent_raw.flags & (EXT2_INDEX_FL | EXT2_UNSUPPORTED_WRITE_LAYOUT_FL) != 0 {
            return Err(FsError::NotSupported);
        }
        if directory && parent_raw.links_count == u16::MAX {
            return Err(FsError::NoSpace);
        }
        let (child, slot) = {
            let _meta = self.meta_lock.lock();
            self.ensure_io_healthy()?;
            let mut journal = self.journal.lock();
            let journal = journal.as_mut().ok_or(FsError::ReadOnly)?;
            let slot = match self.insertion_slot_for_dir(parent, &parent_raw, name, &mut scratch) {
                Ok(slot) => slot,
                Err(FsError::NoSpace) => {
                    self.grow_directory(parent, &mut parent_raw, journal, quota, &mut scratch)?;
                    self.insertion_slot_for_dir(parent, &parent_raw, name, &mut scratch)?
                }
                Err(error) => return Err(error),
            };
            let (ino, old_child) = self.vacant_namespace_inode(parent.ino, &mut scratch)?;
            let sb = *self.superblock.read();
            let mut raw = Ext2InodeRaw::default();
            raw.mode = if directory {
                EXT2_S_IFDIR | (mode.perm & 0o7777) | (parent_raw.mode & 0o2000)
            } else if mode.is_file() {
                EXT2_S_IFREG | (mode.perm & 0o7777)
            } else if socket {
                EXT2_S_IFSOCK | (mode.perm & 0o7777)
            } else {
                EXT2_S_IFLNK | 0o777
            };
            let gid = if parent_raw.mode & 0o2000 != 0 {
                parent_raw.owner_ids(sb.creator_os).1
            } else {
                context.gid
            };
            raw.set_owner_ids(sb.creator_os, context.uid, gid)?;
            raw.atime = super::ext2_now_timestamp();
            raw.mtime = raw.atime;
            raw.ctime = raw.atime;
            raw.dtime = sb.last_orphan;
            if !directory && mode.is_file() && sb.has_extents() {
                raw.flags = EXT4_EXTENTS_FL;
                raw.block = extents::empty_root_block_words();
            }
            if let Some(target) = target.filter(|target| target.len() < 60) {
                raw.size_lo = target.len() as u32;
                for (index, byte) in target.bytes().enumerate() {
                    raw.block[index / 4] |= u32::from(byte) << ((index % 4) * 8);
                }
            }
            let intent = JournalCommitIntent {
                kind: ORPHAN_ALLOC,
                metadata_count: 0,
                inode_number: ino,
                file_block: u32::MAX,
                physical: 0,
                preimage_hashes: [[0; 32]; JOURNAL_MAX_METADATA_BLOCKS],
                old_inode: Ext2InodeRaw::default(),
                new_ino: ino,
                parent_ino: 0,
                rename_dir_off: 0,
                rename_rec_len: 0,
                rename_old_name_len: 0,
                rename_old_name: [0; 255],
                tree_level: 0,
                batch_first_logical: 0,
                namespace: NamespaceExtra {
                    old_child,
                    old_head: sb.last_orphan,
                    ..NamespaceExtra::default()
                },
            };
            let orphan_reservation = orphans.reserve_head(ino, sb.last_orphan)?;
            let mut plan = NamespacePlan::new(intent, raw, Ext2InodeRaw::default());
            plan.prepare(self, journal, &mut scratch)?;
            // Reserve the canonical object and cache entry before durable edits.
            let child = self
                .inode_cache
                .get_or_try_insert_with(ino, || self.new_inode_from_raw(ino, raw))?;
            let result = self.commit_metadata_transaction(
                journal,
                JournalMetadataPlan::Namespace(&plan),
                &mut scratch,
            );
            if let Err(failure) = result {
                if failure.poison {
                    self.io_faulted.store(true, Ordering::Release);
                }
                if !failure.committed {
                    return Err(failure.error);
                }
            }
            *retired_orphan_capacity = orphans.push_head_deferred(orphan_reservation);
            plan.publish_counts(self)?;
            if let Err(failure) = result {
                return Err(failure.error);
            }
            (child, slot)
        };
        if directory {
            let bytes = scratch.block_mut();
            bytes.fill(0);
            bytes[..4].copy_from_slice(&child.ino.to_le_bytes());
            bytes[4..6].copy_from_slice(&12u16.to_le_bytes());
            bytes[6] = 1;
            bytes[7] = self.disk_dirent_type(EXT2_FT_DIR);
            bytes[8] = b'.';
            bytes[12..16].copy_from_slice(&parent.ino.to_le_bytes());
            bytes[16..18].copy_from_slice(
                &u16::try_from(self.block_size - 12)
                    .map_err(|_| FsError::NotSupported)?
                    .to_le_bytes(),
            );
            bytes[18] = 2;
            bytes[19] = self.disk_dirent_type(EXT2_FT_DIR);
            bytes[20..22].copy_from_slice(b"..");
            let written = child
                .write_mutation_inner_with_quota(
                    Ext2WriteMode::Positioned(0),
                    bytes,
                    true,
                    None,
                    None,
                    Some(quota),
                )?
                .0;
            if written != bytes.len() {
                return Err(FsError::Io);
            }
        } else if let Some(target) = target.filter(|target| target.len() >= 60) {
            if child
                .write_mutation_inner_with_quota(
                    Ext2WriteMode::Positioned(0),
                    target.as_bytes(),
                    true,
                    None,
                    None,
                    Some(quota),
                )?
                .0
                != target.len()
            {
                return Err(FsError::Io);
            }
        }
        let _child_write = child.write_lock.lock();
        let mut child_raw = child.raw.write();
        let _meta = self.meta_lock.lock();
        self.ensure_io_healthy()?;
        let mut journal = self.journal.lock();
        let journal = journal.as_mut().ok_or(FsError::ReadOnly)?;
        let mut name_bytes = [0; 255];
        name_bytes[..name.len()].copy_from_slice(name.as_bytes());
        let intent = JournalCommitIntent {
            kind: PUBLISH,
            metadata_count: 0,
            inode_number: parent.ino,
            file_block: u32::MAX,
            physical: slot.home,
            preimage_hashes: [[0; 32]; JOURNAL_MAX_METADATA_BLOCKS],
            old_inode: *parent_raw,
            new_ino: child.ino,
            parent_ino: parent.ino,
            rename_dir_off: slot.offset,
            rename_rec_len: slot.length,
            rename_old_name_len: name.len() as u8,
            rename_old_name: name_bytes,
            tree_level: 0,
            batch_first_logical: 0,
            namespace: NamespaceExtra {
                old_child: *child_raw,
                old_head: self.superblock.read().last_orphan,
                predecessor: 0,
                previous_offset: slot.previous,
                previous_length: slot.previous_length,
                file_type: self.disk_dirent_type(if directory {
                    EXT2_FT_DIR
                } else if mode.is_file() {
                    EXT2_FT_REG_FILE
                } else if socket {
                    EXT2_FT_SOCK
                } else {
                    EXT2_FT_SYMLINK
                }),
                ..NamespaceExtra::default()
            },
        };
        let now = super::ext2_now_timestamp();
        let mut next_child = *child_raw;
        next_child.links_count = if directory { 2 } else { 1 };
        next_child.dtime = 0;
        next_child.ctime = now;
        let mut next_parent = *parent_raw;
        next_parent.mtime = now;
        next_parent.ctime = now;
        if directory {
            next_parent.links_count = next_parent
                .links_count
                .checked_add(1)
                .ok_or(FsError::NoSpace)?;
        }
        let mut plan = NamespacePlan::new(intent, next_child, next_parent);
        plan.prepare(self, journal, &mut scratch)?;
        let result = self.commit_metadata_transaction(
            journal,
            JournalMetadataPlan::Namespace(&plan),
            &mut scratch,
        );
        if let Err(failure) = result {
            if failure.poison {
                self.io_faulted.store(true, Ordering::Release);
            }
            if !failure.committed {
                return Err(failure.error);
            }
        }
        *parent_raw = next_parent;
        *child_raw = next_child;
        child.unlinked.store(false, Ordering::Release);
        self.invalidate_exported_inode_handle(child.ino);
        orphans.remove(child.ino);
        if let Some(retired) = retired_orphan_capacity.take() {
            orphans.restore_retired(retired);
        }
        plan.publish_counts(self)?;
        if let Err(failure) = result {
            return Err(failure.error);
        }
        Ok(child.clone() as Arc<dyn Inode>)
    }
}

impl Ext2Fs {
    /// Bind publication/removal to actual directory records and initialized
    /// child contents, including homes outside this transaction's overlay.
    pub(super) fn validate_namespace_contents(
        &self,
        journal: &Ext2Journal,
        overlay: &[JournalOverlayEntry],
        pre: &[u8],
        post: &[u8],
        intent: &JournalCommitIntent,
        scratch: &mut Ext2MutationScratch,
    ) -> Result<(), FsError> {
        if intent.kind == RENAME_DIR {
            let rd = decode_rename_dir(&intent.namespace)?;
            let same_dir = rd.new_parent_ino == intent.parent_ino;
            let src_target = self.inode_write_target(intent.new_ino)?;
            self.read_virtual_block(journal, overlay, pre, src_target.block, scratch)?;
            let src_raw = inode_from(scratch.block(), src_target.start)?;
            if (src_raw.mode & EXT2_S_IFMT) != EXT2_S_IFDIR
                || src_raw.links_count < 2
                || src_raw.dtime != 0
                || src_raw.flags & (EXT2_IMMUTABLE_FL | EXT2_APPEND_FL) != 0
            {
                return Err(FsError::Invalid);
            }
            self.check_directory_shape(&src_raw)?;

            // Read `new_name` from the post-image of `dest_dir_block`.
            self.read_virtual_block(journal, overlay, post, rd.dest_dir_block, scratch)?;
            let d_off = rd.dest_dir_off as usize;
            let d_bytes = scratch.block();
            let d_head = d_bytes.get(d_off..d_off + 8).ok_or(FsError::Invalid)?;
            let d_ino = u32::from_le_bytes(d_head[..4].try_into().map_err(|_| FsError::Invalid)?);
            let d_name_len = usize::from(d_head[6]);
            if d_ino != intent.new_ino
                || d_name_len == 0
                || 8 + d_name_len > usize::from(rd.dest_rec_len)
            {
                return Err(FsError::Invalid);
            }
            let mut new_name_buf = [0u8; 255];
            new_name_buf[..d_name_len].copy_from_slice(
                d_bytes
                    .get(d_off + 8..d_off + 8 + d_name_len)
                    .ok_or(FsError::Invalid)?,
            );
            let new_name = &new_name_buf[..d_name_len];
            let old_name = &intent.rename_old_name[..usize::from(intent.rename_old_name_len)];
            if new_name == b"."
                || new_name == b".."
                || new_name.iter().any(|b| *b == 0 || *b == b'/')
                || (same_dir && new_name == old_name)
            {
                return Err(FsError::Invalid);
            }

            // Verify `old_name` disappears from `old_parent`.
            let old_parent = &intent.old_inode;
            let old_count = old_parent.size_lo / self.block_size;
            if old_parent.size_lo == 0
                || old_parent.size_lo % self.block_size != 0
                || old_count as usize > MAX_OWNERSHIP_REFERENCES
                || old_parent.flags & EXT2_INDEX_FL != 0
            {
                return Err(FsError::Invalid);
            }
            for (images, expected) in [(pre, 1usize), (post, 0usize)] {
                let mut found = 0usize;
                for logical in 0..old_count {
                    let physical = self
                        .map_tree_block(old_parent, logical, overlay, images, scratch)?
                        .ok_or(FsError::Invalid)?;
                    self.read_virtual_block(journal, overlay, images, physical, scratch)?;
                    let bytes = scratch.block();
                    let mut off = 0usize;
                    while off < bytes.len() {
                        let head = bytes.get(off..off + 8).ok_or(FsError::Invalid)?;
                        let ino =
                            u32::from_le_bytes(head[..4].try_into().map_err(|_| FsError::Invalid)?);
                        let len = usize::from(u16::from_le_bytes(
                            head[4..6].try_into().map_err(|_| FsError::Invalid)?,
                        ));
                        let end = off.checked_add(len).ok_or(FsError::Invalid)?;
                        let name_end = off
                            .checked_add(8 + usize::from(head[6]))
                            .ok_or(FsError::Invalid)?;
                        if len < 8 || len % 4 != 0 || end > bytes.len() || name_end > end {
                            return Err(FsError::Invalid);
                        }
                        if ino != 0 && &bytes[off + 8..name_end] == old_name {
                            if ino != intent.new_ino
                                || physical != intent.physical
                                || off != intent.rename_dir_off as usize
                            {
                                return Err(FsError::Invalid);
                            }
                            found += 1;
                        }
                        off = end;
                    }
                }
                if found != expected {
                    return Err(FsError::Invalid);
                }
            }

            // Verify `new_name` was absent in `new_parent` on `pre` and appears once on `post`.
            let new_parent = if same_dir {
                &intent.old_inode
            } else {
                &intent.namespace.old_child
            };
            let new_count = new_parent.size_lo / self.block_size;
            if new_parent.size_lo == 0
                || new_parent.size_lo % self.block_size != 0
                || new_count as usize > MAX_OWNERSHIP_REFERENCES
                || new_parent.flags & EXT2_INDEX_FL != 0
            {
                return Err(FsError::Invalid);
            }
            for (images, expected) in [(pre, 0usize), (post, 1usize)] {
                let mut found = 0usize;
                for logical in 0..new_count {
                    let physical = self
                        .map_tree_block(new_parent, logical, overlay, images, scratch)?
                        .ok_or(FsError::Invalid)?;
                    self.read_virtual_block(journal, overlay, images, physical, scratch)?;
                    let bytes = scratch.block();
                    let mut off = 0usize;
                    while off < bytes.len() {
                        let head = bytes.get(off..off + 8).ok_or(FsError::Invalid)?;
                        let ino =
                            u32::from_le_bytes(head[..4].try_into().map_err(|_| FsError::Invalid)?);
                        let len = usize::from(u16::from_le_bytes(
                            head[4..6].try_into().map_err(|_| FsError::Invalid)?,
                        ));
                        let end = off.checked_add(len).ok_or(FsError::Invalid)?;
                        let name_end = off
                            .checked_add(8 + usize::from(head[6]))
                            .ok_or(FsError::Invalid)?;
                        if len < 8 || len % 4 != 0 || end > bytes.len() || name_end > end {
                            return Err(FsError::Invalid);
                        }
                        if ino != 0 && &bytes[off + 8..name_end] == new_name {
                            if ino != intent.new_ino
                                || physical != rd.dest_dir_block
                                || off != rd.dest_dir_off as usize
                            {
                                return Err(FsError::Invalid);
                            }
                            found += 1;
                        }
                        off = end;
                    }
                }
                if found != expected {
                    return Err(FsError::Invalid);
                }
            }

            // For cross-directory moves, verify `dotdot_block` is mapped by `src_raw`,
            // `..` flips from `old_parent` to `new_parent`, and no cycle is created.
            if !same_dir {
                let src_blocks = src_raw.size_lo / self.block_size;
                if src_raw.size_lo == 0
                    || src_raw.size_lo % self.block_size != 0
                    || src_blocks as usize > MAX_OWNERSHIP_REFERENCES
                {
                    return Err(FsError::Invalid);
                }
                let mut owns_dotdot = false;
                for logical in 0..src_blocks {
                    if self.map_tree_block(&src_raw, logical, overlay, pre, scratch)?
                        == Some(rd.dotdot_block)
                    {
                        owns_dotdot = true;
                        break;
                    }
                }
                if !owns_dotdot {
                    return Err(FsError::Invalid);
                }
                for (images, expected_parent) in
                    [(pre, intent.parent_ino), (post, rd.new_parent_ino)]
                {
                    self.read_virtual_block(journal, overlay, images, rd.dotdot_block, scratch)?;
                    let bytes = scratch.block();
                    let off = rd.dotdot_off as usize;
                    let head = bytes.get(off..off + 8).ok_or(FsError::Invalid)?;
                    let ino =
                        u32::from_le_bytes(head[..4].try_into().map_err(|_| FsError::Invalid)?);
                    if head[6] != 2
                        || bytes.get(off + 8..off + 10) != Some(b"..".as_slice())
                        || ino != expected_parent
                    {
                        return Err(FsError::Invalid);
                    }
                }
                // Walk `..` from `new_parent` on `pre` to prove `new_parent` is not
                // a descendant of `src_ino`.
                let max_steps = self.superblock.read().inodes_count.min(4096) as usize;
                let mut cur_ino = rd.new_parent_ino;
                let mut reached_root = false;
                for _ in 0..=max_steps {
                    if cur_ino == intent.new_ino {
                        return Err(FsError::Invalid);
                    }
                    if cur_ino == EXT2_ROOT_INO {
                        reached_root = true;
                        break;
                    }
                    let cur_target = self.inode_write_target(cur_ino)?;
                    self.read_virtual_block(journal, overlay, pre, cur_target.block, scratch)?;
                    let cur_raw = inode_from(scratch.block(), cur_target.start)?;
                    if (cur_raw.mode & EXT2_S_IFMT) != EXT2_S_IFDIR || cur_raw.links_count == 0 {
                        return Err(FsError::Invalid);
                    }
                    let cur_blocks = cur_raw.size_lo / self.block_size;
                    if cur_raw.size_lo == 0
                        || cur_raw.size_lo % self.block_size != 0
                        || cur_blocks as usize > MAX_OWNERSHIP_REFERENCES
                    {
                        return Err(FsError::Invalid);
                    }
                    let mut next_parent = 0u32;
                    for logical in 0..cur_blocks {
                        let physical = self
                            .map_tree_block(&cur_raw, logical, overlay, pre, scratch)?
                            .ok_or(FsError::Invalid)?;
                        self.read_virtual_block(journal, overlay, pre, physical, scratch)?;
                        let bytes = scratch.block();
                        let mut off = 0usize;
                        while off < bytes.len() {
                            let head = bytes.get(off..off + 8).ok_or(FsError::Invalid)?;
                            let ino = u32::from_le_bytes(
                                head[..4].try_into().map_err(|_| FsError::Invalid)?,
                            );
                            let len = usize::from(u16::from_le_bytes(
                                head[4..6].try_into().map_err(|_| FsError::Invalid)?,
                            ));
                            let end = off.checked_add(len).ok_or(FsError::Invalid)?;
                            let name_end = off
                                .checked_add(8 + usize::from(head[6]))
                                .ok_or(FsError::Invalid)?;
                            if len < 8 || len % 4 != 0 || end > bytes.len() || name_end > end {
                                return Err(FsError::Invalid);
                            }
                            if ino != 0 && &bytes[off + 8..name_end] == b".." {
                                next_parent = ino;
                                break;
                            }
                            off = end;
                        }
                        if next_parent != 0 {
                            break;
                        }
                    }
                    if next_parent == 0 || next_parent == cur_ino {
                        return Err(FsError::Invalid);
                    }
                    cur_ino = next_parent;
                }
                if !reached_root {
                    return Err(FsError::Invalid);
                }
            }
            return Ok(());
        }
        let removing = matches!(intent.kind, UNLINK | UNLINK_FREE | RENAME_OVERWRITE);
        let inserting = matches!(intent.kind, PUBLISH | HARD_LINK);
        if !removing && !inserting {
            return Ok(());
        }
        let ro_dest = if intent.kind == RENAME_OVERWRITE {
            let ro = decode_rename_overwrite(&intent.namespace)?;
            let src_target = self.inode_write_target(ro.src_ino)?;
            self.read_virtual_block(journal, overlay, pre, src_target.block, scratch)?;
            let src_raw = inode_from(scratch.block(), src_target.start)?;
            let dest_is_dir = (intent.namespace.old_child.mode & EXT2_S_IFMT) == EXT2_S_IFDIR;
            let src_is_dir = (src_raw.mode & EXT2_S_IFMT) == EXT2_S_IFDIR;
            if src_is_dir != dest_is_dir {
                return Err(FsError::Invalid);
            }
            let expected_src_ft = self.disk_dirent_type(match src_raw.mode & EXT2_S_IFMT {
                EXT2_S_IFREG => EXT2_FT_REG_FILE,
                EXT2_S_IFLNK => EXT2_FT_SYMLINK,
                EXT2_S_IFSOCK => EXT2_FT_SOCK,
                EXT2_S_IFDIR => EXT2_FT_DIR,
                _ => return Err(FsError::Invalid),
            });
            if src_raw.links_count < if src_is_dir { 2 } else { 1 }
                || src_raw.dtime != 0
                || src_raw.flags & (EXT2_IMMUTABLE_FL | EXT2_APPEND_FL) != 0
                || ro.new_dest_ft != expected_src_ft
            {
                return Err(FsError::Invalid);
            }
            if !dest_is_dir && (ro.dotdot_block != 0 || ro.dotdot_off != 0) {
                return Err(FsError::Invalid);
            }
            if ro.new_parent_ino != 0 && src_is_dir {
                self.check_directory_shape(&src_raw)?;
                let src_blocks = src_raw.size_lo / self.block_size;
                if src_raw.size_lo == 0
                    || src_raw.size_lo % self.block_size != 0
                    || src_blocks as usize > MAX_OWNERSHIP_REFERENCES
                {
                    return Err(FsError::Invalid);
                }
                let mut owns_dotdot = false;
                for logical in 0..src_blocks {
                    if self.map_tree_block(&src_raw, logical, overlay, pre, scratch)?
                        == Some(ro.dotdot_block)
                    {
                        owns_dotdot = true;
                        break;
                    }
                }
                if !owns_dotdot {
                    return Err(FsError::Invalid);
                }
                for (images, expected_parent) in
                    [(pre, intent.parent_ino), (post, ro.new_parent_ino)]
                {
                    self.read_virtual_block(journal, overlay, images, ro.dotdot_block, scratch)?;
                    let bytes = scratch.block();
                    let off = ro.dotdot_off as usize;
                    let head = bytes.get(off..off + 8).ok_or(FsError::Invalid)?;
                    let ino =
                        u32::from_le_bytes(head[..4].try_into().map_err(|_| FsError::Invalid)?);
                    if head[6] != 2
                        || bytes.get(off + 8..off + 10) != Some(b"..".as_slice())
                        || ino != expected_parent
                    {
                        return Err(FsError::Invalid);
                    }
                }
                // Walk `..` from `new_parent_ino` on `pre` to prove no cycle is created.
                let max_steps = self.superblock.read().inodes_count.min(4096) as usize;
                let mut cur_ino = ro.new_parent_ino;
                let mut reached_root = false;
                for _ in 0..=max_steps {
                    if cur_ino == ro.src_ino {
                        return Err(FsError::Invalid);
                    }
                    if cur_ino == EXT2_ROOT_INO {
                        reached_root = true;
                        break;
                    }
                    let cur_target = self.inode_write_target(cur_ino)?;
                    self.read_virtual_block(journal, overlay, pre, cur_target.block, scratch)?;
                    let cur_raw = inode_from(scratch.block(), cur_target.start)?;
                    if (cur_raw.mode & EXT2_S_IFMT) != EXT2_S_IFDIR || cur_raw.links_count == 0 {
                        return Err(FsError::Invalid);
                    }
                    let cur_blocks = cur_raw.size_lo / self.block_size;
                    if cur_raw.size_lo == 0
                        || cur_raw.size_lo % self.block_size != 0
                        || cur_blocks as usize > MAX_OWNERSHIP_REFERENCES
                    {
                        return Err(FsError::Invalid);
                    }
                    let mut next_parent = 0u32;
                    for logical in 0..cur_blocks {
                        let physical = self
                            .map_tree_block(&cur_raw, logical, overlay, pre, scratch)?
                            .ok_or(FsError::Invalid)?;
                        self.read_virtual_block(journal, overlay, pre, physical, scratch)?;
                        let bytes = scratch.block();
                        let mut off = 0usize;
                        while off < bytes.len() {
                            let head = bytes.get(off..off + 8).ok_or(FsError::Invalid)?;
                            let ino = u32::from_le_bytes(
                                head[..4].try_into().map_err(|_| FsError::Invalid)?,
                            );
                            let len = usize::from(u16::from_le_bytes(
                                head[4..6].try_into().map_err(|_| FsError::Invalid)?,
                            ));
                            let end = off.checked_add(len).ok_or(FsError::Invalid)?;
                            let name_end = off
                                .checked_add(8 + usize::from(head[6]))
                                .ok_or(FsError::Invalid)?;
                            if len < 8 || len % 4 != 0 || end > bytes.len() || name_end > end {
                                return Err(FsError::Invalid);
                            }
                            if ino != 0 && &bytes[off + 8..name_end] == b".." {
                                next_parent = ino;
                                break;
                            }
                            off = end;
                        }
                        if next_parent != 0 {
                            break;
                        }
                    }
                    if next_parent == 0 || next_parent == cur_ino {
                        return Err(FsError::Invalid);
                    }
                    cur_ino = next_parent;
                }
                if !reached_root {
                    return Err(FsError::Invalid);
                }
            }
            Some(ro)
        } else {
            None
        };
        let expected_old_ino = ro_dest.map_or(intent.new_ino, |ro| ro.src_ino);
        if removing {
            self.scan_namespace_links(
                journal,
                overlay,
                pre,
                LinkScan::Replay {
                    target: intent.new_ino,
                    expected: intent.namespace.old_child.links_count,
                },
                scratch,
            )?;
        }
        let parent = &intent.old_inode;
        let count = parent.size_lo / self.block_size;
        if parent.size_lo == 0
            || parent.size_lo % self.block_size != 0
            || count as usize > MAX_OWNERSHIP_REFERENCES
            || parent.flags & EXT2_INDEX_FL != 0
        {
            return Err(FsError::Invalid);
        }
        let cross_ro = ro_dest.filter(|ro| ro.new_parent_ino != 0);
        for (is_post, images, expected) in [
            (false, pre, usize::from(removing)),
            (true, post, usize::from(inserting)),
        ] {
            let mut found = 0;
            let mut found_dest = 0;
            for logical in 0..count {
                let physical = self
                    .map_tree_block(parent, logical, overlay, images, scratch)?
                    .ok_or(FsError::Invalid)?;
                self.read_virtual_block(journal, overlay, images, physical, scratch)?;
                let bytes = scratch.block();
                let mut off = 0;
                while off < bytes.len() {
                    let head = bytes.get(off..off + 8).ok_or(FsError::Invalid)?;
                    let ino =
                        u32::from_le_bytes(head[..4].try_into().map_err(|_| FsError::Invalid)?);
                    let len = usize::from(u16::from_le_bytes(
                        head[4..6].try_into().map_err(|_| FsError::Invalid)?,
                    ));
                    let end = off.checked_add(len).ok_or(FsError::Invalid)?;
                    let name_end = off
                        .checked_add(8 + usize::from(head[6]))
                        .ok_or(FsError::Invalid)?;
                    if len < 8 || len % 4 != 0 || end > bytes.len() || name_end > end {
                        return Err(FsError::Invalid);
                    }
                    if ino != 0
                        && bytes[off + 8..name_end]
                            == intent.rename_old_name[..usize::from(intent.rename_old_name_len)]
                    {
                        if ino != expected_old_ino
                            || physical != intent.physical
                            || off != intent.rename_dir_off as usize
                        {
                            return Err(FsError::Invalid);
                        }
                        found += 1;
                    }
                    if let Some(ro) = ro_dest.filter(|ro| ro.new_parent_ino == 0) {
                        if physical == ro.dest_dir_block && off == ro.dest_dir_off as usize {
                            let expected_dest_ino =
                                if is_post { ro.src_ino } else { intent.new_ino };
                            if ino != expected_dest_ino || head[6] == 0 {
                                return Err(FsError::Invalid);
                            }
                            found_dest += 1;
                        }
                    }
                    off = end;
                }
            }
            if found != expected || (ro_dest.is_some() && cross_ro.is_none() && found_dest != 1) {
                return Err(FsError::Invalid);
            }
        }
        if let Some(ro) = cross_ro {
            let np_target = self.inode_write_target(ro.new_parent_ino)?;
            self.read_virtual_block(journal, overlay, pre, np_target.block, scratch)?;
            let np_raw = inode_from(scratch.block(), np_target.start)?;
            self.check_directory_shape(&np_raw)?;
            let dest_is_dir = intent.namespace.old_child.mode & EXT2_S_IFMT == EXT2_S_IFDIR;
            let min_links = if dest_is_dir { 3 } else { 2 };
            if np_raw.links_count < min_links
                || np_raw.mtime != ro.old_new_parent_mtime
                || np_raw.ctime != ro.old_new_parent_ctime
                || np_raw.flags
                    & (EXT2_IMMUTABLE_FL
                        | EXT2_APPEND_FL
                        | EXT2_INDEX_FL
                        | EXT2_UNSUPPORTED_WRITE_LAYOUT_FL)
                    != 0
            {
                return Err(FsError::Invalid);
            }
            let np_count = np_raw.size_lo / self.block_size;
            if np_raw.size_lo == 0
                || np_raw.size_lo % self.block_size != 0
                || np_count as usize > MAX_OWNERSHIP_REFERENCES
            {
                return Err(FsError::Invalid);
            }
            for (is_post, images) in [(false, pre), (true, post)] {
                let mut found_dest = 0usize;
                for logical in 0..np_count {
                    let physical = self
                        .map_tree_block(&np_raw, logical, overlay, images, scratch)?
                        .ok_or(FsError::Invalid)?;
                    self.read_virtual_block(journal, overlay, images, physical, scratch)?;
                    let bytes = scratch.block();
                    let mut off = 0usize;
                    while off < bytes.len() {
                        let head = bytes.get(off..off + 8).ok_or(FsError::Invalid)?;
                        let ino =
                            u32::from_le_bytes(head[..4].try_into().map_err(|_| FsError::Invalid)?);
                        let len = usize::from(u16::from_le_bytes(
                            head[4..6].try_into().map_err(|_| FsError::Invalid)?,
                        ));
                        let end = off.checked_add(len).ok_or(FsError::Invalid)?;
                        let name_end = off
                            .checked_add(8 + usize::from(head[6]))
                            .ok_or(FsError::Invalid)?;
                        if len < 8 || len % 4 != 0 || end > bytes.len() || name_end > end {
                            return Err(FsError::Invalid);
                        }
                        if physical == ro.dest_dir_block && off == ro.dest_dir_off as usize {
                            let expected_dest_ino =
                                if is_post { ro.src_ino } else { intent.new_ino };
                            if ino != expected_dest_ino || head[6] == 0 {
                                return Err(FsError::Invalid);
                            }
                            found_dest += 1;
                        }
                        off = end;
                    }
                }
                if found_dest != 1 {
                    return Err(FsError::Invalid);
                }
            }
        }
        let expected_dest_parent_ino = cross_ro.map_or(intent.parent_ino, |ro| ro.new_parent_ino);
        let child = &intent.namespace.old_child;
        if child.mode & EXT2_S_IFMT == EXT2_S_IFDIR {
            let mut dot = false;
            let mut dotdot = false;
            if child.size_lo == 0
                || child.size_lo % self.block_size != 0
                || child.size_lo / self.block_size > MAX_OWNERSHIP_REFERENCES as u32
            {
                return Err(FsError::Invalid);
            }
            for logical in 0..child.size_lo / self.block_size {
                let physical = self
                    .map_tree_block(child, logical, overlay, pre, scratch)?
                    .ok_or(FsError::Invalid)?;
                self.read_virtual_block(journal, overlay, pre, physical, scratch)?;
                let bytes = scratch.block();
                let mut off = 0;
                while off < bytes.len() {
                    let head = bytes.get(off..off + 8).ok_or(FsError::Invalid)?;
                    let ino =
                        u32::from_le_bytes(head[..4].try_into().map_err(|_| FsError::Invalid)?);
                    let len = usize::from(u16::from_le_bytes(
                        head[4..6].try_into().map_err(|_| FsError::Invalid)?,
                    ));
                    let end = off.checked_add(len).ok_or(FsError::Invalid)?;
                    let name_end = off
                        .checked_add(8 + usize::from(head[6]))
                        .ok_or(FsError::Invalid)?;
                    if len < 8 || len % 4 != 0 || end > bytes.len() || name_end > end {
                        return Err(FsError::Invalid);
                    }
                    let name = &bytes[off + 8..name_end];
                    if ino != 0 {
                        if name == b"." && ino == intent.new_ino && !dot {
                            dot = true;
                        } else if name == b".." && ino == expected_dest_parent_ino && !dotdot {
                            dotdot = true;
                        } else {
                            return Err(FsError::Invalid);
                        }
                    }
                    off = end;
                }
            }
            if !dot || !dotdot {
                return Err(FsError::Invalid);
            }
        } else if intent.kind == PUBLISH && child.mode & EXT2_S_IFMT == EXT2_S_IFLNK {
            let len = child.size_lo as usize;
            if len == 0 || len >= self.block_size as usize {
                return Err(FsError::Invalid);
            }
            let bytes = if is_inline(child) {
                inline_bytes(child)
            } else {
                if child.blocks_lo != self.block_size / 512
                    || child.block[0] == 0
                    || child.block[1..].iter().any(|p| *p != 0)
                {
                    return Err(FsError::Invalid);
                }
                self.read_virtual_block(journal, overlay, pre, child.block[0], scratch)?;
                scratch.block()
            };
            if bytes[..len].contains(&0) || bytes[len] != 0 {
                return Err(FsError::Invalid);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
pub(super) fn assert_full_queue_enqueue_publishes_retry_before_overflow_mount(fs: &Arc<Ext2Fs>) {
    let saved_global_nonempty = RELEASED_NONEMPTY.load(Ordering::SeqCst);
    let mut queue = ReleasedOrphans {
        entries: [const { None }; RELEASE_CAPACITY],
        first: 0,
        len: 0,
        overflow_mounts: [const { None }; OVERFLOW_MOUNT_CAPACITY],
        overflow_first: 0,
        overflow_len: 0,
    };
    for ino in 1..=(RELEASE_CAPACITY as u32) {
        assert!(queue.enqueue_inner(fs, ino, false));
    }
    assert!(!fs.orphan_retry_pending());
    assert!(!queue.enqueue_inner(fs, (RELEASE_CAPACITY as u32) + 1, false));
    // Retry must already be published inside `enqueue` before any worker can
    // pop the recorded overflow mount entry.
    assert!(fs.orphan_retry_pending());
    for expected_ino in 1..=(RELEASE_CAPACITY as u32) {
        match queue.pop_work_inner(false) {
            Some(ReleasedWork::Inode(_, ino)) => assert_eq!(ino, expected_ino),
            _ => panic!("expected queued inode entry"),
        }
    }
    match queue.pop_work_inner(false) {
        Some(ReleasedWork::OverflowMount(owner)) => {
            let popped = owner.upgrade().expect("mount still live");
            assert!(Arc::ptr_eq(&popped, fs));
            assert!(popped.orphan_retry_pending());
        }
        _ => panic!("expected overflow mount entry after draining inode ring"),
    }
    assert!(queue.pop_work_inner(false).is_none());
    // Private queue operations must never disturb the live global wakeup flag.
    assert_eq!(
        RELEASED_NONEMPTY.load(Ordering::SeqCst),
        saved_global_nonempty
    );
}

#[cfg(test)]
pub(super) fn released_queue_total_len() -> usize {
    let q = RELEASED.lock();
    q.len + q.overflow_len
}

#[cfg(test)]
pub(super) fn reap_released_orphan_overflow_step(fs: &Arc<Ext2Fs>, ino: u32) -> bool {
    fs.reap_released_orphan_status(ino, false)
}
