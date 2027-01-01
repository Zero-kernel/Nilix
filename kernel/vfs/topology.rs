//! Admitted ownership edges with bounded-stack, allocation-free retirement.
use alloc::boxed::Box;
use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use mm::{allocation_charge_bytes, arc_charge_bytes, try_reserve_heap, HeapCharge, HeapClass};
use spin::{Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::context::OperationContext;
use crate::types::FsError;

static TOPOLOGY: RwLock<()> = RwLock::new(());
/// Monotonic VFS mutation sequence counter bumped on every `topology::write()`
/// acquire and release. Because every VFS structural and metadata mutator
/// (create, unlink, rename, mkdir, rmdir, link, symlink, mount, umount,
/// pivot_root, chmod, chown, setattr) holds `topology::write()`, an unchanged
/// sequence observed under two `topology::read()` guards proves zero VFS
/// structural or metadata mutations occurred in the interval.
static TOPOLOGY_SEQ: AtomicU64 = AtomicU64::new(1);
/// Monotonic VFS structural/directory-permission version counter for
/// `OPEN_PATH_CACHE`. Unlike `TOPOLOGY_SEQ`, non-directory inode metadata
/// updates (e.g., regular-file `chmod`) do not alter path resolution or
/// directory search bits, so cached path lookups stay valid across them.
static STRUCTURAL_SEQ: AtomicU64 = AtomicU64::new(1);
/// Monotonic generation bumped whenever directory DAC metadata (`chmod`, `chown`,
/// `utimens`, or untargeted topology writes) may have changed, ensuring lockless
/// RCU-walk never honors stale directory search permissions from `icache`.
static DIR_META_GEN: AtomicU64 = AtomicU64::new(1);
/// Set while an untargeted `topology::write()` transaction (mount, umount,
/// pivot_root, direct `setup()`, or unlocked-fs notification) is active so
/// in-transaction `resolve_at` calls do not repopulate `dcache`/`icache`.
static UNTARGETED_WRITE_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Count of in-flight userspace-blocking filesystem mutations (FUSE unlink /
/// rename / create / etc.) executing outside `TOPOLOGY`. Maintained by
/// [`unlocked_for_userspace_fs`] and [`WriteGuard::drop`] strictly across the
/// blocking RPC and subsequent [`notify_unlocked_mutation`] so commit-time
/// checks (such as single-file `move_mount`) can detect both completed
/// mutations (`STRUCTURAL_SEQ`) and still-in-flight RPCs.
static INFLIGHT_UNLOCKED_MUTATIONS: AtomicUsize = AtomicUsize::new(0);
/// Count of live `Mount` instances backed by a disk filesystem
/// (`FileSystem::is_disk_backed_fs() == true`). When non-zero, single-lock
/// fast-path mutations (`fast_*_abs`) and preflight-skip paths defer to the
/// unlocked per-entry mutation pipeline so disk/journal I/O never executes
/// under the global `TOPOLOGY` write spinlock.
static ACTIVE_DISK_FS_MOUNTS: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub(crate) fn inc_active_disk_fs_mounts() {
    // Bounded by live disk-backed mount instances, never an identity. lint-fetch-add: allow
    ACTIVE_DISK_FS_MOUNTS.fetch_add(1, Ordering::AcqRel);
}

#[inline]
pub(crate) fn dec_active_disk_fs_mounts() {
    ACTIVE_DISK_FS_MOUNTS.fetch_sub(1, Ordering::AcqRel);
}

#[inline]
pub(crate) fn has_active_disk_fs_mounts() -> bool {
    ACTIVE_DISK_FS_MOUNTS.load(Ordering::Acquire) != 0
}

/// RAII lifetime tracker attached to `Mount` so `ACTIVE_DISK_FS_MOUNTS` is
/// always paired 1:1 with mount construction and destruction (including OOM
/// rollback during `Arc::try_new`).
pub(crate) struct DiskFsMountTrack(bool);

impl DiskFsMountTrack {
    #[inline]
    pub(crate) fn new(is_disk_backed: bool) -> Self {
        if is_disk_backed {
            inc_active_disk_fs_mounts();
        }
        Self(is_disk_backed)
    }
}

impl Drop for DiskFsMountTrack {
    #[inline]
    fn drop(&mut self) {
        if self.0 {
            dec_active_disk_fs_mounts();
        }
    }
}

#[inline]
pub(crate) fn has_inflight_unlocked_mutations() -> bool {
    INFLIGHT_UNLOCKED_MUTATIONS.load(Ordering::Acquire) != 0
        || kernel_core::fuse_channel::has_inflight_structural_mutations()
}

/// Pending icache epoch bumped by a targeted write transaction (e.g. OverlayFS
/// full-cache invalidation under `topology::write_targeted()`), drained strictly
/// outside `TOPOLOGY` in `WriteGuard::drop` so strong inode refs never drop
/// under the topology write lock.
static TARGETED_DEFERRED_ICACHE_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Record an icache epoch bumped under `topology::write_targeted()` so
/// `WriteGuard::drop` retires stale cached inodes strictly after releasing
/// `TOPOLOGY`.
#[inline]
pub(crate) fn record_deferred_icache_epoch(epoch: u64) {
    let _ =
        TARGETED_DEFERRED_ICACHE_EPOCH.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            Some(cur.max(epoch))
        });
}

#[inline]
pub(crate) fn is_untargeted_write_active() -> bool {
    UNTARGETED_WRITE_ACTIVE.load(Ordering::Acquire)
}

#[inline]
pub(crate) fn sequence() -> u64 {
    TOPOLOGY_SEQ.load(Ordering::Acquire)
}

#[inline]
pub(crate) fn structural_sequence() -> u64 {
    STRUCTURAL_SEQ.load(Ordering::Acquire)
}

#[inline]
pub(crate) fn dir_meta_gen() -> u64 {
    DIR_META_GEN.load(Ordering::Acquire)
}

/// Begin a lockless RCU-walk seqlock read section without acquiring `TOPOLOGY.read()`.
///
/// Returns `Some((topo_seq, dir_meta_gen))` when no VFS writer is currently active
/// (`TOPOLOGY_SEQ` is odd and no untargeted write is in progress); returns `None`
/// under writer contention so the caller falls back to REF-walk.
#[inline]
pub(crate) fn try_begin_rcu_walk() -> Option<(u64, u64)> {
    let seq = TOPOLOGY_SEQ.load(Ordering::Acquire);
    if (seq & 1) == 0 || UNTARGETED_WRITE_ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    let dir_gen = DIR_META_GEN.load(Ordering::Acquire);
    Some((seq, dir_gen))
}

/// Validate that zero VFS structural or metadata mutations ran since `seq` was
/// sampled by [`try_begin_rcu_walk`].
#[inline]
pub(crate) fn validate_rcu_walk(seq: u64) -> bool {
    core::sync::atomic::fence(Ordering::Acquire);
    TOPOLOGY_SEQ.load(Ordering::Relaxed) == seq
}

/// RAII read guard over `TOPOLOGY`. Releasing the guard runs an uncapped,
/// non-blocking post-unlock handoff loop until global deferred namespace
/// retirements are clear or another active `TOPOLOGY` holder takes
/// responsibility upon its own guard drop.
pub(crate) struct ReadGuard {
    lock: Option<RwLockReadGuard<'static, ()>>,
}

impl Drop for ReadGuard {
    fn drop(&mut self) {
        drop(self.lock.take());
        drain_pending_global_ns_retirement_after_unlock();
    }
}

pub(crate) fn read() -> ReadGuard {
    ReadGuard {
        lock: Some(TOPOLOGY.read()),
    }
}

#[cfg(test)]
pub(crate) fn try_read() -> Option<ReadGuard> {
    Some(ReadGuard {
        lock: Some(TOPOLOGY.try_read()?),
    })
}

#[cfg(test)]
static TEST_RETIREMENT_WAIT_ENTERED: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
pub(crate) fn test_retirement_wait_entered_count() -> usize {
    TEST_RETIREMENT_WAIT_ENTERED.load(Ordering::Acquire)
}

#[cfg(test)]
#[inline]
pub(crate) fn is_write_locked() -> bool {
    TOPOLOGY.try_read().is_none()
}

// A long parent walk can give a waiting writer a chance to enter by
// unwinding its read transaction. Do not block new readers at read()
// itself: a nested read must still be able to finish under an outer guard.
static WAITING_WRITERS: AtomicUsize = AtomicUsize::new(0);

fn acquire_write() -> RwLockWriteGuard<'static, ()> {
    if let Some(lock) = TOPOLOGY.try_write() {
        return lock;
    }
    // Only live callers count, at most one per task. lint-fetch-add: allow
    WAITING_WRITERS.fetch_add(1, Ordering::AcqRel);
    let lock = TOPOLOGY.write();
    WAITING_WRITERS.fetch_sub(1, Ordering::Release);
    lock
}

pub(crate) fn should_restart_walk() -> bool {
    // Even sequences belong to an acquired writer. A lookup inside its
    // own mutation must finish even when a second writer is waiting.
    WAITING_WRITERS.load(Ordering::Acquire) != 0 && sequence() & 1 != 0
}

pub(crate) struct WriteGuard {
    lock: Option<RwLockWriteGuard<'static, ()>>,
    structural: bool,
    untargeted_cache_flush: bool,
    tracks_unlocked_mutation: bool,
    prev_structural_seq: u64,
    deferred: Mutex<[Option<(usize, Arc<dyn DeferredDrain>)>; 8]>,
}

impl WriteGuard {
    /// Returns the `STRUCTURAL_SEQ` value observed immediately before this
    /// write guard incremented it. Comparing against a sequence sampled under
    /// an earlier `topology::read()` proves zero structural writers ran in
    /// between.
    #[inline]
    pub(crate) fn prev_structural_sequence(&self) -> u64 {
        self.prev_structural_seq
    }
}

// Deferred global-VFS namespace peer-group retirement latch: set only when
// `VFS.remove_namespace_id()` runs while `TOPOLOGY` is already locked so
// `ReadGuard::drop()`, `WriteGuard::drop()`, and the post-enqueue handoff
// drain pending retired namespace tables immediately once `TOPOLOGY` unlocks.
static PENDING_GLOBAL_NS_RETIREMENT: AtomicBool = AtomicBool::new(false);

#[inline]
pub(crate) fn mark_pending_global_ns_retirement() {
    PENDING_GLOBAL_NS_RETIREMENT.store(true, Ordering::SeqCst);
}

#[cfg(test)]
pub(crate) static TEST_GLOBAL_RETIRE_DRAIN_HOOK: Mutex<Option<fn()>> = Mutex::new(None);

/// Guaranteed post-unlock handoff using raw `TOPOLOGY.try_write()` (never
/// recurses through `WriteGuard::drop()`). Loops until either
/// `PENDING_GLOBAL_NS_RETIREMENT` is clear or another active `TOPOLOGY` holder
/// takes responsibility for re-checking upon its own guard drop.
pub(crate) fn drain_pending_global_ns_retirement_after_unlock() {
    loop {
        core::sync::atomic::fence(Ordering::SeqCst);
        if !PENDING_GLOBAL_NS_RETIREMENT.load(Ordering::Acquire) {
            break;
        }
        let Some(raw_lock) = TOPOLOGY.try_write() else {
            // Another reader or writer holds `TOPOLOGY`; its own `ReadGuard`/
            // `WriteGuard` drop will re-check after unlocking.
            break;
        };
        // Monotonic VFS topology version counter, never an identity. lint-fetch-add: allow
        TOPOLOGY_SEQ.fetch_add(1, Ordering::Release);
        // Monotonic VFS structural version counter, never an identity. lint-fetch-add: allow
        STRUCTURAL_SEQ.fetch_add(1, Ordering::Release);
        // Monotonic directory DAC generation counter, never an identity. lint-fetch-add: allow
        DIR_META_GEN.fetch_add(1, Ordering::Release);
        UNTARGETED_WRITE_ACTIVE.store(true, Ordering::Release);
        crate::manager::operations::clear_open_path_cache();
        crate::cache::invalidate_dcache_all();
        let _ = crate::cache::bump_icache_epoch();
        while PENDING_GLOBAL_NS_RETIREMENT.swap(false, Ordering::AcqRel) {
            crate::manager::VFS.drain_pending_retired_ns_tables_under_write();
        }
        crate::cache::invalidate_dcache_all();
        let flush_icache_before_epoch = crate::cache::bump_icache_epoch();
        UNTARGETED_WRITE_ACTIVE.store(false, Ordering::Release);
        // Monotonic VFS topology version counter, never an identity. lint-fetch-add: allow
        TOPOLOGY_SEQ.fetch_add(1, Ordering::Release);
        // Monotonic VFS structural version counter, never an identity. lint-fetch-add: allow
        STRUCTURAL_SEQ.fetch_add(1, Ordering::Release);
        #[cfg(test)]
        {
            let hook = *TEST_GLOBAL_RETIRE_DRAIN_HOOK.lock();
            if let Some(f) = hook {
                f();
            }
        }
        drop(raw_lock);
        crate::cache::invalidate_icache_before(flush_icache_before_epoch);
    }
}

pub(crate) fn write() -> WriteGuard {
    let lock = acquire_write();
    // Monotonic VFS topology version counter, never an identity. lint-fetch-add: allow
    TOPOLOGY_SEQ.fetch_add(1, Ordering::Release);
    // Monotonic VFS structural version counter, never an identity. lint-fetch-add: allow
    let prev_structural_seq = STRUCTURAL_SEQ.fetch_add(1, Ordering::Release);
    // Monotonic directory DAC generation counter, never an identity. lint-fetch-add: allow
    DIR_META_GEN.fetch_add(1, Ordering::Release);
    // Invalidate per-CPU open-path cache and VFS dcache under the exclusive
    // topology write lock (zero strong inode drops), and bump the atomic
    // `icache` epoch so pre-existing cached inodes become immediately
    // unreachable while their actual strong-ref retirement runs strictly
    // outside `topology` on `WriteGuard::drop`.
    UNTARGETED_WRITE_ACTIVE.store(true, Ordering::Release);
    crate::manager::operations::clear_open_path_cache();
    crate::cache::invalidate_dcache_all();
    crate::cache::bump_icache_epoch();
    WriteGuard {
        lock: Some(lock),
        structural: true,
        untargeted_cache_flush: true,
        tracks_unlocked_mutation: false,
        prev_structural_seq,
        deferred: Mutex::new(core::array::from_fn(|_| None)),
    }
}

pub(crate) fn try_write() -> Option<WriteGuard> {
    let lock = TOPOLOGY.try_write()?;
    // Monotonic VFS topology version counter, never an identity. lint-fetch-add: allow
    TOPOLOGY_SEQ.fetch_add(1, Ordering::Release);
    // Monotonic VFS structural version counter, never an identity. lint-fetch-add: allow
    let prev_structural_seq = STRUCTURAL_SEQ.fetch_add(1, Ordering::Release);
    // Monotonic directory DAC generation counter, never an identity. lint-fetch-add: allow
    DIR_META_GEN.fetch_add(1, Ordering::Release);
    UNTARGETED_WRITE_ACTIVE.store(true, Ordering::Release);
    crate::manager::operations::clear_open_path_cache();
    crate::cache::invalidate_all();
    Some(WriteGuard {
        lock: Some(lock),
        structural: true,
        untargeted_cache_flush: true,
        tracks_unlocked_mutation: false,
        prev_structural_seq,
        deferred: Mutex::new(core::array::from_fn(|_| None)),
    })
}

/// Exclusive VFS structural write transaction for callers that perform explicit
/// targeted `dcache`/`icache` invalidation (`create`, `mkdir`, `mknod`,
/// `symlink`, `link`, `unlink`, `rmdir`, `rename`) strictly before mutating the
/// backend filesystem, keeping unrelated hot dentries and inodes warm.
pub(crate) fn write_targeted() -> WriteGuard {
    let lock = acquire_write();
    // Monotonic VFS topology version counter, never an identity. lint-fetch-add: allow
    TOPOLOGY_SEQ.fetch_add(1, Ordering::Release);
    // Monotonic VFS structural version counter, never an identity. lint-fetch-add: allow
    let prev_structural_seq = STRUCTURAL_SEQ.fetch_add(1, Ordering::Release);
    crate::manager::operations::clear_open_path_cache();
    WriteGuard {
        lock: Some(lock),
        structural: true,
        untargeted_cache_flush: false,
        tracks_unlocked_mutation: false,
        prev_structural_seq,
        deferred: Mutex::new(core::array::from_fn(|_| None)),
    }
}

/// Exclusive VFS write transaction for inode metadata mutations (`chmod`) that
/// bumps `TOPOLOGY_SEQ` (preserving `observe -> revalidate` consistency) without
/// flushing `OPEN_PATH_CACHE` unless `mark_structural()` is called (e.g. when
/// mutating a directory's permission bits).
pub(crate) fn write_inode_metadata() -> WriteGuard {
    let lock = acquire_write();
    // Monotonic VFS topology version counter, never an identity. lint-fetch-add: allow
    TOPOLOGY_SEQ.fetch_add(1, Ordering::Release);
    let prev_structural_seq = STRUCTURAL_SEQ.load(Ordering::Acquire);
    WriteGuard {
        lock: Some(lock),
        structural: false,
        untargeted_cache_flush: false,
        tracks_unlocked_mutation: false,
        prev_structural_seq,
        deferred: Mutex::new(core::array::from_fn(|_| None)),
    }
}

/// Construct a lock-free `WriteGuard` token for userspace-blocking filesystems
/// (FUSE) so `TOPOLOGY` spinlock is NEVER held while sleeping on daemon IPC.
/// Callers MUST invoke [`notify_unlocked_mutation`] after the FUSE RPC finishes
/// to advance `TOPOLOGY_SEQ` / `STRUCTURAL_SEQ` and flush `OPEN_PATH_CACHE`.
pub(crate) fn unlocked_for_userspace_fs() -> WriteGuard {
    // Only live callers count, at most one per task. lint-fetch-add: allow
    INFLIGHT_UNLOCKED_MUTATIONS.fetch_add(1, Ordering::AcqRel);
    WriteGuard {
        lock: None,
        structural: false,
        untargeted_cache_flush: false,
        tracks_unlocked_mutation: true,
        prev_structural_seq: STRUCTURAL_SEQ.load(Ordering::Acquire),
        deferred: Mutex::new(core::array::from_fn(|_| None)),
    }
}

/// Advance topology/structural sequence numbers and invalidate `OPEN_PATH_CACHE`
/// after a userspace-blocking filesystem mutation completes outside `TOPOLOGY`.
pub(crate) fn notify_unlocked_mutation() {
    let _guard = write();
}

/// Advance topology sequence (and directory metadata generation / open-path
/// cache when `structural` is true) after an unlocked disk-backed inode
/// metadata mutation (`chmod`, `chown`, `utimens`) completes outside `TOPOLOGY`.
pub(crate) fn notify_unlocked_metadata_mutation(structural: bool) {
    let mut guard = write_inode_metadata();
    if structural {
        guard.mark_structural();
    }
}

const DISK_META_LOCK_STRIPES: usize = 16;

static DISK_META_LOCKS: [AtomicU8; DISK_META_LOCK_STRIPES] =
    [const { AtomicU8::new(0) }; DISK_META_LOCK_STRIPES];

/// Striped zero-heap sleepable mutex serializing `stat() -> setattr()` on
/// persistent block-backed filesystems (`ext2`/`fat32`) without holding the
/// global `TOPOLOGY.write()` spinlock across synchronous disk/journal I/O.
pub(crate) struct DiskMetaLockGuard {
    stripe: usize,
}

impl Drop for DiskMetaLockGuard {
    #[inline]
    fn drop(&mut self) {
        if DISK_META_LOCKS[self.stripe].swap(0, Ordering::Release) == 2 {
            kernel_core::wait_key::notify_wait_key(kernel_core::wait_key::WaitKey::DiskMeta(
                self.stripe as u64,
            ));
        }
    }
}

pub(crate) fn lock_disk_inode_metadata(fs_id: u64, ino: u64) -> DiskMetaLockGuard {
    let mixed = fs_id
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(ino.wrapping_mul(0x517c_c1b7_2722_0a95));
    let stripe = ((mixed ^ (mixed >> 32)) as usize) & (DISK_META_LOCK_STRIPES - 1);
    let slot = &DISK_META_LOCKS[stripe];
    if slot
        .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
        .is_ok()
    {
        return DiskMetaLockGuard { stripe };
    }
    let wkey = kernel_core::wait_key::WaitKey::DiskMeta(stripe as u64);
    let wait_guard = kernel_core::wait_key::PollWaitGuard::try_acquire(&[wkey]);
    loop {
        if let Some(ref guard) = wait_guard {
            guard.prepare_scan();
        }
        if slot.swap(2, Ordering::Acquire) == 0 {
            return DiskMetaLockGuard { stripe };
        }
        if let Some(ref guard) = wait_guard {
            guard.wait_or_yield();
        } else {
            #[cfg(target_os = "none")]
            kernel_core::scheduler_hook::drain_and_force_reschedule();
            #[cfg(not(target_os = "none"))]
            core::hint::spin_loop();
        }
    }
}

trait DeferredDrain: Send + Sync {
    fn hold(&self);
    fn release(&self);
}

/// Late-reply callback attached to a `MutationContext` for userspace-blocking
/// (FUSE) namespace mutations.
pub(crate) type LateCompletionCallback = kernel_core::fuse_channel::FuseLateReplyCallback;

/// Owned, zero-allocation post-publication cleanup action (e.g. compensating
/// `FUSE_FORGET` after a synchronous post-RPC materialization failure) that
/// MUST execute strictly AFTER `commit_unlocked_plan` publishes any committed
/// creation event.
pub(crate) enum PostPublishCleanup {
    FuseReservedForget {
        reservation: kernel_core::fuse_channel::OwnedFuseForgetReservation,
        nodeid: u64,
    },
    FuseOwnedForget {
        node: kernel_core::fuse_channel::FuseFinalForgetNode,
        nodeid: u64,
    },
}

#[cfg(test)]
pub(crate) static TEST_POST_PUBLISH_CLEANUP_HOOK: Mutex<
    Option<alloc::boxed::Box<dyn FnMut() + Send>>,
> = Mutex::new(None);

impl PostPublishCleanup {
    pub(crate) fn run(self) {
        #[cfg(test)]
        {
            if let Some(cb) = TEST_POST_PUBLISH_CLEANUP_HOOK.lock().as_mut() {
                cb();
            }
        }
        match self {
            Self::FuseReservedForget {
                reservation,
                nodeid,
            } => reservation.commit_forget(nodeid, 1),
            Self::FuseOwnedForget { node, nodeid } => node.commit_forget(nodeid, 1),
        }
    }
}

struct DeferredPostPublishCleanup(Mutex<Option<PostPublishCleanup>>);

impl DeferredPostPublishCleanup {
    #[inline]
    fn new() -> Self {
        Self(Mutex::new(None))
    }

    #[inline]
    fn replace(&self, cleanup: PostPublishCleanup) {
        let prev = self.0.lock().replace(cleanup);
        if let Some(old) = prev {
            old.run();
        }
    }

    #[inline]
    fn run_pending(&self) {
        let pending = self.0.lock().take();
        if let Some(cleanup) = pending {
            cleanup.run();
        }
    }
}

impl Drop for DeferredPostPublishCleanup {
    fn drop(&mut self) {
        self.run_pending();
    }
}

/// Only a VFS write transaction can construct this token. Filesystem metadata
/// mutators use its prepared host IDs; none reread ambient credentials.
/// Carries backend partial/committed removal state for a single transaction.
pub struct MutationContext<'a> {
    _guard: &'a WriteGuard,
    pub uid: u32,
    pub gid: u32,
    /// True iff `uid`/`gid` came from mapped host credentials (false when the
    /// caller runs in an unmapped child user namespace, so callers like cgroupfs
    /// never mistake the `65534` fallback for an explicitly delegated `nobody` UID).
    mapped: bool,
    /// Set by backends (e.g. Ext2/Fat32) immediately after committing
    /// destination/victim removal so partial-failure error paths know
    /// authoritatively without an allocating recovery lookup.
    target_removed: AtomicBool,
    /// Set by backends immediately after committing removal of the rename
    /// source entry so error-path reconciliation knows authoritatively without
    /// an allocating recovery lookup even under heap exhaustion.
    source_removed: AtomicBool,
    /// Set by backends when an overwrite/rename transaction committed on disk
    /// before a post-commit journal error so error-path reconciliation updates
    /// both destination detaches and moved-source covered entries/exec handles.
    rename_committed: AtomicBool,
    /// Non-zero `fs_id` of a backend (e.g. RamFs) that synchronously notified
    /// leaf trackers under its own directory lock, so VFS post-commit
    /// publication skips duplicate notifications for THAT `fs_id` while still
    /// notifying distinct outer filesystem identities (e.g. OverlayFS over RamFs).
    leaf_tracker_notified_fs_id: AtomicU64,
    /// Set by userspace-blocking backends (FUSE) as soon as the daemon replies
    /// `Ok` to a create/mkdir/mknod/symlink/link RPC, independently of whether
    /// the reply carried a valid child nodeid or local inode insertion succeeded.
    create_succeeded: AtomicBool,
    /// Non-zero, non-root child nodeid recorded by backends when a new entry
    /// was durably linked/created before a post-commit error (e.g. FUSE local
    /// OOM or Ext2/FAT32 partial rename rollback failure).
    created_nodeid: AtomicU64,
    /// Optional late-reply callback attached on userspace-blocking (FUSE)
    /// namespace mutations so an interrupted in-flight RPC reconciles VFS
    /// state if the daemon eventually replies with success.
    late_completion: Mutex<Option<LateCompletionCallback>>,
    /// Shared rename-commit mirror attached alongside `late_completion` so
    /// `mark_rename_committed()` publishes directly to the late callback even
    /// if the callback executes concurrently before `rpc()` returns.
    late_rename_committed: Mutex<Option<alloc::sync::Arc<AtomicBool>>>,
    /// Optional post-publication compensating cleanup (e.g. `FUSE_FORGET`
    /// after a synchronous post-RPC local allocation/parse failure), drained
    /// strictly AFTER `commit_unlocked_plan` finishes (or on field `Drop`).
    post_publish_cleanup: DeferredPostPublishCleanup,
}

impl MutationContext<'_> {
    #[inline]
    pub(crate) fn mapped_uid(&self) -> Option<u32> {
        self.mapped.then_some(self.uid)
    }

    #[inline]
    pub(crate) fn mark_target_removed(&self) {
        self.target_removed.store(true, Ordering::Release);
    }

    #[inline]
    pub(crate) fn target_removed(&self) -> bool {
        self.target_removed.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn mark_source_removed(&self) {
        self.source_removed.store(true, Ordering::Release);
    }

    #[inline]
    pub(crate) fn source_removed(&self) -> bool {
        self.source_removed.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn mark_rename_committed(&self) {
        self.rename_committed.store(true, Ordering::Release);
        if let Some(ref flag) = *self.late_rename_committed.lock() {
            flag.store(true, Ordering::Release);
        }
    }

    #[inline]
    pub(crate) fn rename_committed(&self) -> bool {
        self.rename_committed.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn mark_leaf_tracker_notified(&self, fs_id: u64) {
        if fs_id != 0 {
            self.leaf_tracker_notified_fs_id
                .store(fs_id, Ordering::Release);
        }
    }

    #[inline]
    pub(crate) fn leaf_tracker_notified_for(&self, fs_id: u64) -> bool {
        fs_id != 0 && self.leaf_tracker_notified_fs_id.load(Ordering::Acquire) == fs_id
    }

    #[inline]
    pub(crate) fn mark_create_succeeded(&self) {
        self.create_succeeded.store(true, Ordering::Release);
    }

    #[inline]
    pub(crate) fn create_succeeded(&self) -> bool {
        self.create_succeeded.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn mark_create_committed(&self, nodeid: u64) {
        self.create_succeeded.store(true, Ordering::Release);
        if nodeid != 0 {
            self.created_nodeid.store(nodeid, Ordering::Release);
        }
    }

    #[inline]
    pub(crate) fn created_nodeid(&self) -> Option<u64> {
        let id = self.created_nodeid.load(Ordering::Acquire);
        (id != 0).then_some(id)
    }

    #[inline]
    pub(crate) fn set_late_completion(&self, cb: LateCompletionCallback) {
        *self.late_completion.lock() = Some(cb);
    }

    #[inline]
    pub(crate) fn set_late_rename_committed_flag(
        &self,
        flag: Option<alloc::sync::Arc<AtomicBool>>,
    ) {
        *self.late_rename_committed.lock() = flag;
    }

    #[inline]
    pub(crate) fn take_late_completion(&self) -> Option<LateCompletionCallback> {
        self.late_completion.lock().take()
    }

    #[inline]
    pub(crate) fn defer_post_publish_cleanup(&self, cleanup: PostPublishCleanup) {
        self.post_publish_cleanup.replace(cleanup);
    }

    #[inline]
    pub(crate) fn run_post_publish_cleanup(&self) {
        self.post_publish_cleanup.run_pending();
    }
}

impl WriteGuard {
    pub(crate) fn context<'a>(&'a self, authority: &OperationContext) -> MutationContext<'a> {
        MutationContext {
            _guard: self,
            uid: authority.fsuid.unwrap_or(65534),
            gid: authority.fsgid.unwrap_or(65534),
            mapped: authority.fsuid.is_some() && authority.fsgid.is_some(),
            target_removed: AtomicBool::new(false),
            source_removed: AtomicBool::new(false),
            rename_committed: AtomicBool::new(false),
            leaf_tracker_notified_fs_id: AtomicU64::new(0),
            create_succeeded: AtomicBool::new(false),
            created_nodeid: AtomicU64::new(0),
            late_completion: Mutex::new(None),
            late_rename_committed: Mutex::new(None),
            post_publish_cleanup: DeferredPostPublishCleanup::new(),
        }
    }

    /// Construct a `MutationContext` for inode creation, requiring both host
    /// `fsuid` and `fsgid` to be mapped in the caller's user namespace (returning
    /// `FsError::Overflow` / `EOVERFLOW` when unmapped, matching Linux
    /// `inode_init_owner`).
    pub(crate) fn try_create_context<'a>(
        &'a self,
        authority: &OperationContext,
    ) -> Result<MutationContext<'a>, crate::types::FsError> {
        let uid = authority.fsuid.ok_or(crate::types::FsError::Overflow)?;
        let gid = authority.fsgid.ok_or(crate::types::FsError::Overflow)?;
        Ok(MutationContext {
            _guard: self,
            uid,
            gid,
            mapped: true,
            target_removed: AtomicBool::new(false),
            source_removed: AtomicBool::new(false),
            rename_committed: AtomicBool::new(false),
            leaf_tracker_notified_fs_id: AtomicU64::new(0),
            create_succeeded: AtomicBool::new(false),
            created_nodeid: AtomicU64::new(0),
            late_completion: Mutex::new(None),
            late_rename_committed: Mutex::new(None),
            post_publish_cleanup: DeferredPostPublishCleanup::new(),
        })
    }

    /// Construct a `MutationContext` for inode creation on a specific mount,
    /// translating host `fsuid`/`fsgid` through the mount's idmap into on-disk
    /// filesystem IDs (returning `FsError::Overflow` / `EOVERFLOW` if unmapped).
    pub(crate) fn try_create_context_on_mount<'a>(
        &'a self,
        authority: &OperationContext,
        mount: &crate::path::Mount,
    ) -> Result<MutationContext<'a>, crate::types::FsError> {
        let host_uid = authority.fsuid.ok_or(crate::types::FsError::Overflow)?;
        let host_gid = authority.fsgid.ok_or(crate::types::FsError::Overflow)?;
        let uid = mount
            .map_uid_to_fs(host_uid)
            .ok_or(crate::types::FsError::Overflow)?;
        let gid = mount
            .map_gid_to_fs(host_gid)
            .ok_or(crate::types::FsError::Overflow)?;
        Ok(MutationContext {
            _guard: self,
            uid,
            gid,
            mapped: true,
            target_removed: AtomicBool::new(false),
            source_removed: AtomicBool::new(false),
            rename_committed: AtomicBool::new(false),
            leaf_tracker_notified_fs_id: AtomicU64::new(0),
            create_succeeded: AtomicBool::new(false),
            created_nodeid: AtomicU64::new(0),
            late_completion: Mutex::new(None),
            late_rename_committed: Mutex::new(None),
            post_publish_cleanup: DeferredPostPublishCleanup::new(),
        })
    }

    /// Explicit construction for boot and isolated filesystem fixtures.
    pub(crate) fn setup(&self, uid: u32, gid: u32) -> MutationContext<'_> {
        MutationContext {
            _guard: self,
            uid,
            gid,
            mapped: true,
            target_removed: AtomicBool::new(false),
            source_removed: AtomicBool::new(false),
            rename_committed: AtomicBool::new(false),
            leaf_tracker_notified_fs_id: AtomicU64::new(0),
            create_succeeded: AtomicBool::new(false),
            created_nodeid: AtomicU64::new(0),
            late_completion: Mutex::new(None),
            late_rename_committed: Mutex::new(None),
            post_publish_cleanup: DeferredPostPublishCleanup::new(),
        }
    }

    /// Upgrade an inode-metadata write guard to structural (flushing `OPEN_PATH_CACHE`
    /// and bumping `STRUCTURAL_SEQ`), used when `chmod` targets a directory.
    pub(crate) fn mark_structural(&mut self) {
        if !self.structural {
            self.structural = true;
            // Monotonic VFS structural version counter, never an identity. lint-fetch-add: allow
            STRUCTURAL_SEQ.fetch_add(1, Ordering::Release);
            // Monotonic directory DAC generation counter, never an identity. lint-fetch-add: allow
            DIR_META_GEN.fetch_add(1, Ordering::Release);
            crate::manager::operations::clear_open_path_cache();
        }
    }
}

impl Drop for WriteGuard {
    fn drop(&mut self) {
        let mut flush_icache_before_epoch: Option<u64> = None;
        if let Some(lock) = self.lock.take() {
            if self.structural {
                while PENDING_GLOBAL_NS_RETIREMENT.swap(false, Ordering::AcqRel) {
                    crate::manager::VFS.drain_pending_retired_ns_tables_under_write();
                }
            }
            if self.untargeted_cache_flush {
                crate::cache::invalidate_dcache_all();
                flush_icache_before_epoch = Some(crate::cache::bump_icache_epoch());
                UNTARGETED_WRITE_ACTIVE.store(false, Ordering::Release);
            }
            let targeted_epoch = TARGETED_DEFERRED_ICACHE_EPOCH.swap(0, Ordering::AcqRel);
            if targeted_epoch != 0 {
                flush_icache_before_epoch = Some(match flush_icache_before_epoch {
                    Some(e) => e.max(targeted_epoch),
                    None => targeted_epoch,
                });
            }
            // Monotonic VFS topology version counter, never an identity. lint-fetch-add: allow
            TOPOLOGY_SEQ.fetch_add(1, Ordering::Release);
            if self.structural {
                // Monotonic VFS structural version counter, never an identity. lint-fetch-add: allow
                STRUCTURAL_SEQ.fetch_add(1, Ordering::Release);
            }
            drop(lock);
            drain_pending_global_ns_retirement_after_unlock();
        }
        if self.tracks_unlocked_mutation {
            let prev = INFLIGHT_UNLOCKED_MUTATIONS.fetch_sub(1, Ordering::AcqRel);
            debug_assert!(prev > 0, "INFLIGHT_UNLOCKED_MUTATIONS underflow");
        }
        if let Some(min_epoch) = flush_icache_before_epoch {
            crate::cache::invalidate_icache_before(min_epoch);
        }
        for owner in self.deferred.get_mut().iter_mut() {
            if let Some((_, owner)) = owner.take() {
                owner.release();
            }
        }
    }
}

impl MutationContext<'_> {
    pub(crate) fn defer<T: ?Sized + Send + Sync + 'static>(
        &self,
        retirement: &Arc<Retirement<T>>,
    ) -> Result<(), FsError> {
        let key = Arc::as_ptr(retirement) as usize;
        let mut deferred = self._guard.deferred.lock();
        if deferred
            .iter()
            .flatten()
            .any(|(existing, _)| *existing == key)
        {
            return Ok(());
        }
        let slot = deferred
            .iter_mut()
            .find(|slot| slot.is_none())
            .ok_or(FsError::NoMem)?;
        retirement.hold();
        *slot = Some((key, retirement.clone()));
        Ok(())
    }
}

struct Link<T: ?Sized> {
    target: Option<Arc<T>>,
    next: Option<Box<Link<T>>>,
    charge: Option<HeapCharge>,
}

struct State<T: ?Sized> {
    head: Option<Box<Link<T>>>,
    draining: bool,
    holds: usize,
}

pub(crate) struct Retirement<T: ?Sized> {
    state: Mutex<State<T>>,
    class: HeapClass,
    _charge: HeapCharge,
}

impl<T: ?Sized> Retirement<T> {
    pub(crate) fn try_new(class: HeapClass) -> Result<Arc<Self>, FsError> {
        let bytes = arc_charge_bytes::<Self>().map_err(|_| FsError::NoMem)?;
        let reservation = try_reserve_heap(class, bytes).map_err(|_| FsError::NoMem)?;
        let charge = reservation.commit().map_err(|_| FsError::NoMem)?;
        Arc::try_new(Self {
            state: Mutex::new(State {
                head: None,
                draining: false,
                holds: 0,
            }),
            class,
            _charge: charge,
        })
        .map_err(|_| FsError::NoMem)
    }

    #[inline]
    fn wait_key(&self) -> kernel_core::wait_key::WaitKey {
        kernel_core::wait_key::WaitKey::FsShutdown((self as *const Self as *const ()) as u64)
    }

    #[inline]
    fn notify_idle(&self) {
        kernel_core::wait_key::notify_wait_key_direct(self.wait_key());
    }

    /// Return `true` iff zero deferred holds are active, no drain is running,
    /// and no retired edges remain queued.
    #[inline]
    pub(crate) fn is_idle(&self) -> bool {
        let state = self.state.lock();
        state.holds == 0 && !state.draining && state.head.is_none()
    }

    /// Acquire a scoped retirement hold preventing [`Self::is_idle`] from
    /// reporting idle until the returned [`RetirementHold`] is dropped (used by
    /// `MNT_DETACH` while dropping temporary unlinked `Arc<Mount>` references
    /// outside `TOPOLOGY` before any blocking `shutdown_sync()`).
    pub(crate) fn acquire_hold(self: &Arc<Self>) -> RetirementHold<T>
    where
        T: Send + Sync + 'static,
    {
        DeferredDrain::hold(&**self);
        RetirementHold {
            retirement: Arc::clone(self),
        }
    }

    /// Sleepably wait (outside all topology and mount-view spinlocks) until
    /// every active deferred hold and pending retired edge has finished
    /// draining, mirroring [`crate::path::FsLifecycle::wait_while`].
    /// Caller MUST NOT hold `TOPOLOGY` or any `MountView` lock.
    pub(crate) fn wait_until_drained(&self) {
        if self.is_idle() {
            return;
        }
        #[cfg(test)]
        {
            // lint-fetch-add: allow
            TEST_RETIREMENT_WAIT_ENTERED.fetch_add(1, Ordering::AcqRel);
        }
        let key = self.wait_key();
        let guard = kernel_core::wait_key::PollWaitGuard::try_acquire(&[key]);
        loop {
            if let Some(ref g) = guard {
                g.prepare_scan();
            }
            if self.is_idle() {
                return;
            }
            if let Some(ref g) = guard {
                g.wait_or_yield();
            } else {
                #[cfg(target_os = "none")]
                kernel_core::scheduler_hook::drain_and_force_reschedule();
                #[cfg(not(target_os = "none"))]
                core::hint::spin_loop();
            }
        }
    }

    fn retire(&self, mut link: Box<Link<T>>) {
        {
            let mut state = self.state.lock();
            link.next = state.head.take();
            state.head = Some(link);
            if state.draining || state.holds != 0 {
                return;
            }
            state.draining = true;
        }
        self.drain();
    }

    fn drain(&self) {
        // This strong borrow keeps the coordinator alive through every nested
        // node Drop. A nested retirement only enqueues into this drainer.
        let mut became_idle = false;
        loop {
            let mut link = {
                let mut state = self.state.lock();
                if state.holds != 0 {
                    state.draining = false;
                    break;
                }
                match state.head.take() {
                    Some(mut link) => {
                        state.head = link.next.take();
                        link
                    }
                    None => {
                        state.draining = false;
                        became_idle = true;
                        break;
                    }
                }
            };
            // Moving fields out of *Box does not free its backing allocation
            // until the Box scope ends. Empty it, then explicitly deallocate
            // before making either the target or its charge available to Drop.
            let target = link.target.take();
            let charge = link
                .charge
                .take()
                .expect("retired VFS edge lost its charge");
            debug_assert!(link.next.is_none());
            drop(link);
            drop(target);
            drop(charge);
        }
        if became_idle {
            self.notify_idle();
        }
    }
}

impl<T: ?Sized + Send + Sync + 'static> DeferredDrain for Retirement<T> {
    fn hold(&self) {
        let mut state = self.state.lock();
        state.holds = state
            .holds
            .checked_add(1)
            .expect("VFS retirement hold overflow");
    }

    fn release(&self) {
        let (should_drain, became_idle) = {
            let mut state = self.state.lock();
            state.holds = state
                .holds
                .checked_sub(1)
                .expect("VFS retirement hold underflow");
            if state.holds != 0 || state.draining {
                (false, false)
            } else if state.head.is_none() {
                (false, true)
            } else {
                state.draining = true;
                (true, false)
            }
        };
        if should_drain {
            self.drain();
        } else if became_idle {
            self.notify_idle();
        }
    }
}

/// Scoped RAII hold keeping a [`Retirement`] non-idle while a caller drops
/// unlinked topology objects outside `TOPOLOGY`, releasing and notifying
/// waiters automatically on drop.
pub(crate) struct RetirementHold<T: ?Sized + Send + Sync + 'static> {
    retirement: Arc<Retirement<T>>,
}

impl<T: ?Sized + Send + Sync + 'static> Drop for RetirementHold<T> {
    fn drop(&mut self) {
        DeferredDrain::release(&*self.retirement);
    }
}

/// Every strong topology edge owns the worklist allocation needed by its final
/// drop. No Vec growth, recursive Arc-chain drain, or strong-count guess occurs.
pub(crate) struct Edge<T: ?Sized> {
    link: Option<Box<Link<T>>>,
    retirement: Arc<Retirement<T>>,
}

impl<T: ?Sized> Edge<T> {
    pub(crate) fn try_new(
        target: Arc<T>,
        retirement: &Arc<Retirement<T>>,
    ) -> Result<Self, FsError> {
        let bytes = allocation_charge_bytes(
            core::mem::size_of::<Link<T>>(),
            core::mem::align_of::<Link<T>>(),
        )
        .map_err(|_| FsError::NoMem)?;
        let reservation = try_reserve_heap(retirement.class, bytes).map_err(|_| FsError::NoMem)?;
        let charge = reservation.commit().map_err(|_| FsError::NoMem)?;
        let link = Box::try_new(Link {
            target: Some(target),
            next: None,
            charge: Some(charge),
        })
        .map_err(|_| FsError::NoMem)?;
        Ok(Self {
            link: Some(link),
            retirement: retirement.clone(),
        })
    }

    pub(crate) fn target(&self) -> &Arc<T> {
        self.link.as_ref().unwrap().target.as_ref().unwrap()
    }

    /// A detached directory reuses its former downward edge as an upward edge.
    /// Caller pins the old target independently until after topology unlock.
    pub(crate) fn replace_target(&mut self, target: Arc<T>) -> Arc<T> {
        self.link.as_mut().unwrap().target.replace(target).unwrap()
    }
}

impl<T: ?Sized> Drop for Edge<T> {
    fn drop(&mut self) {
        if let Some(link) = self.link.take() {
            self.retirement.retire(link);
        }
    }
}

impl<T: ?Sized> core::ops::Deref for Edge<T> {
    type Target = Arc<T>;
    fn deref(&self) -> &Self::Target {
        self.target()
    }
}

#[cfg(all(test, feature = "host_harness"))]
mod tests {
    use super::*;
    use crate::allocation_probe::{CHARGED_AT_FREE, FREED, TRACKED};
    use core::sync::atomic::Ordering;

    struct Target;
    impl Drop for Target {
        fn drop(&mut self) {
            assert_eq!(
                FREED.load(Ordering::Acquire),
                1,
                "actual edge allocation must be freed before target destruction"
            );
        }
    }

    #[test]
    fn edge_box_is_deallocated_before_target_and_admission_release() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let baseline = mm::heap_class_snapshot(HeapClass::Vfs);
        let retirement = Retirement::try_new(HeapClass::Vfs).unwrap();
        let edge = Edge::try_new(Arc::new(Target), &retirement).unwrap();
        let live = mm::heap_class_snapshot(HeapClass::Vfs);
        FREED.store(0, Ordering::Release);
        CHARGED_AT_FREE.store(0, Ordering::Release);
        TRACKED.store(
            edge.link.as_deref().unwrap() as *const Link<Target> as usize,
            Ordering::Release,
        );
        drop(edge);
        TRACKED.store(0, Ordering::Release);
        assert_eq!(
            CHARGED_AT_FREE.load(Ordering::Acquire),
            live.committed_bytes,
            "edge credit must still be reserved when the actual allocator frees its storage"
        );
        drop(retirement);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Vfs), baseline);
    }
}
