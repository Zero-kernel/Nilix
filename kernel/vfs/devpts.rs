//! Pseudo-terminal slave filesystem (`devpts`, mounted at `/dev/pts`).
//!
//! Dynamically exposes live PTY slave character device nodes `/dev/pts/<N>`
//! (major 136, minor `N`) backed by `kernel_core::pty`.

use crate::topology::MutationContext;
use crate::traits::{FileSystem, Inode, PreparedFileHandle};
use crate::types::{DirEntry, FileMode, FileType, FsError, OpenFlags, SetAttr, Stat, TimeSpec};
use alloc::string::String;
use alloc::sync::{Arc, Weak};
use core::any::Any;
use core::fmt::Write as _;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use kernel_core::pty::{self, DEVPTS_MAJOR, MAX_PTYS, PTMX_MAJOR, PTMX_MINOR};
use kernel_core::FileDescriptor;
use mm::{arc_charge_bytes, try_reserve_heap, AdmittedVec, HeapCharge, HeapClass};

/// Non-colliding inode number for `<devpts>/ptmx` (root is `1`, slaves are `2..2+MAX_PTYS`).
const DEVPTS_PTMX_INO: u64 = 2 + MAX_PTYS as u64;

/// Mount options governing a single `devpts` filesystem instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DevPtsOptions {
    /// Optional forced host UID for newly allocated PTY slave nodes (`uid=`).
    pub uid: Option<u32>,
    /// Optional forced host GID for newly allocated PTY slave nodes (`gid=`).
    pub gid: Option<u32>,
    /// Permission bits for newly allocated PTY slave nodes (`mode=`, default `0o600`).
    pub mode: u16,
    /// Permission bits for `<devpts>/ptmx` (`ptmxmode=`, default `0o000`).
    pub ptmxmode: u16,
    /// Per-instance PTY cap (`max=`, default `MAX_PTYS`).
    pub max_ptys: usize,
    /// Host UID owning the `<devpts>` root directory (defaults to mounter userns root).
    pub root_uid: u32,
    /// Host GID owning the `<devpts>` root directory (defaults to mounter userns root).
    pub root_gid: u32,
    /// Host UID owning `<devpts>/ptmx` (initialized to `root_uid`, mutable via `chown`).
    pub ptmx_uid: u32,
    /// Host GID owning `<devpts>/ptmx` (initialized to `root_gid`, mutable via `chown`).
    pub ptmx_gid: u32,
}

impl Default for DevPtsOptions {
    fn default() -> Self {
        Self {
            uid: None,
            gid: None,
            mode: 0o600,
            ptmxmode: 0o000,
            max_ptys: MAX_PTYS,
            root_uid: 0,
            root_gid: 0,
            ptmx_uid: 0,
            ptmx_gid: 0,
        }
    }
}

static PRIMARY_DEVPTS: spin::Mutex<Weak<DevPtsFs>> = spin::Mutex::new(Weak::new());
static DEVPTS_INSTANCES: spin::Mutex<AdmittedVec<Weak<DevPtsFs>>> =
    spin::Mutex::new(AdmittedVec::new(HeapClass::Vfs));
static EXTERNAL_PTMX_ACTIVE: AtomicUsize = AtomicUsize::new(0);
static EXTERNAL_PTMX_TRACKERS: spin::Mutex<AdmittedVec<Weak<spin::Mutex<ExternalPtmxLeafState>>>> =
    spin::Mutex::new(AdmittedVec::new(HeapClass::Vfs));

struct ExternalPtmxLeafState {
    fs_id: u64,
    parent_ino: u64,
    ptmx_ino: u64,
    leaf: Option<crate::traits::PinnedLeafName>,
    generation: u64,
    invalidated: bool,
    moved: bool,
    /// When `true` (mount-placement / `O_PATH` entry trackers), cross-directory
    /// renames and `RENAME_EXCHANGE` update `(parent_ino, leaf)` in place
    /// instead of invalidating the tracker. External `devpts` `ptmx` trackers
    /// set this to `false` so moving `ptmx` away from sibling `pts` fails closed.
    follow_cross_dir: bool,
}

struct ExternalPtmxLeafTrackInner {
    state: Option<Arc<spin::Mutex<ExternalPtmxLeafState>>>,
    registered: AtomicBool,
    _heap_charge: HeapCharge,
}

#[derive(Clone)]
pub(crate) struct ExternalPtmxLeafTrack {
    inner: Arc<ExternalPtmxLeafTrackInner>,
}

impl ExternalPtmxLeafTrack {
    pub(crate) fn current_leaf_with_gen(&self) -> Option<(u64, crate::traits::PinnedLeafName)> {
        let st = self.inner.state.as_ref()?.lock();
        if st.invalidated {
            return None;
        }
        Some((st.generation, st.leaf?))
    }

    /// Atomically snapshot `(parent_ino, leaf, generation)` while live; returns
    /// `None` once invalidated by unlink or overwrite.
    pub(crate) fn snapshot_location(&self) -> Option<(u64, crate::traits::PinnedLeafName, u64)> {
        let st = self.inner.state.as_ref()?.lock();
        if st.invalidated {
            return None;
        }
        Some((st.parent_ino, st.leaf?, st.generation))
    }

    pub(crate) fn is_invalidated(&self) -> bool {
        self.inner
            .state
            .as_ref()
            .is_none_or(|s| s.lock().invalidated)
    }

    /// Return `true` only while the tracked link has neither been invalidated
    /// (unlinked/overwritten) nor moved/exchanged away since registration.
    pub(crate) fn is_unmoved_original(&self) -> bool {
        self.inner.state.as_ref().is_some_and(|s| {
            let st = s.lock();
            !st.invalidated && !st.moved
        })
    }
}

/// Verify that `track`'s live leaf still resolves to `ptmx` under `parent_inode`.
/// Retries if a concurrent same-directory rename updated `track` between reading
/// the leaf snapshot and running `fs.lookup()`. Fails closed with `NoSuchDevice`
/// if `track` was invalidated or moved to a different parent directory.
pub(crate) fn verify_tracked_ptmx_leaf(
    track: &ExternalPtmxLeafTrack,
    locks: &mut crate::path::ViewLock<'_>,
    blocking: bool,
    fs: &Arc<dyn FileSystem>,
    parent_inode: &Arc<dyn Inode>,
    ptmx: &Arc<dyn Inode>,
) -> Result<(), FsError> {
    let expected_parent_ino = parent_inode.ino();
    for _ in 0..8 {
        let Some((cur_parent_ino, leaf, gen)) = track.snapshot_location() else {
            return Err(FsError::NoSuchDevice);
        };
        if cur_parent_ino != expected_parent_ino {
            return Err(FsError::NoSuchDevice);
        }
        let Some(leaf_str) = leaf.as_str() else {
            return Err(FsError::NoSuchDevice);
        };
        match locks.with_released_if(blocking, || fs.lookup(parent_inode, leaf_str)) {
            Ok(cur) if cur.ino() == ptmx.ino() && cur.fs_id() == ptmx.fs_id() => {
                match track.snapshot_location() {
                    Some((parent2, _, gen2)) if parent2 == expected_parent_ino && gen2 == gen => {
                        return Ok(());
                    }
                    Some((parent2, _, _)) if parent2 == expected_parent_ino => continue,
                    _ => return Err(FsError::NoSuchDevice),
                }
            }
            Ok(_) | Err(FsError::NotFound | FsError::NotDir) => {
                if track
                    .snapshot_location()
                    .is_some_and(|(parent2, _, gen2)| parent2 == expected_parent_ino && gen2 != gen)
                {
                    continue;
                }
                return Err(FsError::NoSuchDevice);
            }
            Err(err) => return Err(err),
        }
    }
    Err(FsError::NoSuchDevice)
}

impl Drop for ExternalPtmxLeafTrackInner {
    fn drop(&mut self) {
        let dropped = self.state.take();
        if !self.registered.load(Ordering::Acquire) {
            drop(dropped);
            return;
        }
        // Hold `EXTERNAL_PTMX_TRACKERS` while dropping the final strong `Arc`
        // so no concurrent notifier can upgrade it, then purge the dead `Weak`
        // before `_heap_charge` releases its admitted accounting.
        let mut trackers = EXTERNAL_PTMX_TRACKERS.lock();
        drop(dropped);
        trackers.retain(|w| w.strong_count() > 0);
        EXTERNAL_PTMX_ACTIVE.fetch_sub(1, Ordering::Release);
    }
}

pub(crate) fn register_external_ptmx_tracker(
    fs_id: u64,
    parent_ino: u64,
    ptmx_ino: u64,
    leaf: Option<crate::traits::PinnedLeafName>,
) -> Result<ExternalPtmxLeafTrack, FsError> {
    register_leaf_tracker_inner(fs_id, parent_ino, ptmx_ino, leaf, false)
}

pub(crate) struct PreparedExternalPtmxLeafTrack {
    inner: Arc<ExternalPtmxLeafTrackInner>,
}

impl PreparedExternalPtmxLeafTrack {
    /// Pre-allocate and pre-register an inert tracker slot BEFORE publishing a
    /// new directory entry so post-create activation is infallible and never
    /// leaves an untracked file behind on VFS heap exhaustion.
    pub(crate) fn try_new() -> Result<Self, FsError> {
        let track = register_leaf_tracker_inner(0, 0, 0, None, true)?;
        Ok(Self { inner: track.inner })
    }

    /// Infallibly bind this pre-registered slot to the newly published link
    /// while the caller still holds the creation lock (`topology` or
    /// `UnlockedEntryGuard`).
    pub(crate) fn activate(
        self,
        fs_id: u64,
        parent_ino: u64,
        ptmx_ino: u64,
        leaf: crate::traits::PinnedLeafName,
    ) -> ExternalPtmxLeafTrack {
        if let Some(state) = self.inner.state.as_ref() {
            let mut st = state.lock();
            st.fs_id = fs_id;
            st.parent_ino = parent_ino;
            st.ptmx_ino = ptmx_ino;
            st.leaf = Some(leaf);
            st.generation = 0;
            st.invalidated = false;
            st.moved = false;
            st.follow_cross_dir = true;
        }
        ExternalPtmxLeafTrack { inner: self.inner }
    }
}

/// Register a dentry tracker for single-file mountpoints or `O_PATH` handles
/// that follows both same-directory and cross-directory renames/exchanges while
/// still invalidating immediately on unlink or overwrite.
pub(crate) fn register_mount_leaf_tracker(
    fs_id: u64,
    parent_ino: u64,
    ptmx_ino: u64,
    leaf: Option<crate::traits::PinnedLeafName>,
) -> Result<ExternalPtmxLeafTrack, FsError> {
    register_leaf_tracker_inner(fs_id, parent_ino, ptmx_ino, leaf, true)
}

fn register_leaf_tracker_inner(
    fs_id: u64,
    parent_ino: u64,
    ptmx_ino: u64,
    leaf: Option<crate::traits::PinnedLeafName>,
    follow_cross_dir: bool,
) -> Result<ExternalPtmxLeafTrack, FsError> {
    let state_bytes =
        arc_charge_bytes::<spin::Mutex<ExternalPtmxLeafState>>().map_err(|_| FsError::NoMem)?;
    let inner_bytes =
        arc_charge_bytes::<ExternalPtmxLeafTrackInner>().map_err(|_| FsError::NoMem)?;
    let charge_bytes = state_bytes.checked_add(inner_bytes).ok_or(FsError::NoMem)?;
    let reservation = try_reserve_heap(HeapClass::Vfs, charge_bytes).map_err(|_| FsError::NoMem)?;
    let charge = reservation.commit().map_err(|_| FsError::NoMem)?;
    let state = Arc::try_new(spin::Mutex::new(ExternalPtmxLeafState {
        fs_id,
        parent_ino,
        ptmx_ino,
        leaf,
        generation: 0,
        invalidated: leaf.is_none(),
        moved: false,
        follow_cross_dir,
    }))
    .map_err(|_| FsError::NoMem)?;
    let weak_state = Arc::downgrade(&state);
    // Allocate `inner` BEFORE taking `EXTERNAL_PTMX_TRACKERS` so an allocation
    // failure drops `ExternalPtmxLeafTrackInner` with `registered == false`
    // and never re-enters `EXTERNAL_PTMX_TRACKERS.lock()`.
    let inner = Arc::try_new(ExternalPtmxLeafTrackInner {
        state: Some(state),
        registered: AtomicBool::new(false),
        _heap_charge: charge,
    })
    .map_err(|_| FsError::NoMem)?;
    {
        let mut trackers = EXTERNAL_PTMX_TRACKERS.lock();
        trackers.retain(|w| w.strong_count() > 0);
        trackers.try_push(weak_state).map_err(|_| FsError::NoMem)?;
        if EXTERNAL_PTMX_ACTIVE
            .fetch_update(Ordering::Release, Ordering::Relaxed, |v| v.checked_add(1))
            .is_err()
        {
            let _ = trackers.pop();
            return Err(FsError::NoMem);
        }
        inner.registered.store(true, Ordering::Release);
    }
    Ok(ExternalPtmxLeafTrack { inner })
}

#[inline]
fn leaf_name_matches(stored: Option<&str>, target: &str, case_insensitive: bool) -> bool {
    match stored {
        Some(s) if case_insensitive => s.eq_ignore_ascii_case(target),
        Some(s) => s == target,
        None => false,
    }
}

/// Update tracked external `ptmx` open descriptors and single-file mount/O_PATH
/// trackers when an entry is unlinked.
pub(crate) fn notify_external_ptmx_unlink(
    fs_id: u64,
    parent_ino: u64,
    name: &str,
    unlinked_ino: u64,
    case_insensitive: bool,
) {
    if EXTERNAL_PTMX_ACTIVE.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut trackers = EXTERNAL_PTMX_TRACKERS.lock();
    trackers.retain(|w| {
        let Some(arc) = w.upgrade() else {
            return false;
        };
        let mut st = arc.lock();
        if !st.invalidated
            && st.fs_id == fs_id
            && st.parent_ino == parent_ino
            && st.ptmx_ino == unlinked_ino
            && leaf_name_matches(
                st.leaf.as_ref().and_then(|l| l.as_str()),
                name,
                case_insensitive,
            )
        {
            st.invalidated = true;
            st.leaf = None;
        }
        true
    });
}

/// Update tracked external `ptmx` open descriptors and single-file mount/O_PATH
/// trackers when an entry is renamed (and invalidate any tracked entry
/// overwritten as the rename destination victim).
#[allow(clippy::too_many_arguments)]
pub(crate) fn notify_external_ptmx_rename(
    fs_id: u64,
    old_parent_ino: u64,
    old_name: &str,
    new_parent_ino: u64,
    new_name: &str,
    moved_ino: u64,
    victim_ino: Option<u64>,
    case_insensitive: bool,
) {
    if EXTERNAL_PTMX_ACTIVE.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut trackers = EXTERNAL_PTMX_TRACKERS.lock();
    trackers.retain(|w| {
        let Some(arc) = w.upgrade() else {
            return false;
        };
        let mut st = arc.lock();
        if !st.invalidated && st.fs_id == fs_id {
            if victim_ino == Some(st.ptmx_ino)
                && st.parent_ino == new_parent_ino
                && leaf_name_matches(
                    st.leaf.as_ref().and_then(|l| l.as_str()),
                    new_name,
                    case_insensitive,
                )
            {
                st.invalidated = true;
                st.leaf = None;
            } else if st.parent_ino == old_parent_ino
                && st.ptmx_ino == moved_ino
                && leaf_name_matches(
                    st.leaf.as_ref().and_then(|l| l.as_str()),
                    old_name,
                    case_insensitive,
                )
            {
                if old_parent_ino == new_parent_ino || st.follow_cross_dir {
                    st.parent_ino = new_parent_ino;
                    st.leaf = crate::traits::PinnedLeafName::from_path(new_name);
                    st.generation = st.generation.wrapping_add(1);
                    st.moved = true;
                    if st.leaf.is_none() {
                        st.invalidated = true;
                    }
                } else {
                    st.invalidated = true;
                    st.moved = true;
                    st.leaf = None;
                }
            }
        }
        true
    });
}

/// Update tracked external `ptmx` open descriptors and single-file mount/O_PATH
/// trackers when two entries are atomically swapped via `RENAME_EXCHANGE`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn notify_external_ptmx_rename_exchange(
    fs_id: u64,
    parent_a: u64,
    name_a: &str,
    ino_a: u64,
    parent_b: u64,
    name_b: &str,
    ino_b: u64,
    case_insensitive: bool,
) {
    if EXTERNAL_PTMX_ACTIVE.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut trackers = EXTERNAL_PTMX_TRACKERS.lock();
    trackers.retain(|w| {
        let Some(arc) = w.upgrade() else {
            return false;
        };
        let mut st = arc.lock();
        if !st.invalidated && st.fs_id == fs_id {
            if st.parent_ino == parent_a
                && st.ptmx_ino == ino_a
                && leaf_name_matches(
                    st.leaf.as_ref().and_then(|l| l.as_str()),
                    name_a,
                    case_insensitive,
                )
            {
                if parent_a == parent_b || st.follow_cross_dir {
                    st.parent_ino = parent_b;
                    st.leaf = crate::traits::PinnedLeafName::from_path(name_b);
                    st.generation = st.generation.wrapping_add(1);
                    st.moved = true;
                    if st.leaf.is_none() {
                        st.invalidated = true;
                    }
                } else {
                    st.invalidated = true;
                    st.moved = true;
                    st.leaf = None;
                }
            } else if st.parent_ino == parent_b
                && st.ptmx_ino == ino_b
                && leaf_name_matches(
                    st.leaf.as_ref().and_then(|l| l.as_str()),
                    name_b,
                    case_insensitive,
                )
            {
                if parent_a == parent_b || st.follow_cross_dir {
                    st.parent_ino = parent_a;
                    st.leaf = crate::traits::PinnedLeafName::from_path(name_a);
                    st.generation = st.generation.wrapping_add(1);
                    st.moved = true;
                    if st.leaf.is_none() {
                        st.invalidated = true;
                    }
                } else {
                    st.invalidated = true;
                    st.moved = true;
                    st.leaf = None;
                }
            }
        }
        true
    });
}

/// Look up a live `DevPtsFs` instance by its `fs_id`.
pub(crate) fn find_devpts_instance(fs_id: u64) -> Option<Arc<DevPtsFs>> {
    let mut instances = DEVPTS_INSTANCES.lock();
    let mut found = None;
    instances.retain(|w| {
        if let Some(arc) = w.upgrade() {
            if arc.fs_id == fs_id {
                found = Some(arc);
            }
            true
        } else {
            false
        }
    });
    found
}

/// How a PTY master was opened, governing how `TIOCGPTPEER` obtains and
/// revalidates the `devpts` mount (Linux `devpts_mntget()` semantics).
enum DevPtsPeerSource {
    /// Master was opened directly on `<devpts>/ptmx` of a full `devpts` mount.
    /// `master_fd` itself holds the strong `Arc<Mount>`, so storing a `Weak`
    /// avoids artificially extending mount busyness while still letting
    /// `TIOCGPTPEER` pin the mount across `MNT_DETACH` and master close.
    DirectMount(Weak<crate::path::Mount>),
    /// Master was opened via an external `ptmx` (`/dev/ptmx`, RamFS `5:2`, or
    /// a single-file bind mount of `<devpts>/ptmx`). Holds NO strong `Arc<Mount>`
    /// on the sibling `devpts` mount (so ordinary `umount` succeeds while only
    /// the master is open), and revalidates sibling `"pts"` at `TIOCGPTPEER`
    /// time against the PTY's `devpts_instance`.
    ExternalSibling {
        parent_mount: crate::path::MountIdentityRef,
        parent_inode: Arc<dyn Inode>,
        ptmx_inode: Option<Arc<dyn Inode>>,
        ptmx_track: Option<ExternalPtmxLeafTrack>,
        bind_mount: Option<(crate::path::MountIdentityRef, u64)>,
    },
    /// Direct unit-test allocation without a VFS mount.
    Unmounted,
}

/// Pinned `devpts` superblock and peer-mount resolution metadata stored on each `PtyPair`.
struct DevPtsPeerOwner {
    fs: Arc<DevPtsFs>,
    source: DevPtsPeerSource,
    _heap_charge: HeapCharge,
}

/// `devpts` virtual filesystem exposing `/dev/pts/<N>` slave nodes and `/dev/pts/ptmx`.
pub struct DevPtsFs {
    fs_id: u64,
    owner_user_ns: Arc<kernel_core::user_namespace::UserNamespace>,
    options: Arc<spin::RwLock<DevPtsOptions>>,
    self_weak: spin::Once<Weak<DevPtsFs>>,
    root: Arc<DevPtsRootInode>,
}

impl DevPtsFs {
    fn normalize_options(options: DevPtsOptions) -> DevPtsOptions {
        DevPtsOptions {
            uid: options.uid,
            gid: options.gid,
            mode: options.mode & 0o7777,
            ptmxmode: options.ptmxmode & 0o7777,
            max_ptys: options.max_ptys,
            root_uid: options.root_uid,
            root_gid: options.root_gid,
            ptmx_uid: options.ptmx_uid,
            ptmx_gid: options.ptmx_gid,
        }
    }

    /// Fallibly allocate a new `devpts` filesystem instance with explicit mount options
    /// owned by the root user namespace.
    pub fn try_new_with_options(options: DevPtsOptions) -> Result<Arc<Self>, FsError> {
        Self::try_new_with_options_in_user_ns(
            options,
            kernel_core::user_namespace::root_user_namespace(),
        )
    }

    /// Fallibly allocate a new `devpts` filesystem instance with explicit mount options
    /// owned by `owner_user_ns` (Linux `sb->s_user_ns`).
    pub fn try_new_with_options_in_user_ns(
        options: DevPtsOptions,
        owner_user_ns: Arc<kernel_core::user_namespace::UserNamespace>,
    ) -> Result<Arc<Self>, FsError> {
        let options = Self::normalize_options(options);
        let fs_id = crate::identity::allocate_fs_id()?;
        let opts_charge_bytes =
            arc_charge_bytes::<spin::RwLock<DevPtsOptions>>().map_err(|_| FsError::NoMem)?;
        let root_charge_bytes =
            arc_charge_bytes::<DevPtsRootInode>().map_err(|_| FsError::NoMem)?;
        let fs_charge_bytes = arc_charge_bytes::<Self>().map_err(|_| FsError::NoMem)?;
        let total = opts_charge_bytes
            .checked_add(root_charge_bytes)
            .and_then(|v| v.checked_add(fs_charge_bytes))
            .ok_or(FsError::NoMem)?;
        let reservation = try_reserve_heap(HeapClass::Vfs, total).map_err(|_| FsError::NoMem)?;
        let charge = reservation.commit().map_err(|_| FsError::NoMem)?;
        let shared_options =
            Arc::try_new(spin::RwLock::new(options)).map_err(|_| FsError::NoMem)?;
        let root = Arc::try_new(DevPtsRootInode {
            fs_id,
            ino: 1,
            options: Arc::clone(&shared_options),
            _heap_charge: charge,
        })
        .map_err(|_| FsError::NoMem)?;
        let fs = Arc::try_new(Self {
            fs_id,
            owner_user_ns,
            options: shared_options,
            self_weak: spin::Once::new(),
            root,
        })
        .map_err(|_| FsError::NoMem)?;
        fs.self_weak.call_once(|| Arc::downgrade(&fs));
        {
            let mut instances = DEVPTS_INSTANCES.lock();
            instances.retain(|w| w.strong_count() > 0);
            instances
                .try_push(Arc::downgrade(&fs))
                .map_err(|_| FsError::NoMem)?;
        }
        let mut primary = PRIMARY_DEVPTS.lock();
        if primary.strong_count() == 0 {
            *primary = Arc::downgrade(&fs);
        }
        Ok(fs)
    }

    /// Fallibly allocate a new `devpts` filesystem instance with default options.
    pub fn try_new() -> Result<Arc<Self>, FsError> {
        Self::try_new_with_options(DevPtsOptions::default())
    }

    /// Boot-time infallible wrapper (matches `DevFs::new` / `CgroupFs::new`).
    pub fn new() -> Arc<Self> {
        Self::try_new().expect("devpts: boot initialization failed")
    }

    /// Return this instance's configured mount options.
    pub fn options(&self) -> DevPtsOptions {
        *self.options.read()
    }

    /// Return the owning user namespace (`sb->s_user_ns`) of this `devpts` instance.
    pub fn owner_user_ns(&self) -> &Arc<kernel_core::user_namespace::UserNamespace> {
        &self.owner_user_ns
    }

    /// Atomically replace this instance's live mount options (used by `MS_REMOUNT`).
    pub fn update_options(&self, options: DevPtsOptions) {
        *self.options.write() = Self::normalize_options(options);
    }

    #[inline]
    fn upgrade_self(&self) -> Option<Arc<DevPtsFs>> {
        self.self_weak.get().and_then(Weak::upgrade)
    }

    /// Allocate a PTY master endpoint scoped to this `devpts` instance, applying
    /// `uid=`, `gid=`, `mode=`, and `max=` mount options and pinning this
    /// `DevPtsFs` instance for the PTY pair's lifetime.
    pub fn allocate_master(
        &self,
        caller_uid: u32,
        caller_gid: u32,
    ) -> Result<pty::PtyEndpoint, FsError> {
        self.allocate_master_with_source(caller_uid, caller_gid, DevPtsPeerSource::Unmounted)
    }

    /// Allocate a PTY master endpoint opened directly on a full `devpts` mount's `ptmx`.
    pub(crate) fn allocate_master_direct_mount(
        &self,
        caller_uid: u32,
        caller_gid: u32,
        mount: Option<Arc<crate::path::Mount>>,
    ) -> Result<pty::PtyEndpoint, FsError> {
        let source = match mount {
            Some(m) => DevPtsPeerSource::DirectMount(Arc::downgrade(&m)),
            None => DevPtsPeerSource::Unmounted,
        };
        self.allocate_master_with_source(caller_uid, caller_gid, source)
    }

    /// Allocate a PTY master endpoint opened via an external `ptmx` or single-file
    /// bind mount, retaining only weak parent-mount metadata so ordinary unmount
    /// of the sibling `devpts` mount is not blocked by the master descriptor.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn allocate_master_external(
        &self,
        caller_uid: u32,
        caller_gid: u32,
        parent_mount: crate::path::MountIdentityRef,
        parent_inode: Arc<dyn Inode>,
        ptmx_inode: Option<Arc<dyn Inode>>,
        ptmx_track: Option<ExternalPtmxLeafTrack>,
        bind_mount: Option<(crate::path::MountIdentityRef, u64)>,
    ) -> Result<pty::PtyEndpoint, FsError> {
        self.allocate_master_with_source(
            caller_uid,
            caller_gid,
            DevPtsPeerSource::ExternalSibling {
                parent_mount,
                parent_inode,
                ptmx_inode,
                ptmx_track,
                bind_mount,
            },
        )
    }

    /// Allocate a PTY master endpoint whose `TIOCGPTPEER` always fails closed with `ENODEV`
    /// (e.g., single-file bind-mounted `ptmx` without a valid sibling parent directory).
    pub(crate) fn allocate_master_no_peer(
        &self,
        caller_uid: u32,
        caller_gid: u32,
    ) -> Result<pty::PtyEndpoint, FsError> {
        self.allocate_master_with_source(
            caller_uid,
            caller_gid,
            DevPtsPeerSource::DirectMount(Weak::new()),
        )
    }

    fn allocate_master_with_source(
        &self,
        caller_uid: u32,
        caller_gid: u32,
        source: DevPtsPeerSource,
    ) -> Result<pty::PtyEndpoint, FsError> {
        let fs = self.upgrade_self().ok_or(FsError::NoSuchDevice)?;
        let owner_charge_bytes =
            arc_charge_bytes::<DevPtsPeerOwner>().map_err(|_| FsError::NoMem)?;
        let owner_reservation =
            try_reserve_heap(HeapClass::Vfs, owner_charge_bytes).map_err(|_| FsError::NoMem)?;
        let owner_charge = owner_reservation.commit().map_err(|_| FsError::NoMem)?;
        let peer_owner = Arc::try_new(DevPtsPeerOwner {
            fs,
            source,
            _heap_charge: owner_charge,
        })
        .map_err(|_| FsError::NoMem)?;
        let opts = *self.options.read();
        pty::allocate_pty_with_options(pty::PtyAllocOptions {
            devpts_instance: self.fs_id,
            owner_uid: opts.uid.unwrap_or(caller_uid),
            owner_gid: opts.gid.unwrap_or(caller_gid),
            mode: opts.mode,
            max_ptys: opts.max_ptys,
            owner: Some(peer_owner as Arc<dyn Any + Send + Sync>),
        })
        .map_err(syscall_to_fs_error)
    }
}

impl Drop for DevPtsFs {
    fn drop(&mut self) {
        if let Some(mut instances) = DEVPTS_INSTANCES.try_lock() {
            instances.retain(|w| w.strong_count() > 0);
        }
    }
}

/// Revalidate sibling `"pts"` under `(parent_mount, parent_inode)` at `TIOCGPTPEER`
/// time, returning the live topmost `devpts` mount iff its superblock `fs_id` matches
/// `expected_fs_id` (Linux `devpts_mntget()` / `path_pts()` semantics).
fn revalidate_sibling_devpts_mount(
    parent_mount: &crate::path::MountIdentityRef,
    parent_inode: &Arc<dyn Inode>,
    ptmx_inode: Option<&Arc<dyn Inode>>,
    ptmx_track: Option<&ExternalPtmxLeafTrack>,
    bind_mount: Option<&(crate::path::MountIdentityRef, u64)>,
    expected_fs_id: u64,
) -> Result<Arc<crate::path::Mount>, kernel_core::syscall::SyscallError> {
    use kernel_core::syscall::SyscallError;
    let (_pm_state, owner_table) = parent_mount.upgrade_table().ok_or(SyscallError::ENODEV)?;
    let mut locks = crate::path::ViewLock::new_releasable(&owner_table);
    let (active_pm, pts_inode) = {
        let mut resolved = None;
        for _ in 0..4 {
            let epoch_before = locks.view().epoch;
            let active_pm = parent_mount
                .resolve_live(locks.view(), false)
                .ok_or(SyscallError::ENODEV)?;
            let blocking = active_pm.fs.is_userspace_blocking();
            // Verify the opened `ptmx` entry/bind-mount still resides under `parent_inode`
            // (rejecting stale pre-rename parents even with sibling hard links, and rejecting
            // single-file bind mounts moved via `MS_MOVE` to another directory on the same mount).
            let mut blocking_bind_cov: Option<Arc<dyn Inode>> = None;
            if let Some((bm_ref, expected_covered_ino)) = bind_mount {
                let live_bm = bm_ref
                    .resolve_live(locks.view(), true)
                    .ok_or(SyscallError::ENODEV)?;
                let base_bm = crate::path::base_single_file_bind_mount(locks.view(), &live_bm)
                    .ok_or(SyscallError::ENODEV)?;
                if base_bm.parent_id != active_pm.id || base_bm.covered_ino != *expected_covered_ino
                {
                    return Err(SyscallError::ENODEV);
                }
                let Some(cov) = base_bm.covered.as_ref() else {
                    return Err(SyscallError::ENODEV);
                };
                let Some(track) = ptmx_track else {
                    return Err(SyscallError::ENODEV);
                };
                if blocking {
                    blocking_bind_cov = Some(Arc::clone(cov));
                }
                let leaf_res = verify_tracked_ptmx_leaf(
                    track,
                    &mut locks,
                    blocking,
                    &active_pm.fs,
                    parent_inode,
                    cov,
                );
                if blocking && locks.view().epoch != epoch_before {
                    continue;
                }
                leaf_res.map_err(|err| match err {
                    FsError::NoSuchDevice | FsError::NotFound | FsError::NotDir => {
                        SyscallError::ENODEV
                    }
                    other => crate::manager::fs_error_to_syscall(other),
                })?;
            } else if let Some(ptmx) = ptmx_inode {
                let Some(track) = ptmx_track else {
                    return Err(SyscallError::ENODEV);
                };
                let leaf_res = verify_tracked_ptmx_leaf(
                    track,
                    &mut locks,
                    blocking,
                    &active_pm.fs,
                    parent_inode,
                    ptmx,
                );
                if blocking && locks.view().epoch != epoch_before {
                    continue;
                }
                leaf_res.map_err(|err| match err {
                    FsError::NoSuchDevice | FsError::NotFound | FsError::NotDir => {
                        SyscallError::ENODEV
                    }
                    other => crate::manager::fs_error_to_syscall(other),
                })?;
            }
            let pts_res =
                locks.with_released_if(blocking, || active_pm.fs.lookup(parent_inode, "pts"));
            if blocking && locks.view().epoch != epoch_before {
                continue;
            }
            let pts_inode = pts_res.map_err(|err| match err {
                FsError::NotFound => SyscallError::ENOENT,
                FsError::NotDir | FsError::NoSuchDevice | FsError::SymlinkLoop => {
                    SyscallError::ENODEV
                }
                other => crate::manager::fs_error_to_syscall(other),
            })?;
            if blocking {
                if let Some(ref cov) = blocking_bind_cov {
                    let Some(track) = ptmx_track else {
                        return Err(SyscallError::ENODEV);
                    };
                    let recheck = verify_tracked_ptmx_leaf(
                        track,
                        &mut locks,
                        true,
                        &active_pm.fs,
                        parent_inode,
                        cov,
                    );
                    if locks.view().epoch != epoch_before {
                        continue;
                    }
                    recheck.map_err(|err| match err {
                        FsError::NoSuchDevice | FsError::NotFound | FsError::NotDir => {
                            SyscallError::ENODEV
                        }
                        other => crate::manager::fs_error_to_syscall(other),
                    })?;
                } else if let (Some(ptmx), Some(track)) = (ptmx_inode, ptmx_track) {
                    let recheck = verify_tracked_ptmx_leaf(
                        track,
                        &mut locks,
                        true,
                        &active_pm.fs,
                        parent_inode,
                        ptmx,
                    );
                    if locks.view().epoch != epoch_before {
                        continue;
                    }
                    recheck.map_err(|err| match err {
                        FsError::NoSuchDevice | FsError::NotFound | FsError::NotDir => {
                            SyscallError::ENODEV
                        }
                        other => crate::manager::fs_error_to_syscall(other),
                    })?;
                }
            }
            resolved = Some((active_pm, pts_inode));
            break;
        }
        resolved.ok_or(SyscallError::ENODEV)?
    };
    if pts_inode.is_symlink() {
        return Err(SyscallError::ENODEV);
    }
    let mut cur_mount = active_pm;
    let mut cur_inode = pts_inode;
    for _ in 0..crate::mount_namespace::MAX_MOUNTS_PER_NS {
        let cur_mount_id = cur_mount.id;
        let cur_fs_id = cur_inode.fs_id();
        let cur_ino = cur_inode.ino();
        let next = locks
            .view()
            .mounts
            .values()
            .find(|m| {
                m.parent_id == cur_mount_id
                    && m.covered_fs_id == cur_fs_id
                    && m.covered_ino == cur_ino
                    && m.covered.is_some()
            })
            .cloned();
        let Some(child) = next else {
            break;
        };
        if child.is_unmounting() {
            return Err(SyscallError::ENODEV);
        }
        cur_inode = child.root_inode();
        cur_mount = child;
    }
    if cur_mount.is_unmounting()
        || cur_mount.fs.fs_type() != "devpts"
        || cur_mount.fs.fs_id() != expected_fs_id
        || !cur_inode.is_dir()
        || cur_inode.ino() != cur_mount.fs.root_inode().ino()
    {
        return Err(SyscallError::ENODEV);
    }
    cur_mount.clear_expire_mark();
    Ok(cur_mount)
}

/// Open a PTY slave descriptor directly from `(devpts_instance, index, generation, raw_flags)`
/// for `ioctl(master_fd, TIOCGPTPEER, flags)` without resolving `/dev/pts/<N>`.
pub fn open_slave_peer(
    devpts_instance: u64,
    index: u32,
    generation: u64,
    raw_flags: u32,
) -> Result<FileDescriptor, kernel_core::syscall::SyscallError> {
    use kernel_core::syscall::SyscallError;
    let (flags, _) = pty::parse_peer_open_flags(u64::from(raw_flags))?;
    let open_flags = OpenFlags::new(flags);
    let pair = pty::get_pty_by_generation(generation)
        .filter(|p| p.devpts_instance() == devpts_instance && p.index() == index)
        .ok_or(SyscallError::ENODEV)?;
    let (fs, mount) = if let Some(po) = pair
        .owner()
        .and_then(|o| o.downcast_ref::<DevPtsPeerOwner>())
    {
        let mount = match &po.source {
            DevPtsPeerSource::DirectMount(weak_mount) => {
                let m = weak_mount.upgrade().ok_or(SyscallError::ENODEV)?;
                if m.fs.fs_id() != devpts_instance || m.is_unmounting() {
                    return Err(SyscallError::ENODEV);
                }
                m.clear_expire_mark();
                Some(m)
            }
            DevPtsPeerSource::ExternalSibling {
                parent_mount,
                parent_inode,
                ptmx_inode,
                ptmx_track,
                bind_mount,
            } => {
                let m = revalidate_sibling_devpts_mount(
                    parent_mount,
                    parent_inode,
                    ptmx_inode.as_ref(),
                    ptmx_track.as_ref(),
                    bind_mount.as_ref(),
                    devpts_instance,
                )?;
                Some(m)
            }
            DevPtsPeerSource::Unmounted => None,
        };
        (Arc::clone(&po.fs), mount)
    } else {
        let devpts = if devpts_instance != pty::DEFAULT_DEVPTS_INSTANCE {
            find_devpts_instance(devpts_instance)
        } else {
            PRIMARY_DEVPTS.lock().upgrade()
        };
        (devpts.ok_or(SyscallError::ENODEV)?, None)
    };
    if mount.as_ref().is_some_and(|m| m.is_nodev()) {
        return Err(SyscallError::EACCES);
    }
    let context =
        crate::context::OperationContext::current().map_err(crate::manager::fs_error_to_syscall)?;
    let inode: Arc<dyn Inode> = crate::types::alloc_arc_vfs(|charge| DevPtsSlaveInode {
        fs_id: fs.fs_id(),
        pty_instance: devpts_instance,
        index,
        generation,
        pair: Some(pair),
        _heap_charge: charge,
    })
    .map_err(crate::manager::fs_error_to_syscall)?;
    // This path bypasses pathname lookup. Authorize the live slave, not
    // the master that supplied its identity, before acquiring an endpoint.
    let stat = inode.stat().map_err(crate::manager::fs_error_to_syscall)?;
    let read = open_flags.is_readable();
    let write = open_flags.is_writable();
    let permitted = match &mount {
        Some(m) => context.permits_on_mount(m, &stat, read, write, false),
        None => context.permits(&stat, read, write, false),
    };
    if !permitted {
        return Err(SyscallError::EACCES);
    }
    if let Some(domain) = context
        .landlock_domain
        .as_ref()
        .filter(|d| d.has_fs_restrictions())
    {
        let access = crate::manager::Vfs::landlock_open_access(open_flags, false);
        let allowed = match &mount {
            Some(m) => crate::manager::VFS.landlock_allows_target_access(
                &context,
                m,
                &inode,
                Some(&fs.root_inode()),
                access,
            ),
            None => {
                // A legacy, unmounted pair has no verified path ancestors.
                let mut eval = domain.fs_evaluator();
                eval.visit_ancestor(inode.fs_id(), inode.ino(), generation);
                eval.permits(access)
            }
        };
        if !allowed {
            return Err(SyscallError::EACCES);
        }
    }
    lsm::hook_file_open(
        &context.subject,
        stat.ino,
        lsm::OpenFlags(open_flags.0),
        &lsm::FileCtx::new(stat.ino, stat.mode.to_raw(), 0),
    )
    .map_err(|_| SyscallError::EACCES)?;
    let mask = (if read { 4 } else { 0 }) | (if write { 2 } else { 0 });
    lsm::hook_file_permission(&context.subject, stat.ino, mask)
        .map_err(|_| SyscallError::EACCES)?;
    context
        .revalidate()
        .map_err(crate::manager::fs_error_to_syscall)?;
    let prepared = PreparedFileHandle::try_new().map_err(|_| SyscallError::ENOMEM)?;
    let prepared = match mount {
        Some(mount) => prepared.bind_mount_only_owned(mount),
        None => prepared.bind_filesystem(fs),
    };
    inode.open(open_flags, prepared).map_err(|e| match e {
        FsError::NoMem => SyscallError::ENOMEM,
        FsError::NotFound | FsError::NoSuchDevice => SyscallError::ENODEV,
        FsError::NoDevice => SyscallError::ENXIO,
        FsError::PermDenied => SyscallError::EACCES,
        FsError::NotPermitted => SyscallError::EPERM,
        FsError::Io => SyscallError::EIO,
        FsError::Invalid => SyscallError::EINVAL,
        _ => SyscallError::EIO,
    })
}

impl FileSystem for DevPtsFs {
    fn sync(&self) -> Result<(), FsError> {
        Ok(())
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        "devpts"
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        Arc::clone(&self.root) as Arc<dyn Inode>
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        if parent.ino() != 1 {
            return Err(FsError::NotDir);
        }
        if name == "ptmx" {
            let charge_bytes = arc_charge_bytes::<DevPtsPtmxInode>().map_err(|_| FsError::NoMem)?;
            let reservation =
                try_reserve_heap(HeapClass::Vfs, charge_bytes).map_err(|_| FsError::NoMem)?;
            let charge = reservation.commit().map_err(|_| FsError::NoMem)?;
            let fs_weak = self.self_weak.get().cloned().unwrap_or_default();
            let inode = Arc::try_new(DevPtsPtmxInode {
                fs_id: self.fs_id,
                fs_weak,
                options: Arc::clone(&self.options),
                _heap_charge: charge,
            })
            .map_err(|_| FsError::NoMem)?;
            return Ok(inode as Arc<dyn Inode>);
        }
        let index = parse_canonical_pty_index(name).ok_or(FsError::NotFound)?;
        let (pair, info) =
            pty::lookup_active_pty_pair_in_instance(self.fs_id, index).ok_or(FsError::NotFound)?;
        let charge_bytes = arc_charge_bytes::<DevPtsSlaveInode>().map_err(|_| FsError::NoMem)?;
        let reservation =
            try_reserve_heap(HeapClass::Vfs, charge_bytes).map_err(|_| FsError::NoMem)?;
        let charge = reservation.commit().map_err(|_| FsError::NoMem)?;
        let inode = Arc::try_new(DevPtsSlaveInode {
            fs_id: self.fs_id,
            pty_instance: self.fs_id,
            index: info.index,
            generation: info.generation,
            pair: Some(pair),
            _heap_charge: charge,
        })
        .map_err(|_| FsError::NoMem)?;
        Ok(inode as Arc<dyn Inode>)
    }
}

/// Parse a strict canonical decimal PTY index (`"0"`, `"1"`, ..., `< MAX_PTYS`).
/// Rejects leading zeros (`"00"`, `"01"`), signs (`"+0"`), and non-ASCII digits.
fn parse_canonical_pty_index(name: &str) -> Option<u32> {
    if name.is_empty() || name.len() > 10 {
        return None;
    }
    let bytes = name.as_bytes();
    if bytes.len() > 1 && bytes[0] == b'0' {
        return None;
    }
    if !bytes.iter().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let index: u32 = name.parse().ok()?;
    if (index as usize) >= MAX_PTYS {
        return None;
    }
    Some(index)
}

#[inline]
fn make_dev(major: u32, minor: u32) -> u32 {
    ((major & 0xFFF) << 8) | (minor & 0xFF) | ((minor & 0xFFF00) << 12)
}

/// Root directory inode of `devpts` (`/dev/pts`).
struct DevPtsRootInode {
    fs_id: u64,
    ino: u64,
    options: Arc<spin::RwLock<DevPtsOptions>>,
    _heap_charge: HeapCharge,
}

impl Inode for DevPtsRootInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let opts = *self.options.read();
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::directory(0o755),
            nlink: 2,
            uid: opts.root_uid,
            gid: opts.root_gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        // Linux `devpts` always creates `<devpts>/ptmx` in the root directory
        // regardless of `ptmxmode=` (even when `ptmxmode=0000`).
        if offset == 0 {
            let mut name = String::new();
            name.try_reserve(4).map_err(|_| FsError::NoMem)?;
            let _ = write!(&mut name, "ptmx");
            return Ok(Some((
                1,
                DirEntry {
                    name,
                    ino: DEVPTS_PTMX_INO,
                    file_type: FileType::CharDevice,
                },
            )));
        }
        let pty_offset = offset - 1;
        let Some(index) = pty::nth_active_pty_in_instance(self.fs_id, pty_offset) else {
            return Ok(None);
        };
        let mut name = String::new();
        name.try_reserve(12).map_err(|_| FsError::NoMem)?;
        let _ = write!(&mut name, "{index}");
        Ok(Some((
            offset + 1,
            DirEntry {
                name,
                ino: 2 + index as u64,
                file_type: FileType::CharDevice,
            },
        )))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Per-instance PTY master multiplexer character device node (`<devpts>/ptmx`, 5:2).
pub(crate) struct DevPtsPtmxInode {
    fs_id: u64,
    fs_weak: Weak<DevPtsFs>,
    options: Arc<spin::RwLock<DevPtsOptions>>,
    _heap_charge: HeapCharge,
}

impl Inode for DevPtsPtmxInode {
    fn ino(&self) -> u64 {
        DEVPTS_PTMX_INO
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let opts = *self.options.read();
        Ok(Stat {
            dev: self.fs_id,
            ino: DEVPTS_PTMX_INO,
            mode: FileMode::char_device(opts.ptmxmode),
            nlink: 1,
            uid: opts.ptmx_uid,
            gid: opts.ptmx_gid,
            rdev: make_dev(PTMX_MAJOR, PTMX_MINOR),
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn setattr(&self, attr: &SetAttr, _context: &MutationContext<'_>) -> Result<(), FsError> {
        if attr.atime.is_some() || attr.mtime.is_some() {
            return Err(FsError::NotSupported);
        }
        let mut opts = self.options.write();
        if let Some(m) = attr.mode {
            opts.ptmxmode = m & 0o7777;
        }
        if let Some(u) = attr.uid {
            opts.ptmx_uid = u;
        }
        if let Some(g) = attr.gid {
            opts.ptmx_gid = g;
        }
        if attr.clear_setid && (attr.uid.is_some() || attr.gid.is_some()) {
            opts.ptmxmode &= !0o6000;
        }
        Ok(())
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        mut prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        let binding = prepared.take_devpts_binding();
        if matches!(
            binding,
            crate::traits::DevPtsOpenBinding::Error(FsError::Again)
        ) {
            return Err(FsError::Again);
        }
        let mount = prepared.bound_mount();
        let prepared = prepared.try_reserve_extra()?;
        let (uid, gid) =
            crate::context::ptmx_owner(kernel_core::current_pid().ok_or(FsError::PermDenied)?)?;
        let is_single_file_bind = mount.as_ref().is_some_and(|m| {
            !m.root_inode().is_dir() || m.root_inode().ino() != m.fs.root_inode().ino()
        });
        // Linux `devpts_acquire()`: a single-file bind mount of `<devpts>/ptmx`
        // ALWAYS allocates in its own `DevPtsFs` instance (`self.fs_weak`);
        // sibling `"pts"` is only revalidated against this instance on `TIOCGPTPEER`.
        let fs = self.fs_weak.upgrade().ok_or(FsError::NoSuchDevice)?;
        let endpoint = if is_single_file_bind {
            match binding {
                crate::traits::DevPtsOpenBinding::SingleFileParent {
                    parent_mount,
                    parent_inode,
                    bind_mount,
                    covered_ino,
                    covered_track,
                } => fs.allocate_master_external(
                    uid,
                    gid,
                    parent_mount,
                    parent_inode,
                    None,
                    Some(covered_track),
                    Some((bind_mount, covered_ino)),
                )?,
                _ => fs.allocate_master_no_peer(uid, gid)?,
            }
        } else {
            fs.allocate_master_direct_mount(uid, gid, mount)?
        };
        let inode: Arc<dyn Inode> = self;
        prepared.finalize_pty(inode, flags, endpoint)
    }

    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::Io)
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::Io)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Dynamic slave character device inode (`/dev/pts/<index>`).
pub(crate) struct DevPtsSlaveInode {
    fs_id: u64,
    pty_instance: u64,
    index: u32,
    generation: u64,
    /// Shared reference to the underlying `PtyPair` so `O_PATH` descriptors
    /// always observe live `chmod`/`chown` mutations made via any path and
    /// retain the final ownership/mode with `nlink = 0` after master close.
    pair: Option<Arc<pty::PtyPair>>,
    _heap_charge: HeapCharge,
}

impl Inode for DevPtsSlaveInode {
    fn ino(&self) -> u64 {
        2 + self.index as u64
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        Some(self.generation)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let (uid, gid, mode, nlink) = if let Some(ref pair) = self.pair {
            let (info, master_open) = pair.stat_snapshot();
            (
                info.uid,
                info.gid,
                info.mode,
                if master_open { 1 } else { 0 },
            )
        } else {
            match pty::lookup_pty_stat_in_instance(self.pty_instance, self.index, self.generation) {
                Some((info, master_open)) => (
                    info.uid,
                    info.gid,
                    info.mode,
                    if master_open { 1 } else { 0 },
                ),
                None => (0, 0, 0o600, 0),
            }
        };
        Ok(Stat {
            dev: self.fs_id,
            ino: 2 + self.index as u64,
            mode: FileMode::char_device(mode),
            nlink,
            uid,
            gid,
            rdev: make_dev(DEVPTS_MAJOR, self.index),
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn setattr(&self, attr: &SetAttr, _context: &MutationContext<'_>) -> Result<(), FsError> {
        if attr.atime.is_some() || attr.mtime.is_some() {
            return Err(FsError::NotSupported);
        }
        pty::set_slave_attrs_in_instance(
            self.pty_instance,
            self.index,
            self.generation,
            attr.mode,
            attr.uid,
            attr.gid,
            attr.clear_setid,
        )
        .map_err(syscall_to_fs_error)
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        let prepared = prepared.try_reserve_extra()?;
        let endpoint = pty::open_slave_in_instance(self.pty_instance, self.index, self.generation)
            .map_err(syscall_to_fs_error)?;
        let inode: Arc<dyn Inode> = self;
        prepared.finalize_pty(inode, flags, endpoint)
    }

    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::Io)
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::Io)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub(crate) fn syscall_to_fs_error(err: kernel_core::syscall::SyscallError) -> FsError {
    use kernel_core::syscall::SyscallError;
    match err {
        SyscallError::EAGAIN => FsError::Again,
        SyscallError::EINTR => FsError::Interrupted,
        SyscallError::ENOMEM => FsError::NoMem,
        SyscallError::ENOSPC => FsError::NoSpace,
        SyscallError::ENXIO => FsError::NoDevice,
        SyscallError::ENODEV => FsError::NoSuchDevice,
        SyscallError::EACCES => FsError::PermDenied,
        SyscallError::EPERM => FsError::NotPermitted,
        SyscallError::EINVAL => FsError::Invalid,
        SyscallError::EBADF => FsError::BadFd,
        SyscallError::EPIPE => FsError::Pipe,
        _ => FsError::Io,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::FileHandle;

    #[test]
    fn devpts_lists_and_opens_unlocked_slave() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let devpts = DevPtsFs::try_new().expect("devpts");
        let root = devpts.root_inode();

        // Allocate a PTY master scoped to this devpts instance.
        let master = devpts.allocate_master(1000, 1000).expect("allocate pty");
        let idx = master.index();
        let name = alloc::format!("{idx}");

        // Lookup succeeds and reports char device 136:<idx>.
        let slave_inode = devpts.lookup(&root, &name).expect("lookup /dev/pts/<N>");
        let st = slave_inode.stat().expect("stat slave");
        assert!(st.mode.is_char_device());
        assert_eq!(st.rdev, make_dev(DEVPTS_MAJOR, idx));
        assert_eq!(st.uid, 1000);

        // Leading-zero or invalid names are rejected.
        assert_eq!(devpts.lookup(&root, "00").err(), Some(FsError::NotFound));
        assert_eq!(devpts.lookup(&root, "abc").err(), Some(FsError::NotFound));

        // Readdir lists our active PTY.
        let mut found = false;
        let mut off = 0usize;
        while let Some((next, entry)) = root.readdir(off).expect("readdir") {
            if entry.name == name {
                assert_eq!(entry.file_type, FileType::CharDevice);
                found = true;
            }
            off = next;
        }
        assert!(found, "devpts readdir must contain active PTY {name}");

        // Opening locked slave fails with FsError::Io.
        let prepared_locked = PreparedFileHandle::try_new()
            .expect("prep")
            .bind_filesystem(devpts.clone());
        assert_eq!(
            Arc::clone(&slave_inode)
                .open(OpenFlags::new(OpenFlags::O_RDWR), prepared_locked)
                .err(),
            Some(FsError::Io)
        );

        // Unlock via PtyPair and open slave through devpts.
        let pair = pty::get_pty_by_generation(master.generation()).expect("pair");
        pair.set_locked(false);
        let prepared = PreparedFileHandle::try_new()
            .expect("prep")
            .bind_filesystem(devpts.clone());
        let slave_fd = slave_inode
            .open(
                OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NONBLOCK | OpenFlags::O_NOCTTY),
                prepared,
            )
            .expect("open unlocked slave");
        let slave_fh = slave_fd
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("FileHandle");
        assert!(slave_fh.is_pty());

        // Round-trip through master -> slave -> master.
        assert_eq!(master.write(b"ping\n", true).unwrap(), 5);
        let mut buf = [0u8; 32];
        let n = slave_fh.read(&mut buf).expect("slave read");
        assert_eq!(&buf[..n], b"ping\n");
        assert_eq!(slave_fh.write(b"pong\n").expect("slave write"), 5);

        let mut master_out = alloc::vec![0u8; 32];
        let mut collected = alloc::vec::Vec::new();
        let m = master
            .read_with_commit(&mut master_out, true, &mut |b| {
                collected.extend_from_slice(b);
                Ok(())
            })
            .expect("master read");
        assert_eq!(m, collected.len());
        // Contains echoed "ping\r\n" + slave output "pong\r\n".
        assert_eq!(collected.as_slice(), b"ping\r\npong\r\n");

        use kernel_core::process::FileOps as _;
        let (first_gen, _first_pin) = slave_fh
            .landlock_inode_pin(st.dev, st.ino)
            .expect("pin live devpts slave");
        assert_eq!(first_gen, master.generation());

        drop(slave_fd);
        drop(master);
        drop(pair);
        assert_eq!(devpts.lookup(&root, &name).err(), Some(FsError::NotFound));

        // Recycling the same PTY index while the old Landlock rule pin is alive
        // reuses `(dev, ino)` but MUST carry a distinct `landlock_generation()`.
        let reused_master = devpts.allocate_master(1000, 1000).expect("reallocate pty");
        if reused_master.index() == idx {
            let reused_slave = devpts
                .lookup(&root, &name)
                .expect("lookup recycled /dev/pts/<N>");
            assert_eq!(reused_slave.fs_id(), st.dev);
            assert_eq!(reused_slave.ino(), st.ino);
            assert_eq!(
                reused_slave.landlock_generation(),
                Some(reused_master.generation())
            );
            assert_ne!(reused_slave.landlock_generation(), Some(first_gen));
        }
        drop(reused_master);
    }

    #[test]
    fn devpts_instances_isolate_ptys_and_honor_options() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let boot_pts = DevPtsFs::try_new().expect("boot devpts");
        let container_pts = DevPtsFs::try_new_with_options(DevPtsOptions {
            uid: Some(2000),
            gid: Some(5),
            mode: 0o620,
            ptmxmode: 0o666,
            max_ptys: 2,
            ..DevPtsOptions::default()
        })
        .expect("container devpts");
        let plain_newinstance = DevPtsFs::try_new().expect("plain newinstance devpts");

        // Allocate a PTY on the boot instance (gets index 0).
        let boot_master = boot_pts.allocate_master(0, 0).expect("allocate boot pty");
        assert_eq!(boot_master.index(), 0);
        assert!(boot_pts.lookup(&boot_pts.root_inode(), "0").is_ok());

        // Plain newinstance (ptmxmode=0) lists only `ptmx` and cannot see boot PTY 0.
        let (plain_next, plain_first) = plain_newinstance
            .root_inode()
            .readdir(0)
            .expect("readdir")
            .expect("ptmx entry always present");
        assert_eq!(plain_first.name, "ptmx");
        assert!(plain_newinstance
            .root_inode()
            .readdir(plain_next)
            .expect("readdir after ptmx")
            .is_none());
        assert_eq!(
            plain_newinstance
                .lookup(&plain_newinstance.root_inode(), "0")
                .err(),
            Some(FsError::NotFound)
        );
        // Even with ptmxmode=0, lookup("ptmx") still exposes 5:2 with mode 0o000.
        let plain_ptmx = plain_newinstance
            .lookup(&plain_newinstance.root_inode(), "ptmx")
            .expect("lookup ptmx");
        let plain_ptmx_st = plain_ptmx.stat().expect("stat plain ptmx");
        assert_eq!(plain_ptmx_st.mode.perm, 0o000);
        assert_eq!(plain_ptmx_st.rdev, make_dev(PTMX_MAJOR, PTMX_MINOR));

        // Container devpts cannot see boot PTY 0, exposes ptmx (mode 0666) in readdir.
        assert_eq!(
            container_pts.lookup(&container_pts.root_inode(), "0").err(),
            Some(FsError::NotFound)
        );
        let (next_off, first_entry) = container_pts
            .root_inode()
            .readdir(0)
            .expect("readdir")
            .expect("ptmx entry");
        assert_eq!(first_entry.name, "ptmx");
        assert!(container_pts
            .root_inode()
            .readdir(next_off)
            .expect("readdir end")
            .is_none());
        let c_ptmx = container_pts
            .lookup(&container_pts.root_inode(), "ptmx")
            .expect("lookup container ptmx");
        assert_eq!(c_ptmx.stat().expect("stat").mode.perm, 0o666);

        // Container allocates its own PTY 0 with uid=2000, gid=5, mode=0620, and enforces max=2.
        let c_master0 = container_pts
            .allocate_master(1000, 1000)
            .expect("container pty 0");
        assert_eq!(c_master0.index(), 0);
        let c_slave0 = container_pts
            .lookup(&container_pts.root_inode(), "0")
            .expect("lookup container 0");
        let c_st0 = c_slave0.stat().expect("stat container 0");
        assert_eq!(c_st0.uid, 2000);
        assert_eq!(c_st0.gid, 5);
        assert_eq!(c_st0.mode.perm, 0o620);

        let c_master1 = container_pts
            .allocate_master(1000, 1000)
            .expect("container pty 1");
        assert_eq!(c_master1.index(), 1);
        assert_eq!(
            container_pts.allocate_master(1000, 1000).err(),
            Some(FsError::NoSpace)
        );

        // Boot instance still sees ONLY its own PTY 0 (not container's PTY 1).
        assert_eq!(
            boot_pts.lookup(&boot_pts.root_inode(), "1").err(),
            Some(FsError::NotFound)
        );

        // Cross-instance open_slave_in_instance is rejected even with valid generation.
        let boot_pair = pty::get_pty_by_generation(boot_master.generation()).expect("boot pair");
        boot_pair.set_locked(false);
        assert_eq!(
            pty::open_slave_in_instance(container_pts.fs_id(), 0, boot_master.generation()).err(),
            Some(kernel_core::syscall::SyscallError::EIO)
        );

        drop(boot_pair);
        drop(c_master1);
        drop(c_master0);
        drop(boot_master);
    }
}
