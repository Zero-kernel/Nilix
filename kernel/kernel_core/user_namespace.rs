//! User Namespace Implementation for Zero-OS
//!
//! Provides Linux-compatible user namespaces (CLONE_NEWUSER) with UID/GID
//! mapping support. User namespaces virtualize user/group identities so that
//! processes can appear as root (uid/gid 0) inside the namespace while still
//! retaining their host credentials for security isolation.
//!
//! # Design
//!
//! Follows the same hierarchical model as other namespaces (PID, Mount, IPC, Net):
//! - Root namespace at level 0 (shared by default, identity mapping)
//! - Child namespaces created via CLONE_NEWUSER or unshare(CLONE_NEWUSER)
//! - Maximum nesting depth of 32 levels (MAX_USER_NS_LEVEL)
//!
//! # UID/GID Mapping
//!
//! Each user namespace maintains separate UID and GID mapping tables:
//! - Up to MAX_MAPPINGS (340) mapping extents per table (matching Linux 4.15+)
//! - Single-write semantics (mirrors Linux /proc/[pid]/uid_map behavior)
//! - Sorted forward/reverse tables with O(log N) binary-search translation
//! - Mappings translate between host IDs and namespace-local IDs
//!
//! ```text
//! Host System:        User Namespace:
//! uid=1000 --------> uid=0 (root in namespace)
//! gid=1000 --------> gid=0 (root in namespace)
//! ```
//!
//! # Security
//!
//! Unlike other namespace types, CLONE_NEWUSER does NOT require CAP_SYS_ADMIN
//! or root privileges. This is by design - user namespaces enable unprivileged
//! container creation. However:
//!
//! - Namespace depth is limited to prevent resource exhaustion
//! - Total namespace count is limited (MAX_USER_NS_COUNT)
//! - Mapping must be valid (no overlaps, no overflow, non-zero count)
//! - Mappings can only be written once (single-write semantics)
//!
//! # References
//!
//! - Linux user_namespaces(7) man page
//! - Phase F.1 in roadmap.md

extern crate alloc;

use alloc::sync::Arc;
use alloc::vec::Vec;
use cap::NamespaceId;
use core::any::Any;
use core::fmt;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use mm::{arc_charge_bytes, try_reserve_heap, HeapCharge, HeapClass};
use spin::{Lazy, Mutex, RwLock};

use crate::mount_namespace::namespace_accounting::{
    NamespaceChargeSet, NamespaceCountPermit, NamespaceCreateContext, NamespaceCreateError,
    NamespaceCreateStage, NamespaceKind,
};
use crate::{FileDescriptor, FileOps, SyscallError, VfsStat};

// ============================================================================
// Constants
// ============================================================================

/// Maximum nesting depth for user namespaces.
///
/// This matches the Linux default of 32 levels. Prevents stack overflow
/// during recursive operations and limits resource consumption.
pub const MAX_USER_NS_LEVEL: u8 = 32;

/// Maximum UID/GID mapping extents per namespace.
///
/// Matches Linux 4.15+ (340 extents per uid_map/gid_map file) so rootless
/// containers and multi-tenant sandboxes can map arbitrary subuid/subgid sets.
pub const MAX_MAPPINGS: usize = 340;

/// Maximum bytes accepted by the procfs uid_map/gid_map writers.
///
/// 16 KiB accommodates 340 full 32-bit mapping lines ("4294967294 4294967294 4294967294\n"
/// is 33 bytes -> 11,220 bytes) while bounding staging memory in the VFS.
pub const MAX_MAPPING_TEXT_BYTES: usize = 16384;

/// Maximum number of user namespaces system-wide.
///
/// Prevents DoS via unbounded namespace creation.
pub const MAX_USER_NS_COUNT: u32 = 4096;

/// CLONE_NEWUSER flag value (Linux x86_64 ABI).
///
/// This flag is used with clone(2) or unshare(2) to create a new user namespace.
pub const CLONE_NEWUSER: u64 = 0x1000_0000;

// ============================================================================
// Global State
// ============================================================================

/// Root user namespace (level 0, identity mapping).
///
/// All processes start in this namespace unless CLONE_NEWUSER is used.
/// The root namespace provides identity mapping: uid/gid values are unchanged.
pub static ROOT_USER_NAMESPACE: Lazy<Arc<UserNamespace>> =
    Lazy::new(|| Arc::new(UserNamespace::new_root()));

/// Next available namespace ID (0 reserved for root).
static NEXT_USER_NS_ID: AtomicU64 = AtomicU64::new(1);

/// Current user namespace count (root counts as 1).
static USER_NS_COUNT: AtomicU32 = AtomicU32::new(1);

// ============================================================================
// Types
// ============================================================================

/// UID/GID mapping extent.
///
/// Represents a contiguous range of IDs mapped between namespace and host.
///
/// # Example
///
/// A mapping of `{ ns_id: 0, host_id: 1000, count: 1 }` means:
/// - namespace UID 0 maps to host UID 1000
/// - Only one ID is covered by this extent
///
/// For a range: `{ ns_id: 1000, host_id: 100000, count: 65536 }` means:
/// - namespace UIDs 1000-66535 map to host UIDs 100000-165535
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UidGidMapping {
    /// UID/GID inside the namespace (start of range).
    pub ns_id: u32,
    /// Corresponding host UID/GID (start of range).
    pub host_id: u32,
    /// Number of contiguous IDs covered by this extent.
    pub count: u32,
}

/// Parse the Linux uid_map/gid_map text representation.
///
/// Parsing is kept in the kernel-core namespace module so every future writer
/// (procfs or a dedicated syscall) gets the same strict grammar and bounds.
pub fn parse_mapping_text(data: &[u8]) -> Result<Vec<UidGidMapping>, UserNsError> {
    if data.is_empty() || data.len() > MAX_MAPPING_TEXT_BYTES {
        return Err(UserNsError::InvalidMapping);
    }
    let text = core::str::from_utf8(data).map_err(|_| UserNsError::InvalidMapping)?;
    let line_count = text.lines().count().min(MAX_MAPPINGS);
    let mut mappings = Vec::new();
    mappings
        .try_reserve_exact(line_count)
        .map_err(|_| UserNsError::OutOfMemory)?;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            return Err(UserNsError::InvalidMapping);
        }
        let mut fields = line.split_ascii_whitespace();
        let parse_u32_digits = |tok: &str| -> Result<u32, UserNsError> {
            if tok.is_empty() || !tok.bytes().all(|b| b.is_ascii_digit()) {
                return Err(UserNsError::InvalidMapping);
            }
            tok.parse::<u32>().map_err(|_| UserNsError::InvalidMapping)
        };
        let ns_id = parse_u32_digits(fields.next().ok_or(UserNsError::InvalidMapping)?)?;
        let host_id = parse_u32_digits(fields.next().ok_or(UserNsError::InvalidMapping)?)?;
        let count = parse_u32_digits(fields.next().ok_or(UserNsError::InvalidMapping)?)?;
        if fields.next().is_some()
            || mappings.len() >= MAX_MAPPINGS
            || count == 0
            || ns_id.checked_add(count).is_none()
            || host_id.checked_add(count).is_none()
        {
            return Err(if mappings.len() >= MAX_MAPPINGS {
                UserNsError::TooManyMappings
            } else {
                UserNsError::InvalidMapping
            });
        }
        mappings.push(UidGidMapping {
            ns_id,
            host_id,
            count,
        });
    }
    if mappings.is_empty() {
        return Err(UserNsError::InvalidMapping);
    }
    Ok(mappings)
}

/// User namespace operation errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UserNsError {
    /// Maximum namespace depth exceeded (MAX_USER_NS_LEVEL).
    MaxDepthExceeded,
    /// Maximum system-wide namespace count exceeded (MAX_USER_NS_COUNT).
    MaxNamespaces,
    /// Too many mapping extents (exceeds MAX_MAPPINGS).
    TooManyMappings,
    /// Invalid mapping (overlap, overflow, or empty count).
    InvalidMapping,
    /// Mapping already set (single-write semantics).
    MappingAlreadySet,
    /// Permission denied for mapping operation.
    PermissionDenied,
    /// Namespace ID counter overflow (u64 exhausted)
    NamespaceIdOverflow,
    /// Namespace object admission/allocation failed.
    OutOfMemory,
}

impl fmt::Display for UserNsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UserNsError::MaxDepthExceeded => {
                write!(
                    f,
                    "user namespace depth exceeds MAX_USER_NS_LEVEL ({})",
                    MAX_USER_NS_LEVEL
                )
            }
            UserNsError::MaxNamespaces => {
                write!(
                    f,
                    "user namespace count exceeds MAX_USER_NS_COUNT ({})",
                    MAX_USER_NS_COUNT
                )
            }
            UserNsError::TooManyMappings => {
                write!(f, "too many mapping extents (max {})", MAX_MAPPINGS)
            }
            UserNsError::InvalidMapping => write!(f, "invalid mapping (overlap/overflow/empty)"),
            UserNsError::MappingAlreadySet => write!(f, "mapping already set (single-write)"),
            UserNsError::PermissionDenied => write!(f, "permission denied"),
            UserNsError::NamespaceIdOverflow => write!(f, "namespace ID counter overflow"),
            UserNsError::OutOfMemory => write!(f, "insufficient memory"),
        }
    }
}

/// Mapping kind for permission checks.
#[derive(Clone, Copy, PartialEq, Eq)]
enum MappingKind {
    Uid,
    Gid,
}

/// Sorted dual-index UID/GID mapping table for O(log N) binary-search lookup.
#[derive(Debug, Default)]
struct IdMapTable {
    /// Non-overlapping extents sorted ascending by `ns_id`.
    forward: Vec<UidGidMapping>,
    /// Same extents sorted ascending by `host_id` (parent-namespace ID).
    reverse: Vec<UidGidMapping>,
}

impl IdMapTable {
    #[inline]
    fn lookup_from_ns(&self, ns_id: u32) -> Option<u32> {
        let idx = self.forward.partition_point(|m| m.ns_id <= ns_id);
        let m = self.forward.get(idx.checked_sub(1)?)?;
        let offset = ns_id.checked_sub(m.ns_id)?;
        if offset < m.count {
            m.host_id.checked_add(offset)
        } else {
            None
        }
    }

    #[inline]
    fn lookup_to_ns(&self, parent_id: u32) -> Option<u32> {
        let idx = self.reverse.partition_point(|m| m.host_id <= parent_id);
        let m = self.reverse.get(idx.checked_sub(1)?)?;
        let offset = parent_id.checked_sub(m.host_id)?;
        if offset < m.count {
            m.ns_id.checked_add(offset)
        } else {
            None
        }
    }
}

/// Immutable ID mapping attached to a mount via `mount_setattr(MOUNT_ATTR_IDMAP)`.
///
/// Captures a non-root [`UserNamespace`] and snapshots which maps were already
/// published at attachment time so a map that was unset when `MOUNT_ATTR_IDMAP`
/// ran remains permanently unmapped on this mount (matching Linux `struct mnt_idmap`).
/// Because `UserNamespace` maps are strictly single-write and child maps require
/// non-empty parent maps, any map that was set at snapshot time has an immutable
/// ancestor chain up to the root namespace.
#[derive(Debug)]
pub struct MountIdmap {
    user_ns: Arc<UserNamespace>,
    uid_mapped: bool,
    gid_mapped: bool,
    _arc_heap_charge: Option<HeapCharge>,
}

impl MountIdmap {
    /// Create a mount idmap from a non-root user namespace.
    ///
    /// Rejects the root user namespace with [`UserNsError::InvalidMapping`]
    /// (matching Linux `do_idmap_mount` returning `-EINVAL` for `init_user_ns`).
    pub fn try_from_user_ns(user_ns: Arc<UserNamespace>) -> Result<Arc<Self>, UserNsError> {
        if user_ns.is_root() {
            return Err(UserNsError::InvalidMapping);
        }
        let uid_mapped = user_ns.uid_map_is_set();
        let gid_mapped = user_ns.gid_map_is_set();
        let arc_bytes = arc_charge_bytes::<Self>().map_err(|_| UserNsError::OutOfMemory)?;
        let reservation =
            try_reserve_heap(HeapClass::Vfs, arc_bytes).map_err(|_| UserNsError::OutOfMemory)?;
        let mut idmap = Arc::try_new(Self {
            user_ns,
            uid_mapped,
            gid_mapped,
            _arc_heap_charge: None,
        })
        .map_err(|_| UserNsError::OutOfMemory)?;
        let charge = reservation.commit().map_err(|_| UserNsError::OutOfMemory)?;
        Arc::get_mut(&mut idmap)
            .expect("fresh MountIdmap Arc must be unique")
            ._arc_heap_charge = Some(charge);
        Ok(idmap)
    }

    /// Translate an on-disk filesystem UID (`s_user_ns` = root) into a host
    /// VFS UID (`vfsuid`) for this idmapped mount.
    #[inline]
    pub fn map_uid_from_fs(&self, fs_uid: u32) -> Option<u32> {
        if !self.uid_mapped {
            return None;
        }
        self.user_ns.map_uid_from_ns(fs_uid)
    }

    /// Translate an on-disk filesystem GID (`s_user_ns` = root) into a host
    /// VFS GID (`vfsgid`) for this idmapped mount.
    #[inline]
    pub fn map_gid_from_fs(&self, fs_gid: u32) -> Option<u32> {
        if !self.gid_mapped {
            return None;
        }
        self.user_ns.map_gid_from_ns(fs_gid)
    }

    /// Translate a host VFS UID (`vfsuid`) into an on-disk filesystem UID
    /// for inode creation or `chown` on this idmapped mount.
    #[inline]
    pub fn map_uid_to_fs(&self, host_uid: u32) -> Option<u32> {
        if !self.uid_mapped {
            return None;
        }
        self.user_ns.map_uid_to_ns(host_uid)
    }

    /// Translate a host VFS GID (`vfsgid`) into an on-disk filesystem GID
    /// for inode creation or `chown` on this idmapped mount.
    #[inline]
    pub fn map_gid_to_fs(&self, host_gid: u32) -> Option<u32> {
        if !self.gid_mapped {
            return None;
        }
        self.user_ns.map_gid_to_ns(host_gid)
    }

    /// Return the underlying user namespace backing this mount idmap.
    #[inline]
    pub fn user_ns(&self) -> &Arc<UserNamespace> {
        &self.user_ns
    }
}

// ============================================================================
// User Namespace
// ============================================================================

/// Separately admitted, strong-reference-only liveness token shared between a
/// non-initial `UserNamespace` and its keys.
///
/// Neither `UserNamespace` nor `UserNsKeyringLiveness` ever creates `Weak`
/// handles, so `UserNamespace`'s `ArcInner` and `_arc_heap_charge` drop
/// together immediately when its last strong reference disappears, while
/// `UserNsKeyringLiveness`'s own `_arc_heap_charge` remains committed for the
/// entire lifetime of its allocation until the last key reference drops.
pub(crate) struct UserNsKeyringLiveness {
    destroyed: AtomicBool,
    _arc_heap_charge: Option<HeapCharge>,
}

impl UserNsKeyringLiveness {
    fn try_new() -> Result<Arc<Self>, UserNsError> {
        let arc_bytes = arc_charge_bytes::<Self>().map_err(|_| UserNsError::OutOfMemory)?;
        let reservation = try_reserve_heap(HeapClass::CoreProcess, arc_bytes)
            .map_err(|_| UserNsError::OutOfMemory)?;
        let mut token = Arc::try_new(Self {
            destroyed: AtomicBool::new(false),
            _arc_heap_charge: None,
        })
        .map_err(|_| UserNsError::OutOfMemory)?;
        let charge = reservation.commit().map_err(|_| UserNsError::OutOfMemory)?;
        Arc::get_mut(&mut token)
            .expect("fresh UserNsKeyringLiveness Arc must be unique")
            ._arc_heap_charge = Some(charge);
        Ok(token)
    }

    #[inline]
    pub(crate) fn is_destroyed(&self) -> bool {
        self.destroyed.load(Ordering::Acquire)
    }

    #[inline]
    fn mark_destroyed(&self) {
        self.destroyed.store(true, Ordering::Release);
    }
}

/// A user namespace providing UID/GID isolation with mapping tables.
///
/// User namespaces allow processes to have different privilege levels
/// inside and outside the namespace. A process can be UID 0 (root) inside
/// its user namespace while being an unprivileged user on the host.
pub struct UserNamespace {
    /// Unique namespace identifier.
    id: NamespaceId,

    /// Parent namespace (None for root).
    parent: Option<Arc<UserNamespace>>,

    /// Nesting level (0 = root).
    level: u8,

    /// Manual reference count (for namespace file descriptors).
    refcount: AtomicU32,

    /// UID mapping table (namespace ID <-> parent ID).
    uid_map: RwLock<IdMapTable>,

    /// GID mapping table (namespace ID <-> parent ID).
    gid_map: RwLock<IdMapTable>,

    /// Flag indicating UID map has been written (single-write semantics).
    uid_map_set: AtomicBool,

    /// Flag indicating GID map has been written (single-write semantics).
    gid_map_set: AtomicBool,

    /// Sticky `/proc/<pid>/setgroups` = `"deny"` latch (CVE-2014-8989).
    /// Required before an unprivileged caller (without `CAP_SETGID` in parent)
    /// may write `gid_map`, and once latched permanently denies `setgroups(2)`
    /// for all tasks in this user namespace.
    setgroups_denied: AtomicBool,

    /// Creator's effective UID/GID in `parent` at `unshare(CLONE_NEWUSER)` /
    /// `clone(CLONE_NEWUSER)` time. Used to account for child network namespaces and authorize single-extent
    /// self-mapping (`uid_map` / `gid_map`) from inside the newly created
    /// namespace (matching Linux `user_namespace.owner`/`group` in
    /// `new_idmap_permitted()`). `None` for root and synthetic test fixtures.
    owner_parent_uid: Option<u32>,
    owner_parent_gid: Option<u32>,

    /// Creator's canonical host **real UID** (`ruid`) at `CLONE_NEWUSER` /
    /// `unshare(CLONE_NEWUSER)` time for hierarchical `RLIMIT_NPROC`
    /// creator-chain accounting (`#450`). Separated deliberately from
    /// `owner_parent_uid` / S7 namespace quotas (which use effective UID) so a
    /// process with `ruid != euid` cannot bypass `(parent_ns, ruid)` ceilings
    /// via `clone(CLONE_NEWUSER)` and `unshare(CLONE_NEWUSER)` never shifts
    /// real-UID NPROC charges onto a different parent UID without `setuid`.
    /// `None` for the root user namespace and synthetic ownerless test fixtures.
    creator_host_ruid: Option<u32>,

    /// Creator's enforced `RLIMIT_NPROC` ceiling at namespace creation time
    /// (Linux `enforced_nproc_rlimit()`): `u64::MAX` (`RLIM_INFINITY`) ONLY for
    /// canonical host real UID 0 in the root user namespace (and synthetic
    /// ownerless fixtures); otherwise the creator's soft `RLIMIT_NPROC`.
    parent_nproc_limit: u64,

    /// Lazily initialized, separately admitted liveness token shared with keys
    /// created in this non-initial namespace so deferred namespace retirement
    /// never keeps `UserNamespace` or any uncharged `ArcInner` alive.
    keyring_liveness: Mutex<Option<Arc<UserNsKeyringLiveness>>>,

    _count_permit: Option<NamespaceCountPermit>,

    /// Exact heap charge for the namespace Arc allocation.
    _arc_heap_charge: Option<HeapCharge>,
}

impl fmt::Debug for UserNamespace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UserNamespace")
            .field("id", &self.id.raw())
            .field("level", &self.level)
            .field("refcount", &self.refcount.load(Ordering::Relaxed))
            .field("uid_map_set", &self.uid_map_set.load(Ordering::Relaxed))
            .field("gid_map_set", &self.gid_map_set.load(Ordering::Relaxed))
            .finish()
    }
}

impl UserNamespace {
    /// Create the root user namespace (identity mapping).
    ///
    /// The root namespace has no mapping tables - all UIDs/GIDs pass through
    /// unchanged (identity mapping).
    fn new_root() -> Self {
        Self {
            id: NamespaceId::new(0),
            parent: None,
            level: 0,
            refcount: AtomicU32::new(1),
            uid_map: RwLock::new(IdMapTable::default()),
            gid_map: RwLock::new(IdMapTable::default()),
            // Root mapping is implicitly fixed (identity)
            uid_map_set: AtomicBool::new(true),
            gid_map_set: AtomicBool::new(true),
            setgroups_denied: AtomicBool::new(false),
            owner_parent_uid: None,
            owner_parent_gid: None,
            creator_host_ruid: None,
            parent_nproc_limit: u64::MAX,
            keyring_liveness: Mutex::new(None),
            _count_permit: None,
            _arc_heap_charge: None,
        }
    }

    /// Create a new child user namespace.
    ///
    /// # Arguments
    ///
    /// * `parent` - Parent namespace to derive from
    ///
    /// # Returns
    ///
    /// New child namespace with empty mapping tables (to be configured later)
    ///
    /// # Errors
    ///
    /// * `MaxDepthExceeded` - Maximum nesting depth reached
    /// * `MaxNamespaces` - System-wide namespace limit reached
    pub fn new_child(parent: Arc<UserNamespace>) -> Result<Arc<Self>, UserNsError> {
        let charge_set = NamespaceChargeSet::for_owner_user_ns(&parent);
        Self::new_child_with_owner_and_nproc_context(
            parent,
            None,
            None,
            u64::MAX,
            &NamespaceCreateContext::with_quota(
                &USER_NS_COUNT,
                &NEXT_USER_NS_ID,
                MAX_USER_NS_COUNT,
                NamespaceKind::User,
                charge_set,
            ),
        )
    }

    /// Create a new child user namespace recording the creator's parent-namespace
    /// effective `(uid, gid)` for Linux single-extent self-mapping after
    /// `unshare(CLONE_NEWUSER)` / `clone(CLONE_NEWUSER)`.
    pub fn new_child_with_owner(
        parent: Arc<UserNamespace>,
        owner_parent_ids: Option<(u32, u32)>,
    ) -> Result<Arc<Self>, UserNsError> {
        let creator_host_uid_opt =
            owner_parent_ids.and_then(|(uid, _)| parent.map_uid_from_ns(uid));
        let quota_host_uid = match owner_parent_ids {
            Some((uid, _)) => parent.map_uid_from_ns(uid).unwrap_or(u32::MAX),
            None => crate::mount_namespace::namespace_accounting::current_effective_host_uid(),
        };
        let charge_set = NamespaceChargeSet::from_user_ns(&parent, quota_host_uid);
        Self::new_child_with_owner_and_nproc_context(
            parent,
            owner_parent_ids,
            creator_host_uid_opt,
            u64::MAX,
            &NamespaceCreateContext::with_quota(
                &USER_NS_COUNT,
                &NEXT_USER_NS_ID,
                MAX_USER_NS_COUNT,
                NamespaceKind::User,
                charge_set,
            ),
        )
    }

    /// Create a new child user namespace recording both owner IDs (effective
    /// UID/GID for single-extent self-mapping and S7 namespace quota charging)
    /// and the creator's canonical host real UID + enforced `RLIMIT_NPROC`
    /// ceiling for hierarchical `RLIMIT_NPROC` ancestor accounting.
    pub fn new_child_with_owner_and_nproc(
        parent: Arc<UserNamespace>,
        owner_parent_ids: Option<(u32, u32)>,
        quota_host_euid: Option<u32>,
        nproc_creator_host_ruid: Option<u32>,
        parent_nproc_limit: u64,
    ) -> Result<Arc<Self>, UserNsError> {
        let quota_host_uid = quota_host_euid
            .or_else(|| owner_parent_ids.and_then(|(uid, _)| parent.map_uid_from_ns(uid)))
            .unwrap_or_else(|| {
                if owner_parent_ids.is_some() {
                    u32::MAX
                } else {
                    crate::mount_namespace::namespace_accounting::current_effective_host_uid()
                }
            });
        let charge_set = NamespaceChargeSet::from_user_ns(&parent, quota_host_uid);
        Self::new_child_with_owner_and_nproc_context(
            parent,
            owner_parent_ids,
            nproc_creator_host_ruid,
            parent_nproc_limit,
            &NamespaceCreateContext::with_quota(
                &USER_NS_COUNT,
                &NEXT_USER_NS_ID,
                MAX_USER_NS_COUNT,
                NamespaceKind::User,
                charge_set,
            ),
        )
    }

    fn new_child_with_context(
        parent: Arc<UserNamespace>,
        context: &NamespaceCreateContext,
    ) -> Result<Arc<Self>, UserNsError> {
        Self::new_child_with_owner_and_nproc_context(parent, None, None, u64::MAX, context)
    }

    fn new_child_with_owner_and_nproc_context(
        parent: Arc<UserNamespace>,
        owner_parent_ids: Option<(u32, u32)>,
        creator_host_ruid: Option<u32>,
        parent_nproc_limit: u64,
        context: &NamespaceCreateContext,
    ) -> Result<Arc<Self>, UserNsError> {
        // Check depth limit
        if parent.level >= MAX_USER_NS_LEVEL {
            return Err(UserNsError::MaxDepthExceeded);
        }

        let (count_permit, id) = context.reserve_id().map_err(|error| match error {
            NamespaceCreateError::MaxCount => UserNsError::MaxNamespaces,
            NamespaceCreateError::IdOverflow => UserNsError::NamespaceIdOverflow,
            NamespaceCreateError::OutOfMemory => UserNsError::OutOfMemory,
        })?;

        context
            .check(NamespaceCreateStage::ArcLayout)
            .map_err(|_| UserNsError::OutOfMemory)?;
        let arc_bytes =
            arc_charge_bytes::<UserNamespace>().map_err(|_| UserNsError::OutOfMemory)?;
        context
            .check(NamespaceCreateStage::HeapReserve)
            .map_err(|_| UserNsError::OutOfMemory)?;
        let arc_reservation = try_reserve_heap(HeapClass::CoreProcess, arc_bytes)
            .map_err(|_| UserNsError::OutOfMemory)?;
        let mut child = context
            .try_arc(Self {
                id: NamespaceId::new(id),
                parent: Some(parent.clone()),
                level: parent.level.saturating_add(1),
                refcount: AtomicU32::new(1),
                uid_map: RwLock::new(IdMapTable::default()),
                gid_map: RwLock::new(IdMapTable::default()),
                // Child starts with unset mappings
                uid_map_set: AtomicBool::new(false),
                gid_map_set: AtomicBool::new(false),
                setgroups_denied: AtomicBool::new(parent.is_setgroups_denied()),
                owner_parent_uid: owner_parent_ids.map(|(uid, _)| uid),
                owner_parent_gid: owner_parent_ids.map(|(_, gid)| gid),
                creator_host_ruid,
                parent_nproc_limit,
                keyring_liveness: Mutex::new(None),
                _count_permit: Some(count_permit),
                _arc_heap_charge: None,
            })
            .map_err(|_| UserNsError::OutOfMemory)?;

        context
            .check(NamespaceCreateStage::HeapCommit)
            .map_err(|_| UserNsError::OutOfMemory)?;
        let charge = arc_reservation
            .commit()
            .map_err(|_| UserNsError::OutOfMemory)?;
        Arc::get_mut(&mut child)
            .expect("fresh user namespace Arc must be unique")
            ._arc_heap_charge = Some(charge);

        Ok(child)
    }

    #[cfg(feature = "namespace_probe")]
    pub(crate) fn probe_child(context: NamespaceCreateContext) -> Result<Arc<Self>, UserNsError> {
        Self::new_child_with_context(
            ROOT_USER_NAMESPACE.clone(),
            &context.with_id_source(&NEXT_USER_NS_ID),
        )
    }

    /// Fast non-allocating fetch of the keyring liveness token for a
    /// non-initial user namespace (returns `None` for root or if not yet
    /// initialized).
    #[inline]
    pub(crate) fn try_keyring_liveness(&self) -> Option<Arc<UserNsKeyringLiveness>> {
        if self.is_root() {
            return None;
        }
        self.keyring_liveness.lock().as_ref().map(Arc::clone)
    }

    /// Fetch or lazily allocate the separately admitted keyring liveness token
    /// for a non-initial user namespace. Allocates outside any internal lock.
    pub(crate) fn get_or_init_keyring_liveness(
        &self,
    ) -> Result<Option<Arc<UserNsKeyringLiveness>>, UserNsError> {
        if self.is_root() {
            return Ok(None);
        }
        if let Some(existing) = self.keyring_liveness.lock().as_ref().map(Arc::clone) {
            return Ok(Some(existing));
        }
        let fresh = UserNsKeyringLiveness::try_new()?;
        let mut guard = self.keyring_liveness.lock();
        let chosen = if let Some(existing) = guard.as_ref() {
            Arc::clone(existing)
        } else {
            *guard = Some(Arc::clone(&fresh));
            Arc::clone(&fresh)
        };
        drop(guard);
        // Drop any redundant candidate AFTER releasing the spinlock.
        drop(fresh);
        Ok(Some(chosen))
    }

    /// Get namespace identifier.
    #[inline]
    pub fn id(&self) -> NamespaceId {
        self.id
    }

    /// Get parent namespace.
    #[inline]
    pub fn parent(&self) -> Option<Arc<UserNamespace>> {
        self.parent.clone()
    }

    /// Borrow parent namespace without cloning its `Arc`.
    #[inline]
    pub(crate) fn parent_ref(&self) -> Option<&UserNamespace> {
        self.parent.as_deref()
    }

    /// Creator's canonical host real UID recorded for hierarchical `RLIMIT_NPROC`
    /// ancestor accounting (`None` for root or synthetic ownerless fixtures).
    #[inline]
    pub(crate) fn creator_host_ruid(&self) -> Option<u32> {
        self.creator_host_ruid
    }

    /// Creator's captured `RLIMIT_NPROC` ceiling for ancestor admission checks.
    #[inline]
    pub(crate) fn parent_nproc_limit(&self) -> u64 {
        self.parent_nproc_limit
    }

    /// Get nesting level.
    #[inline]
    pub fn level(&self) -> u8 {
        self.level
    }

    /// Borrow the unique map at a given level in this immutable lineage.
    pub(crate) fn ancestor_at_level(&self, level: u8) -> Option<&Self> {
        let mut ns = self;
        while ns.level > level {
            ns = ns.parent.as_deref()?;
        }
        (ns.level == level).then_some(ns)
    }

    /// Check if this is the root namespace.
    #[inline]
    pub fn is_root(&self) -> bool {
        self.parent.is_none()
    }

    /// Charge the creator recorded in the *parent* before the child's own
    /// maps exist. CLONE_NEWUSER validates that this translation exists.
    /// In the initial user namespace use the creating task's real host UID.
    pub(crate) fn network_owner_uid(&self) -> u32 {
        match self.parent.as_ref() {
            None => mm::heap_admission::current_host_uid().unwrap_or(0),
            Some(parent) => self
                .owner_parent_uid
                .and_then(|uid| parent.map_uid_from_ns(uid))
                .unwrap_or(u32::MAX),
        }
    }

    /// Return `true` iff `self` is the same user namespace as `target` or an ancestor of `target`.
    pub fn is_same_or_ancestor_of(&self, target: &UserNamespace) -> bool {
        target.managed_by(self.id)
    }

    /// Namespace handles carry the ID of their governing user namespace.
    /// Walk the immutable parent links without a registry lookup or locks.
    pub(crate) fn managed_by(&self, id: NamespaceId) -> bool {
        let mut cur = Some(self);
        while let Some(ns) = cur {
            if ns.id == id {
                return true;
            }
            cur = ns.parent_ref();
        }
        false
    }

    /// The creator has authority over the child (and its descendants)
    /// only while acting with the recorded effective UID in that parent.
    pub(crate) fn owned_by(&self, parent: &Self, euid: u32) -> bool {
        self.ancestor_at_level(parent.level + 1)
            .is_some_and(|child| {
                child.parent_ref().is_some_and(|ns| ns.id == parent.id)
                    && child.owner_parent_uid == Some(euid)
            })
    }

    /// Get reference count.
    #[inline]
    pub fn ref_count(&self) -> u32 {
        self.refcount.load(Ordering::Acquire)
    }

    /// Increment reference count (R112-2: overflow-safe).
    #[inline]
    pub fn inc_ref(&self) {
        self.refcount
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| v.checked_add(1))
            .expect("UserNamespace refcount overflow");
    }

    /// Decrement reference count.
    #[inline]
    pub fn dec_ref(&self) {
        self.refcount.fetch_sub(1, Ordering::AcqRel);
    }

    /// Check if UID mapping has been configured.
    #[inline]
    pub fn uid_map_is_set(&self) -> bool {
        self.uid_map_set.load(Ordering::Acquire)
    }

    /// Check if GID mapping has been configured.
    #[inline]
    pub fn gid_map_is_set(&self) -> bool {
        self.gid_map_set.load(Ordering::Acquire)
    }

    /// Latch `setgroups = "deny"` on this user namespace (sticky, Linux
    /// `user_namespaces(7)` / CVE-2014-8989). Returns `true` if this call
    /// transitioned the state from allowed to denied.
    #[inline]
    pub fn set_setgroups_denied(&self) -> bool {
        !self.setgroups_denied.swap(true, Ordering::AcqRel)
    }

    /// Return `true` iff `setgroups(2)` is permitted by this user namespace
    /// (not denied in this namespace or any ancestor, and if non-root,
    /// `gid_map` has been written — Linux `user_namespaces(7)` / CVE-2014-8989).
    ///
    /// Checking `gid_map_is_set()` (Acquire) BEFORE `is_setgroups_denied()`
    /// (Acquire) synchronizes-with `set_mapping`'s Release store so a
    /// concurrent `"deny"` + `gid_map` writer can never be torn across the two
    /// loads.
    #[inline]
    pub fn is_setgroups_allowed(&self) -> bool {
        self.is_root() || (self.gid_map_is_set() && !self.is_setgroups_denied())
    }

    /// Atomically validate and latch `setgroups = "deny"` against concurrent
    /// `gid_map` writes by serializing on `self.gid_map.write()`.
    ///
    /// Rejects the initial (root) user namespace and any namespace whose
    /// `gid_map` was already committed while `setgroups` is still allowed.
    pub fn try_set_setgroups_denied(&self) -> Result<bool, UserNsError> {
        if self.is_root() {
            return Err(UserNsError::PermissionDenied);
        }
        let _gid_guard = self.gid_map.write();
        if self.gid_map_set.load(Ordering::Acquire) && !self.is_setgroups_denied() {
            return Err(UserNsError::PermissionDenied);
        }
        Ok(!self.setgroups_denied.swap(true, Ordering::AcqRel))
    }

    /// Return `true` iff `setgroups` has been permanently denied for this
    /// user namespace or any of its ancestors.
    pub fn is_setgroups_denied(&self) -> bool {
        if self.setgroups_denied.load(Ordering::Acquire) {
            return true;
        }
        let mut cur = self.parent.as_ref();
        while let Some(ns) = cur {
            if ns.setgroups_denied.load(Ordering::Acquire) {
                return true;
            }
            cur = ns.parent.as_ref();
        }
        false
    }

    /// Alias for [`Self::is_setgroups_allowed`] (Linux `userns_may_setgroups`).
    #[inline]
    pub fn may_setgroups(&self) -> bool {
        self.is_setgroups_allowed()
    }

    /// Translate a host UID into this namespace's UID.
    ///
    /// # Arguments
    ///
    /// * `host_uid` - UID on the host system
    ///
    /// # Returns
    ///
    /// The corresponding UID in this namespace, or None if unmapped.
    /// Root namespace always returns identity (input = output).
    pub fn map_uid_to_ns(&self, host_uid: u32) -> Option<u32> {
        if self.is_root() {
            return Some(host_uid);
        }

        // A child map's outside ID is expressed in the parent namespace.  Map
        // the global host ID through the parent chain first, then apply this
        // namespace's sorted reverse extent table in O(log N).
        let parent_uid = self.parent.as_ref()?.map_uid_to_ns(host_uid)?;
        self.uid_map.read().lookup_to_ns(parent_uid)
    }

    /// Translate a namespace UID back to host UID.
    ///
    /// # Arguments
    ///
    /// * `ns_uid` - UID inside this namespace
    ///
    /// # Returns
    ///
    /// The corresponding host UID, or None if unmapped.
    /// Root namespace always returns identity (input = output).
    pub fn map_uid_from_ns(&self, ns_uid: u32) -> Option<u32> {
        if self.is_root() {
            return Some(ns_uid);
        }

        let parent_uid = self.uid_map.read().lookup_from_ns(ns_uid)?;
        self.parent.as_ref()?.map_uid_from_ns(parent_uid)
    }

    /// Translate a host GID into this namespace's GID.
    ///
    /// # Arguments
    ///
    /// * `host_gid` - GID on the host system
    ///
    /// # Returns
    ///
    /// The corresponding GID in this namespace, or None if unmapped.
    /// Root namespace always returns identity (input = output).
    pub fn map_gid_to_ns(&self, host_gid: u32) -> Option<u32> {
        if self.is_root() {
            return Some(host_gid);
        }

        let parent_gid = self.parent.as_ref()?.map_gid_to_ns(host_gid)?;
        self.gid_map.read().lookup_to_ns(parent_gid)
    }

    /// Translate a namespace GID back to host GID.
    ///
    /// # Arguments
    ///
    /// * `ns_gid` - GID inside this namespace
    ///
    /// # Returns
    ///
    /// The corresponding host GID, or None if unmapped.
    /// Root namespace always returns identity (input = output).
    pub fn map_gid_from_ns(&self, ns_gid: u32) -> Option<u32> {
        if self.is_root() {
            return Some(ns_gid);
        }

        let parent_gid = self.gid_map.read().lookup_from_ns(ns_gid)?;
        self.parent.as_ref()?.map_gid_from_ns(parent_gid)
    }

    /// Set UID mapping table.
    ///
    /// This can only be called once (single-write semantics, matching Linux).
    ///
    /// # Arguments
    ///
    /// * `mappings` - Vector of UID mapping extents
    ///
    /// # Errors
    ///
    /// * `MappingAlreadySet` - UID mapping was already written
    /// * `InvalidMapping` - Mapping has overlaps, overflow, or empty count
    /// * `TooManyMappings` - More than MAX_MAPPINGS extents
    /// * `PermissionDenied` - Caller lacks permission to set this mapping
    pub fn set_uid_map(&self, mappings: Vec<UidGidMapping>) -> Result<(), UserNsError> {
        // Check permission before attempting to set mapping
        self.ensure_mapping_allowed(&mappings, MappingKind::Uid)?;
        set_mapping(&self.uid_map, &self.uid_map_set, mappings)
    }

    /// Set the UID map on behalf of the process that created this namespace.
    ///
    /// Procfs keeps the process-relationship check (the writer must be the
    /// target's direct parent, or host root) at the VFS boundary.  This method
    /// performs the namespace-side half of that check and, importantly, does
    /// not consult the ambient `current_euid()`: the caller snapshot captured
    /// by procfs is passed in explicitly.  That prevents a namespace-local
    /// UID 0 from being mistaken for host root when a caller races a setns or
    /// credential change.
    ///
    /// `caller_is_namespace_root` must be derived from the caller's effective
    /// UID (not the GID used for a gid_map write); it is supplied separately so
    /// an egid of zero cannot grant UID/GID administration by accident.
    pub fn set_uid_map_from_parent(
        &self,
        mappings: Vec<UidGidMapping>,
        caller_user_ns: &Arc<UserNamespace>,
        caller_id: u32,
        caller_is_namespace_root: bool,
        caller_is_host_root: bool,
    ) -> Result<(), UserNsError> {
        self.ensure_parent_mapping_allowed(
            &mappings,
            MappingKind::Uid,
            caller_user_ns,
            caller_id,
            caller_is_namespace_root,
            caller_is_host_root,
        )?;
        set_mapping(&self.uid_map, &self.uid_map_set, mappings)
    }

    /// Set GID mapping table.
    ///
    /// This can only be called once (single-write semantics, matching Linux).
    ///
    /// # Arguments
    ///
    /// * `mappings` - Vector of GID mapping extents
    ///
    /// # Errors
    ///
    /// * `MappingAlreadySet` - GID mapping was already written
    /// * `InvalidMapping` - Mapping has overlaps, overflow, or empty count
    /// * `TooManyMappings` - More than MAX_MAPPINGS extents
    /// * `PermissionDenied` - Caller lacks permission to set this mapping
    pub fn set_gid_map(&self, mappings: Vec<UidGidMapping>) -> Result<(), UserNsError> {
        // Check permission before attempting to set mapping
        self.ensure_mapping_allowed(&mappings, MappingKind::Gid)?;
        set_mapping(&self.gid_map, &self.gid_map_set, mappings)
    }

    /// Set the GID map on behalf of the process that created this namespace.
    ///
    /// See [`Self::set_uid_map_from_parent`] for the authorization contract.
    pub fn set_gid_map_from_parent(
        &self,
        mappings: Vec<UidGidMapping>,
        caller_user_ns: &Arc<UserNamespace>,
        caller_id: u32,
        caller_is_namespace_root: bool,
        caller_is_host_root: bool,
    ) -> Result<(), UserNsError> {
        self.ensure_parent_mapping_allowed(
            &mappings,
            MappingKind::Gid,
            caller_user_ns,
            caller_id,
            caller_is_namespace_root,
            caller_is_host_root,
        )?;
        set_mapping(&self.gid_map, &self.gid_map_set, mappings)
    }

    /// Fallibly get current UID mappings (for procfs display, sorted by `ns_id`).
    pub fn try_uid_mappings(&self) -> Result<Vec<UidGidMapping>, UserNsError> {
        let guard = self.uid_map.read();
        let mut out = Vec::new();
        out.try_reserve_exact(guard.forward.len())
            .map_err(|_| UserNsError::OutOfMemory)?;
        out.extend_from_slice(&guard.forward);
        Ok(out)
    }

    /// Fallibly get current GID mappings (for procfs display, sorted by `ns_id`).
    pub fn try_gid_mappings(&self) -> Result<Vec<UidGidMapping>, UserNsError> {
        let guard = self.gid_map.read();
        let mut out = Vec::new();
        out.try_reserve_exact(guard.forward.len())
            .map_err(|_| UserNsError::OutOfMemory)?;
        out.extend_from_slice(&guard.forward);
        Ok(out)
    }

    /// Get current UID mappings (sorted by `ns_id`).
    pub fn uid_mappings(&self) -> Vec<UidGidMapping> {
        self.try_uid_mappings().unwrap_or_default()
    }

    /// Get current GID mappings (sorted by `ns_id`).
    pub fn gid_mappings(&self) -> Vec<UidGidMapping> {
        self.try_gid_mappings().unwrap_or_default()
    }

    /// Ensure the caller has permission to set mappings in this namespace.
    ///
    /// Linux permission model (user_namespaces(7)):
    /// - Process must have CAP_SETUID/CAP_SETGID in parent namespace, OR
    /// - Process can only map its own UID/GID (single-extent mapping to self)
    /// - Mapped host IDs must be within parent namespace's mapped range
    ///
    /// # Arguments
    ///
    /// * `mappings` - The proposed mapping extents
    /// * `kind` - Whether this is a UID or GID mapping
    ///
    /// # Returns
    ///
    /// Ok(()) if the caller has permission, Err(PermissionDenied) otherwise
    fn ensure_mapping_allowed(
        &self,
        mappings: &[UidGidMapping],
        kind: MappingKind,
    ) -> Result<(), UserNsError> {
        // Resolve the complete caller snapshot, including its user namespace.
        // Looking only at the numeric euid would let UID 0 in an unrelated
        // descendant namespace configure this target (the original dead-setter
        // implementation had exactly that flaw).
        let caller_pid = crate::process::current_pid().ok_or(UserNsError::PermissionDenied)?;
        let caller = {
            let table = crate::process::PROCESS_TABLE.read();
            table
                .get(caller_pid)
                .and_then(|slot| slot.as_ref())
                .cloned()
                .ok_or(UserNsError::PermissionDenied)?
        };
        let (caller_user_ns, caller_euid, caller_egid, has_required_cap) = {
            let caller_guard = caller.lock();
            if matches!(
                caller_guard.state,
                crate::process::ProcessState::Zombie | crate::process::ProcessState::Terminated
            ) {
                return Err(UserNsError::PermissionDenied);
            }
            let creds = caller_guard
                .try_credentials_read()
                .ok_or(UserNsError::PermissionDenied)?;
            let req_cap = match kind {
                MappingKind::Uid => crate::process::CAP_SETUID,
                MappingKind::Gid => crate::process::CAP_SETGID,
            };
            (
                caller_guard.user_ns.clone(),
                creds.euid,
                creds.egid,
                creds.has_cap(req_cap),
            )
        };
        let caller_id = match kind {
            MappingKind::Uid => caller_euid,
            MappingKind::Gid => caller_egid,
        };
        // Linux `new_idmap_permitted`: arbitrary ID mappings require explicit
        // `CAP_SETUID`/`CAP_SETGID` in the parent (or root) user namespace,
        // never bare `euid == 0`.
        let caller_is_namespace_root = has_required_cap;
        let caller_is_host_root = caller_user_ns.is_root() && has_required_cap;
        self.ensure_parent_mapping_allowed_pair(
            mappings,
            kind,
            &caller_user_ns,
            caller_id,
            caller_euid,
            caller_egid,
            caller_is_namespace_root,
            caller_is_host_root,
        )
    }

    /// Translate `ns_id` one hop up into `self`'s parent namespace using `self`'s
    /// local mapping table (returning `None` if unmapped).
    fn map_id_to_parent_local(&self, ns_id: u32, kind: MappingKind) -> Option<u32> {
        match kind {
            MappingKind::Uid => self.uid_map.read().lookup_from_ns(ns_id),
            MappingKind::Gid => self.gid_map.read().lookup_from_ns(ns_id),
        }
    }

    /// Validate the namespace-side authorization for a procfs map writer.
    ///
    /// A non-root caller must be in the *exact* parent user namespace.  Merely
    /// being UID 0 in a descendant namespace is not sufficient: capabilities
    /// are scoped to the namespace that owns the target map.  Host root is a
    /// deliberate exception, but even it remains subject to parent-range
    /// containment so nested mappings cannot name IDs invisible to the parent.
    fn ensure_parent_mapping_allowed(
        &self,
        mappings: &[UidGidMapping],
        kind: MappingKind,
        caller_user_ns: &Arc<UserNamespace>,
        caller_id: u32,
        caller_is_namespace_root: bool,
        caller_is_host_root: bool,
    ) -> Result<(), UserNsError> {
        self.ensure_parent_mapping_allowed_pair(
            mappings,
            kind,
            caller_user_ns,
            caller_id,
            caller_id,
            caller_id,
            caller_is_namespace_root,
            caller_is_host_root,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_parent_mapping_allowed_pair(
        &self,
        mappings: &[UidGidMapping],
        kind: MappingKind,
        caller_user_ns: &Arc<UserNamespace>,
        caller_id: u32,
        caller_euid: u32,
        caller_egid: u32,
        caller_is_namespace_root: bool,
        caller_is_host_root: bool,
    ) -> Result<(), UserNsError> {
        if self.is_root() {
            return Err(UserNsError::PermissionDenied);
        }

        let parent = self.parent.as_ref().ok_or(UserNsError::PermissionDenied)?;
        let caller_cap_over_parent = caller_is_host_root
            || (caller_is_namespace_root && caller_user_ns.is_same_or_ancestor_of(parent));
        if !caller_cap_over_parent && !Arc::ptr_eq(parent, caller_user_ns) {
            // Linux `new_idmap_permitted()`: after `unshare(CLONE_NEWUSER)` or
            // `clone(CLONE_NEWUSER)`, a task inside the newly created namespace
            // may publish a single-extent mapping of its creator's own parent
            // UID/GID ONLY if the caller's own effective UID/GID in `parent`
            // STILL matches the namespace creator's `(owner_parent_uid,
            // owner_parent_gid)` (preventing another UID/GID added via a
            // multi-entry map from stealing the creator's parent UID/GID),
            // enforcing CVE-2014-8989 `setgroups="deny"` for `gid_map` and
            // parent-range containment.
            let self_in_target_ns = core::ptr::eq(self as *const Self, Arc::as_ptr(caller_user_ns));
            if !self_in_target_ns {
                return Err(UserNsError::PermissionDenied);
            }
            let (Some(owner_uid), Some(owner_gid)) = (self.owner_parent_uid, self.owner_parent_gid)
            else {
                return Err(UserNsError::PermissionDenied);
            };
            // In Nilix, `unshare(CLONE_NEWUSER)` preserves the creator's raw
            // parent-namespace `(euid, egid)` in `Credentials` until an explicit
            // `setuid`/`setgid` (whereas `setns` translates credentials and
            // `set*id` rejects unmapped IDs). Thus a caller's ID matches the
            // creator iff either its local translation equals the owner's parent
            // ID, or it is still unmapped in `self` and equals the owner's raw
            // parent ID. Any ID mapped to a different parent ID (e.g. a second
            // UID/GID added via a multi-entry map) is strictly rejected.
            let caller_matches_owner_uid =
                match self.map_id_to_parent_local(caller_euid, MappingKind::Uid) {
                    Some(mapped) => mapped == owner_uid,
                    None => caller_euid == owner_uid,
                };
            let caller_matches_owner_gid =
                match self.map_id_to_parent_local(caller_egid, MappingKind::Gid) {
                    Some(mapped) => mapped == owner_gid,
                    None => caller_egid == owner_gid,
                };
            if !caller_matches_owner_uid || !caller_matches_owner_gid {
                return Err(UserNsError::PermissionDenied);
            }
            if matches!(kind, MappingKind::Gid) && !self.is_setgroups_denied() {
                return Err(UserNsError::PermissionDenied);
            }
            if mappings.len() != 1 {
                return Err(UserNsError::PermissionDenied);
            }
            let owner_parent_id = match kind {
                MappingKind::Uid => owner_uid,
                MappingKind::Gid => owner_gid,
            };
            let mapping = &mappings[0];
            if mapping.count != 1 || mapping.host_id != owner_parent_id {
                return Err(UserNsError::PermissionDenied);
            }
            return self.validate_parent_containment(mappings, kind);
        }

        if !caller_cap_over_parent {
            // CVE-2014-8989: an unprivileged writer (lacking `CAP_SETGID` in
            // the parent namespace) MUST write `"deny"` to `/proc/<pid>/setgroups`
            // before publishing `gid_map`, preventing supplementary-group drop
            // bypasses on negative-group ACLs.
            if matches!(kind, MappingKind::Gid) && !self.is_setgroups_denied() {
                return Err(UserNsError::PermissionDenied);
            }
            // A non-root writer may only map its own parent-namespace ID to a
            // single namespace ID.  This is the unprivileged user-namespace
            // rule and also prevents arbitrary range grants by a same-UID
            // procfs peer.
            if mappings.len() != 1 {
                return Err(UserNsError::PermissionDenied);
            }
            let mapping = &mappings[0];
            if mapping.count != 1 || mapping.host_id != caller_id {
                return Err(UserNsError::PermissionDenied);
            }
        }

        self.validate_parent_containment(mappings, kind)
    }

    /// Validate that all IDs supplied in a child mapping are visible in the
    /// parent namespace.
    ///
    /// The `host_id` field of a child map is an ID in the *parent namespace*,
    /// not a host-global ID.  Therefore containment is checked against the
    /// parent's `ns_id` ranges.  Checking the parent's `host_id` ranges would
    /// reject valid nested maps (and could make the accepted set depend on an
    /// unrelated outer mapping offset).
    fn validate_parent_containment(
        &self,
        mappings: &[UidGidMapping],
        kind: MappingKind,
    ) -> Result<(), UserNsError> {
        let parent = match &self.parent {
            Some(p) => p,
            None => return Ok(()), // Root has no restrictions
        };

        // Root parent has identity mapping - all IDs are valid
        if parent.is_root() {
            return Ok(());
        }

        // Check each child extent against the parent's sorted `ns_id` table
        // without cloning the parent's vector.
        let parent_guard = match kind {
            MappingKind::Uid => parent.uid_map.read(),
            MappingKind::Gid => parent.gid_map.read(),
        };
        for m in mappings {
            if !range_within_parent(&parent_guard.forward, m.host_id, m.count) {
                return Err(UserNsError::PermissionDenied);
            }
        }

        Ok(())
    }
}

/// Validate and store UID/GID mappings with O(N log N) overlap/overflow checks.
fn set_mapping(
    table: &RwLock<IdMapTable>,
    flag: &AtomicBool,
    mappings: Vec<UidGidMapping>,
) -> Result<(), UserNsError> {
    // Fast path for the common repeated-write case.  Do not set the flag yet:
    // readers use it as the publication bit, so setting it before the table
    // write would expose a transient "set but empty" mapping.
    if flag.load(Ordering::Acquire) {
        return Err(UserNsError::MappingAlreadySet);
    }

    let built = validate_and_build_idmap(mappings)?;

    // Serialize the final single-write decision with the table publication.
    // A concurrent writer that won the race re-checks the flag while holding
    // the same lock and cannot overwrite the first committed map.
    let mut guard = table.write();
    if flag.load(Ordering::Acquire) {
        return Err(UserNsError::MappingAlreadySet);
    }
    *guard = built;
    flag.store(true, Ordering::Release);
    drop(guard);
    crate::process::bump_syscall_slow_event_seq();
    Ok(())
}

/// Validate mapping extents and build sorted forward/reverse lookup tables in O(N log N).
fn validate_and_build_idmap(mappings: Vec<UidGidMapping>) -> Result<IdMapTable, UserNsError> {
    if mappings.is_empty() {
        return Err(UserNsError::InvalidMapping);
    }
    if mappings.len() > MAX_MAPPINGS {
        return Err(UserNsError::TooManyMappings);
    }
    for m in &mappings {
        if m.count == 0 {
            return Err(UserNsError::InvalidMapping);
        }
        m.ns_id
            .checked_add(m.count)
            .ok_or(UserNsError::InvalidMapping)?;
        m.host_id
            .checked_add(m.count)
            .ok_or(UserNsError::InvalidMapping)?;
    }

    let mut reverse = Vec::new();
    reverse
        .try_reserve_exact(mappings.len())
        .map_err(|_| UserNsError::OutOfMemory)?;
    reverse.extend_from_slice(&mappings);

    let mut forward = mappings;
    forward.sort_unstable_by_key(|m| m.ns_id);
    for w in forward.windows(2) {
        if w[0].ns_id + w[0].count > w[1].ns_id {
            return Err(UserNsError::InvalidMapping);
        }
    }

    reverse.sort_unstable_by_key(|m| m.host_id);
    for w in reverse.windows(2) {
        if w[0].host_id + w[0].count > w[1].host_id {
            return Err(UserNsError::InvalidMapping);
        }
    }

    Ok(IdMapTable { forward, reverse })
}

/// Validate mapping extents for correctness.
#[cfg(test)]
fn validate_mappings(mappings: &[UidGidMapping]) -> Result<(), UserNsError> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(mappings.len())
        .map_err(|_| UserNsError::OutOfMemory)?;
    copy.extend_from_slice(mappings);
    validate_and_build_idmap(copy).map(|_| ())
}

/// Check if two ranges overlap.
#[cfg(test)]
#[inline]
fn ranges_overlap(start_a: u32, count_a: u32, start_b: u32, count_b: u32) -> bool {
    let end_a = start_a.saturating_add(count_a);
    let end_b = start_b.saturating_add(count_b);
    start_a < end_b && start_b < end_a
}

/// Check if a parent-namespace ID range `[parent_id_start, parent_id_start + count)`
/// is fully covered by the union of contiguous parent `ns_id` extents.
///
/// For example, if a parent maps `0..1` and `1..65537` (from separate subuid
/// allocations), a child mapping `0..1000` is fully covered across both adjacent
/// extents, while any gap in the parent's mapped set is rejected.
fn range_within_parent(
    parent_mappings: &[UidGidMapping],
    parent_id_start: u32,
    count: u32,
) -> bool {
    if count == 0 {
        return false;
    }
    let Some(parent_id_end) = parent_id_start.checked_add(count) else {
        return false;
    };
    let mut cur = parent_id_start;
    if parent_mappings.windows(2).all(|w| w[0].ns_id <= w[1].ns_id) {
        let mut idx = parent_mappings.partition_point(|pm| pm.ns_id <= cur);
        if idx == 0 {
            return false;
        }
        idx -= 1;
        while cur < parent_id_end {
            let Some(pm) = parent_mappings.get(idx) else {
                return false;
            };
            let Some(pm_end) = pm.ns_id.checked_add(pm.count) else {
                return false;
            };
            if cur < pm.ns_id || cur >= pm_end {
                return false;
            }
            cur = pm_end;
            idx += 1;
        }
        return true;
    }
    while cur < parent_id_end {
        let mut advanced = false;
        for pm in parent_mappings {
            let Some(pm_end) = pm.ns_id.checked_add(pm.count) else {
                return false;
            };
            if cur >= pm.ns_id && cur < pm_end {
                cur = pm_end;
                advanced = true;
                break;
            }
        }
        if !advanced {
            return false;
        }
    }
    true
}

// ============================================================================
// Public API
// ============================================================================

/// Initialize the user namespace subsystem.
///
/// Returns the root user namespace. Should be called during kernel initialization.
#[inline]
pub fn init() -> Arc<UserNamespace> {
    ROOT_USER_NAMESPACE.clone()
}

/// Create a new child user namespace (for CLONE_NEWUSER).
///
/// # Arguments
///
/// * `parent` - Parent namespace to clone from
///
/// # Returns
///
/// New child namespace with isolated user/group ID space
///
/// # Errors
///
/// * `MaxDepthExceeded` - Maximum nesting depth reached
/// * `MaxNamespaces` - System-wide namespace limit reached
pub fn clone_user_namespace(parent: Arc<UserNamespace>) -> Result<Arc<UserNamespace>, UserNsError> {
    UserNamespace::new_child(parent)
}

pub fn clone_user_namespace_with_owner(
    parent: Arc<UserNamespace>,
    owner_parent_ids: Option<(u32, u32)>,
) -> Result<Arc<UserNamespace>, UserNsError> {
    UserNamespace::new_child_with_owner(parent, owner_parent_ids)
}

pub fn clone_user_namespace_with_owner_and_nproc(
    parent: Arc<UserNamespace>,
    owner_parent_ids: Option<(u32, u32)>,
    quota_host_euid: Option<u32>,
    nproc_creator_host_ruid: Option<u32>,
    parent_nproc_limit: u64,
) -> Result<Arc<UserNamespace>, UserNsError> {
    UserNamespace::new_child_with_owner_and_nproc(
        parent,
        owner_parent_ids,
        quota_host_euid,
        nproc_creator_host_ruid,
        parent_nproc_limit,
    )
}

/// Get the root user namespace.
#[inline]
pub fn root_user_namespace() -> Arc<UserNamespace> {
    ROOT_USER_NAMESPACE.clone()
}

/// Print namespace information for debugging.
pub fn print_user_namespace_info(ns: &Arc<UserNamespace>) {
    kprintln!(
        "[USER NS] id={}, level={}, refcount={}, uid_map_set={}, gid_map_set={}",
        ns.id().raw(),
        ns.level(),
        ns.ref_count(),
        ns.uid_map_is_set(),
        ns.gid_map_is_set()
    );
}

/// Get the current user namespace count.
#[inline]
pub fn user_ns_count() -> u32 {
    USER_NS_COUNT.load(Ordering::Relaxed)
}

// ============================================================================
// User Namespace File Descriptor
// ============================================================================

/// File descriptor wrapper for user namespace.
///
/// Used by setns(2) to switch a process's user namespace by holding
/// an open file descriptor to a namespace.
pub struct UserNamespaceFd {
    ns: Arc<UserNamespace>,
}

impl UserNamespaceFd {
    /// Create a new user namespace file descriptor.
    pub fn new(ns: Arc<UserNamespace>) -> Self {
        ns.inc_ref();
        Self { ns }
    }

    /// Access the underlying namespace.
    pub fn namespace(&self) -> Arc<UserNamespace> {
        self.ns.clone()
    }
}

impl Drop for UserNamespace {
    fn drop(&mut self) {
        if !self.is_root() {
            if let Some(liveness) = self.keyring_liveness.get_mut().as_ref() {
                liveness.mark_destroyed();
            }
            crate::syscall::retire_user_ns_keyrings(self.id.raw());
        }
    }
}

impl Drop for UserNamespaceFd {
    fn drop(&mut self) {
        self.ns.dec_ref();
    }
}

impl FileOps for UserNamespaceFd {
    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        self.try_clone_box()
    }

    fn try_clone_box(&self) -> Result<FileDescriptor, ()> {
        let prepared = FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)?;
        self.ns.inc_ref();
        Ok(prepared.finalize(Self {
            ns: Arc::clone(&self.ns),
        }))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "user_namespace_fd"
    }

    fn is_namespace_fd(&self) -> bool {
        true
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(crate::namespace_fd_stat(CLONE_NEWUSER, self.ns.id().raw()))
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mount_namespace::namespace_accounting::tests::{
        check_concurrent, check_constructor, check_depth,
    };
    use alloc::vec;

    #[test]
    fn user_constructor_failures_and_lifetime() {
        let root = Arc::new(UserNamespace::new_root());
        check_constructor(
            |context| UserNamespace::new_child_with_context(Arc::clone(&root), context),
            UserNsError::OutOfMemory,
            UserNsError::MaxNamespaces,
            UserNsError::NamespaceIdOverflow,
            &[
                NamespaceCreateStage::ArcLayout,
                NamespaceCreateStage::HeapReserve,
                NamespaceCreateStage::ArcAllocation,
                NamespaceCreateStage::HeapCommit,
            ],
        );
        assert_eq!(Arc::strong_count(&root), 1);
    }

    #[test]
    fn user_depth_retains_and_releases_parents() {
        check_depth(
            Arc::new(UserNamespace::new_root()),
            MAX_USER_NS_LEVEL,
            UserNamespace::new_child_with_context,
            UserNsError::MaxDepthExceeded,
        );
    }

    #[test]
    fn user_concurrent_limit() {
        let root = Arc::new(UserNamespace::new_root());
        check_concurrent(|context| {
            UserNamespace::new_child_with_context(Arc::clone(&root), context)
        });
        assert_eq!(Arc::strong_count(&root), 1);
    }
    #[test]
    fn test_root_namespace_identity() {
        let root = ROOT_USER_NAMESPACE.clone();
        assert!(root.is_root());
        assert_eq!(root.level(), 0);
        assert_eq!(root.map_uid_to_ns(1000), Some(1000));
        assert_eq!(root.map_uid_from_ns(0), Some(0));
    }

    #[test]
    fn test_mapping_validation() {
        let mappings = vec![
            UidGidMapping {
                ns_id: 0,
                host_id: 1000,
                count: 1,
            },
            UidGidMapping {
                ns_id: 1,
                host_id: 1001,
                count: 1,
            },
        ];
        assert!(validate_mappings(&mappings).is_ok());

        // Overlapping ns_id
        let bad_mappings = vec![
            UidGidMapping {
                ns_id: 0,
                host_id: 1000,
                count: 2,
            },
            UidGidMapping {
                ns_id: 1,
                host_id: 2000,
                count: 1,
            },
        ];
        assert!(validate_mappings(&bad_mappings).is_err());
    }

    #[test]
    fn test_ranges_overlap() {
        assert!(ranges_overlap(0, 10, 5, 10));
        assert!(!ranges_overlap(0, 5, 5, 5));
        assert!(!ranges_overlap(10, 5, 0, 5));
    }

    #[test]
    fn mapping_text_parser_is_strict_and_bounded() {
        let parsed = parse_mapping_text(b"0 1000 1\n10 2000 5\n").expect("valid map");
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[1].host_id, 2000);
        assert!(parse_mapping_text(b"0 1000").is_err());
        assert!(parse_mapping_text(b"0 1000 0").is_err());
        assert!(parse_mapping_text(b"0 1000 1 extra").is_err());
        let mut too_many = alloc::string::String::new();
        for i in 0..=MAX_MAPPINGS {
            use core::fmt::Write;
            let _ = writeln!(too_many, "{} {} 1", i, 1000 + i);
        }
        assert_eq!(
            parse_mapping_text(too_many.as_bytes()),
            Err(UserNsError::TooManyMappings)
        );
        assert!(parse_mapping_text(b"\xff").is_err());
        assert!(parse_mapping_text(&[b'1'; MAX_MAPPING_TEXT_BYTES + 1]).is_err());
    }

    #[test]
    fn mapping_validation_rejects_zero_and_overflow_ranges() {
        assert!(validate_mappings(&[UidGidMapping {
            ns_id: 0,
            host_id: 0,
            count: 0,
        }])
        .is_err());
        assert!(validate_mappings(&[UidGidMapping {
            ns_id: u32::MAX,
            host_id: 0,
            count: 2,
        }])
        .is_err());
    }

    #[test]
    fn parent_mapping_authorization_is_namespace_scoped() {
        let root = ROOT_USER_NAMESPACE.clone();
        let target = UserNamespace::new_child(root.clone()).expect("target namespace");
        let mapping = vec![UidGidMapping {
            ns_id: 0,
            host_id: 1000,
            count: 1,
        }];

        // An unprivileged writer in the exact parent may map only its own ID.
        assert_eq!(
            target.set_uid_map_from_parent(mapping.clone(), &root, 1000, false, false),
            Ok(())
        );

        // The single-write rule remains enforced after authorization succeeds.
        assert_eq!(
            target.set_uid_map_from_parent(mapping.clone(), &root, 1000, false, false),
            Err(UserNsError::MappingAlreadySet)
        );

        // A caller in a different user namespace cannot configure this child,
        // even when its numeric UID is the same.
        let other_parent = UserNamespace::new_child(root.clone()).expect("other namespace");
        let other_target = UserNamespace::new_child(root.clone()).expect("other target");
        assert_eq!(
            other_target.set_uid_map_from_parent(
                mapping.clone(),
                &other_parent,
                1000,
                false,
                false,
            ),
            Err(UserNsError::PermissionDenied)
        );

        // Host root is allowed to configure a child through a different view,
        // but still cannot mutate the root namespace itself.
        assert_eq!(
            other_target.set_uid_map_from_parent(mapping, &root, 0, true, true),
            Ok(())
        );
        assert_eq!(
            root.set_uid_map_from_parent(
                vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 0,
                    count: 1,
                }],
                &root,
                0,
                true,
                true,
            ),
            Err(UserNsError::PermissionDenied)
        );

        // Validation failures do not consume the one-shot publication slot.
        let retry_target = UserNamespace::new_child(root.clone()).expect("retry target");
        assert_eq!(
            retry_target.set_uid_map_from_parent(
                vec![UidGidMapping {
                    ns_id: u32::MAX,
                    host_id: 1000,
                    count: 1,
                }],
                &root,
                1000,
                false,
                false,
            ),
            Err(UserNsError::InvalidMapping)
        );
        assert_eq!(
            retry_target.set_uid_map_from_parent(
                vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 1000,
                    count: 1,
                }],
                &root,
                1000,
                false,
                false,
            ),
            Ok(())
        );
    }

    #[test]
    fn nested_parent_mapping_requires_containment() {
        let root = ROOT_USER_NAMESPACE.clone();
        let parent = UserNamespace::new_child(root.clone()).expect("parent namespace");
        parent
            .set_uid_map_from_parent(
                vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 1000,
                    count: 10,
                }],
                &root,
                0,
                true,
                true,
            )
            .expect("seed parent map");
        parent
            .set_gid_map_from_parent(
                vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 1000,
                    count: 10,
                }],
                &root,
                0,
                true,
                true,
            )
            .expect("seed parent gid map");
        let target = UserNamespace::new_child(parent.clone()).expect("nested namespace");

        assert_eq!(
            target.set_uid_map_from_parent(
                vec![UidGidMapping {
                    ns_id: 0,
                    // Child outside-IDs are parent-namespace IDs, so 5 is
                    // covered by the parent's ns_id range 0..10.
                    host_id: 5,
                    count: 1,
                }],
                &parent,
                0,
                true,
                false,
            ),
            Ok(())
        );
        target
            .set_gid_map_from_parent(
                vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 5,
                    count: 1,
                }],
                &parent,
                0,
                true,
                false,
            )
            .expect("nested gid map");
        assert_eq!(target.map_uid_from_ns(0), Some(1005));
        assert_eq!(target.map_uid_to_ns(1005), Some(0));
        assert_eq!(target.map_gid_from_ns(0), Some(1005));
        assert_eq!(target.map_gid_to_ns(1005), Some(0));

        let rejected = UserNamespace::new_child(parent.clone()).expect("second nested namespace");
        assert_eq!(
            rejected.set_uid_map_from_parent(
                vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 2000,
                    count: 1,
                }],
                &parent,
                0,
                true,
                false,
            ),
            Err(UserNsError::PermissionDenied)
        );

        // The containment check is against the parent's namespace IDs, not
        // its outer host IDs: the parent map is 0..10 -> 1000..1010.
        assert!(range_within_parent(
            &[UidGidMapping {
                ns_id: 0,
                host_id: 1000,
                count: 10,
            }],
            5,
            1,
        ));
        assert!(!range_within_parent(
            &[UidGidMapping {
                ns_id: 0,
                host_id: 1000,
                count: 10,
            }],
            1005,
            1,
        ));
    }

    #[test]
    fn batch11a_cve_2014_8989_requires_setgroups_deny_for_unpriv_gid_map() {
        mm::publish_heap_budgets();
        let root = root_user_namespace();
        let child = UserNamespace::new_child(root.clone()).expect("child user_ns");
        let self_map = vec![UidGidMapping {
            ns_id: 0,
            host_id: 1000,
            count: 1,
        }];
        // Unprivileged caller (not host root, not ns CAP_SETGID) MUST be denied
        // gid_map until setgroups is denied on the child namespace.
        assert_eq!(
            child.set_gid_map_from_parent(self_map.clone(), &root, 1000, false, false),
            Err(UserNsError::PermissionDenied)
        );
        assert!(!child.gid_map_is_set());

        // Pre-existing nested grandchild MUST observe ancestor setgroups_denied
        // immediately when parent latches it, and post-deny grandchildren inherit it.
        let grandchild_before =
            UserNamespace::new_child(child.clone()).expect("grandchild before deny");
        assert!(!grandchild_before.is_setgroups_denied());

        // Once setgroups = "deny" is latched, single-extent self gid_map succeeds.
        assert!(child.set_setgroups_denied());
        assert!(!child.set_setgroups_denied());
        assert!(child.is_setgroups_denied());
        assert!(grandchild_before.is_setgroups_denied());
        let grandchild_after =
            UserNamespace::new_child(child.clone()).expect("grandchild after deny");
        assert!(grandchild_after.is_setgroups_denied());
        assert_eq!(
            child.set_gid_map_from_parent(self_map, &root, 1000, false, false),
            Ok(())
        );
        assert!(child.gid_map_is_set());
    }

    #[test]
    fn self_mapping_inside_child_user_namespace_enforces_owner_single_extent_and_cve_2014_8989() {
        let root = root_user_namespace();
        let child =
            UserNamespace::new_child_with_owner(root.clone(), Some((1000, 1000))).expect("child");

        assert_eq!(child.network_owner_uid(), 1000);
        // Multi-extent or non-owner host_id must be rejected from inside `child`.
        assert_eq!(
            child.set_uid_map_from_parent(
                alloc::vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 2000,
                    count: 1,
                }],
                &child,
                1000,
                true,
                false,
            ),
            Err(UserNsError::PermissionDenied)
        );
        assert_eq!(
            child.set_uid_map_from_parent(
                alloc::vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 1000,
                    count: 2,
                }],
                &child,
                1000,
                true,
                false,
            ),
            Err(UserNsError::PermissionDenied)
        );
        // Single-extent mapping of creator's own parent UID succeeds from inside `child`.
        assert_eq!(
            child.set_uid_map_from_parent(
                alloc::vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 1000,
                    count: 1,
                }],
                &child,
                1000,
                false,
                false,
            ),
            Ok(())
        );
        // Second write still fails with MappingAlreadySet (single-write invariant).
        assert_eq!(
            child.set_uid_map_from_parent(
                alloc::vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 1000,
                    count: 1,
                }],
                &child,
                1000,
                false,
                false,
            ),
            Err(UserNsError::MappingAlreadySet)
        );
        // CVE-2014-8989: gid_map from inside `child` MUST fail before setgroups="deny".
        let gid_self_map = alloc::vec![UidGidMapping {
            ns_id: 0,
            host_id: 1000,
            count: 1,
        }];
        assert_eq!(
            child.set_gid_map_from_parent(gid_self_map.clone(), &child, 1000, true, false),
            Err(UserNsError::PermissionDenied)
        );
        assert!(child.set_setgroups_denied());
        assert_eq!(
            child.set_gid_map_from_parent(gid_self_map, &child, 1000, false, false),
            Ok(())
        );
        let nested = UserNamespace::new_child_with_owner(child.clone(), Some((0, 0))).unwrap();
        assert_eq!(nested.network_owner_uid(), 1000);
        // A sibling/unrelated user_ns still cannot self-map `child`.
        let sibling =
            UserNamespace::new_child_with_owner(root.clone(), Some((1000, 1000))).expect("sibling");
        assert_eq!(
            sibling.set_uid_map_from_parent(
                alloc::vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 1000,
                    count: 1,
                }],
                &child,
                1000,
                true,
                false,
            ),
            Err(UserNsError::PermissionDenied)
        );

        // P0-1 regression: after parent installs a multi-UID map (`0->0`, `1000->1000`)
        // on a root-owned child user_ns, a non-creator task (uid=1000 inside the ns)
        // MUST NOT be able to self-map the creator's parent GID 0 via `gid_map`.
        let multi = UserNamespace::new_child_with_owner(root.clone(), Some((0, 0))).expect("multi");
        multi
            .set_uid_map_from_parent(
                alloc::vec![
                    UidGidMapping {
                        ns_id: 0,
                        host_id: 0,
                        count: 1,
                    },
                    UidGidMapping {
                        ns_id: 1000,
                        host_id: 1000,
                        count: 1,
                    },
                ],
                &root,
                0,
                true,
                true,
            )
            .expect("parent sets multi uid_map");
        multi.set_setgroups_denied();
        assert_eq!(
            multi.ensure_parent_mapping_allowed_pair(
                &[UidGidMapping {
                    ns_id: 1000,
                    host_id: 0,
                    count: 1,
                }],
                MappingKind::Gid,
                &multi,
                1000,
                1000,
                0,
                false,
                false,
            ),
            Err(UserNsError::PermissionDenied)
        );
    }

    #[test]
    fn multi_extent_340_parse_validate_and_binary_search_roundtrip() {
        mm::publish_heap_budgets();
        let root = root_user_namespace();
        let child = UserNamespace::new_child(root.clone()).expect("child");

        // Build 340 non-overlapping, unsorted extents exceeding 4096 text bytes.
        let mut text = alloc::string::String::new();
        for idx in (0..MAX_MAPPINGS as u32).rev() {
            use core::fmt::Write;
            let ns_id = idx * 100;
            let host_id = 100_000 + idx * 200;
            let _ = writeln!(text, "{} {} 50", ns_id, host_id);
        }
        assert!(text.len() > 4096 && text.len() <= MAX_MAPPING_TEXT_BYTES);

        let parsed = parse_mapping_text(text.as_bytes()).expect("parse 340 extents");
        assert_eq!(parsed.len(), MAX_MAPPINGS);
        child
            .set_uid_map_from_parent(parsed, &root, 0, true, true)
            .expect("set 340 extents");

        // Verify sorted forward output and O(log N) boundary roundtrips.
        let stored = child.uid_mappings();
        assert_eq!(stored.len(), MAX_MAPPINGS);
        assert!(stored.windows(2).all(|w| w[0].ns_id < w[1].ns_id));
        for idx in [0u32, 1, 169, 170, 339] {
            let ns_start = idx * 100;
            let host_start = 100_000 + idx * 200;
            assert_eq!(child.map_uid_from_ns(ns_start), Some(host_start));
            assert_eq!(child.map_uid_from_ns(ns_start + 49), Some(host_start + 49));
            assert_eq!(child.map_uid_from_ns(ns_start + 50), None);
            assert_eq!(child.map_uid_to_ns(host_start), Some(ns_start));
            assert_eq!(child.map_uid_to_ns(host_start + 49), Some(ns_start + 49));
            assert_eq!(child.map_uid_to_ns(host_start + 50), None);
        }

        // Strict u32::MAX (INVALID_UID) rejection in parse_mapping_text.
        assert_eq!(
            parse_mapping_text(b"4294967295 1000 1\n"),
            Err(UserNsError::InvalidMapping)
        );
        assert_eq!(
            parse_mapping_text(b"0 4294967295 1\n"),
            Err(UserNsError::InvalidMapping)
        );
    }

    #[test]
    fn nested_multi_extent_parent_containment_across_adjacent_extents() {
        mm::publish_heap_budgets();
        let root = root_user_namespace();
        let parent = UserNamespace::new_child(root.clone()).expect("parent");
        parent
            .set_uid_map_from_parent(
                vec![
                    UidGidMapping {
                        ns_id: 0,
                        host_id: 1000,
                        count: 1,
                    },
                    UidGidMapping {
                        ns_id: 1,
                        host_id: 100_000,
                        count: 65536,
                    },
                ],
                &root,
                0,
                true,
                true,
            )
            .expect("parent multi-extent map");

        // Child single range 0..1000 spans parent's adjacent extents [0..1) and [1..65537).
        let child = UserNamespace::new_child(parent.clone()).expect("child");
        child
            .set_uid_map_from_parent(
                vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 0,
                    count: 1000,
                }],
                &parent,
                0,
                true,
                false,
            )
            .expect("adjacent parent extents must cover child range");
        assert_eq!(child.map_uid_from_ns(0), Some(1000));
        assert_eq!(child.map_uid_from_ns(1), Some(100_000));
        assert_eq!(child.map_uid_from_ns(999), Some(100_998));
        assert_eq!(child.map_uid_to_ns(1000), Some(0));
        assert_eq!(child.map_uid_to_ns(100_000), Some(1));

        // A gap in parent's mapped range MUST be rejected.
        let gapped_parent = UserNamespace::new_child(root.clone()).expect("gapped");
        gapped_parent
            .set_uid_map_from_parent(
                vec![
                    UidGidMapping {
                        ns_id: 0,
                        host_id: 1000,
                        count: 1,
                    },
                    UidGidMapping {
                        ns_id: 2,
                        host_id: 100_000,
                        count: 100,
                    },
                ],
                &root,
                0,
                true,
                true,
            )
            .expect("gapped parent map");
        let rejected = UserNamespace::new_child(gapped_parent.clone()).expect("rejected");
        assert_eq!(
            rejected.set_uid_map_from_parent(
                vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 0,
                    count: 10,
                }],
                &gapped_parent,
                0,
                true,
                false,
            ),
            Err(UserNsError::PermissionDenied)
        );
    }

    #[test]
    fn unpriv_still_restricted_while_parent_cap_allows_multi_extent() {
        mm::publish_heap_budgets();
        let root = root_user_namespace();
        let grandparent = UserNamespace::new_child(root.clone()).expect("grandparent");
        grandparent
            .set_uid_map_from_parent(
                vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 100_000,
                    count: 10_000,
                }],
                &root,
                0,
                true,
                true,
            )
            .expect("grandparent map");
        let parent = UserNamespace::new_child(grandparent.clone()).expect("parent");
        parent
            .set_uid_map_from_parent(
                vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 0,
                    count: 5_000,
                }],
                &grandparent,
                0,
                true,
                false,
            )
            .expect("parent map");

        let multi = vec![
            UidGidMapping {
                ns_id: 0,
                host_id: 10,
                count: 1,
            },
            UidGidMapping {
                ns_id: 1,
                host_id: 100,
                count: 50,
            },
        ];

        // Unprivileged caller in parent or grandparent cannot write multi-extent.
        let child1 = UserNamespace::new_child(parent.clone()).expect("child1");
        assert_eq!(
            child1.set_uid_map_from_parent(multi.clone(), &parent, 10, false, false),
            Err(UserNsError::PermissionDenied)
        );
        assert_eq!(
            child1.set_uid_map_from_parent(multi.clone(), &grandparent, 10, false, false),
            Err(UserNsError::PermissionDenied)
        );
        // Caller with CAP_SETUID in an ancestor of parent (grandparent) succeeds.
        assert_eq!(
            child1.set_uid_map_from_parent(multi.clone(), &grandparent, 0, true, false),
            Ok(())
        );
        // Caller with CAP_SETUID inside target itself still cannot bypass parent restriction.
        let child2 = UserNamespace::new_child(parent.clone()).expect("child2");
        assert_eq!(
            child2.set_uid_map_from_parent(multi, &child2, 0, true, false),
            Err(UserNsError::PermissionDenied)
        );
    }

    #[test]
    fn mount_idmap_translation_and_immutability() {
        mm::publish_heap_budgets();
        let root = root_user_namespace();
        // Root user namespace cannot be used for MOUNT_ATTR_IDMAP.
        assert_eq!(
            MountIdmap::try_from_user_ns(root.clone()).unwrap_err(),
            UserNsError::InvalidMapping
        );

        let ns = UserNamespace::new_child(root.clone()).expect("ns");
        ns.set_uid_map_from_parent(
            vec![
                UidGidMapping {
                    ns_id: 0,
                    host_id: 100_000,
                    count: 1,
                },
                UidGidMapping {
                    ns_id: 1000,
                    host_id: 200_000,
                    count: 10,
                },
            ],
            &root,
            0,
            true,
            true,
        )
        .expect("uid_map");

        // Snapshot before gid_map is set: uid translations work, gid stays unmapped forever.
        let idmap = MountIdmap::try_from_user_ns(ns.clone()).expect("idmap");
        assert_eq!(idmap.map_uid_from_fs(0), Some(100_000));
        assert_eq!(idmap.map_uid_from_fs(1005), Some(200_005));
        assert_eq!(idmap.map_uid_from_fs(500), None);
        assert_eq!(idmap.map_uid_to_fs(100_000), Some(0));
        assert_eq!(idmap.map_uid_to_fs(200_005), Some(1005));
        assert_eq!(idmap.map_uid_to_fs(0), None);
        assert_eq!(idmap.map_gid_from_fs(0), None);
        assert_eq!(idmap.map_gid_to_fs(100_000), None);

        // Even after gid_map is written later, the already-created MountIdmap stays immutable.
        ns.set_gid_map_from_parent(
            vec![UidGidMapping {
                ns_id: 0,
                host_id: 100_000,
                count: 10,
            }],
            &root,
            0,
            true,
            true,
        )
        .expect("gid_map");
        assert_eq!(idmap.map_gid_from_fs(0), None);
        assert_eq!(idmap.map_gid_to_fs(100_000), None);

        // A new MountIdmap created after gid_map sees both maps.
        let idmap2 = MountIdmap::try_from_user_ns(ns).expect("idmap2");
        assert_eq!(idmap2.map_gid_from_fs(0), Some(100_000));
        assert_eq!(idmap2.map_gid_to_fs(100_000), Some(0));
    }

    #[test]
    fn audit_447_try_set_setgroups_denied_rejects_root_and_post_gid_map() {
        mm::publish_heap_budgets();
        let root = root_user_namespace();

        // 1. Initial (root) user namespace must always reject `setgroups = "deny"`.
        assert_eq!(
            root.try_set_setgroups_denied(),
            Err(UserNsError::PermissionDenied)
        );
        assert!(!root.is_setgroups_denied());

        // 2. Child user namespace with `gid_map` already committed must reject
        //    `try_set_setgroups_denied()` with `PermissionDenied` (EPERM).
        let child_mapped = UserNamespace::new_child(root.clone()).expect("child_mapped");
        child_mapped
            .set_gid_map_from_parent(
                vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 1000,
                    count: 1,
                }],
                &root,
                0,
                true,
                true,
            )
            .expect("commit gid_map in child userns");
        assert!(child_mapped.gid_map_is_set());
        assert_eq!(
            child_mapped.try_set_setgroups_denied(),
            Err(UserNsError::PermissionDenied),
            "setting setgroups=deny after gid_map is written must return PermissionDenied"
        );
        assert!(!child_mapped.is_setgroups_denied());

        // 3. Child user namespace denied BEFORE `gid_map` transitions once (`Ok(true)`),
        //    permits unprivileged single-extent `gid_map`, and stays idempotent (`Ok(false)`).
        let child_denied = UserNamespace::new_child(root.clone()).expect("child_denied");
        assert_eq!(child_denied.try_set_setgroups_denied(), Ok(true));
        assert!(child_denied.is_setgroups_denied());
        child_denied
            .set_gid_map_from_parent(
                vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 1000,
                    count: 1,
                }],
                &root,
                1000,
                false,
                false,
            )
            .expect("unprivileged gid_map after setgroups=deny");
        assert_eq!(child_denied.try_set_setgroups_denied(), Ok(false));
        assert!(child_denied.is_setgroups_denied());
    }
}
