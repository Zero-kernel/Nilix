//! Cgroup Namespace Implementation for Zero-OS
//!
//! Provides isolated cgroup hierarchy root views for containerization support.
//! Each cgroup namespace records the cgroup ID that acts as the virtual `/`
//! root for processes executing inside it.

extern crate alloc;

use crate::mount_namespace::namespace_accounting::{
    NamespaceChargeSet, NamespaceCountPermit, NamespaceCreateContext, NamespaceCreateError,
    NamespaceCreateStage, NamespaceKind,
};
use crate::{FileDescriptor, FileOps, SyscallError};
use alloc::sync::Arc;
use cap::NamespaceId;
use core::any::Any;
use core::fmt;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use mm::{arc_charge_bytes, try_reserve_heap, HeapCharge, HeapClass};

// ============================================================================
// Constants
// ============================================================================

/// Maximum cgroup namespace nesting depth.
pub const MAX_CGROUP_NS_LEVEL: u8 = 32;

/// CLONE_NEWCGROUP flag for clone/unshare/setns.
pub const CLONE_NEWCGROUP: u64 = 0x0200_0000;

/// Maximum number of cgroup namespaces allowed system-wide.
pub const MAX_CGROUP_NS_COUNT: u32 = 4096;

/// Current cgroup namespace count (root starts at 1).
static CGROUP_NS_COUNT: AtomicU32 = AtomicU32::new(1);

/// Next available cgroup namespace ID (starts at 1, 0 is reserved for root).
static NEXT_CGROUP_NS_ID: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Error Types
// ============================================================================

/// Cgroup namespace operation errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CgroupNsError {
    /// Maximum namespace depth exceeded.
    MaxDepthExceeded,
    /// Maximum system-wide namespace count exceeded.
    MaxNamespaces,
    /// Namespace ID counter overflow (u64 exhausted).
    NamespaceIdOverflow,
    /// Namespace object admission/allocation failed.
    OutOfMemory,
}

// ============================================================================
// Global State
// ============================================================================

lazy_static::lazy_static! {
    /// Root cgroup namespace - shared by all processes by default.
    pub static ref ROOT_CGROUP_NAMESPACE: Arc<CgroupNamespace> =
        Arc::new(CgroupNamespace::new_root());
}

// ============================================================================
// Cgroup Namespace
// ============================================================================

/// A cgroup namespace virtualizing the cgroup v2 hierarchy root.
pub struct CgroupNamespace {
    id: NamespaceId,
    parent: Option<Arc<CgroupNamespace>>,
    level: u8,
    root_cgroup_id: u64,
    refcount: AtomicU32,
    _count_permit: Option<NamespaceCountPermit>,
    _arc_heap_charge: Option<HeapCharge>,
}

impl fmt::Debug for CgroupNamespace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CgroupNamespace")
            .field("id", &self.id.raw())
            .field("level", &self.level)
            .field("root_cgroup_id", &self.root_cgroup_id)
            .field("refcount", &self.refcount.load(Ordering::Relaxed))
            .finish()
    }
}

impl CgroupNamespace {
    fn new_root() -> Self {
        Self {
            id: NamespaceId::new(0),
            parent: None,
            level: 0,
            root_cgroup_id: 0,
            refcount: AtomicU32::new(1),
            _count_permit: None,
            _arc_heap_charge: None,
        }
    }

    /// Create a new child cgroup namespace rooted at `root_cgroup_id`.
    pub fn new_child(
        parent: Arc<CgroupNamespace>,
        root_cgroup_id: u64,
    ) -> Result<Arc<Self>, CgroupNsError> {
        Self::new_child_with_context(
            parent,
            root_cgroup_id,
            &NamespaceCreateContext::with_quota(
                &CGROUP_NS_COUNT,
                &NEXT_CGROUP_NS_ID,
                MAX_CGROUP_NS_COUNT,
                NamespaceKind::Cgroup,
                NamespaceChargeSet::for_current_task(),
            ),
        )
    }

    /// Create a child cgroup namespace charged against `creator_host_uid`,
    /// `owner_user_ns`, and its ancestor user-namespace creators.
    pub fn new_child_in_user_ns(
        parent: Arc<CgroupNamespace>,
        root_cgroup_id: u64,
        owner_user_ns: &crate::user_namespace::UserNamespace,
        creator_host_uid: u32,
    ) -> Result<Arc<Self>, CgroupNsError> {
        let charge_set = NamespaceChargeSet::from_user_ns(owner_user_ns, creator_host_uid);
        Self::new_child_with_context(
            parent,
            root_cgroup_id,
            &NamespaceCreateContext::with_quota(
                &CGROUP_NS_COUNT,
                &NEXT_CGROUP_NS_ID,
                MAX_CGROUP_NS_COUNT,
                NamespaceKind::Cgroup,
                charge_set,
            ),
        )
    }

    fn new_child_with_context(
        parent: Arc<CgroupNamespace>,
        root_cgroup_id: u64,
        context: &NamespaceCreateContext,
    ) -> Result<Arc<Self>, CgroupNsError> {
        if parent.level >= MAX_CGROUP_NS_LEVEL {
            return Err(CgroupNsError::MaxDepthExceeded);
        }

        let (count_permit, id) = context.reserve_id().map_err(|error| match error {
            NamespaceCreateError::MaxCount => CgroupNsError::MaxNamespaces,
            NamespaceCreateError::IdOverflow => CgroupNsError::NamespaceIdOverflow,
            NamespaceCreateError::OutOfMemory => CgroupNsError::OutOfMemory,
        })?;

        context
            .check(NamespaceCreateStage::ArcLayout)
            .map_err(|_| CgroupNsError::OutOfMemory)?;
        let arc_bytes =
            arc_charge_bytes::<CgroupNamespace>().map_err(|_| CgroupNsError::OutOfMemory)?;
        context
            .check(NamespaceCreateStage::HeapReserve)
            .map_err(|_| CgroupNsError::OutOfMemory)?;
        let arc_reservation = try_reserve_heap(HeapClass::CoreProcess, arc_bytes)
            .map_err(|_| CgroupNsError::OutOfMemory)?;

        let mut child = context
            .try_arc(Self {
                id: NamespaceId::new(id),
                parent: Some(parent.clone()),
                level: parent.level.saturating_add(1),
                root_cgroup_id,
                refcount: AtomicU32::new(1),
                _count_permit: Some(count_permit),
                _arc_heap_charge: None,
            })
            .map_err(|_| CgroupNsError::OutOfMemory)?;

        context
            .check(NamespaceCreateStage::HeapCommit)
            .map_err(|_| CgroupNsError::OutOfMemory)?;
        let charge = arc_reservation
            .commit()
            .map_err(|_| CgroupNsError::OutOfMemory)?;
        Arc::get_mut(&mut child)
            .expect("fresh cgroup namespace Arc must be unique")
            ._arc_heap_charge = Some(charge);

        Ok(child)
    }

    #[inline]
    pub fn id(&self) -> NamespaceId {
        self.id
    }

    #[inline]
    pub fn parent(&self) -> Option<Arc<CgroupNamespace>> {
        self.parent.clone()
    }

    #[inline]
    pub fn level(&self) -> u8 {
        self.level
    }

    #[inline]
    pub fn root_cgroup_id(&self) -> u64 {
        self.root_cgroup_id
    }

    #[inline]
    pub fn is_root(&self) -> bool {
        self.parent.is_none()
    }

    #[inline]
    pub fn ref_count(&self) -> u32 {
        self.refcount.load(Ordering::Acquire)
    }

    #[inline]
    pub fn inc_ref(&self) {
        self.refcount
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| v.checked_add(1))
            .expect("CgroupNamespace refcount overflow");
    }

    #[inline]
    pub fn dec_ref(&self) {
        self.refcount.fetch_sub(1, Ordering::AcqRel);
    }
}

// ============================================================================
// Public API
// ============================================================================

/// Initialize the cgroup namespace subsystem.
pub fn init() -> Arc<CgroupNamespace> {
    ROOT_CGROUP_NAMESPACE.clone()
}

/// Create a new child cgroup namespace rooted at `root_cgroup_id`.
pub fn clone_cgroup_namespace(
    parent: Arc<CgroupNamespace>,
    root_cgroup_id: u64,
) -> Result<Arc<CgroupNamespace>, CgroupNsError> {
    CgroupNamespace::new_child(parent, root_cgroup_id)
}

pub fn clone_cgroup_namespace_in_user_ns(
    parent: Arc<CgroupNamespace>,
    root_cgroup_id: u64,
    owner_user_ns: &crate::user_namespace::UserNamespace,
    creator_host_uid: u32,
) -> Result<Arc<CgroupNamespace>, CgroupNsError> {
    CgroupNamespace::new_child_in_user_ns(parent, root_cgroup_id, owner_user_ns, creator_host_uid)
}

/// Get the root cgroup namespace.
#[inline]
pub fn root_cgroup_namespace() -> Arc<CgroupNamespace> {
    ROOT_CGROUP_NAMESPACE.clone()
}

// ============================================================================
// Cgroup Namespace File Descriptor (for /proc/[pid]/ns/cgroup and sys_setns)
// ============================================================================

/// File descriptor wrapper for a cgroup namespace.
pub struct CgroupNamespaceFd {
    ns: Arc<CgroupNamespace>,
}

impl CgroupNamespaceFd {
    /// Create a new cgroup namespace file descriptor.
    pub fn new(ns: Arc<CgroupNamespace>) -> Self {
        ns.inc_ref();
        Self { ns }
    }

    /// Get the underlying cgroup namespace.
    pub fn namespace(&self) -> Arc<CgroupNamespace> {
        self.ns.clone()
    }
}

impl Drop for CgroupNamespaceFd {
    fn drop(&mut self) {
        self.ns.dec_ref();
    }
}

impl FileOps for CgroupNamespaceFd {
    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        self.try_clone_box()
    }

    fn try_clone_box(&self) -> Result<FileDescriptor, ()> {
        let prepared = FileDescriptor::try_prepare(HeapClass::CoreProcess)?;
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

    fn cap_id(&self) -> Option<cap::CapId> {
        None
    }

    fn set_cap_id(&self, _id: cap::CapId) {}

    fn type_name(&self) -> &'static str {
        "cgroup_namespace_fd"
    }

    fn is_namespace_fd(&self) -> bool {
        true
    }

    fn stat(&self) -> Result<crate::VfsStat, SyscallError> {
        Ok(crate::namespace_fd_stat(
            CLONE_NEWCGROUP,
            self.ns.id().raw(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mount_namespace::namespace_accounting::tests::{
        check_concurrent, check_constructor, check_depth,
    };

    #[test]
    fn cgroup_constructor_failures_and_lifetime() {
        let root = Arc::new(CgroupNamespace::new_root());
        check_constructor(
            |context| CgroupNamespace::new_child_with_context(Arc::clone(&root), 7, context),
            CgroupNsError::OutOfMemory,
            CgroupNsError::MaxNamespaces,
            CgroupNsError::NamespaceIdOverflow,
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
    fn cgroup_depth_retains_and_releases_parents() {
        check_depth(
            Arc::new(CgroupNamespace::new_root()),
            MAX_CGROUP_NS_LEVEL,
            |parent, context| CgroupNamespace::new_child_with_context(parent, 0, context),
            CgroupNsError::MaxDepthExceeded,
        );
    }

    #[test]
    fn cgroup_concurrent_limit() {
        let root = Arc::new(CgroupNamespace::new_root());
        check_concurrent(|context| {
            CgroupNamespace::new_child_with_context(Arc::clone(&root), 0, context)
        });
        assert_eq!(Arc::strong_count(&root), 1);
    }

    #[test]
    fn cgroup_root_id_preserved() {
        let root = Arc::new(CgroupNamespace::new_root());
        assert_eq!(root.root_cgroup_id(), 0);
        let child = clone_cgroup_namespace(Arc::clone(&root), 42).expect("clone child cgroup ns");
        assert_eq!(child.root_cgroup_id(), 42);
        assert_eq!(child.level(), 1);
        assert!(!child.is_root());
    }
}
