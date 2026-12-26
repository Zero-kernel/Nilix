//! UTS Namespace Implementation for Zero-OS
//!
//! Provides isolated UTS identifiers (nodename / hostname and NIS domainname)
//! for containerization support. Each UTS namespace owns an independent copy of
//! `nodename` and `domainname`, inherited from its parent at creation time.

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
use spin::RwLock;

// ============================================================================
// Constants
// ============================================================================

/// Maximum UTS namespace nesting depth (same as PID/Mount/IPC namespaces).
pub const MAX_UTS_NS_LEVEL: u8 = 32;

/// CLONE_NEWUTS flag for clone/unshare/setns.
pub const CLONE_NEWUTS: u64 = 0x0400_0000;

/// Maximum number of UTS namespaces allowed system-wide.
pub const MAX_UTS_NS_COUNT: u32 = 4096;

/// Current UTS namespace count (root starts at 1).
static UTS_NS_COUNT: AtomicU32 = AtomicU32::new(1);

/// Next available UTS namespace ID (starts at 1, 0 is reserved for root).
static NEXT_UTS_NS_ID: AtomicU64 = AtomicU64::new(1);

/// Set once any UTS namespace mutates its identity (`sysname`/`release`/`version`/`nodename`/`domainname`).
static UTS_IDENTITY_MODIFIED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Returns `true` if any UTS namespace identity field has been modified from boot defaults.
#[inline]
pub fn uts_identity_modified() -> bool {
    UTS_IDENTITY_MODIFIED.load(Ordering::Acquire)
}

/// Mark UTS identity as modified so `sys_uname` reads live `UtsNamespace` strings.
#[inline]
pub fn mark_uts_identity_modified() {
    UTS_IDENTITY_MODIFIED.store(true, Ordering::Release);
}

// ============================================================================
// Error Types
// ============================================================================

/// UTS namespace operation errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UtsNsError {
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
// UTS Strings Storage
// ============================================================================

/// Fixed-size UTS identity storage (zero heap allocation).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct UtsStrings {
    pub sysname: [u8; 65],
    pub release: [u8; 65],
    pub version: [u8; 65],
    pub nodename: [u8; 65],
    pub domainname: [u8; 65],
}

const fn copy_uts_field(src: &[u8]) -> [u8; 65] {
    let mut out = [0u8; 65];
    let len = if src.len() < 64 { src.len() } else { 64 };
    let mut i = 0;
    while i < len {
        out[i] = src[i];
        i += 1;
    }
    out
}

/// Single source-of-truth native UTS identity constants (shared with
/// `syscall::sys::DEFAULT_UTS_BYTES` so `uname(2)` and `/proc/sys/kernel/*`
/// never drift across releases).
pub const NILIX_UTS_SYSNAME: &[u8] = b"Zero-OS";
pub const NILIX_UTS_RELEASE: &[u8] = b"1.6.0";
pub const NILIX_UTS_VERSION: &[u8] = b"#1 SMP PREEMPT_DYNAMIC Nilix 1.6.0";
pub const NILIX_UTS_NODENAME: &[u8] = b"zero-node";
pub const NILIX_UTS_DOMAINNAME: &[u8] = b"(none)";
pub const NILIX_LINUX_COMPAT_RELEASE: &[u8] = b"6.12.0-nilix";
pub const NILIX_LINUX_COMPAT_VERSION: &[u8] = b"#1 SMP PREEMPT_DYNAMIC Nilix 1.6.0";

impl UtsStrings {
    /// Initial default strings (`Zero-OS` / `1.6.0` / `zero-node` / `(none)`).
    pub const fn default_init() -> Self {
        Self {
            sysname: copy_uts_field(NILIX_UTS_SYSNAME),
            release: copy_uts_field(NILIX_UTS_RELEASE),
            version: copy_uts_field(NILIX_UTS_VERSION),
            nodename: copy_uts_field(NILIX_UTS_NODENAME),
            domainname: copy_uts_field(NILIX_UTS_DOMAINNAME),
        }
    }
}

// ============================================================================
// Global State
// ============================================================================

lazy_static::lazy_static! {
    /// Root UTS namespace - shared by all processes by default.
    pub static ref ROOT_UTS_NAMESPACE: Arc<UtsNamespace> = Arc::new(UtsNamespace::new_root());
}

// ============================================================================
// UTS Namespace
// ============================================================================

/// A UTS namespace providing isolated hostname and NIS domainname.
pub struct UtsNamespace {
    id: NamespaceId,
    parent: Option<Arc<UtsNamespace>>,
    level: u8,
    refcount: AtomicU32,
    strings: RwLock<UtsStrings>,
    _count_permit: Option<NamespaceCountPermit>,
    _arc_heap_charge: Option<HeapCharge>,
}

impl fmt::Debug for UtsNamespace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UtsNamespace")
            .field("id", &self.id.raw())
            .field("level", &self.level)
            .field("refcount", &self.refcount.load(Ordering::Relaxed))
            .finish()
    }
}

impl UtsNamespace {
    fn new_root() -> Self {
        Self {
            id: NamespaceId::new(0),
            parent: None,
            level: 0,
            refcount: AtomicU32::new(1),
            strings: RwLock::new(UtsStrings::default_init()),
            _count_permit: None,
            _arc_heap_charge: None,
        }
    }

    /// Create a new child UTS namespace inheriting its parent's current strings.
    pub fn new_child(parent: Arc<UtsNamespace>) -> Result<Arc<Self>, UtsNsError> {
        Self::new_child_with_context(
            parent,
            &NamespaceCreateContext::with_quota(
                &UTS_NS_COUNT,
                &NEXT_UTS_NS_ID,
                MAX_UTS_NS_COUNT,
                NamespaceKind::Uts,
                NamespaceChargeSet::for_current_task(),
            ),
        )
    }

    /// Create a child UTS namespace charged against `creator_host_uid`,
    /// `owner_user_ns`, and its ancestor user-namespace creators.
    pub fn new_child_in_user_ns(
        parent: Arc<UtsNamespace>,
        owner_user_ns: &crate::user_namespace::UserNamespace,
        creator_host_uid: u32,
    ) -> Result<Arc<Self>, UtsNsError> {
        let charge_set = NamespaceChargeSet::from_user_ns(owner_user_ns, creator_host_uid);
        Self::new_child_with_context(
            parent,
            &NamespaceCreateContext::with_quota(
                &UTS_NS_COUNT,
                &NEXT_UTS_NS_ID,
                MAX_UTS_NS_COUNT,
                NamespaceKind::Uts,
                charge_set,
            ),
        )
    }

    fn new_child_with_context(
        parent: Arc<UtsNamespace>,
        context: &NamespaceCreateContext,
    ) -> Result<Arc<Self>, UtsNsError> {
        if parent.level >= MAX_UTS_NS_LEVEL {
            return Err(UtsNsError::MaxDepthExceeded);
        }

        let (count_permit, id) = context.reserve_id().map_err(|error| match error {
            NamespaceCreateError::MaxCount => UtsNsError::MaxNamespaces,
            NamespaceCreateError::IdOverflow => UtsNsError::NamespaceIdOverflow,
            NamespaceCreateError::OutOfMemory => UtsNsError::OutOfMemory,
        })?;

        context
            .check(NamespaceCreateStage::ArcLayout)
            .map_err(|_| UtsNsError::OutOfMemory)?;
        let arc_bytes = arc_charge_bytes::<UtsNamespace>().map_err(|_| UtsNsError::OutOfMemory)?;
        context
            .check(NamespaceCreateStage::HeapReserve)
            .map_err(|_| UtsNsError::OutOfMemory)?;
        let arc_reservation = try_reserve_heap(HeapClass::CoreProcess, arc_bytes)
            .map_err(|_| UtsNsError::OutOfMemory)?;

        let inherited_strings = *parent.strings.read();
        let mut child = context
            .try_arc(Self {
                id: NamespaceId::new(id),
                parent: Some(parent.clone()),
                level: parent.level.saturating_add(1),
                refcount: AtomicU32::new(1),
                strings: RwLock::new(inherited_strings),
                _count_permit: Some(count_permit),
                _arc_heap_charge: None,
            })
            .map_err(|_| UtsNsError::OutOfMemory)?;

        context
            .check(NamespaceCreateStage::HeapCommit)
            .map_err(|_| UtsNsError::OutOfMemory)?;
        let charge = arc_reservation
            .commit()
            .map_err(|_| UtsNsError::OutOfMemory)?;
        Arc::get_mut(&mut child)
            .expect("fresh UTS namespace Arc must be unique")
            ._arc_heap_charge = Some(charge);

        Ok(child)
    }

    #[inline]
    pub fn id(&self) -> NamespaceId {
        self.id
    }

    #[inline]
    pub fn parent(&self) -> Option<Arc<UtsNamespace>> {
        self.parent.clone()
    }

    #[inline]
    pub fn level(&self) -> u8 {
        self.level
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
            .expect("UtsNamespace refcount overflow");
    }

    #[inline]
    pub fn dec_ref(&self) {
        self.refcount.fetch_sub(1, Ordering::AcqRel);
    }

    /// Snapshot both `nodename` and `domainname` under a single read lock.
    #[inline]
    pub fn read_strings(&self) -> UtsStrings {
        *self.strings.read()
    }

    /// Update `nodename` in this UTS namespace.
    #[inline]
    pub fn set_nodename(&self, nodename: [u8; 65]) {
        self.strings.write().nodename = nodename;
        mark_uts_identity_modified();
    }

    /// Update `domainname` in this UTS namespace.
    #[inline]
    pub fn set_domainname(&self, domainname: [u8; 65]) {
        self.strings.write().domainname = domainname;
        mark_uts_identity_modified();
    }

    /// Update `sysname` (`ostype`) in this UTS namespace.
    #[inline]
    pub fn set_sysname(&self, sysname: [u8; 65]) {
        self.strings.write().sysname = sysname;
        mark_uts_identity_modified();
    }

    /// Update `release` (`osrelease`) in this UTS namespace.
    #[inline]
    pub fn set_release(&self, release: [u8; 65]) {
        self.strings.write().release = release;
        mark_uts_identity_modified();
    }

    /// Toggle Linux-compatible `uname(2)` identity (`Linux` / `6.12.0-nilix`)
    /// vs native Nilix identity (`Zero-OS` / `1.6.0`).
    pub fn set_linux_compat(&self, enabled: bool) {
        let mut s = self.strings.write();
        if enabled {
            s.sysname = copy_uts_field(b"Linux");
            s.release = copy_uts_field(NILIX_LINUX_COMPAT_RELEASE);
            s.version = copy_uts_field(NILIX_LINUX_COMPAT_VERSION);
        } else {
            s.sysname = copy_uts_field(NILIX_UTS_SYSNAME);
            s.release = copy_uts_field(NILIX_UTS_RELEASE);
            s.version = copy_uts_field(NILIX_UTS_VERSION);
        }
        mark_uts_identity_modified();
    }

    /// True if this UTS namespace currently advertises `sysname == "Linux"`.
    #[inline]
    pub fn is_linux_compat(&self) -> bool {
        let s = self.strings.read();
        s.sysname[..6] == *b"Linux\0"
    }
}

// ============================================================================
// Public API
// ============================================================================

/// Initialize the UTS namespace subsystem.
pub fn init() -> Arc<UtsNamespace> {
    ROOT_UTS_NAMESPACE.clone()
}

/// Create a new child UTS namespace (for CLONE_NEWUTS / unshare).
pub fn clone_uts_namespace(parent: Arc<UtsNamespace>) -> Result<Arc<UtsNamespace>, UtsNsError> {
    UtsNamespace::new_child(parent)
}

pub fn clone_uts_namespace_in_user_ns(
    parent: Arc<UtsNamespace>,
    owner_user_ns: &crate::user_namespace::UserNamespace,
    creator_host_uid: u32,
) -> Result<Arc<UtsNamespace>, UtsNsError> {
    UtsNamespace::new_child_in_user_ns(parent, owner_user_ns, creator_host_uid)
}

/// Get the root UTS namespace.
#[inline]
pub fn root_uts_namespace() -> Arc<UtsNamespace> {
    ROOT_UTS_NAMESPACE.clone()
}

// ============================================================================
// UTS Namespace File Descriptor (for /proc/[pid]/ns/uts and sys_setns)
// ============================================================================

/// File descriptor wrapper for a UTS namespace.
pub struct UtsNamespaceFd {
    ns: Arc<UtsNamespace>,
}

impl UtsNamespaceFd {
    /// Create a new UTS namespace file descriptor.
    pub fn new(ns: Arc<UtsNamespace>) -> Self {
        ns.inc_ref();
        Self { ns }
    }

    /// Get the underlying UTS namespace.
    pub fn namespace(&self) -> Arc<UtsNamespace> {
        self.ns.clone()
    }
}

impl Drop for UtsNamespaceFd {
    fn drop(&mut self) {
        self.ns.dec_ref();
    }
}

impl FileOps for UtsNamespaceFd {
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
        "uts_namespace_fd"
    }

    fn is_namespace_fd(&self) -> bool {
        true
    }

    fn stat(&self) -> Result<crate::VfsStat, SyscallError> {
        Ok(crate::namespace_fd_stat(CLONE_NEWUTS, self.ns.id().raw()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mount_namespace::namespace_accounting::tests::{
        check_concurrent, check_constructor, check_depth,
    };

    #[test]
    fn uts_constructor_failures_and_lifetime() {
        let root = Arc::new(UtsNamespace::new_root());
        check_constructor(
            |context| UtsNamespace::new_child_with_context(Arc::clone(&root), context),
            UtsNsError::OutOfMemory,
            UtsNsError::MaxNamespaces,
            UtsNsError::NamespaceIdOverflow,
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
    fn uts_depth_retains_and_releases_parents() {
        check_depth(
            Arc::new(UtsNamespace::new_root()),
            MAX_UTS_NS_LEVEL,
            UtsNamespace::new_child_with_context,
            UtsNsError::MaxDepthExceeded,
        );
    }

    #[test]
    fn uts_concurrent_limit() {
        let root = Arc::new(UtsNamespace::new_root());
        check_concurrent(|context| {
            UtsNamespace::new_child_with_context(Arc::clone(&root), context)
        });
        assert_eq!(Arc::strong_count(&root), 1);
    }

    #[test]
    fn uts_hostname_and_domainname_isolation() {
        let root = Arc::new(UtsNamespace::new_root());
        let mut host_a = [0u8; 65];
        host_a[..6].copy_from_slice(b"host-a");
        root.set_nodename(host_a);

        let child = clone_uts_namespace(Arc::clone(&root)).expect("clone child uts");
        assert_eq!(child.read_strings().nodename, host_a);

        let mut host_b = [0u8; 65];
        host_b[..6].copy_from_slice(b"host-b");
        let mut dom_b = [0u8; 65];
        dom_b[..5].copy_from_slice(b"dom-b");
        child.set_nodename(host_b);
        child.set_domainname(dom_b);

        assert_eq!(root.read_strings().nodename, host_a);
        assert_eq!(&root.read_strings().domainname[..6], b"(none)");
        assert_eq!(child.read_strings().nodename, host_b);
        assert_eq!(child.read_strings().domainname, dom_b);
    }

    #[test]
    fn uts_linux_compat_and_ostype_osrelease_isolation() {
        fn field_str(buf: &[u8; 65]) -> &str {
            let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            core::str::from_utf8(&buf[..len]).expect("uts ascii")
        }

        let root = Arc::new(UtsNamespace::new_root());
        assert!(!root.is_linux_compat());
        assert_eq!(field_str(&root.read_strings().sysname), "Zero-OS");
        assert_eq!(field_str(&root.read_strings().release), "1.6.0");

        let child = clone_uts_namespace(Arc::clone(&root)).expect("clone child uts");
        child.set_linux_compat(true);
        assert!(child.is_linux_compat());
        assert_eq!(field_str(&child.read_strings().sysname), "Linux");
        assert_eq!(field_str(&child.read_strings().release), "6.12.0-nilix");
        assert!(!root.is_linux_compat());
        assert_eq!(field_str(&root.read_strings().sysname), "Zero-OS");

        let mut custom_rel = [0u8; 65];
        custom_rel[..13].copy_from_slice(b"6.12.0-custom");
        child.set_release(custom_rel);
        assert_eq!(field_str(&child.read_strings().release), "6.12.0-custom");

        child.set_linux_compat(false);
        assert!(!child.is_linux_compat());
        assert_eq!(field_str(&child.read_strings().sysname), "Zero-OS");
        assert_eq!(field_str(&child.read_strings().release), "1.6.0");
    }
}
