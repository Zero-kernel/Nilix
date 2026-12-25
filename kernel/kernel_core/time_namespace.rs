//! Time Namespace (`CLONE_NEWTIME`) implementation for Zero-OS.
//!
//! Provides per-namespace `CLOCK_MONOTONIC` and `CLOCK_BOOTTIME` clock offsets
//! matching Linux `time_namespaces(7)`:
//! - `unshare(CLONE_NEWTIME)` allocates a new unfrozen child `TimeNamespace`
//!   and assigns `time_ns_for_children` (not the caller's own `time_ns`).
//! - Writing `/proc/<pid>/timens_offsets` configures `monotonic` / `boottime`
//!   offsets on `time_ns_for_children` until the first child process enters it,
//!   at which point `freeze()` locks the offsets permanently (`EACCES` on write).
//! - `CLOCK_REALTIME` and `CLOCK_MONOTONIC_RAW` are never shifted by time
//!   namespaces.

extern crate alloc;

use crate::mount_namespace::namespace_accounting::{
    NamespaceChargeSet, NamespaceCountPermit, NamespaceCreateContext, NamespaceCreateError,
    NamespaceCreateStage, NamespaceKind,
};
use crate::{FileDescriptor, FileOps, SyscallError};
use alloc::string::String;
use alloc::sync::Arc;
use cap::NamespaceId;
use core::any::Any;
use core::fmt::{self, Write};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use mm::{arc_charge_bytes, try_reserve_heap, HeapCharge, HeapClass};
use spin::RwLock;

/// Maximum time namespace nesting depth.
pub const MAX_TIME_NS_LEVEL: u8 = 32;

/// Linux `CLONE_NEWTIME` flag (`0x0000_0080`).
pub const CLONE_NEWTIME: u64 = 0x0000_0080;

/// Maximum number of time namespaces allowed system-wide.
pub const MAX_TIME_NS_COUNT: u32 = 4096;

/// Maximum absolute seconds offset allowed in `/proc/<pid>/timens_offsets`
/// (bounded well inside `i64` nanosecond arithmetic without overflow).
const MAX_OFFSET_SEC: i64 = 4_000_000_000;
const NS_PER_SEC: i128 = 1_000_000_000;

/// Current time namespace count (root starts at 1).
static TIME_NS_COUNT: AtomicU32 = AtomicU32::new(1);

/// Next available time namespace ID (starts at 1, 0 is reserved for root).
static NEXT_TIME_NS_ID: AtomicU64 = AtomicU64::new(1);

/// Global fast-path flag set once any time namespace configures non-zero clock offsets.
static ANY_NONZERO_TIMENS_OFFSETS: AtomicBool = AtomicBool::new(false);

/// Lock-free check whether any time namespace in the system has non-zero offsets.
#[inline]
pub fn any_nonzero_timens_offsets() -> bool {
    ANY_NONZERO_TIMENS_OFFSETS.load(Ordering::Acquire)
}

/// Time namespace creation errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeNsError {
    /// Maximum namespace depth exceeded.
    MaxDepthExceeded,
    /// Maximum system-wide namespace count exceeded.
    MaxNamespaces,
    /// Namespace ID counter overflow (u64 exhausted).
    NamespaceIdOverflow,
    /// Namespace object admission/allocation failed.
    OutOfMemory,
}

/// Clock offsets stored per `TimeNamespace` (normalized `0 <= nsec < 1e9`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TimeNsOffsets {
    pub monotonic_sec: i64,
    pub monotonic_nsec: i64,
    pub boottime_sec: i64,
    pub boottime_nsec: i64,
}

impl TimeNsOffsets {
    #[inline]
    pub const fn is_zero(&self) -> bool {
        self.monotonic_sec == 0
            && self.monotonic_nsec == 0
            && self.boottime_sec == 0
            && self.boottime_nsec == 0
    }

    #[inline]
    pub const fn monotonic_offset_ns(&self) -> i128 {
        (self.monotonic_sec as i128) * NS_PER_SEC + (self.monotonic_nsec as i128)
    }

    #[inline]
    pub const fn boottime_offset_ns(&self) -> i128 {
        (self.boottime_sec as i128) * NS_PER_SEC + (self.boottime_nsec as i128)
    }
}

lazy_static::lazy_static! {
    /// Root time namespace (zero offsets, permanently frozen).
    pub static ref ROOT_TIME_NAMESPACE: Arc<TimeNamespace> = Arc::new(TimeNamespace::new_root());
}

/// A Linux-compatible time namespace.
pub struct TimeNamespace {
    id: NamespaceId,
    parent: Option<Arc<TimeNamespace>>,
    /// Owning user namespace that governs `CAP_SYS_TIME` authority for
    /// `/proc/<pid>/timens_offsets` writes (Linux `time_namespace->user_ns`).
    owner_user_ns: Arc<crate::user_namespace::UserNamespace>,
    level: u8,
    refcount: AtomicU32,
    offsets: RwLock<TimeNsOffsets>,
    /// Fast-path indicator whether any offset is non-zero (avoids taking `offsets` lock in root ns).
    nonzero_offsets: AtomicBool,
    /// Set once any task enters this time namespace (locks `/proc/<pid>/timens_offsets` writes).
    frozen: AtomicBool,
    _count_permit: Option<NamespaceCountPermit>,
    _arc_heap_charge: Option<HeapCharge>,
}

impl fmt::Debug for TimeNamespace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TimeNamespace")
            .field("id", &self.id.raw())
            .field("level", &self.level)
            .field("frozen", &self.frozen.load(Ordering::Relaxed))
            .field("refcount", &self.refcount.load(Ordering::Relaxed))
            .finish()
    }
}

impl TimeNamespace {
    fn new_root() -> Self {
        Self {
            id: NamespaceId::new(0),
            parent: None,
            owner_user_ns: crate::user_namespace::ROOT_USER_NAMESPACE.clone(),
            level: 0,
            refcount: AtomicU32::new(1),
            offsets: RwLock::new(TimeNsOffsets::default()),
            nonzero_offsets: AtomicBool::new(false),
            frozen: AtomicBool::new(true),
            _count_permit: None,
            _arc_heap_charge: None,
        }
    }

    /// Create a new unfrozen child time namespace inheriting its parent's offsets
    /// and owned by `owner_user_ns`.
    pub fn new_child_with_owner(
        parent: Arc<TimeNamespace>,
        owner_user_ns: Arc<crate::user_namespace::UserNamespace>,
    ) -> Result<Arc<Self>, TimeNsError> {
        let creator_host_uid =
            crate::mount_namespace::namespace_accounting::current_effective_host_uid();
        Self::new_child_with_owner_and_creator(parent, owner_user_ns, creator_host_uid)
    }

    /// Create a new unfrozen child time namespace owned by `owner_user_ns`,
    /// charging a pre-snapshotted `creator_host_uid`.
    pub fn new_child_with_owner_and_creator(
        parent: Arc<TimeNamespace>,
        owner_user_ns: Arc<crate::user_namespace::UserNamespace>,
        creator_host_uid: u32,
    ) -> Result<Arc<Self>, TimeNsError> {
        let charge_set = NamespaceChargeSet::from_user_ns(&owner_user_ns, creator_host_uid);
        Self::new_child_with_context(
            parent,
            owner_user_ns,
            &NamespaceCreateContext::with_quota(
                &TIME_NS_COUNT,
                &NEXT_TIME_NS_ID,
                MAX_TIME_NS_COUNT,
                NamespaceKind::Time,
                charge_set,
            ),
        )
    }

    /// Create a new unfrozen child time namespace inheriting its parent's offsets
    /// and owning user namespace.
    pub fn new_child(parent: Arc<TimeNamespace>) -> Result<Arc<Self>, TimeNsError> {
        let owner = parent.owner_user_ns.clone();
        Self::new_child_with_owner(parent, owner)
    }

    fn new_child_with_context(
        parent: Arc<TimeNamespace>,
        owner_user_ns: Arc<crate::user_namespace::UserNamespace>,
        context: &NamespaceCreateContext,
    ) -> Result<Arc<Self>, TimeNsError> {
        if parent.level >= MAX_TIME_NS_LEVEL {
            return Err(TimeNsError::MaxDepthExceeded);
        }

        let (count_permit, id) = context.reserve_id().map_err(|error| match error {
            NamespaceCreateError::MaxCount => TimeNsError::MaxNamespaces,
            NamespaceCreateError::IdOverflow => TimeNsError::NamespaceIdOverflow,
            NamespaceCreateError::OutOfMemory => TimeNsError::OutOfMemory,
        })?;

        context
            .check(NamespaceCreateStage::ArcLayout)
            .map_err(|_| TimeNsError::OutOfMemory)?;
        let arc_bytes =
            arc_charge_bytes::<TimeNamespace>().map_err(|_| TimeNsError::OutOfMemory)?;
        context
            .check(NamespaceCreateStage::HeapReserve)
            .map_err(|_| TimeNsError::OutOfMemory)?;
        let arc_reservation = try_reserve_heap(HeapClass::CoreProcess, arc_bytes)
            .map_err(|_| TimeNsError::OutOfMemory)?;

        let inherited = *parent.offsets.read();
        let has_nonzero = !inherited.is_zero();

        let mut child = context
            .try_arc(Self {
                id: NamespaceId::new(id),
                parent: Some(parent.clone()),
                owner_user_ns,
                level: parent.level.saturating_add(1),
                refcount: AtomicU32::new(1),
                offsets: RwLock::new(inherited),
                nonzero_offsets: AtomicBool::new(has_nonzero),
                frozen: AtomicBool::new(false),
                _count_permit: Some(count_permit),
                _arc_heap_charge: None,
            })
            .map_err(|_| TimeNsError::OutOfMemory)?;

        context
            .check(NamespaceCreateStage::HeapCommit)
            .map_err(|_| TimeNsError::OutOfMemory)?;
        let charge = arc_reservation
            .commit()
            .map_err(|_| TimeNsError::OutOfMemory)?;
        Arc::get_mut(&mut child)
            .expect("fresh TimeNamespace Arc must be unique")
            ._arc_heap_charge = Some(charge);

        Ok(child)
    }

    #[inline]
    pub fn id(&self) -> NamespaceId {
        self.id
    }

    #[inline]
    pub fn parent(&self) -> Option<Arc<TimeNamespace>> {
        self.parent.clone()
    }

    #[inline]
    pub fn owner_user_ns(&self) -> &Arc<crate::user_namespace::UserNamespace> {
        &self.owner_user_ns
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
    pub fn is_frozen(&self) -> bool {
        self.frozen.load(Ordering::Acquire)
    }

    /// Freeze this time namespace's offsets permanently upon first task entry.
    ///
    /// Takes `offsets.write()` so any concurrent `/proc/<pid>/timens_offsets`
    /// writer either completes before freeze or fails with `EACCES`.
    #[inline]
    pub fn freeze(&self) {
        if !self.frozen.load(Ordering::Acquire) {
            let _guard = self.offsets.write();
            self.frozen.store(true, Ordering::Release);
        }
    }

    #[inline]
    pub fn has_nonzero_offsets(&self) -> bool {
        self.nonzero_offsets.load(Ordering::Acquire)
    }

    #[inline]
    pub fn inc_ref(&self) {
        self.refcount
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| v.checked_add(1))
            .expect("TimeNamespace refcount overflow");
    }

    #[inline]
    pub fn dec_ref(&self) {
        self.refcount.fetch_sub(1, Ordering::AcqRel);
    }

    #[inline]
    pub fn offsets(&self) -> TimeNsOffsets {
        *self.offsets.read()
    }

    /// Apply this namespace's `CLOCK_MONOTONIC` offset to `host_ns`.
    #[inline]
    pub fn apply_monotonic_ns(&self, host_ns: u64) -> u64 {
        if !self.nonzero_offsets.load(Ordering::Acquire) {
            return host_ns;
        }
        let off = self.offsets.read().monotonic_offset_ns();
        let shifted = (host_ns as i128).saturating_add(off);
        shifted.clamp(0, u64::MAX as i128) as u64
    }

    /// Apply this namespace's `CLOCK_BOOTTIME` offset to `host_ns`.
    #[inline]
    pub fn apply_boottime_ns(&self, host_ns: u64) -> u64 {
        if !self.nonzero_offsets.load(Ordering::Acquire) {
            return host_ns;
        }
        let off = self.offsets.read().boottime_offset_ns();
        let shifted = (host_ns as i128).saturating_add(off);
        shifted.clamp(0, u64::MAX as i128) as u64
    }

    /// Convert a namespace-relative `CLOCK_MONOTONIC` absolute deadline (`TIMER_ABSTIME`)
    /// back into the host monotonic clock domain by subtracting this namespace's offset.
    #[inline]
    pub fn unapply_monotonic_ns(&self, ns_time: u64) -> u64 {
        if !self.nonzero_offsets.load(Ordering::Acquire) {
            return ns_time;
        }
        let off = self.offsets.read().monotonic_offset_ns();
        let host = (ns_time as i128).saturating_sub(off);
        host.clamp(0, u64::MAX as i128) as u64
    }

    /// Convert a namespace-relative `CLOCK_BOOTTIME` absolute deadline (`TIMER_ABSTIME`)
    /// back into the host monotonic/boottime clock domain by subtracting this namespace's offset.
    #[inline]
    pub fn unapply_boottime_ns(&self, ns_time: u64) -> u64 {
        if !self.nonzero_offsets.load(Ordering::Acquire) {
            return ns_time;
        }
        let off = self.offsets.read().boottime_offset_ns();
        let host = (ns_time as i128).saturating_sub(off);
        host.clamp(0, u64::MAX as i128) as u64
    }

    /// Parse and apply Linux `/proc/<pid>/timens_offsets` lines.
    ///
    /// Format (one or more lines):
    /// `<clock> <sec> <nsec>` where `<clock>` is `"monotonic"` / `"1"` or `"boottime"` / `"7"`.
    pub fn parse_and_set_offsets(
        &self,
        input: &[u8],
        current_monotonic_ns: u64,
        current_boottime_ns: u64,
    ) -> Result<(), SyscallError> {
        if input.len() > 4096 {
            return Err(SyscallError::EINVAL);
        }
        let text = core::str::from_utf8(input).map_err(|_| SyscallError::EINVAL)?;

        let mut new_mono: Option<(i64, i64)> = None;
        let mut new_boot: Option<(i64, i64)> = None;
        let mut any_line = false;

        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            any_line = true;
            let mut parts = line.split_whitespace();
            let clock = parts.next().ok_or(SyscallError::EINVAL)?;
            let sec_str = parts.next().ok_or(SyscallError::EINVAL)?;
            let nsec_str = parts.next().ok_or(SyscallError::EINVAL)?;
            if parts.next().is_some() {
                return Err(SyscallError::EINVAL);
            }
            let sec: i64 = sec_str.parse().map_err(|_| SyscallError::EINVAL)?;
            let nsec: i64 = nsec_str.parse().map_err(|_| SyscallError::EINVAL)?;
            if !(0..1_000_000_000).contains(&nsec) {
                return Err(SyscallError::EINVAL);
            }
            if !(-MAX_OFFSET_SEC..=MAX_OFFSET_SEC).contains(&sec) {
                return Err(SyscallError::ERANGE);
            }
            let delta = (sec as i128) * NS_PER_SEC + (nsec as i128);
            match clock {
                "monotonic" | "1" => {
                    let shifted = (current_monotonic_ns as i128) + delta;
                    if shifted < 0 || shifted > (i64::MAX as i128) {
                        return Err(SyscallError::ERANGE);
                    }
                    new_mono = Some((sec, nsec));
                }
                "boottime" | "7" => {
                    let shifted = (current_boottime_ns as i128) + delta;
                    if shifted < 0 || shifted > (i64::MAX as i128) {
                        return Err(SyscallError::ERANGE);
                    }
                    new_boot = Some((sec, nsec));
                }
                _ => return Err(SyscallError::EINVAL),
            }
        }

        if !any_line {
            return Err(SyscallError::EINVAL);
        }

        let mut guard = self.offsets.write();
        if self.frozen.load(Ordering::Acquire) {
            return Err(SyscallError::EACCES);
        }
        if let Some((sec, nsec)) = new_mono {
            guard.monotonic_sec = sec;
            guard.monotonic_nsec = nsec;
        }
        if let Some((sec, nsec)) = new_boot {
            guard.boottime_sec = sec;
            guard.boottime_nsec = nsec;
        }
        let nonzero = !guard.is_zero();
        // Publish global fast-path flag BEFORE per-namespace `nonzero_offsets`
        // so `self.has_nonzero_offsets() => any_nonzero_timens_offsets()` holds
        // at every instant across CPUs.
        if nonzero {
            ANY_NONZERO_TIMENS_OFFSETS.store(true, Ordering::Release);
        }
        self.nonzero_offsets.store(nonzero, Ordering::Release);
        Ok(())
    }

    /// Format `/proc/<pid>/timens_offsets` output matching Linux ABI using
    /// fallible admitted procfs heap accounting.
    pub fn format_offsets(&self) -> Result<mm::AdmittedString, SyscallError> {
        let off = self.offsets();
        let mut out = mm::AdmittedString::new(HeapClass::Procfs);
        out.try_reserve(96).map_err(|_| SyscallError::ENOMEM)?;
        writeln!(
            &mut out,
            "monotonic {:10} {:9}",
            off.monotonic_sec, off.monotonic_nsec
        )
        .map_err(|_| SyscallError::ENOMEM)?;
        writeln!(
            &mut out,
            "boottime  {:10} {:9}",
            off.boottime_sec, off.boottime_nsec
        )
        .map_err(|_| SyscallError::ENOMEM)?;
        Ok(out)
    }
}

/// Initialize the time namespace subsystem.
pub fn init() -> Arc<TimeNamespace> {
    ROOT_TIME_NAMESPACE.clone()
}

/// Create a new child time namespace (for `CLONE_NEWTIME` / `unshare`).
pub fn clone_time_namespace(parent: Arc<TimeNamespace>) -> Result<Arc<TimeNamespace>, TimeNsError> {
    TimeNamespace::new_child(parent)
}

/// Create a new child time namespace owned by `owner_user_ns`.
pub fn clone_time_namespace_with_owner(
    parent: Arc<TimeNamespace>,
    owner_user_ns: Arc<crate::user_namespace::UserNamespace>,
) -> Result<Arc<TimeNamespace>, TimeNsError> {
    TimeNamespace::new_child_with_owner(parent, owner_user_ns)
}

/// Create a new child time namespace owned by `owner_user_ns` using a
/// pre-snapshotted `creator_host_uid`.
pub fn clone_time_namespace_with_owner_and_creator(
    parent: Arc<TimeNamespace>,
    owner_user_ns: Arc<crate::user_namespace::UserNamespace>,
    creator_host_uid: u32,
) -> Result<Arc<TimeNamespace>, TimeNsError> {
    TimeNamespace::new_child_with_owner_and_creator(parent, owner_user_ns, creator_host_uid)
}

/// Get the root time namespace.
#[inline]
pub fn root_time_namespace() -> Arc<TimeNamespace> {
    ROOT_TIME_NAMESPACE.clone()
}

/// File descriptor wrapper for `/proc/<pid>/ns/time{,_for_children}` and `setns(2)`.
pub struct TimeNamespaceFd {
    ns: Arc<TimeNamespace>,
}

impl TimeNamespaceFd {
    pub fn new(ns: Arc<TimeNamespace>) -> Self {
        ns.inc_ref();
        Self { ns }
    }

    pub fn namespace(&self) -> Arc<TimeNamespace> {
        self.ns.clone()
    }
}

impl Drop for TimeNamespaceFd {
    fn drop(&mut self) {
        self.ns.dec_ref();
    }
}

impl FileOps for TimeNamespaceFd {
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
        "time_namespace_fd"
    }

    fn is_namespace_fd(&self) -> bool {
        true
    }

    fn stat(&self) -> Result<crate::VfsStat, SyscallError> {
        Ok(crate::namespace_fd_stat(CLONE_NEWTIME, self.ns.id().raw()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_namespace_offsets_freeze_and_clock_shifting() {
        let root = Arc::new(TimeNamespace::new_root());
        assert!(root.is_frozen());
        assert_eq!(
            root.parse_and_set_offsets(b"monotonic 10 0\n", 5_000_000_000, 5_000_000_000),
            Err(SyscallError::EACCES)
        );

        let child = TimeNamespace::new_child(Arc::clone(&root)).expect("create child time_ns");
        assert!(!child.is_frozen());
        assert!(!child.has_nonzero_offsets());

        // Reject negative offset underflowing current uptime below 0.
        assert_eq!(
            child.parse_and_set_offsets(b"monotonic -100 0\n", 5_000_000_000, 5_000_000_000),
            Err(SyscallError::ERANGE)
        );
        // Reject invalid nsec >= 1e9.
        assert_eq!(
            child.parse_and_set_offsets(b"monotonic 1 1000000000\n", 5_000_000_000, 5_000_000_000),
            Err(SyscallError::EINVAL)
        );

        // Apply valid positive monotonic and boottime offsets.
        child
            .parse_and_set_offsets(
                b"monotonic 3600 500000000\nboottime 7200 250000000\n",
                10_000_000_000,
                10_000_000_000,
            )
            .expect("set timens offsets");
        assert!(child.has_nonzero_offsets());
        assert_eq!(child.apply_monotonic_ns(10_000_000_000), 3_610_500_000_000);
        assert_eq!(child.apply_boottime_ns(10_000_000_000), 7_210_250_000_000);

        let formatted = child.format_offsets().expect("format offsets");
        assert!(formatted.contains("monotonic"));
        assert!(formatted.contains("3600"));
        assert!(formatted.contains("boottime"));
        assert!(formatted.contains("7200"));

        // Freeze locks subsequent writes with EACCES.
        child.freeze();
        assert!(child.is_frozen());
        assert_eq!(
            child.parse_and_set_offsets(b"monotonic 0 0\n", 10_000_000_000, 10_000_000_000),
            Err(SyscallError::EACCES)
        );
    }
}
