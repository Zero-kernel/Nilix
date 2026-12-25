//! `/dev/fuse` Kernel-Userspace Transport Channel
//!
//! Implements the Linux FUSE ABI v7.31 character-device transport (`/dev/fuse`,
//! major 10, minor 229) bridging VFS [`FuseFs`] operations to a userspace FUSE
//! daemon without creating a cyclic crate dependency between `kernel_core` and `vfs`.
//!
//! # Concurrency, Fallibility & Deadlock Safety
//! - `FuseChannel::inner` spinlock is NEVER held across `PollWaitGuard::wait_with_timeout`,
//!   `wait_key::notify_wait_key`, `epoll::detach_watches_for_wait_key`, or usercopy.
//! - All maps and queues use allocation-fallible reservations (`FallibleOrderedMap`,
//!   `VecDeque::try_reserve`, `Vec::try_reserve_exact`); `abort()` is allocation-free
//!   (drains wakeups in fixed stack batches).
//! - Concurrent readers on `/dev/fuse` (`dup` / `FUSE_DEV_IOC_CLONE`) atomically
//!   claim requests/forgets under lock before usercopy and roll back on `EFAULT`.
//! - Closing the last open `/dev/fuse` file description (or unmounting the FUSE
//!   filesystem) immediately marks the channel aborted and wakes every blocked VFS
//!   caller with `ENOTCONN`, preventing unkillable hangs if a FUSE daemon crashes.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use mm::fallible_map::FallibleOrderedMap;
use mm::{
    allocation_charge_bytes, arc_charge_bytes, try_reserve_heap, vec_charge_bytes, HeapCharge,
    HeapClass,
};
use spin::Mutex;

use crate::poll::PollStatus;
use crate::syscall::SyscallError;
use crate::wait_key::{self, PollWaitGuard, WaitKey};

/// Linux `/dev/fuse` misc character device major/minor (`10:229`).
pub const FUSE_DEV_MAJOR: u32 = 10;
pub const FUSE_DEV_MINOR: u32 = 229;

/// Linux `FUSE_DEV_IOC_CLONE` (`_IOR(229, 0, uint32_t)`).
pub const FUSE_DEV_IOC_CLONE: u32 = 0x8004_E500;

/// Linux FUSE protocol version supported by Nilix.
pub const FUSE_KERNEL_VERSION: u32 = 7;
pub const FUSE_KERNEL_MINOR_VERSION: u32 = 31;

/// Fixed root inode ID in the FUSE protocol.
pub const FUSE_ROOT_ID: u64 = 1;

/// Wire header sizes (bytes).
pub const FUSE_IN_HEADER_LEN: usize = 40;
pub const FUSE_OUT_HEADER_LEN: usize = 16;

/// Upper bounds for FUSE transport frames and queues.
pub const FUSE_MAX_PACKET_SIZE: usize = 256 * 1024;
pub const FUSE_DEFAULT_MAX_WRITE: u32 = 64 * 1024;
pub const FUSE_DEFAULT_MAX_READAHEAD: u32 = 128 * 1024;
const MAX_PENDING_REQUESTS: usize = 256;
const MAX_PENDING_FORGETS: usize = 512;
const MAX_RESERVED_FORGETS: usize = MAX_PENDING_REQUESTS;
const MAX_FORGET_QUEUE_CAPACITY: usize = MAX_PENDING_FORGETS + MAX_RESERVED_FORGETS;
const MAX_ASYNC_IN_FLIGHT: usize = 512;

// Linux FUSE opcodes (`/usr/include/linux/fuse.h`).
pub const FUSE_LOOKUP: u32 = 1;
pub const FUSE_FORGET: u32 = 2;
pub const FUSE_GETATTR: u32 = 3;
pub const FUSE_SETATTR: u32 = 4;
pub const FUSE_READLINK: u32 = 5;
pub const FUSE_SYMLINK: u32 = 6;
pub const FUSE_MKNOD: u32 = 8;
pub const FUSE_MKDIR: u32 = 9;
pub const FUSE_UNLINK: u32 = 10;
pub const FUSE_RMDIR: u32 = 11;
pub const FUSE_RENAME: u32 = 12;
pub const FUSE_LINK: u32 = 13;
pub const FUSE_OPEN: u32 = 14;
pub const FUSE_READ: u32 = 15;
pub const FUSE_WRITE: u32 = 16;
pub const FUSE_STATFS: u32 = 17;
pub const FUSE_RELEASE: u32 = 18;
pub const FUSE_FSYNC: u32 = 20;
pub const FUSE_FLUSH: u32 = 25;
pub const FUSE_INIT: u32 = 26;
pub const FUSE_OPENDIR: u32 = 27;
pub const FUSE_READDIR: u32 = 28;
pub const FUSE_RELEASEDIR: u32 = 29;
pub const FUSE_CREATE: u32 = 35;
pub const FUSE_DESTROY: u32 = 38;
pub const FUSE_RENAME2: u32 = 45;

/// Negotiated FUSE session parameters from `FUSE_INIT` handshake.
#[derive(Debug, Clone, Copy)]
pub struct FuseInitParams {
    pub major: u32,
    pub minor: u32,
    pub max_readahead: u32,
    pub max_write: u32,
    pub flags: u32,
}

impl Default for FuseInitParams {
    fn default() -> Self {
        Self {
            major: FUSE_KERNEL_VERSION,
            minor: FUSE_KERNEL_MINOR_VERSION,
            max_readahead: FUSE_DEFAULT_MAX_READAHEAD,
            max_write: FUSE_DEFAULT_MAX_WRITE,
            flags: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum FuseInitState {
    NotStarted,
    InFlight(u64),
    Ready(FuseInitParams),
    Failed(i32),
}

enum RequestOutcome {
    Pending,
    Completed(Result<Vec<u8>, i32>),
    Aborted,
}

struct CancelReleaseSpec {
    release_opcode: u32,
    /// Target inode `nodeid`, or `None` for `FUSE_CREATE` where the newly
    /// created `nodeid` is read from `reply[0..8]`.
    nodeid: Option<u64>,
    /// Byte offset of `fh: u64` inside the reply payload (`0` for
    /// `FUSE_OPEN`/`FUSE_OPENDIR`, `128` for `FUSE_CREATE`).
    fh_offset: usize,
    flags: u32,
    uid: u32,
    gid: u32,
    pid: u32,
    reservation: FuseReleaseReservation,
    /// Optional pre-allocated forget node for `FUSE_CREATE` so an interrupted
    /// `FUSE_CREATE` whose daemon reply arrives late both releases `fh` and
    /// forgets the newly created node after `FUSE_RELEASE` completes.
    forget_node: Option<FuseFinalForgetNode>,
}

impl CancelReleaseSpec {
    fn extract_nodeid_and_fh(&self, reply: &[u8]) -> Option<(u64, u64)> {
        let fh_end = self.fh_offset.checked_add(8)?;
        if reply.len() < fh_end {
            return None;
        }
        let target_nodeid = match self.nodeid {
            Some(id) => id,
            None => {
                if reply.len() < 8 {
                    return None;
                }
                u64::from_le_bytes(reply[0..8].try_into().unwrap())
            }
        };
        let fh = u64::from_le_bytes(reply[self.fh_offset..fh_end].try_into().unwrap());
        Some((target_nodeid, fh))
    }
}

struct FusePendingRequest {
    unique: u64,
    opcode: u32,
    nodeid: u64,
    /// Per-open-file-description identity (`open_id`) bound to this request,
    /// if any, so `RELEASE`/`RELEASEDIR` waits only for operations on the
    /// exact same open description (preventing cross-open deadlocks when a
    /// daemon returns identical `fh`, such as `fh = 0`, for independent opens).
    open_id: Option<u64>,
    /// True when this request carries a `CancelReleaseSpec` (`OPEN`, `OPENDIR`,
    /// or `CREATE`), allowing `has_pending_release_for_node` to check canceled
    /// opens without acquiring `cancel_release`.
    has_cancel_release: bool,
    /// Wire request frame; drained once successfully copied out to userspace
    /// so in-flight requests do not retain up to 256 KiB buffers until reply.
    bytes: Mutex<Vec<u8>>,
    fire_and_forget: bool,
    canceled: AtomicBool,
    cancel_release: Mutex<Option<CancelReleaseSpec>>,
    outcome: Mutex<RequestOutcome>,
}

#[derive(Clone, Copy)]
struct PendingForget {
    nodeid: u64,
    nlookup: u64,
    reserved: bool,
    blocked: bool,
}

/// Pre-allocated, heap-admitted intrusive node guaranteeing zero-allocation
/// delivery of a final `FUSE_FORGET` when a `FuseInode` drops (or when an
/// interrupted `FUSE_CREATE` completes late), regardless of how many distinct
/// inodes are simultaneously waiting behind `FUSE_RELEASE` reply barriers.
struct PendingForgetNode {
    nodeid: u64,
    nlookup: u64,
    next: Option<Box<PendingForgetNode>>,
    _heap_charge: HeapCharge,
}

/// Safe, zero-allocation two-stack FIFO of pre-allocated `PendingForgetNode`s.
struct PendingForgetQueue {
    front: Option<Box<PendingForgetNode>>,
    back: Option<Box<PendingForgetNode>>,
}

impl PendingForgetQueue {
    const fn new() -> Self {
        Self {
            front: None,
            back: None,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.front.is_none() && self.back.is_none()
    }

    #[inline]
    fn push_back(&mut self, mut node: Box<PendingForgetNode>) {
        node.next = self.back.take();
        self.back = Some(node);
    }

    #[inline]
    fn push_front(&mut self, mut node: Box<PendingForgetNode>) {
        node.next = self.front.take();
        self.front = Some(node);
    }

    fn pop_front(&mut self) -> Option<Box<PendingForgetNode>> {
        if self.front.is_none() {
            self.normalize_back_into_front();
        }
        let mut head = self.front.take()?;
        self.front = head.next.take();
        Some(head)
    }

    fn try_coalesce(&mut self, nodeid: u64, nlookup: u64) -> bool {
        let mut cur = self.front.as_deref_mut();
        while let Some(node) = cur {
            if node.nodeid == nodeid {
                if let Some(sum) = node.nlookup.checked_add(nlookup) {
                    node.nlookup = sum;
                    return true;
                }
            }
            cur = node.next.as_deref_mut();
        }
        let mut cur = self.back.as_deref_mut();
        while let Some(node) = cur {
            if node.nodeid == nodeid {
                if let Some(sum) = node.nlookup.checked_add(nlookup) {
                    node.nlookup = sum;
                    return true;
                }
            }
            cur = node.next.as_deref_mut();
        }
        false
    }

    fn normalize_back_into_front(&mut self) {
        if self.back.is_none() {
            return;
        }
        let mut rev: Option<Box<PendingForgetNode>> = None;
        let mut cur = self.back.take();
        while let Some(mut node) = cur {
            cur = node.next.take();
            node.next = rev;
            rev = Some(node);
        }
        let mut tail = &mut self.front;
        while tail.is_some() {
            tail = &mut tail.as_mut().unwrap().next;
        }
        *tail = rev;
    }

    /// Move every node with `node.nodeid == target_nodeid` into `dst` in O(len)
    /// without allocating. Returns `true` if at least one node moved.
    fn move_matching_nodeid_to(&mut self, target_nodeid: u64, dst: &mut PendingForgetQueue) -> bool {
        self.normalize_back_into_front();
        let mut moved = false;
        let mut cursor = &mut self.front;
        loop {
            let matches = match cursor.as_deref() {
                Some(node) => node.nodeid == target_nodeid,
                None => break,
            };
            if matches {
                let mut found = cursor.take().unwrap();
                *cursor = found.next.take();
                dst.push_back(found);
                moved = true;
            } else {
                cursor = &mut cursor.as_mut().unwrap().next;
            }
        }
        moved
    }

    fn clear_iterative(&mut self) {
        drain_forget_chain(self.front.take());
        drain_forget_chain(self.back.take());
    }
}

fn drain_forget_chain(mut head: Option<Box<PendingForgetNode>>) {
    while let Some(mut node) = head {
        head = node.next.take();
        drop(node);
    }
}

/// Pre-allocated, heap-admitted intrusive node for one guaranteed
/// `FUSE_RELEASE` or `FUSE_RELEASEDIR` request. Allocated fallibly BEFORE
/// issuing `FUSE_OPEN` / `FUSE_OPENDIR` / `FUSE_CREATE` so closing any number
/// of open handles never hits a fixed mount-wide handle cap and never allocates
/// or drops on close under memory or queue pressure.
struct PendingReleaseNode {
    opcode: u32,
    nodeid: u64,
    fh: u64,
    flags: u32,
    uid: u32,
    gid: u32,
    pid: u32,
    /// Per-open-description identity bound to this release (`0` for
    /// one-shot `FUSE_CREATE` releases with no exposed open description).
    open_id: u64,
    unique: u64,
    next: Option<Box<PendingReleaseNode>>,
    _heap_charge: HeapCharge,
}

/// Safe, zero-allocation two-stack FIFO of pre-allocated `PendingReleaseNode`s.
struct PendingReleaseQueue {
    front: Option<Box<PendingReleaseNode>>,
    back: Option<Box<PendingReleaseNode>>,
}

impl PendingReleaseQueue {
    const fn new() -> Self {
        Self {
            front: None,
            back: None,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.front.is_none() && self.back.is_none()
    }

    #[inline]
    fn push_back(&mut self, mut node: Box<PendingReleaseNode>) {
        node.next = self.back.take();
        self.back = Some(node);
    }

    #[inline]
    fn push_front(&mut self, mut node: Box<PendingReleaseNode>) {
        node.next = self.front.take();
        self.front = Some(node);
    }

    fn pop_front(&mut self) -> Option<Box<PendingReleaseNode>> {
        if self.front.is_none() {
            self.normalize_back_into_front();
        }
        let mut head = self.front.take()?;
        self.front = head.next.take();
        Some(head)
    }

    fn normalize_back_into_front(&mut self) {
        if self.back.is_none() {
            return;
        }
        let mut rev: Option<Box<PendingReleaseNode>> = None;
        let mut cur = self.back.take();
        while let Some(mut node) = cur {
            cur = node.next.take();
            node.next = rev;
            rev = Some(node);
        }
        let mut tail = &mut self.front;
        while tail.is_some() {
            tail = &mut tail.as_mut().unwrap().next;
        }
        *tail = rev;
    }

    /// Move every release node with `node.open_id == target_open_id` into `dst`
    /// in O(len) without allocating. Returns `true` if at least one node moved.
    fn move_matching_open_id_to(
        &mut self,
        target_open_id: u64,
        dst: &mut PendingReleaseQueue,
    ) -> bool {
        self.normalize_back_into_front();
        let mut moved = false;
        let mut cursor = &mut self.front;
        loop {
            let matches = match cursor.as_deref() {
                Some(node) => node.open_id == target_open_id,
                None => break,
            };
            if matches {
                let mut found = cursor.take().unwrap();
                *cursor = found.next.take();
                dst.push_back(found);
                moved = true;
            } else {
                cursor = &mut cursor.as_mut().unwrap().next;
            }
        }
        moved
    }

    fn contains_nodeid(&self, nodeid: u64) -> bool {
        let mut cur = self.front.as_deref();
        while let Some(node) = cur {
            if node.nodeid == nodeid {
                return true;
            }
            cur = node.next.as_deref();
        }
        let mut cur = self.back.as_deref();
        while let Some(node) = cur {
            if node.nodeid == nodeid {
                return true;
            }
            cur = node.next.as_deref();
        }
        false
    }

    fn clear_iterative(&mut self) {
        drain_release_chain(self.front.take());
        drain_release_chain(self.back.take());
    }
}

fn drain_release_chain(mut head: Option<Box<PendingReleaseNode>>) {
    while let Some(mut node) = head {
        head = node.next.take();
        drop(node);
    }
}

fn release_chain_contains_nodeid(mut cur: Option<&PendingReleaseNode>, nodeid: u64) -> bool {
    while let Some(node) = cur {
        if node.nodeid == nodeid {
            return true;
        }
        cur = node.next.as_deref();
    }
    false
}

fn release_chain_remove_by_unique(
    head: &mut Option<Box<PendingReleaseNode>>,
    unique: u64,
) -> Option<Box<PendingReleaseNode>> {
    let mut cursor = head;
    loop {
        let matches = match cursor.as_deref() {
            Some(node) => node.unique == unique,
            None => return None,
        };
        if matches {
            let mut found = cursor.take().unwrap();
            *cursor = found.next.take();
            return Some(found);
        }
        cursor = &mut cursor.as_mut().unwrap().next;
    }
}

struct FuseChannelInner {
    mounted: bool,
    aborted: bool,
    dev_open_count: usize,
    init_state: FuseInitState,
    pending_reqs: VecDeque<Arc<FusePendingRequest>>,
    in_flight: FallibleOrderedMap<u64, Arc<FusePendingRequest>>,
    /// Fire-and-forget / canceled requests awaiting reply, retaining
    /// `(open_id, release_nodeid)` when the request operated on an open
    /// description or is a legacy `enqueue_async` release.
    async_in_flight: FallibleOrderedMap<u64, (Option<u64>, Option<u64>)>,
    /// Immediately deliverable `FUSE_RELEASE` / `FUSE_RELEASEDIR` nodes
    /// (O(1) readiness & pop in `poll_status` / `read_request_with_commit`).
    ready_releases: PendingReleaseQueue,
    /// `FUSE_RELEASE` / `FUSE_RELEASEDIR` nodes waiting for an active or
    /// interrupted operation on the exact same `open_id` to complete.
    blocked_releases: PendingReleaseQueue,
    /// Delivered `FUSE_RELEASE` / `FUSE_RELEASEDIR` nodes currently in copyout
    /// or awaiting daemon completion reply (`write_reply`). Blocks `FUSE_FORGET`
    /// for the same `nodeid` until the daemon replies, matching Linux FUSE.
    in_flight_releases: Option<Box<PendingReleaseNode>>,
    /// Immediately deliverable per-inode `FUSE_FORGET` nodes (O(1) readiness & pop).
    ready_owned_forgets: PendingForgetQueue,
    /// Per-inode `FUSE_FORGET` nodes deferred behind pending/in-flight releases
    /// or canceled opens for the same `nodeid`.
    blocked_owned_forgets: PendingForgetQueue,
    forgets: VecDeque<PendingForget>,
    /// Exact count of entries in `forgets` whose `blocked == false` (O(1) readiness).
    ready_legacy_forgets: usize,
    queued_unreserved_forgets: usize,
    in_flight_unreserved_forgets: usize,
    queued_reserved_forgets: usize,
    in_flight_reserved_forgets: usize,
    reserved_forgets: usize,
}

impl Drop for FuseChannelInner {
    fn drop(&mut self) {
        self.ready_releases.clear_iterative();
        self.blocked_releases.clear_iterative();
        drain_release_chain(self.in_flight_releases.take());
        self.ready_owned_forgets.clear_iterative();
        self.blocked_owned_forgets.clear_iterative();
    }
}

impl FuseChannelInner {
    #[inline]
    fn unreserved_forget_slots(&self) -> usize {
        self.queued_unreserved_forgets + self.in_flight_unreserved_forgets
    }

    #[inline]
    fn reserved_forget_slots(&self) -> usize {
        self.queued_reserved_forgets + self.in_flight_reserved_forgets + self.reserved_forgets
    }

    #[inline]
    fn has_active_open_id(&self, open_id: u64) -> bool {
        if open_id == 0 {
            return false;
        }
        self.pending_reqs.iter().any(|r| r.open_id == Some(open_id))
            || self
                .in_flight
                .values()
                .any(|r| r.open_id == Some(open_id))
            || self
                .async_in_flight
                .values()
                .any(|(oid, _)| *oid == Some(open_id))
    }

    #[inline]
    fn has_deliverable_release(&self) -> bool {
        !self.ready_releases.is_empty()
    }

    #[inline]
    fn has_pending_release_for_node(&self, nodeid: u64) -> bool {
        self.ready_releases.contains_nodeid(nodeid)
            || self.blocked_releases.contains_nodeid(nodeid)
            || release_chain_contains_nodeid(self.in_flight_releases.as_deref(), nodeid)
            || self.pending_reqs.iter().any(|r| {
                r.nodeid == nodeid && matches!(r.opcode, FUSE_RELEASE | FUSE_RELEASEDIR)
            })
            || self
                .async_in_flight
                .values()
                .any(|(_, rel_nid)| *rel_nid == Some(nodeid))
            || self
                .in_flight
                .values()
                .any(|r| r.nodeid == nodeid && r.canceled.load(Ordering::Acquire))
    }

    #[inline]
    fn has_deliverable_forget(&self) -> bool {
        !self.ready_owned_forgets.is_empty() || self.ready_legacy_forgets > 0
    }

    #[inline]
    fn next_deliverable_forget_pos(&self) -> Option<usize> {
        if self.ready_legacy_forgets == 0 {
            return None;
        }
        self.forgets.iter().position(|f| !f.blocked)
    }

    /// Park any currently-ready forgets for `nodeid` behind a newly queued
    /// release or canceled open for `nodeid`.
    fn block_forgets_for_node(&mut self, nodeid: u64) {
        self.ready_owned_forgets
            .move_matching_nodeid_to(nodeid, &mut self.blocked_owned_forgets);
        if self.ready_legacy_forgets > 0 {
            for entry in &mut self.forgets {
                if entry.nodeid == nodeid && !entry.blocked {
                    entry.blocked = true;
                    self.ready_legacy_forgets = self.ready_legacy_forgets.saturating_sub(1);
                }
            }
        }
    }

    /// If `nodeid` no longer has any pending/in-flight release or canceled open,
    /// promote all blocked forgets for `nodeid` into the O(1) ready queues.
    /// Returns `true` if any forget became deliverable.
    fn maybe_unblock_forgets_for_node(&mut self, nodeid: u64) -> bool {
        if self.has_pending_release_for_node(nodeid) {
            return false;
        }
        let mut unblocked = self
            .blocked_owned_forgets
            .move_matching_nodeid_to(nodeid, &mut self.ready_owned_forgets);
        for entry in &mut self.forgets {
            if entry.nodeid == nodeid && entry.blocked {
                entry.blocked = false;
                self.ready_legacy_forgets = self.ready_legacy_forgets.saturating_add(1);
                unblocked = true;
            }
        }
        unblocked
    }

    /// If `open_id` no longer has any active/canceled operation in flight,
    /// promote its blocked release node into `ready_releases`.
    fn maybe_unblock_releases_for_open(&mut self, open_id: u64) -> bool {
        if open_id == 0 || self.blocked_releases.is_empty() || self.has_active_open_id(open_id) {
            return false;
        }
        self.blocked_releases
            .move_matching_open_id_to(open_id, &mut self.ready_releases)
    }

    /// Enqueue a release node into `ready_releases` or `blocked_releases` and
    /// park any ready forgets for `node.nodeid` behind it. Returns `true` if
    /// the release is immediately deliverable.
    fn enqueue_release_node(&mut self, node: Box<PendingReleaseNode>, front: bool) -> bool {
        let nodeid = node.nodeid;
        let blocked = self.has_active_open_id(node.open_id);
        self.block_forgets_for_node(nodeid);
        if blocked {
            if front {
                self.blocked_releases.push_front(node);
            } else {
                self.blocked_releases.push_back(node);
            }
            false
        } else {
            if front {
                self.ready_releases.push_front(node);
            } else {
                self.ready_releases.push_back(node);
            }
            true
        }
    }

    /// Push a pre-allocated `PendingForgetNode` (coalescing into any existing
    /// queued forget for `nodeid` across all forget queues). Returns `Some(node)`
    /// if coalesced so the caller drops the spare allocation strictly outside
    /// `self.inner.lock()`.
    fn push_owned_forget_coalesced(
        &mut self,
        mut node: Box<PendingForgetNode>,
        nodeid: u64,
        nlookup: u64,
        front: bool,
    ) -> (bool, Option<Box<PendingForgetNode>>) {
        if let Some(existing) = self.forgets.iter_mut().find(|entry| entry.nodeid == nodeid) {
            if let Some(sum) = existing.nlookup.checked_add(nlookup) {
                existing.nlookup = sum;
                return (!existing.blocked, Some(node));
            }
        }
        if self.ready_owned_forgets.try_coalesce(nodeid, nlookup) {
            return (true, Some(node));
        }
        if self.blocked_owned_forgets.try_coalesce(nodeid, nlookup) {
            return (false, Some(node));
        }
        node.nodeid = nodeid;
        node.nlookup = nlookup;
        let blocked = self.has_pending_release_for_node(nodeid);
        if blocked {
            if front {
                self.blocked_owned_forgets.push_front(node);
            } else {
                self.blocked_owned_forgets.push_back(node);
            }
            (false, None)
        } else {
            if front {
                self.ready_owned_forgets.push_front(node);
            } else {
                self.ready_owned_forgets.push_back(node);
            }
            (true, None)
        }
    }

    fn push_forget_coalesced(
        &mut self,
        nodeid: u64,
        nlookup: u64,
        front: bool,
        reserved: bool,
    ) -> bool {
        if self.ready_owned_forgets.try_coalesce(nodeid, nlookup) {
            return true;
        }
        if self.blocked_owned_forgets.try_coalesce(nodeid, nlookup) {
            return true;
        }
        if let Some(existing) = self.forgets.iter_mut().find(|entry| entry.nodeid == nodeid) {
            if let Some(sum) = existing.nlookup.checked_add(nlookup) {
                existing.nlookup = sum;
                return true;
            }
        }
        let has_slot = if reserved {
            self.reserved_forget_slots() < MAX_RESERVED_FORGETS
        } else {
            self.unreserved_forget_slots() < MAX_PENDING_FORGETS
        };
        if !has_slot {
            return false;
        }
        let blocked = self.has_pending_release_for_node(nodeid);
        let entry = PendingForget {
            nodeid,
            nlookup,
            reserved,
            blocked,
        };
        if front {
            // lint-fallible: PREALLOCATED(forgets pre-reserved to MAX_FORGET_QUEUE_CAPACITY in FuseChannel::try_new)
            self.forgets.push_front(entry);
        } else {
            // lint-fallible: PREALLOCATED(forgets pre-reserved to MAX_FORGET_QUEUE_CAPACITY in FuseChannel::try_new)
            self.forgets.push_back(entry);
        }
        if !blocked {
            self.ready_legacy_forgets = self.ready_legacy_forgets.saturating_add(1);
        }
        if reserved {
            self.queued_reserved_forgets += 1;
        } else {
            self.queued_unreserved_forgets += 1;
        }
        true
    }
}

/// RAII reservation guaranteeing space for one compensating `FUSE_FORGET`
/// without heap allocation or queue-full drops if a lookup cannot be cached.
pub struct FuseForgetReservation<'a> {
    channel: &'a FuseChannel,
    active: bool,
}

impl FuseForgetReservation<'_> {
    /// Consume this reservation and enqueue a compensating `FUSE_FORGET`.
    pub fn commit_forget(mut self, nodeid: u64, nlookup: u64) {
        self.active = false;
        let should_notify = {
            let mut st = self.channel.inner.lock();
            st.reserved_forgets = st.reserved_forgets.saturating_sub(1);
            if nodeid == FUSE_ROOT_ID || nlookup == 0 || st.aborted || !st.mounted {
                false
            } else {
                st.push_forget_coalesced(nodeid, nlookup, false, true)
                    && !st.has_pending_release_for_node(nodeid)
            }
        };
        if should_notify {
            wait_key::notify_wait_key(WaitKey::FuseDev(self.channel.conn_id));
        }
    }
}

impl Drop for FuseForgetReservation<'_> {
    fn drop(&mut self) {
        if self.active {
            let mut st = self.channel.inner.lock();
            st.reserved_forgets = st.reserved_forgets.saturating_sub(1);
        }
    }
}

/// Owned, pre-allocated final `FUSE_FORGET` node attached to every live
/// non-root `FuseInode` (and pre-allocated before `FUSE_CREATE`) so dropping
/// any number of inodes behind outstanding `FUSE_RELEASE` barriers never loses
/// a `FUSE_FORGET` and never allocates on `Drop`.
pub struct FuseFinalForgetNode {
    channel: Weak<FuseChannel>,
    node: Option<Box<PendingForgetNode>>,
}

impl FuseFinalForgetNode {
    /// Consume this pre-allocated node and enqueue a guaranteed `FUSE_FORGET`.
    pub fn commit_forget(mut self, nodeid: u64, nlookup: u64) {
        let Some(node) = self.node.take() else {
            return;
        };
        if nodeid == FUSE_ROOT_ID || nlookup == 0 {
            drop(node);
            return;
        }
        let Some(ch) = self.channel.upgrade() else {
            drop(node);
            return;
        };
        let (should_notify, discarded) = {
            let mut st = ch.inner.lock();
            if st.aborted || !st.mounted {
                (false, Some(node))
            } else {
                st.push_owned_forget_coalesced(node, nodeid, nlookup, false)
            }
        };
        drop(discarded);
        if should_notify {
            wait_key::notify_wait_key(WaitKey::FuseDev(ch.conn_id));
        }
    }

    #[inline]
    fn into_node(mut self) -> Option<Box<PendingForgetNode>> {
        self.node.take()
    }
}

/// RAII pre-allocated release node guaranteeing zero-allocation delivery of one
/// `FUSE_RELEASE` or `FUSE_RELEASEDIR` when an open FUSE file or directory
/// handle closes (or when an interrupted `FUSE_OPEN`/`FUSE_OPENDIR`/`FUSE_CREATE`
/// completes late), without imposing a fixed mount-wide handle cap.
pub struct FuseReleaseReservation {
    channel: Weak<FuseChannel>,
    node: Option<Box<PendingReleaseNode>>,
}

impl FuseReleaseReservation {
    /// Return the unique non-zero per-open-description ID bound to this
    /// release node (used to serialize active operations on this exact open
    /// description ahead of its `FUSE_RELEASE` / `FUSE_RELEASEDIR`).
    #[inline]
    pub fn open_id(&self) -> u64 {
        self.node.as_deref().map(|n| n.open_id).unwrap_or(0)
    }

    /// Consume this pre-allocated node and enqueue a guaranteed `FUSE_RELEASE` /
    /// `FUSE_RELEASEDIR` prioritized ahead of any `FUSE_FORGET` for the node.
    pub fn commit_release(self, opcode: u32, nodeid: u64, fh: u64, flags: u32) {
        self.commit_release_with_creds(opcode, nodeid, fh, flags, 0, 0, 0);
    }

    /// Same as [`commit_release`], preserving caller `(uid, gid, pid)` in the
    /// FUSE request header (used by `FUSE_CREATE` temporary handle cleanup).
    #[allow(clippy::too_many_arguments)]
    pub fn commit_release_with_creds(
        mut self,
        opcode: u32,
        nodeid: u64,
        fh: u64,
        flags: u32,
        uid: u32,
        gid: u32,
        pid: u32,
    ) {
        let Some(mut node) = self.node.take() else {
            return;
        };
        let Some(ch) = self.channel.upgrade() else {
            drop(node);
            return;
        };
        let (should_notify, discarded) = {
            let mut st = ch.inner.lock();
            if st.aborted || !st.mounted {
                (false, Some(node))
            } else {
                node.opcode = opcode;
                node.nodeid = nodeid;
                node.fh = fh;
                node.flags = flags;
                node.uid = uid;
                node.gid = gid;
                node.pid = pid;
                node.unique = 0;
                (st.enqueue_release_node(node, false), None)
            }
        };
        drop(discarded);
        if should_notify {
            wait_key::notify_wait_key(WaitKey::FuseDev(ch.conn_id));
        }
    }

    #[inline]
    fn into_node(mut self) -> Option<Box<PendingReleaseNode>> {
        self.node.take()
    }
}

/// Core shared FUSE channel connecting one `/dev/fuse` open file description
/// (and any `FUSE_DEV_IOC_CLONE` clones) to one mounted `FuseFs`.
pub struct FuseChannel {
    conn_id: u64,
    next_unique: AtomicU64,
    next_open_id: AtomicU64,
    inner: Mutex<FuseChannelInner>,
    _heap_charge: HeapCharge,
}

static NEXT_FUSE_CONN_ID: AtomicU64 = AtomicU64::new(1);
static FUSE_CHANNELS: Mutex<FallibleOrderedMap<u64, Weak<FuseChannel>>> =
    Mutex::new(FallibleOrderedMap::new());

fn allocate_conn_id() -> Result<u64, SyscallError> {
    NEXT_FUSE_CONN_ID
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_add(1))
        .map_err(|_| SyscallError::ENOMEM)
}

#[inline]
fn reply_wait_key(conn_id: u64, unique: u64) -> WaitKey {
    let mixed = conn_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ unique;
    WaitKey::FuseReply(mixed)
}

#[inline]
fn caller_has_deliverable_signal() -> bool {
    crate::process::current_pid().is_some_and(crate::signal::has_deliverable_signal)
}

fn serialize_in_header(
    total_len: u32,
    opcode: u32,
    unique: u64,
    nodeid: u64,
    uid: u32,
    gid: u32,
    pid: u32,
) -> [u8; FUSE_IN_HEADER_LEN] {
    let mut hdr = [0u8; FUSE_IN_HEADER_LEN];
    hdr[0..4].copy_from_slice(&total_len.to_le_bytes());
    hdr[4..8].copy_from_slice(&opcode.to_le_bytes());
    hdr[8..16].copy_from_slice(&unique.to_le_bytes());
    hdr[16..24].copy_from_slice(&nodeid.to_le_bytes());
    hdr[24..28].copy_from_slice(&uid.to_le_bytes());
    hdr[28..32].copy_from_slice(&gid.to_le_bytes());
    hdr[32..36].copy_from_slice(&pid.to_le_bytes());
    hdr
}

impl FuseChannel {
    fn try_new() -> Result<Arc<Self>, SyscallError> {
        let conn_id = allocate_conn_id()?;
        let arc_bytes = arc_charge_bytes::<Self>().map_err(|_| SyscallError::ENOMEM)?;
        let min_forgets_bytes = vec_charge_bytes::<PendingForget>(MAX_FORGET_QUEUE_CAPACITY)
            .map_err(|_| SyscallError::ENOMEM)?;
        let initial_charge = arc_bytes
            .checked_add(min_forgets_bytes)
            .ok_or(SyscallError::ENOMEM)?;
        let mut reservation = try_reserve_heap(HeapClass::Device, initial_charge)
            .map_err(|_| SyscallError::ENOMEM)?;
        let mut forgets = VecDeque::new();
        forgets
            .try_reserve_exact(MAX_FORGET_QUEUE_CAPACITY)
            .map_err(|_| SyscallError::ENOMEM)?;
        let actual_forgets_bytes = vec_charge_bytes::<PendingForget>(forgets.capacity())
            .map_err(|_| SyscallError::ENOMEM)?;
        let actual_charge = arc_bytes
            .checked_add(actual_forgets_bytes)
            .ok_or(SyscallError::ENOMEM)?;
        reservation
            .resize(actual_charge)
            .map_err(|_| SyscallError::ENOMEM)?;
        let heap_charge = reservation.commit().map_err(|_| SyscallError::ENOMEM)?;

        let channel = Arc::try_new(Self {
            conn_id,
            next_unique: AtomicU64::new(1),
            next_open_id: AtomicU64::new(1),
            inner: Mutex::new(FuseChannelInner {
                mounted: false,
                aborted: false,
                dev_open_count: 1,
                init_state: FuseInitState::NotStarted,
                pending_reqs: VecDeque::new(),
                in_flight: FallibleOrderedMap::new(),
                async_in_flight: FallibleOrderedMap::new(),
                ready_releases: PendingReleaseQueue::new(),
                blocked_releases: PendingReleaseQueue::new(),
                in_flight_releases: None,
                ready_owned_forgets: PendingForgetQueue::new(),
                blocked_owned_forgets: PendingForgetQueue::new(),
                forgets,
                ready_legacy_forgets: 0,
                queued_unreserved_forgets: 0,
                in_flight_unreserved_forgets: 0,
                queued_reserved_forgets: 0,
                in_flight_reserved_forgets: 0,
                reserved_forgets: 0,
            }),
            _heap_charge: heap_charge,
        })
        .map_err(|_| SyscallError::ENOMEM)?;

        FUSE_CHANNELS
            .lock()
            .try_insert(conn_id, Arc::downgrade(&channel))
            .map_err(|_| SyscallError::ENOMEM)?;
        Ok(channel)
    }

    #[inline]
    pub fn conn_id(&self) -> u64 {
        self.conn_id
    }

    /// True once the `/dev/fuse` daemon endpoint has closed or the mount was aborted.
    pub fn is_aborted(&self) -> bool {
        self.inner.lock().aborted
    }

    fn alloc_unique(&self) -> Result<u64, SyscallError> {
        self.next_unique
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_add(1))
            .map_err(|_| SyscallError::ENOMEM)
    }

    /// Mark this channel mounted by a `FuseFs` and enqueue the asynchronous
    /// `FUSE_INIT` request without blocking `mount(2)`.
    pub fn bind_mount(&self) -> Result<(), SyscallError> {
        let unique = self.alloc_unique()?;

        let payload_len = 64usize;
        let total_len = (FUSE_IN_HEADER_LEN + payload_len) as u32;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(total_len as usize)
            .map_err(|_| SyscallError::ENOMEM)?;
        let hdr = serialize_in_header(total_len, FUSE_INIT, unique, 0, 0, 0, 0);
        bytes.extend_from_slice(&hdr);
        let mut init_in = [0u8; 64];
        init_in[0..4].copy_from_slice(&FUSE_KERNEL_VERSION.to_le_bytes());
        init_in[4..8].copy_from_slice(&FUSE_KERNEL_MINOR_VERSION.to_le_bytes());
        init_in[8..12].copy_from_slice(&FUSE_DEFAULT_MAX_READAHEAD.to_le_bytes());
        bytes.extend_from_slice(&init_in);

        let req = Arc::try_new(FusePendingRequest {
            unique,
            opcode: FUSE_INIT,
            nodeid: 0,
            open_id: None,
            has_cancel_release: false,
            bytes: Mutex::new(bytes),
            fire_and_forget: false,
            canceled: AtomicBool::new(false),
            cancel_release: Mutex::new(None),
            outcome: Mutex::new(RequestOutcome::Pending),
        })
        .map_err(|_| SyscallError::ENOMEM)?;

        {
            let mut st = self.inner.lock();
            if st.mounted || st.aborted {
                return Err(SyscallError::EINVAL);
            }
            st.pending_reqs
                .try_reserve(1)
                .map_err(|_| SyscallError::ENOMEM)?;
            st.mounted = true;
            st.init_state = FuseInitState::InFlight(unique);
            st.pending_reqs.push_back(req);
        }
        wait_key::notify_wait_key(WaitKey::FuseDev(self.conn_id));
        Ok(())
    }

    /// Return current negotiated `max_write` (bytes).
    pub fn max_write(&self) -> usize {
        let st = self.inner.lock();
        match st.init_state {
            FuseInitState::Ready(p) => {
                (p.max_write as usize).clamp(4096, FUSE_MAX_PACKET_SIZE - 128)
            }
            _ => FUSE_DEFAULT_MAX_WRITE as usize,
        }
    }

    /// Abort the channel (on `/dev/fuse` close or `umount`), immediately waking
    /// every blocked VFS caller and `/dev/fuse` reader with zero heap allocation.
    pub fn abort(&self) {
        const BATCH: usize = 64;
        let conn_id = self.conn_id;

        loop {
            let mut batch = [0u64; BATCH];
            let mut count = 0usize;
            let mut more = false;

            {
                let mut st = self.inner.lock();
                st.aborted = true;
                if let FuseInitState::InFlight(init_u) = st.init_state {
                    st.init_state = FuseInitState::Failed(-107); // -ENOTCONN
                    batch[count] = init_u;
                    count += 1;
                }
                while count < BATCH {
                    if let Some(req) = st.pending_reqs.pop_front() {
                        *req.outcome.lock() = RequestOutcome::Aborted;
                        batch[count] = req.unique;
                        count += 1;
                    } else {
                        let next_key = st.in_flight.iter().next().map(|(&k, _)| k);
                        if let Some(k) = next_key {
                            if let Some(req) = st.in_flight.remove(&k) {
                                *req.outcome.lock() = RequestOutcome::Aborted;
                                batch[count] = req.unique;
                                count += 1;
                            }
                        } else {
                            break;
                        }
                    }
                }
                if !st.pending_reqs.is_empty() || !st.in_flight.is_empty() {
                    more = true;
                } else {
                    st.async_in_flight.clear();
                    st.ready_releases.clear_iterative();
                    st.blocked_releases.clear_iterative();
                    drain_release_chain(st.in_flight_releases.take());
                    st.ready_owned_forgets.clear_iterative();
                    st.blocked_owned_forgets.clear_iterative();
                    st.forgets.clear();
                    st.ready_legacy_forgets = 0;
                    st.queued_unreserved_forgets = 0;
                    st.queued_reserved_forgets = 0;
                }
            }

            for &u in &batch[..count] {
                wait_key::notify_wait_key(reply_wait_key(conn_id, u));
            }
            if !more {
                break;
            }
        }

        wait_key::notify_wait_key(WaitKey::FuseDev(conn_id));
    }

    /// Reserve capacity for one compensating `FUSE_FORGET` before asking the
    /// daemon to grant a new lookup reference.
    pub fn reserve_forget_slot(&self) -> Result<FuseForgetReservation<'_>, SyscallError> {
        let mut st = self.inner.lock();
        if st.aborted || !st.mounted {
            return Err(SyscallError::ENOTCONN);
        }
        if st.reserved_forget_slots() >= MAX_RESERVED_FORGETS {
            return Err(SyscallError::EAGAIN);
        }
        st.reserved_forgets += 1;
        Ok(FuseForgetReservation {
            channel: self,
            active: true,
        })
    }

    /// Pre-allocate a heap-admitted release node for one `FUSE_RELEASE` or
    /// `FUSE_RELEASEDIR` before issuing `FUSE_OPEN` / `FUSE_OPENDIR`.
    pub fn reserve_release_slot(
        self: &Arc<Self>,
    ) -> Result<FuseReleaseReservation, SyscallError> {
        {
            let st = self.inner.lock();
            if st.aborted || !st.mounted {
                return Err(SyscallError::ENOTCONN);
            }
        }
        let bytes = allocation_charge_bytes(
            core::mem::size_of::<PendingReleaseNode>(),
            core::mem::align_of::<PendingReleaseNode>(),
        )
        .map_err(|_| SyscallError::ENOMEM)?;
        let charge = try_reserve_heap(HeapClass::Device, bytes)
            .map_err(|_| SyscallError::ENOMEM)?
            .commit()
            .map_err(|_| SyscallError::ENOMEM)?;
        let open_id = self
            .next_open_id
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_add(1))
            .map_err(|_| SyscallError::ENOMEM)?;
        let node = Box::try_new(PendingReleaseNode {
            opcode: 0,
            nodeid: 0,
            fh: 0,
            flags: 0,
            uid: 0,
            gid: 0,
            pid: 0,
            open_id,
            unique: 0,
            next: None,
            _heap_charge: charge,
        })
        .map_err(|_| SyscallError::ENOMEM)?;
        Ok(FuseReleaseReservation {
            channel: Arc::downgrade(self),
            node: Some(node),
        })
    }

    /// Pre-allocate a heap-admitted final `FUSE_FORGET` node so a live
    /// `FuseInode` (or interrupted `FUSE_CREATE`) is guaranteed zero-allocation
    /// forget delivery regardless of how many nodes await `FUSE_RELEASE` replies.
    pub fn reserve_forget_node(self: &Arc<Self>) -> Result<FuseFinalForgetNode, SyscallError> {
        {
            let st = self.inner.lock();
            if st.aborted || !st.mounted {
                return Err(SyscallError::ENOTCONN);
            }
        }
        let bytes = allocation_charge_bytes(
            core::mem::size_of::<PendingForgetNode>(),
            core::mem::align_of::<PendingForgetNode>(),
        )
        .map_err(|_| SyscallError::ENOMEM)?;
        let charge = try_reserve_heap(HeapClass::Device, bytes)
            .map_err(|_| SyscallError::ENOMEM)?
            .commit()
            .map_err(|_| SyscallError::ENOMEM)?;
        let node = Box::try_new(PendingForgetNode {
            nodeid: 0,
            nlookup: 0,
            next: None,
            _heap_charge: charge,
        })
        .map_err(|_| SyscallError::ENOMEM)?;
        Ok(FuseFinalForgetNode {
            channel: Arc::downgrade(self),
            node: Some(node),
        })
    }

    /// Queue an asynchronous `FUSE_FORGET` notification (no reply expected).
    pub fn queue_forget(&self, nodeid: u64, nlookup: u64) {
        if nodeid == FUSE_ROOT_ID || nlookup == 0 {
            return;
        }
        let should_notify = {
            let mut st = self.inner.lock();
            if st.aborted || !st.mounted {
                false
            } else {
                st.push_forget_coalesced(nodeid, nlookup, false, false)
                    && !st.has_pending_release_for_node(nodeid)
            }
        };
        if should_notify {
            wait_key::notify_wait_key(WaitKey::FuseDev(self.conn_id));
        }
    }

    /// Enqueue a fire-and-forget FUSE request (such as `FUSE_RELEASE`,
    /// `FUSE_RELEASEDIR`, or `FUSE_DESTROY`) whose reply will be silently
    /// accepted when the daemon writes it, without blocking the caller.
    pub fn enqueue_async(
        &self,
        opcode: u32,
        nodeid: u64,
        uid: u32,
        gid: u32,
        pid: u32,
        payload: &[u8],
    ) {
        let total_len = match FUSE_IN_HEADER_LEN.checked_add(payload.len()) {
            Some(l) if l <= FUSE_MAX_PACKET_SIZE => l as u32,
            _ => return,
        };
        let Ok(unique) = self.alloc_unique() else {
            return;
        };
        let mut bytes = Vec::new();
        if bytes.try_reserve_exact(total_len as usize).is_err() {
            return;
        }
        let hdr = serialize_in_header(total_len, opcode, unique, nodeid, uid, gid, pid);
        bytes.extend_from_slice(&hdr);
        bytes.extend_from_slice(payload);

        let Ok(req) = Arc::try_new(FusePendingRequest {
            unique,
            opcode,
            nodeid,
            open_id: None,
            has_cancel_release: false,
            bytes: Mutex::new(bytes),
            fire_and_forget: true,
            canceled: AtomicBool::new(false),
            cancel_release: Mutex::new(None),
            outcome: Mutex::new(RequestOutcome::Pending),
        }) else {
            return;
        };

        let notify = {
            let mut st = self.inner.lock();
            if st.aborted || !st.mounted || st.pending_reqs.len() >= MAX_PENDING_REQUESTS {
                false
            } else if st.pending_reqs.try_reserve(1).is_ok() {
                if matches!(opcode, FUSE_RELEASE | FUSE_RELEASEDIR) {
                    st.block_forgets_for_node(nodeid);
                }
                st.pending_reqs.push_back(req);
                true
            } else {
                false
            }
        };
        if notify {
            wait_key::notify_wait_key(WaitKey::FuseDev(self.conn_id));
        }
    }

    /// Wait until the initial `FUSE_INIT` handshake completes (or aborts/interrupts).
    fn wait_for_init(&self) -> Result<(), i32> {
        loop {
            let init_unique = {
                let st = self.inner.lock();
                if st.aborted {
                    return Err(-107); // -ENOTCONN
                }
                match st.init_state {
                    FuseInitState::Ready(_) => return Ok(()),
                    FuseInitState::Failed(e) => return Err(e),
                    FuseInitState::NotStarted => return Err(-107),
                    FuseInitState::InFlight(u) => u,
                }
            };

            if caller_has_deliverable_signal() {
                return Err(-4); // -EINTR
            }

            let key = reply_wait_key(self.conn_id, init_unique);
            if let Some(wait_guard) = PollWaitGuard::try_acquire(&[key]) {
                wait_guard.prepare_scan();
                {
                    let st = self.inner.lock();
                    if st.aborted || !matches!(st.init_state, FuseInitState::InFlight(_)) {
                        continue;
                    }
                }
                if caller_has_deliverable_signal() {
                    return Err(-4);
                }
                let outcome = wait_guard.wait_with_timeout(None);
                if matches!(outcome, net::WaitOutcome::Interrupted) {
                    return Err(-4);
                }
            } else {
                crate::scheduler_hook::force_reschedule();
            }
        }
    }

    /// Send a synchronous FUSE request to the userspace daemon and block until
    /// its reply arrives, returning either the reply payload bytes (after the
    /// 16-byte `fuse_out_header`) or a negative Linux errno.
    pub fn call(
        &self,
        opcode: u32,
        nodeid: u64,
        uid: u32,
        gid: u32,
        pid: u32,
        payload: &[u8],
    ) -> Result<Vec<u8>, i32> {
        self.call_inner(opcode, nodeid, uid, gid, pid, payload, None, None)
            .map(|(reply, _)| reply)
    }

    /// Send a synchronous FUSE request associated with a specific open file
    /// description (`open_id`) so its `FUSE_RELEASE` / `FUSE_RELEASEDIR` waits
    /// if this operation is interrupted in flight, without blocking independent
    /// opens that happen to share the same `fh` (e.g., `fh = 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn call_for_open(
        &self,
        opcode: u32,
        nodeid: u64,
        uid: u32,
        gid: u32,
        pid: u32,
        payload: &[u8],
        open_id: u64,
    ) -> Result<Vec<u8>, i32> {
        self.call_inner(
            opcode,
            nodeid,
            uid,
            gid,
            pid,
            payload,
            (open_id != 0).then_some(open_id),
            None,
        )
        .map(|(reply, _)| reply)
    }

    /// Send a synchronous `FUSE_OPEN` or `FUSE_OPENDIR` request carrying a
    /// pre-allocated [`FuseReleaseReservation`]. If a signal interrupts the
    /// wait after the daemon has read the request, any subsequent successful
    /// daemon reply automatically extracts `fh` and enqueues the matching
    /// `FUSE_RELEASE` / `FUSE_RELEASEDIR` without leaking a daemon handle.
    #[allow(clippy::too_many_arguments)]
    pub fn call_open(
        &self,
        opcode: u32,
        nodeid: u64,
        uid: u32,
        gid: u32,
        pid: u32,
        payload: &[u8],
        release_opcode: u32,
        release_flags: u32,
        release_res: FuseReleaseReservation,
    ) -> Result<(Vec<u8>, FuseReleaseReservation), i32> {
        let spec = CancelReleaseSpec {
            release_opcode,
            nodeid: Some(nodeid),
            fh_offset: 0,
            flags: release_flags,
            uid: 0,
            gid: 0,
            pid: 0,
            reservation: release_res,
            forget_node: None,
        };
        let (reply, returned_spec) =
            self.call_inner(opcode, nodeid, uid, gid, pid, payload, None, Some(spec))?;
        let res = returned_spec.ok_or(-12)?.reservation;
        Ok((reply, res))
    }

    /// Send a synchronous `FUSE_CREATE` request carrying both a pre-allocated
    /// [`FuseReleaseReservation`] and a pre-allocated [`FuseFinalForgetNode`].
    /// If interrupted after daemon pickup, a late successful daemon reply
    /// automatically queues `FUSE_RELEASE` (preserving caller `(uid, gid, pid)`
    /// and extracting `fh` at `fh_offset`) followed by `FUSE_FORGET(created_nodeid, 1)`
    /// behind the release barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn call_create(
        &self,
        parent_nodeid: u64,
        uid: u32,
        gid: u32,
        pid: u32,
        payload: &[u8],
        fh_offset: usize,
        release_res: FuseReleaseReservation,
        forget_node: FuseFinalForgetNode,
    ) -> Result<(Vec<u8>, FuseReleaseReservation, FuseFinalForgetNode), i32> {
        let spec = CancelReleaseSpec {
            release_opcode: FUSE_RELEASE,
            nodeid: None,
            fh_offset,
            flags: 0,
            uid,
            gid,
            pid,
            reservation: release_res,
            forget_node: Some(forget_node),
        };
        let (reply, returned_spec) = self.call_inner(
            FUSE_CREATE,
            parent_nodeid,
            uid,
            gid,
            pid,
            payload,
            None,
            Some(spec),
        )?;
        let spec = returned_spec.ok_or(-12)?;
        let forget = spec.forget_node.ok_or(-12)?;
        Ok((reply, spec.reservation, forget))
    }

    #[allow(clippy::too_many_arguments)]
    fn call_inner(
        &self,
        opcode: u32,
        nodeid: u64,
        uid: u32,
        gid: u32,
        pid: u32,
        payload: &[u8],
        open_id: Option<u64>,
        cancel_release: Option<CancelReleaseSpec>,
    ) -> Result<(Vec<u8>, Option<CancelReleaseSpec>), i32> {
        if opcode != FUSE_INIT {
            self.wait_for_init()?;
        }

        let total_len = FUSE_IN_HEADER_LEN
            .checked_add(payload.len())
            .filter(|&l| l <= FUSE_MAX_PACKET_SIZE)
            .ok_or(-22)?; // -EINVAL
        let unique = self.alloc_unique().map_err(|_| -12)?; // -ENOMEM

        let mut bytes = Vec::new();
        bytes.try_reserve_exact(total_len).map_err(|_| -12)?;
        let hdr = serialize_in_header(total_len as u32, opcode, unique, nodeid, uid, gid, pid);
        bytes.extend_from_slice(&hdr);
        bytes.extend_from_slice(payload);

        let has_cancel_release = cancel_release.is_some();
        let req = Arc::try_new(FusePendingRequest {
            unique,
            opcode,
            nodeid,
            open_id,
            has_cancel_release,
            bytes: Mutex::new(bytes),
            fire_and_forget: false,
            canceled: AtomicBool::new(false),
            cancel_release: Mutex::new(cancel_release),
            outcome: Mutex::new(RequestOutcome::Pending),
        })
        .map_err(|_| -12)?;

        {
            let mut st = self.inner.lock();
            if st.aborted || !st.mounted {
                return Err(-107); // -ENOTCONN
            }
            if st.pending_reqs.len() >= MAX_PENDING_REQUESTS {
                return Err(-11); // -EAGAIN
            }
            st.pending_reqs.try_reserve(1).map_err(|_| -12)?;
            st.pending_reqs.push_back(req.clone());
        }

        wait_key::notify_wait_key(WaitKey::FuseDev(self.conn_id));

        let reply_key = reply_wait_key(self.conn_id, unique);
        let cancel_and_reap_late_open = |req: &Arc<FusePendingRequest>| {
            self.cancel_request(unique);
            // If `write_reply` completed this open/create right before `cancel_request`
            // acquired `self.inner`, release the granted handle (and forget any
            // newly created node for FUSE_CREATE) immediately.
            if let RequestOutcome::Completed(Ok(reply)) =
                core::mem::replace(&mut *req.outcome.lock(), RequestOutcome::Pending)
            {
                if let Some(spec) = req.cancel_release.lock().take() {
                    if let Some((target_nodeid, fh)) = spec.extract_nodeid_and_fh(&reply) {
                        spec.reservation.commit_release_with_creds(
                            spec.release_opcode,
                            target_nodeid,
                            fh,
                            spec.flags,
                            spec.uid,
                            spec.gid,
                            spec.pid,
                        );
                        if let Some(forget_node) = spec.forget_node {
                            forget_node.commit_forget(target_nodeid, 1);
                        }
                    }
                }
            }
        };
        loop {
            {
                let mut out = req.outcome.lock();
                match core::mem::replace(&mut *out, RequestOutcome::Pending) {
                    RequestOutcome::Pending => {}
                    RequestOutcome::Completed(Ok(reply)) => {
                        let spec = req.cancel_release.lock().take();
                        return Ok((reply, spec));
                    }
                    RequestOutcome::Completed(Err(e)) => return Err(e),
                    RequestOutcome::Aborted => return Err(-107),
                }
            }

            if caller_has_deliverable_signal() {
                cancel_and_reap_late_open(&req);
                return Err(-4); // -EINTR
            }

            if let Some(wait_guard) = PollWaitGuard::try_acquire(&[reply_key]) {
                wait_guard.prepare_scan();
                {
                    let out = req.outcome.lock();
                    if !matches!(*out, RequestOutcome::Pending) {
                        continue;
                    }
                }
                if caller_has_deliverable_signal() {
                    cancel_and_reap_late_open(&req);
                    return Err(-4);
                }
                let outcome = wait_guard.wait_with_timeout(None);
                if matches!(outcome, net::WaitOutcome::Interrupted) {
                    cancel_and_reap_late_open(&req);
                    return Err(-4);
                }
            } else {
                crate::scheduler_hook::force_reschedule();
            }
        }
    }

    fn cancel_request(&self, unique: u64) {
        let mut dropped_req: Option<Arc<FusePendingRequest>> = None;
        let wake_dev = {
            let mut st = self.inner.lock();
            if let Some(pos) = st.pending_reqs.iter().position(|r| r.unique == unique) {
                let removed = st.pending_reqs.remove(pos).unwrap();
                let mut wake = false;
                if let Some(oid) = removed.open_id {
                    wake |= st.maybe_unblock_releases_for_open(oid);
                }
                if matches!(removed.opcode, FUSE_RELEASE | FUSE_RELEASEDIR) {
                    wake |= st.maybe_unblock_forgets_for_node(removed.nodeid);
                }
                dropped_req = Some(removed);
                wake
            } else if let Some(req) = st.in_flight.get(&unique) {
                let is_open = req.has_cancel_release;
                let nodeid = req.nodeid;
                let has_open_id = req.open_id.is_some();
                if is_open || has_open_id || nodeid != 0 {
                    // Keep canceled in-flight OPEN/OPENDIR/CREATE, open-bound
                    // ops, and ANY node-targeted request (including `no_open`
                    // READ/WRITE/READDIR/FSYNC) inside `in_flight` with zero
                    // allocation until the daemon replies, holding a node-level
                    // FORGET barrier so final FORGET never overtakes in-flight I/O.
                    req.canceled.store(true, Ordering::Release);
                    if nodeid != 0 {
                        st.block_forgets_for_node(nodeid);
                    }
                    false
                } else {
                    dropped_req = st.in_flight.remove(&unique);
                    if dropped_req.is_some() && st.async_in_flight.len() < MAX_ASYNC_IN_FLIGHT {
                        let _ = st.async_in_flight.try_insert(unique, (None, None));
                    }
                    false
                }
            } else {
                false
            }
        };
        drop(dropped_req);
        if wake_dev {
            wait_key::notify_wait_key(WaitKey::FuseDev(self.conn_id));
        }
    }

    /// Poll readiness snapshot for `/dev/fuse`.
    pub fn poll_status(&self) -> PollStatus {
        let st = self.inner.lock();
        if st.aborted {
            return PollStatus {
                readable: true,
                writable: true,
                hup: false,
                err: true,
                rdhup: false,
            };
        }
        PollStatus {
            readable: st.has_deliverable_release()
                || !st.pending_reqs.is_empty()
                || st.has_deliverable_forget(),
            writable: true,
            hup: false,
            err: false,
            rdhup: false,
        }
    }

    /// Transactional, concurrency-safe read of the next FUSE request from `/dev/fuse`.
    ///
    /// Atomically claims the front item under `self.inner.lock()` before copying
    /// out to userspace so concurrent readers (`dup` / `FUSE_DEV_IOC_CLONE`) can
    /// never deliver the same request or forget twice; on `commit` error (`EFAULT`),
    /// restores the claimed item to the front of its queue.
    pub fn read_request_with_commit(
        &self,
        dst: &mut [u8],
        nonblock: bool,
        commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        let dev_key = WaitKey::FuseDev(self.conn_id);

        loop {
            #[derive(Clone, Copy)]
            struct ReleaseFrame {
                opcode: u32,
                nodeid: u64,
                fh: u64,
                flags: u32,
                uid: u32,
                gid: u32,
                pid: u32,
                unique: u64,
            }

            enum ClaimedItem {
                Release(ReleaseFrame),
                OwnedForget(Box<PendingForgetNode>),
                Forget(PendingForget),
                Request {
                    req: Arc<FusePendingRequest>,
                    bytes: Vec<u8>,
                },
                BufferTooSmall,
                NoMem,
                Empty,
                Aborted,
            }

            let claimed = {
                let mut st = self.inner.lock();
                if st.aborted {
                    ClaimedItem::Aborted
                } else if !st.ready_releases.is_empty() {
                    let needed = FUSE_IN_HEADER_LEN + 24;
                    if dst.len() < needed {
                        ClaimedItem::BufferTooSmall
                    } else if let Ok(unique) = self.alloc_unique() {
                        let mut node = st.ready_releases.pop_front().unwrap();
                        let frame = ReleaseFrame {
                            opcode: node.opcode,
                            nodeid: node.nodeid,
                            fh: node.fh,
                            flags: node.flags,
                            uid: node.uid,
                            gid: node.gid,
                            pid: node.pid,
                            unique,
                        };
                        // Track this release node in `in_flight_releases` until
                        // the daemon writes its completion reply in `write_reply`,
                        // holding back any `FUSE_FORGET` for `node.nodeid` until
                        // the daemon finishes processing `RELEASE`/`RELEASEDIR`.
                        node.unique = unique;
                        node.next = st.in_flight_releases.take();
                        st.in_flight_releases = Some(node);
                        ClaimedItem::Release(frame)
                    } else {
                        ClaimedItem::NoMem
                    }
                } else if !st.ready_owned_forgets.is_empty() {
                    let needed = FUSE_IN_HEADER_LEN + 8;
                    if dst.len() < needed {
                        ClaimedItem::BufferTooSmall
                    } else {
                        let node = st.ready_owned_forgets.pop_front().unwrap();
                        ClaimedItem::OwnedForget(node)
                    }
                } else if let Some(pos) = st.next_deliverable_forget_pos() {
                    let needed = FUSE_IN_HEADER_LEN + 8;
                    if dst.len() < needed {
                        ClaimedItem::BufferTooSmall
                    } else {
                        let forget = st.forgets.remove(pos).unwrap();
                        st.ready_legacy_forgets = st.ready_legacy_forgets.saturating_sub(1);
                        if forget.reserved {
                            st.queued_reserved_forgets =
                                st.queued_reserved_forgets.saturating_sub(1);
                            st.in_flight_reserved_forgets =
                                st.in_flight_reserved_forgets.saturating_add(1);
                        } else {
                            st.queued_unreserved_forgets =
                                st.queued_unreserved_forgets.saturating_sub(1);
                            st.in_flight_unreserved_forgets =
                                st.in_flight_unreserved_forgets.saturating_add(1);
                        }
                        ClaimedItem::Forget(forget)
                    }
                } else if let Some(front_req) = st.pending_reqs.front() {
                    let needed = front_req.bytes.lock().len();
                    if dst.len() < needed {
                        ClaimedItem::BufferTooSmall
                    } else {
                        let req = st.pending_reqs.pop_front().unwrap();
                        let is_async_release = req.fire_and_forget
                            && matches!(req.opcode, FUSE_RELEASE | FUSE_RELEASEDIR);
                        let track_res = if req.fire_and_forget {
                            let rel_nid = is_async_release.then_some(req.nodeid);
                            if st.async_in_flight.len() < MAX_ASYNC_IN_FLIGHT {
                                st.async_in_flight
                                    .try_insert(req.unique, (req.open_id, rel_nid))
                                    .map(|_| ())
                            } else {
                                if let Some(nid) = rel_nid {
                                    let _ = st.maybe_unblock_forgets_for_node(nid);
                                }
                                Ok(())
                            }
                        } else {
                            st.in_flight.try_insert(req.unique, req.clone()).map(|_| ())
                        };
                        match track_res {
                            Ok(()) => {
                                let bytes = core::mem::take(&mut *req.bytes.lock());
                                ClaimedItem::Request { req, bytes }
                            }
                            Err(_) => {
                                st.pending_reqs.push_front(req);
                                ClaimedItem::NoMem
                            }
                        }
                    }
                } else {
                    ClaimedItem::Empty
                }
            };

            match claimed {
                ClaimedItem::Aborted => return Err(SyscallError::ENODEV),
                ClaimedItem::BufferTooSmall => return Err(SyscallError::EINVAL),
                ClaimedItem::NoMem => return Err(SyscallError::ENOMEM),
                ClaimedItem::Release(rel) => {
                    let total_len = FUSE_IN_HEADER_LEN + 24;
                    let hdr = serialize_in_header(
                        total_len as u32,
                        rel.opcode,
                        rel.unique,
                        rel.nodeid,
                        rel.uid,
                        rel.gid,
                        rel.pid,
                    );
                    let mut payload = [0u8; 24];
                    payload[0..8].copy_from_slice(&rel.fh.to_le_bytes());
                    payload[8..12].copy_from_slice(&rel.flags.to_le_bytes());
                    dst[..FUSE_IN_HEADER_LEN].copy_from_slice(&hdr);
                    dst[FUSE_IN_HEADER_LEN..total_len].copy_from_slice(&payload);

                    if let Err(err) = commit(&dst[..total_len]) {
                        let (notify, discarded) = {
                            let mut st = self.inner.lock();
                            if let Some(mut node) = release_chain_remove_by_unique(
                                &mut st.in_flight_releases,
                                rel.unique,
                            ) {
                                if !st.aborted {
                                    node.unique = 0;
                                    (st.enqueue_release_node(node, true), None)
                                } else {
                                    (false, Some(node))
                                }
                            } else {
                                (false, None)
                            }
                        };
                        drop(discarded);
                        if notify {
                            wait_key::notify_wait_key(dev_key);
                        }
                        return Err(err);
                    }
                    return Ok(total_len);
                }
                ClaimedItem::OwnedForget(node) => {
                    let total_len = FUSE_IN_HEADER_LEN + 8;
                    let unique = match self.alloc_unique() {
                        Ok(u) => u,
                        Err(e) => {
                            let discarded = {
                                let mut st = self.inner.lock();
                                if !st.aborted {
                                    let nodeid = node.nodeid;
                                    let nlookup = node.nlookup;
                                    st.push_owned_forget_coalesced(node, nodeid, nlookup, true).1
                                } else {
                                    Some(node)
                                }
                            };
                            drop(discarded);
                            return Err(e);
                        }
                    };
                    let hdr = serialize_in_header(
                        total_len as u32,
                        FUSE_FORGET,
                        unique,
                        node.nodeid,
                        0,
                        0,
                        0,
                    );
                    dst[..FUSE_IN_HEADER_LEN].copy_from_slice(&hdr);
                    dst[FUSE_IN_HEADER_LEN..total_len]
                        .copy_from_slice(&node.nlookup.to_le_bytes());

                    if let Err(err) = commit(&dst[..total_len]) {
                        let (notify, discarded) = {
                            let mut st = self.inner.lock();
                            if !st.aborted {
                                let nodeid = node.nodeid;
                                let nlookup = node.nlookup;
                                st.push_owned_forget_coalesced(node, nodeid, nlookup, true)
                            } else {
                                (false, Some(node))
                            }
                        };
                        drop(discarded);
                        if notify {
                            wait_key::notify_wait_key(dev_key);
                        }
                        return Err(err);
                    }
                    drop(node);
                    return Ok(total_len);
                }
                ClaimedItem::Forget(forget) => {
                    let total_len = FUSE_IN_HEADER_LEN + 8;
                    let unique = match self.alloc_unique() {
                        Ok(u) => u,
                        Err(e) => {
                            let mut st = self.inner.lock();
                            if forget.reserved {
                                st.in_flight_reserved_forgets =
                                    st.in_flight_reserved_forgets.saturating_sub(1);
                            } else {
                                st.in_flight_unreserved_forgets =
                                    st.in_flight_unreserved_forgets.saturating_sub(1);
                            }
                            if !st.aborted {
                                let _ = st.push_forget_coalesced(
                                    forget.nodeid,
                                    forget.nlookup,
                                    true,
                                    forget.reserved,
                                );
                            }
                            return Err(e);
                        }
                    };
                    let hdr = serialize_in_header(
                        total_len as u32,
                        FUSE_FORGET,
                        unique,
                        forget.nodeid,
                        0,
                        0,
                        0,
                    );
                    dst[..FUSE_IN_HEADER_LEN].copy_from_slice(&hdr);
                    dst[FUSE_IN_HEADER_LEN..total_len]
                        .copy_from_slice(&forget.nlookup.to_le_bytes());

                    if let Err(err) = commit(&dst[..total_len]) {
                        let notify = {
                            let mut st = self.inner.lock();
                            if forget.reserved {
                                st.in_flight_reserved_forgets =
                                    st.in_flight_reserved_forgets.saturating_sub(1);
                            } else {
                                st.in_flight_unreserved_forgets =
                                    st.in_flight_unreserved_forgets.saturating_sub(1);
                            }
                            !st.aborted
                                && st.push_forget_coalesced(
                                    forget.nodeid,
                                    forget.nlookup,
                                    true,
                                    forget.reserved,
                                )
                        };
                        if notify {
                            wait_key::notify_wait_key(dev_key);
                        }
                        return Err(err);
                    }
                    {
                        let mut st = self.inner.lock();
                        if forget.reserved {
                            st.in_flight_reserved_forgets =
                                st.in_flight_reserved_forgets.saturating_sub(1);
                        } else {
                            st.in_flight_unreserved_forgets =
                                st.in_flight_unreserved_forgets.saturating_sub(1);
                        }
                    }
                    return Ok(total_len);
                }
                ClaimedItem::Request { req, bytes } => {
                    let len = bytes.len();
                    dst[..len].copy_from_slice(&bytes);
                    if let Err(err) = commit(&dst[..len]) {
                        // Copyout failed: restore request back to pending queue if not aborted/canceled.
                        *req.bytes.lock() = bytes;
                        let (notify_dev, notify_reply_unique) = {
                            let mut st = self.inner.lock();
                            if st.aborted {
                                (false, None)
                            } else if req.fire_and_forget {
                                let removed_async = st.async_in_flight.remove(&req.unique);
                                if st.pending_reqs.try_reserve(1).is_ok() {
                                    st.pending_reqs.push_front(req);
                                    (true, None)
                                } else {
                                    let mut wake_dev = false;
                                    if let Some((oid, rel_nid)) = removed_async {
                                        if let Some(o) = oid {
                                            wake_dev |= st.maybe_unblock_releases_for_open(o);
                                        }
                                        if let Some(nid) = rel_nid {
                                            wake_dev |= st.maybe_unblock_forgets_for_node(nid);
                                        }
                                    }
                                    if matches!(st.init_state, FuseInitState::InFlight(u) if u == req.unique)
                                    {
                                        st.init_state = FuseInitState::Failed(-107);
                                        (wake_dev, Some(req.unique))
                                    } else {
                                        (wake_dev, None)
                                    }
                                }
                            } else if let Some(restored) = st.in_flight.remove(&req.unique) {
                                if restored.canceled.load(Ordering::Acquire) {
                                    // Copyout itself failed (`EFAULT`), so the daemon never
                                    // saw this canceled request; drop without requeueing and
                                    // unblock any RELEASE/FORGET waiting on it.
                                    let mut wake = false;
                                    if let Some(oid) = restored.open_id {
                                        wake |= st.maybe_unblock_releases_for_open(oid);
                                    }
                                    if restored.nodeid != 0 {
                                        wake |= st.maybe_unblock_forgets_for_node(restored.nodeid);
                                    }
                                    (wake, None)
                                } else if st.pending_reqs.try_reserve(1).is_ok() {
                                    st.pending_reqs.push_front(restored);
                                    (true, None)
                                } else {
                                    *restored.outcome.lock() = RequestOutcome::Aborted;
                                    if matches!(st.init_state, FuseInitState::InFlight(u) if u == restored.unique)
                                    {
                                        st.init_state = FuseInitState::Failed(-107);
                                    }
                                    (false, Some(restored.unique))
                                }
                            } else {
                                // Request was canceled concurrently while copyout failed.
                                st.async_in_flight.remove(&req.unique);
                                (false, None)
                            }
                        };
                        if notify_dev {
                            wait_key::notify_wait_key(dev_key);
                        }
                        if let Some(u) = notify_reply_unique {
                            wait_key::notify_wait_key(reply_wait_key(self.conn_id, u));
                        }
                        return Err(err);
                    }
                    return Ok(len);
                }
                ClaimedItem::Empty => {
                    if nonblock {
                        return Err(SyscallError::EAGAIN);
                    }
                    if caller_has_deliverable_signal() {
                        return Err(SyscallError::EINTR);
                    }
                    if let Some(wait_guard) = PollWaitGuard::try_acquire(&[dev_key]) {
                        wait_guard.prepare_scan();
                        {
                            let st = self.inner.lock();
                            if st.aborted
                                || st.has_deliverable_release()
                                || !st.pending_reqs.is_empty()
                                || st.has_deliverable_forget()
                            {
                                continue;
                            }
                        }
                        if caller_has_deliverable_signal() {
                            return Err(SyscallError::EINTR);
                        }
                        let outcome = wait_guard.wait_with_timeout(None);
                        if matches!(outcome, net::WaitOutcome::Interrupted) {
                            return Err(SyscallError::EINTR);
                        }
                    } else {
                        crate::scheduler_hook::force_reschedule();
                    }
                }
            }
        }
    }

    /// Process a FUSE daemon reply written to `/dev/fuse`.
    pub fn write_reply(&self, data: &[u8]) -> Result<usize, SyscallError> {
        if data.len() < FUSE_OUT_HEADER_LEN || data.len() > FUSE_MAX_PACKET_SIZE {
            return Err(SyscallError::EINVAL);
        }

        let len = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
        let error = i32::from_le_bytes(data[4..8].try_into().unwrap());
        let unique = u64::from_le_bytes(data[8..16].try_into().unwrap());

        if len != data.len() || len < FUSE_OUT_HEADER_LEN {
            return Err(SyscallError::EINVAL);
        }
        // Linux FUSE errors are 0 (success) or negative errnos (-1..-4095).
        if error > 0 || error < -4095 {
            return Err(SyscallError::EINVAL);
        }

        let payload_slice = &data[FUSE_OUT_HEADER_LEN..];

        // Pre-allocate reply payload copy BEFORE removing the request from
        // `in_flight` so an OOM cannot orphan a waiting VFS thread.
        let prealloc_copy = if error == 0 && !payload_slice.is_empty() {
            let mut copy = Vec::new();
            copy.try_reserve_exact(payload_slice.len())
                .map_err(|_| SyscallError::ENOMEM)?;
            copy.extend_from_slice(payload_slice);
            Some(copy)
        } else {
            None
        };

        // Atomically look up in-flight request AND update `init_state` (for
        // `FUSE_INIT`) under a single `self.inner.lock()` acquisition so a
        // concurrent `abort()` cannot interleave between lookup and init commit.
        enum ReplyHandled {
            Completed {
                req: Arc<FusePendingRequest>,
                wake_dev: bool,
            },
            ReleaseOrCanceled {
                wake_dev: bool,
            },
        }
        let mut completed_release_node: Option<Box<PendingReleaseNode>> = None;
        let mut completed_forget_node: Option<Box<PendingForgetNode>> = None;
        let mut dropped_canceled_req: Option<Arc<FusePendingRequest>> = None;
        let handled = {
            let mut st = self.inner.lock();
            if st.aborted {
                return Err(SyscallError::ENODEV);
            }
            if let Some(rel_node) =
                release_chain_remove_by_unique(&mut st.in_flight_releases, unique)
            {
                let released_nodeid = rel_node.nodeid;
                completed_release_node = Some(rel_node);
                let wake_dev = st.maybe_unblock_forgets_for_node(released_nodeid);
                ReplyHandled::ReleaseOrCanceled { wake_dev }
            } else if let Some((async_open_id, async_rel_nodeid)) =
                st.async_in_flight.remove(&unique)
            {
                let mut wake_dev = false;
                if let Some(oid) = async_open_id {
                    wake_dev |= st.maybe_unblock_releases_for_open(oid);
                }
                if let Some(nid) = async_rel_nodeid {
                    wake_dev |= st.maybe_unblock_forgets_for_node(nid);
                }
                ReplyHandled::ReleaseOrCanceled { wake_dev }
            } else {
                let Some(req) = st.in_flight.remove(&unique) else {
                    return Err(SyscallError::ENOENT);
                };

                if req.canceled.load(Ordering::Acquire) {
                    let mut wake_dev = false;
                    if let Some(oid) = req.open_id {
                        wake_dev |= st.maybe_unblock_releases_for_open(oid);
                    }
                    let mut queued_release_for_req_node = false;
                    if error == 0 {
                        if let Some(spec) = req.cancel_release.lock().take() {
                            if let Some((target_nodeid, fh)) =
                                spec.extract_nodeid_and_fh(payload_slice)
                            {
                                if let Some(mut node) = spec.reservation.into_node() {
                                    node.opcode = spec.release_opcode;
                                    node.nodeid = target_nodeid;
                                    node.fh = fh;
                                    node.flags = spec.flags;
                                    node.uid = spec.uid;
                                    node.gid = spec.gid;
                                    node.pid = spec.pid;
                                    node.unique = 0;
                                    if target_nodeid == req.nodeid {
                                        queued_release_for_req_node = true;
                                    }
                                    wake_dev |= st.enqueue_release_node(node, false);
                                }
                                if let Some(forget_res) = spec.forget_node {
                                    if target_nodeid != FUSE_ROOT_ID {
                                        if let Some(fnode) = forget_res.into_node() {
                                            let (ready, spare) = st.push_owned_forget_coalesced(
                                                fnode,
                                                target_nodeid,
                                                1,
                                                false,
                                            );
                                            wake_dev |= ready;
                                            completed_forget_node = spare;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if req.nodeid != 0 && !queued_release_for_req_node {
                        wake_dev |= st.maybe_unblock_forgets_for_node(req.nodeid);
                    }
                    dropped_canceled_req = Some(req);
                    ReplyHandled::ReleaseOrCanceled { wake_dev }
                } else if req.opcode == FUSE_INIT {
                    if error != 0 {
                        st.init_state = FuseInitState::Failed(error);
                        *req.outcome.lock() = RequestOutcome::Completed(Err(error));
                    } else if payload_slice.len() < 8 {
                        st.init_state = FuseInitState::Failed(-22);
                        *req.outcome.lock() = RequestOutcome::Completed(Err(-22));
                    } else {
                        let major = u32::from_le_bytes(payload_slice[0..4].try_into().unwrap());
                        let minor = u32::from_le_bytes(payload_slice[4..8].try_into().unwrap());
                        if major != FUSE_KERNEL_VERSION {
                            st.init_state = FuseInitState::Failed(-22);
                            *req.outcome.lock() = RequestOutcome::Completed(Err(-22));
                        } else {
                            let max_readahead = if payload_slice.len() >= 12 {
                                u32::from_le_bytes(payload_slice[8..12].try_into().unwrap())
                                    .min(FUSE_DEFAULT_MAX_READAHEAD)
                            } else {
                                FUSE_DEFAULT_MAX_READAHEAD
                            };
                            let flags = if payload_slice.len() >= 16 {
                                u32::from_le_bytes(payload_slice[12..16].try_into().unwrap())
                            } else {
                                0
                            };
                            let max_write = if payload_slice.len() >= 24 {
                                u32::from_le_bytes(payload_slice[20..24].try_into().unwrap())
                                    .clamp(4096, (FUSE_MAX_PACKET_SIZE - 128) as u32)
                            } else {
                                FUSE_DEFAULT_MAX_WRITE
                            };
                            let params = FuseInitParams {
                                major,
                                minor: minor.min(FUSE_KERNEL_MINOR_VERSION),
                                max_readahead,
                                max_write,
                                flags,
                            };
                            st.init_state = FuseInitState::Ready(params);
                            *req.outcome.lock() = RequestOutcome::Completed(Ok(Vec::new()));
                        }
                    }
                    ReplyHandled::Completed {
                        req,
                        wake_dev: false,
                    }
                } else {
                    let outcome = if error != 0 {
                        RequestOutcome::Completed(Err(error))
                    } else {
                        RequestOutcome::Completed(Ok(prealloc_copy.unwrap_or_default()))
                    };
                    *req.outcome.lock() = outcome;
                    let wake_dev = req
                        .open_id
                        .is_some_and(|oid| st.maybe_unblock_releases_for_open(oid));
                    ReplyHandled::Completed { req, wake_dev }
                }
            }
        };
        drop(completed_release_node);
        drop(completed_forget_node);
        drop(dropped_canceled_req);

        match handled {
            ReplyHandled::Completed {
                req: completed_req,
                wake_dev,
            } => {
                wait_key::notify_wait_key(reply_wait_key(self.conn_id, completed_req.unique));
                if wake_dev {
                    wait_key::notify_wait_key(WaitKey::FuseDev(self.conn_id));
                }
            }
            ReplyHandled::ReleaseOrCanceled { wake_dev } => {
                if wake_dev {
                    wait_key::notify_wait_key(WaitKey::FuseDev(self.conn_id));
                }
            }
        }
        Ok(data.len())
    }
}

impl Drop for FuseChannel {
    fn drop(&mut self) {
        FUSE_CHANNELS.lock().remove(&self.conn_id);
    }
}

struct FuseDevEndpointInner {
    channel: Mutex<Arc<FuseChannel>>,
}

impl Drop for FuseDevEndpointInner {
    fn drop(&mut self) {
        let ch = self.channel.lock().clone();
        let should_abort = {
            let mut st = ch.inner.lock();
            st.dev_open_count = st.dev_open_count.saturating_sub(1);
            st.dev_open_count == 0
        };
        if should_abort {
            ch.abort();
            crate::epoll::detach_watches_for_wait_key(WaitKey::FuseDev(ch.conn_id()));
            wait_key::notify_wait_key(WaitKey::FuseDev(ch.conn_id()));
        }
    }
}

/// Shareable open-file-description handle for `/dev/fuse`.
#[derive(Clone)]
pub struct FuseDevEndpoint {
    inner: Arc<FuseDevEndpointInner>,
}

impl FuseDevEndpoint {
    /// Open a fresh unmounted `/dev/fuse` channel endpoint.
    pub fn open_new() -> Result<Self, SyscallError> {
        let channel = FuseChannel::try_new()?;
        let inner = Arc::try_new(FuseDevEndpointInner {
            channel: Mutex::new(channel),
        })
        .map_err(|_| SyscallError::ENOMEM)?;
        Ok(Self { inner })
    }

    pub fn channel(&self) -> Arc<FuseChannel> {
        self.inner.channel.lock().clone()
    }

    pub fn conn_id(&self) -> u64 {
        self.inner.channel.lock().conn_id()
    }

    /// Clone another open `/dev/fuse` endpoint's channel onto this unmounted endpoint
    /// (`FUSE_DEV_IOC_CLONE`), using address-ordered locking to prevent TOCTOU races
    /// against `bind_mount()`/`abort()` and detaching any epoll watches on the old channel.
    pub fn clone_from(&self, src: &FuseDevEndpoint) -> Result<(), SyscallError> {
        let src_ch = src.channel();
        let mut dst_guard = self.inner.channel.lock();
        if Arc::ptr_eq(&dst_guard, &src_ch) {
            return Err(SyscallError::EINVAL);
        }

        let old_ch = dst_guard.clone();
        let old_ptr = Arc::as_ptr(&old_ch) as usize;
        let src_ptr = Arc::as_ptr(&src_ch) as usize;

        let abort_old = {
            let (mut old_st, mut src_st) = if old_ptr < src_ptr {
                let a = old_ch.inner.lock();
                let b = src_ch.inner.lock();
                (a, b)
            } else {
                let b = src_ch.inner.lock();
                let a = old_ch.inner.lock();
                (a, b)
            };

            if !src_st.mounted || src_st.aborted || old_st.mounted {
                return Err(SyscallError::EINVAL);
            }
            src_st.dev_open_count = src_st
                .dev_open_count
                .checked_add(1)
                .ok_or(SyscallError::ENOMEM)?;
            old_st.dev_open_count = old_st.dev_open_count.saturating_sub(1);
            let should_abort = old_st.dev_open_count == 0;
            *dst_guard = Arc::clone(&src_ch);
            should_abort
        };
        drop(dst_guard);

        if abort_old {
            old_ch.abort();
            crate::epoll::detach_watches_for_wait_key(WaitKey::FuseDev(old_ch.conn_id()));
            wait_key::notify_wait_key(WaitKey::FuseDev(old_ch.conn_id()));
        }
        Ok(())
    }

    pub fn read_with_commit(
        &self,
        dst: &mut [u8],
        nonblock: bool,
        commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        let ch = self.channel();
        ch.read_request_with_commit(dst, nonblock, commit)
    }

    pub fn read(&self, dst: &mut [u8], nonblock: bool) -> Result<usize, SyscallError> {
        let mut nop = |_: &[u8]| Ok(());
        self.read_with_commit(dst, nonblock, &mut nop)
    }

    pub fn write(&self, data: &[u8]) -> Result<usize, SyscallError> {
        let ch = self.channel();
        ch.write_reply(data)
    }

    pub fn poll_status(&self) -> PollStatus {
        self.channel().poll_status()
    }
}

/// Per-open-file-description FUSE file handle state stored in `SharedFileOffsetInner`,
/// ensuring `FUSE_RELEASE` / `FUSE_RELEASEDIR` is sent when the last duplicate fd closes.
pub struct FuseOpenFileState {
    nodeid: u64,
    fh: u64,
    flags: u32,
    is_dir: bool,
    open_id: u64,
    release_reservation: Option<FuseReleaseReservation>,
}

impl FuseOpenFileState {
    /// Construct a `no_open` handle state after a daemon replied `-ENOSYS`
    /// (`NotSupported`) to `FUSE_OPEN`: uses `fh = 0` for direct I/O without
    /// emitting `FUSE_RELEASE` on close (matching Linux FUSE `fc->no_open`).
    pub fn new_no_release(nodeid: u64, fh: u64, flags: u32, is_dir: bool) -> Self {
        Self {
            nodeid,
            fh,
            flags,
            is_dir,
            open_id: 0,
            release_reservation: None,
        }
    }

    pub fn new_with_reservation(
        _channel: Weak<FuseChannel>,
        nodeid: u64,
        fh: u64,
        flags: u32,
        is_dir: bool,
        release_reservation: FuseReleaseReservation,
    ) -> Self {
        let open_id = release_reservation.open_id();
        Self {
            nodeid,
            fh,
            flags,
            is_dir,
            open_id,
            release_reservation: Some(release_reservation),
        }
    }

    #[inline]
    pub fn fh(&self) -> u64 {
        self.fh
    }

    #[inline]
    pub fn open_id(&self) -> u64 {
        self.open_id
    }
}

impl Drop for FuseOpenFileState {
    fn drop(&mut self) {
        let opcode = if self.is_dir {
            FUSE_RELEASEDIR
        } else {
            FUSE_RELEASE
        };
        if let Some(reservation) = self.release_reservation.take() {
            reservation.commit_release(opcode, self.nodeid, self.fh, self.flags);
        }
    }
}

/// Poll a `/dev/fuse` connection by `conn_id` without holding a Process lock or `Arc`.
pub fn poll_fuse_dev(conn_id: u64) -> PollStatus {
    let ch = {
        let map = FUSE_CHANNELS.lock();
        map.get(&conn_id).and_then(|w| w.upgrade())
    };
    match ch {
        Some(c) => c.poll_status(),
        None => PollStatus {
            readable: true,
            writable: true,
            hup: true,
            err: true,
            rdhup: false,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fuse_channel_clone_forget_and_reply_validation() {
        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let primary = FuseDevEndpoint::open_new().expect("open primary /dev/fuse");
        let cloned = FuseDevEndpoint::open_new().expect("open secondary /dev/fuse");

        // Cloning before mount must fail with EINVAL.
        assert_eq!(cloned.clone_from(&primary), Err(SyscallError::EINVAL));

        // Mount primary channel (enqueues FUSE_INIT) and clone onto secondary fd.
        primary.channel().bind_mount().expect("bind_mount");
        cloned.clone_from(&primary).expect("clone_from mounted");
        assert_eq!(primary.conn_id(), cloned.conn_id());

        // Malformed reply (bad length, positive errno, unknown unique) rejected.
        assert_eq!(primary.write(&[0u8; 8]), Err(SyscallError::EINVAL));
        let mut bad_err = [0u8; 16];
        bad_err[0..4].copy_from_slice(&16u32.to_le_bytes());
        bad_err[4..8].copy_from_slice(&1i32.to_le_bytes());
        bad_err[8..16].copy_from_slice(&999u64.to_le_bytes());
        assert_eq!(primary.write(&bad_err), Err(SyscallError::EINVAL));

        let mut unknown = [0u8; 16];
        unknown[0..4].copy_from_slice(&16u32.to_le_bytes());
        unknown[4..8].copy_from_slice(&0i32.to_le_bytes());
        unknown[8..16].copy_from_slice(&99999u64.to_le_bytes());
        assert_eq!(primary.write(&unknown), Err(SyscallError::ENOENT));

        // Queue a forget and verify failed commit restores it without loss.
        primary.channel().queue_forget(42, 3);
        let mut buf = [0u8; 256];
        let mut fail_commit = |_: &[u8]| Err(SyscallError::EFAULT);
        assert_eq!(
            cloned.read_with_commit(&mut buf, true, &mut fail_commit),
            Err(SyscallError::EFAULT)
        );

        let n = cloned.read(&mut buf, true).expect("read restored forget");
        assert_eq!(n, FUSE_IN_HEADER_LEN + 8);
        assert_eq!(
            u32::from_le_bytes(buf[4..8].try_into().unwrap()),
            FUSE_FORGET
        );
        assert_eq!(u64::from_le_bytes(buf[16..24].try_into().unwrap()), 42);
        assert_eq!(
            u64::from_le_bytes(
                buf[FUSE_IN_HEADER_LEN..FUSE_IN_HEADER_LEN + 8]
                    .try_into()
                    .unwrap()
            ),
            3
        );

        // Verify exact heap admission charge includes actual preallocated forgets capacity.
        let ch = primary.channel();
        let actual_forgets_cap = ch.inner.lock().forgets.capacity();
        assert!(actual_forgets_cap >= MAX_FORGET_QUEUE_CAPACITY);
        assert_eq!(
            ch._heap_charge.bytes(),
            arc_charge_bytes::<FuseChannel>().unwrap()
                + vec_charge_bytes::<PendingForget>(actual_forgets_cap).unwrap()
        );

        // Verify per-handle pre-allocated release reservations are NOT capped
        // at 256 mount-wide handles (>300 concurrent opens succeed), and that
        // FUSE_FORGET for a nodeid is strictly held back until the daemon
        // replies to FUSE_RELEASEDIR for that nodeid.
        {
            let mut many_res = Vec::new();
            many_res.try_reserve_exact(300).unwrap();
            for _ in 0..300 {
                many_res.push(ch.reserve_release_slot().expect("reserve >256 release slots"));
            }
            drop(many_res);

            let rel_res = ch.reserve_release_slot().expect("reserve release slot");
            ch.queue_forget(555, 1);
            rel_res.commit_release(FUSE_RELEASEDIR, 555, 0xCAFE, 0);
            let n1 = cloned.read(&mut buf, true).expect("read release first");
            assert_eq!(n1, FUSE_IN_HEADER_LEN + 24);
            assert_eq!(
                u32::from_le_bytes(buf[4..8].try_into().unwrap()),
                FUSE_RELEASEDIR
            );
            let rel_unique = u64::from_le_bytes(buf[8..16].try_into().unwrap());
            assert_eq!(u64::from_le_bytes(buf[16..24].try_into().unwrap()), 555);
            // FORGET(555) must remain held back until daemon completes RELEASEDIR(555)
            // (draining any pending FUSE_INIT does not release FORGET(555) early).
            let n_init = cloned.read(&mut buf, true).expect("read queued FUSE_INIT");
            assert_eq!(
                u32::from_le_bytes(buf[4..8].try_into().unwrap()),
                FUSE_INIT
            );
            assert_eq!(n_init, FUSE_IN_HEADER_LEN + 64);
            assert_eq!(cloned.read(&mut buf, true), Err(SyscallError::EAGAIN));
            let mut rel_reply = [0u8; 16];
            rel_reply[0..4].copy_from_slice(&16u32.to_le_bytes());
            rel_reply[4..8].copy_from_slice(&0i32.to_le_bytes());
            rel_reply[8..16].copy_from_slice(&rel_unique.to_le_bytes());
            assert_eq!(cloned.write(&rel_reply), Ok(16));
            // Once RELEASEDIR reply arrives, FORGET(555) becomes immediately readable.
            let n2 = cloned.read(&mut buf, true).expect("read forget after release reply");
            assert_eq!(n2, FUSE_IN_HEADER_LEN + 8);
            assert_eq!(
                u32::from_le_bytes(buf[4..8].try_into().unwrap()),
                FUSE_FORGET
            );
            assert_eq!(u64::from_le_bytes(buf[16..24].try_into().unwrap()), 555);
        }

        // Verify forget coalescing, unreserved 512th final inode drop preservation
        // even after a reserved forget is committed, reservation isolation up to
        // MAX_RESERVED_FORGETS, and saturated EFAULT rollback.
        for idx in 0..(MAX_PENDING_FORGETS - 1) {
            ch.queue_forget(1000 + idx as u64, 1);
        }
        // Coalescing onto an existing nodeid succeeds without consuming a new slot.
        ch.queue_forget(1000, 2);
        // Reserve all dedicated lookup-forget slots, commit one BEFORE the 512th
        // unreserved forget, and verify the 512th unreserved forget is still preserved.
        let mut reservations = Vec::new();
        reservations
            .try_reserve_exact(MAX_RESERVED_FORGETS)
            .unwrap();
        for _ in 0..MAX_RESERVED_FORGETS {
            // lint-fallible: PREALLOCATED(MAX_RESERVED_FORGETS reserved above)
            reservations.push(
                ch.reserve_forget_slot()
                    .expect("reserve dedicated forget slot"),
            );
        }
        assert_eq!(ch.reserve_forget_slot().err(), Some(SyscallError::EAGAIN));
        let committed_res = reservations.pop().unwrap();
        committed_res.commit_forget(777_777, 1);
        assert_eq!(ch.reserve_forget_slot().err(), Some(SyscallError::EAGAIN));
        ch.queue_forget(888_888, 1); // 512th unreserved forget must not be lost
                                     // Saturated EFAULT copyout rollback restores the front forget without losing it.
        assert_eq!(
            cloned.read_with_commit(&mut buf, true, &mut fail_commit),
            Err(SyscallError::EFAULT)
        );
        drop(reservations);

        let mut saw_coalesced = false;
        let mut saw_512th_unreserved = false;
        let mut saw_reserved = false;
        let mut total_forgets = 0usize;
        while let Ok(n) = cloned.read(&mut buf, true) {
            let op = u32::from_le_bytes(buf[4..8].try_into().unwrap());
            if op != FUSE_FORGET {
                continue;
            }
            assert_eq!(n, FUSE_IN_HEADER_LEN + 8);
            total_forgets += 1;
            let nid = u64::from_le_bytes(buf[16..24].try_into().unwrap());
            let cnt = u64::from_le_bytes(
                buf[FUSE_IN_HEADER_LEN..FUSE_IN_HEADER_LEN + 8]
                    .try_into()
                    .unwrap(),
            );
            if nid == 1000 {
                assert_eq!(cnt, 3);
                saw_coalesced = true;
            } else if nid == 888_888 {
                assert_eq!(cnt, 1);
                saw_512th_unreserved = true;
            } else if nid == 777_777 {
                assert_eq!(cnt, 1);
                saw_reserved = true;
            }
        }
        assert_eq!(total_forgets, MAX_PENDING_FORGETS + 1);
        assert!(saw_coalesced);
        assert!(saw_512th_unreserved);
        assert!(saw_reserved);

        // Dropping primary leaves channel alive while cloned is open; dropping cloned aborts it.
        drop(primary);
        assert!(!cloned.poll_status().err);
        drop(cloned);
        assert!(ch.poll_status().err);
    }
}
