//! `/dev/fuse` Kernel-Userspace Transport Channel
//!
//! Implements the Linux FUSE ABI v7.31 character-device transport (`/dev/fuse`,
//! major 10, minor 229) bridging VFS [`FuseFs`] operations to a userspace FUSE
//! daemon without creating a cyclic crate dependency between `kernel_core` and `vfs`.
//!
//! # Concurrency, Fallibility & Deadlock Safety
//! - `FuseChannel::inner` spinlock is NEVER held across `PollWaitGuard::wait_with_timeout`,
//!   `wait_key::notify_wait_key`, `epoll::detach_watches_for_wait_key`, or usercopy.
//! - Device heap admission covers transport buffers, request objects and queue
//!   backing. `abort()` is allocation-free (drains wakeups in fixed stack batches).
//! - Concurrent readers on `/dev/fuse` (`dup` / `FUSE_DEV_IOC_CLONE`) atomically
//!   claim requests/forgets under lock before usercopy and roll back on `EFAULT`.
//! - Closing the last open `/dev/fuse` file description (or unmounting the FUSE
//!   filesystem) immediately marks the channel aborted and wakes every blocked VFS
//!   caller with `ENOTCONN`, preventing unkillable hangs if a FUSE daemon crashes.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::marker::PhantomData;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use mm::{
    allocation_charge_bytes, arc_charge_bytes, try_reserve_heap, vec_charge_bytes, AdmittedDeque,
    AdmittedMap, HeapCharge, HeapClass,
};
use spin::{Mutex, Once};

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

/// Count of active structural-mutation FUSE requests (`SETATTR`, `UNLINK`,
/// `RMDIR`, `RENAME`, `RENAME2`, `LINK`, `CREATE`, `MKDIR`, `MKNOD`,
/// `SYMLINK`) whose daemon execution may still complete (including requests
/// interrupted by signals after daemon pickup). Held until
/// cancellation-before-pickup or post-reply structural notification completes
/// so VFS blocking mount/pivot commits cannot race an interrupted in-flight
/// FUSE structural or directory-metadata mutation.
static INFLIGHT_FUSE_STRUCTURAL_MUTATIONS: AtomicUsize = AtomicUsize::new(0);
static FUSE_STRUCTURAL_COMPLETE_HOOK: Once<fn()> = Once::new();
#[cfg(test)]
static TEST_FUSE_STRUCTURAL_COMPLETE_HOOK: Mutex<Option<fn()>> = Mutex::new(None);

#[inline]
fn is_structural_mutation_opcode(opcode: u32) -> bool {
    matches!(
        opcode,
        FUSE_SETATTR
            | FUSE_MKNOD
            | FUSE_MKDIR
            | FUSE_UNLINK
            | FUSE_RMDIR
            | FUSE_SYMLINK
            | FUSE_RENAME
            | FUSE_LINK
            | FUSE_CREATE
            | FUSE_RENAME2
    )
}

/// Register the VFS callback invoked (strictly outside `FuseChannel::inner`)
/// when a structural-mutation FUSE request finishes at the daemon or aborts
/// while in flight, advancing VFS `STRUCTURAL_SEQ` before the in-flight
/// structural barrier is released.
pub fn register_structural_mutation_complete_hook(hook: fn()) {
    FUSE_STRUCTURAL_COMPLETE_HOOK.call_once(|| hook);
}

/// Returns `true` if any FUSE channel has a structural mutation queued,
/// in flight at a daemon, or awaiting post-reply VFS structural invalidation.
#[inline]
pub fn has_inflight_structural_mutations() -> bool {
    INFLIGHT_FUSE_STRUCTURAL_MUTATIONS.load(Ordering::Acquire) != 0
}

fn release_structural_mutation_barrier(req: &FusePendingRequest, notify_vfs: bool) {
    if req.structural_tracked.swap(false, Ordering::AcqRel) {
        if notify_vfs {
            #[cfg(test)]
            let test_hook = *TEST_FUSE_STRUCTURAL_COMPLETE_HOOK.lock();
            #[cfg(test)]
            if let Some(hook) = test_hook {
                hook();
            } else if let Some(hook) = FUSE_STRUCTURAL_COMPLETE_HOOK.get() {
                hook();
            }
            #[cfg(not(test))]
            if let Some(hook) = FUSE_STRUCTURAL_COMPLETE_HOOK.get() {
                hook();
            }
        }
        let prev = INFLIGHT_FUSE_STRUCTURAL_MUTATIONS.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0, "INFLIGHT_FUSE_STRUCTURAL_MUTATIONS underflow");
    }
}

/// Pre-allocated `FUSE_INIT` mount reservation returned by
/// [`FuseChannel::prepare_mount`] so VFS can validate mount destination
/// stability before reserving or binding the `/dev/fuse` channel.
pub struct PreparedFuseMount {
    channel: Arc<FuseChannel>,
    req: Arc<FusePendingRequest>,
    unique: u64,
}

/// Exclusive channel mount reservation returned by
/// [`FuseChannel::reserve_mount_commit`]. Prevents competing mounts from
/// binding the same `/dev/fuse` channel while keeping `FUSE_INIT` completely
/// invisible to the daemon until [`ReservedFuseMount::finalize`] runs
/// (after all fallible VFS mount insertion and propagation steps succeed).
/// Dropping a `ReservedFuseMount` without finalizing automatically releases the
/// reservation without exposing any `FUSE_INIT` request or aborting the channel.
pub struct ReservedFuseMount {
    channel: Arc<FuseChannel>,
    req: Option<Arc<FusePendingRequest>>,
    unique: u64,
    active: bool,
}

impl ReservedFuseMount {
    /// Return `true` iff this reservation was created for `channel`.
    #[inline]
    pub fn belongs_to(&self, channel: &Arc<FuseChannel>) -> bool {
        Arc::ptr_eq(&self.channel, channel)
    }

    /// Infallibly publish this reserved mount on its originating channel:
    /// enqueues the pre-allocated `FUSE_INIT` into pre-reserved capacity, marks
    /// the channel mounted, and wakes the daemon.
    pub fn finalize(mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        let req = self
            .req
            .take()
            .expect("active ReservedFuseMount holds pre-allocated FUSE_INIT");
        let unique = self.unique;
        let wake = {
            let mut st = self.channel.inner.lock();
            st.mount_reserved = false;
            if st.aborted || st.dev_open_count == 0 {
                false
            } else {
                st.pending_reqs
                    .push_back_reserved(req)
                    .unwrap_or_else(|_| unreachable!("pending_reqs capacity reserved above"));
                st.pending_foreground = st.pending_foreground.saturating_add(1);
                st.mounted = true;
                st.init_state = FuseInitState::InFlight(unique);
                true
            }
        };
        if wake {
            wait_key::notify_wait_key(WaitKey::FuseDev(self.channel.conn_id));
        }
    }
}

impl Drop for ReservedFuseMount {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let mut st = self.channel.inner.lock();
            st.mount_reserved = false;
            st.reclaim_idle_tracking_capacity();
        }
    }
}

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

/// Keep the charge with the allocation through copyout rollback and reply
/// delivery. The VFS takes ownership of the plain Vec at the end of call_inner.
#[derive(Default)]
struct FuseBuffer {
    bytes: Vec<u8>,
    _charge: Option<HeapCharge>,
}

impl FuseBuffer {
    fn try_copy(header: &[u8], payload: &[u8]) -> Result<Self, SyscallError> {
        let len = header
            .len()
            .checked_add(payload.len())
            .ok_or(SyscallError::EINVAL)?;
        if len == 0 {
            return Ok(Self::default());
        }
        let charge_bytes = |cap| vec_charge_bytes::<u8>(cap).map_err(|_| SyscallError::ENOMEM);
        let mut reservation = try_reserve_heap(HeapClass::Device, charge_bytes(len)?)
            .map_err(|_| SyscallError::ENOMEM)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(len)
            .map_err(|_| SyscallError::ENOMEM)?;
        reservation
            .resize(charge_bytes(bytes.capacity())?)
            .map_err(|_| SyscallError::ENOMEM)?;
        let charge = reservation.commit().map_err(|_| SyscallError::ENOMEM)?;
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(payload);
        Ok(Self {
            bytes,
            _charge: Some(charge),
        })
    }
}

enum RequestOutcome {
    Pending,
    Completed(Result<FuseBuffer, i32>),
    Aborted,
}

/// Late-reply callback invoked strictly outside `FuseChannel::inner` when an
/// interrupted in-flight request later receives a daemon reply. The second
/// argument carries the created `nodeid` extracted from an entry/create reply
/// payload on success (`error == 0`), or `None` otherwise.
pub type FuseLateReplyCallback = Box<dyn FnOnce(i32, Option<u64>) + Send>;

enum CancelCleanup {
    Release {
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
        /// Optional VFS late-reply hook invoked strictly outside `self.inner.lock()`
        /// after compensating release/forget when an interrupted create later
        /// receives a daemon reply (or dropped without invoking on pre-dispatch
        /// cancel / channel abort).
        late_cb: Option<FuseLateReplyCallback>,
    },
    /// Reserved zero-allocation compensating forget for entry-granting requests
    /// (`FUSE_LOOKUP`, `FUSE_MKDIR`, `FUSE_MKNOD`, `FUSE_SYMLINK`, `FUSE_LINK`).
    /// Owns one `st.reserved_forgets` slot until either returned to the caller
    /// on normal completion or consumed/released on cancellation/abort.
    EntryForget {
        /// Whether a reply naming `FUSE_ROOT_ID` grants an extra lookup
        /// reference that must be balanced (`true` for `FUSE_LOOKUP`, e.g.
        /// parent `".."` lookups returning root).
        allow_root: bool,
        /// Optional VFS late-reply hook invoked strictly outside `self.inner.lock()`
        /// after compensating forget when an interrupted entry creation later
        /// receives a daemon reply.
        late_cb: Option<FuseLateReplyCallback>,
    },
    /// Deferred VFS completion hook invoked strictly outside `self.inner.lock()`
    /// if a canceled in-flight namespace mutation later receives a daemon reply.
    /// Dropped without invoking on pre-dispatch cancellation or channel abort.
    LateCallback(FuseLateReplyCallback),
}

impl CancelCleanup {
    fn extract_target_nodeid(&self, reply: &[u8]) -> Option<u64> {
        match self {
            CancelCleanup::Release {
                nodeid: Some(id), ..
            } => (*id != 0).then_some(*id),
            CancelCleanup::Release { nodeid: None, .. } | CancelCleanup::EntryForget { .. } => {
                if reply.len() < 8 {
                    return None;
                }
                let id = u64::from_le_bytes(reply[0..8].try_into().unwrap());
                (id != 0).then_some(id)
            }
            CancelCleanup::LateCallback(_) => None,
        }
    }

    fn extract_nodeid_and_fh(&self, reply: &[u8]) -> Option<(u64, u64)> {
        let CancelCleanup::Release { fh_offset, .. } = self else {
            return None;
        };
        let fh_end = fh_offset.checked_add(8)?;
        if reply.len() < fh_end {
            return None;
        }
        let target_nodeid = self.extract_target_nodeid(reply)?;
        let fh = u64::from_le_bytes(reply[*fh_offset..fh_end].try_into().unwrap());
        Some((target_nodeid, fh))
    }
}

struct FusePendingRequest {
    unique: u64,
    opcode: u32,
    nodeid: u64,
    /// Secondary nodeid referenced in the request payload (e.g. `oldnodeid` for
    /// `FUSE_LINK` or `newdir` for `FUSE_RENAME`/`FUSE_RENAME2`), when nonzero
    /// and distinct from `nodeid`, so cancellation also holds a `FORGET`
    /// barrier for the payload-referenced node.
    secondary_nodeid: Option<u64>,
    /// Per-open-file-description identity (`open_id`) bound to this request,
    /// if any, so `RELEASE`/`RELEASEDIR` waits only for operations on the
    /// exact same open description (preventing cross-open deadlocks when a
    /// daemon returns identical `fh`, such as `fh = 0`, for independent opens).
    open_id: Option<u64>,
    /// True when this request carries a `CancelCleanup` (`OPEN`, `OPENDIR`,
    /// `CREATE`, or entry-granting `LOOKUP`/`MKDIR`/`MKNOD`/`SYMLINK`/`LINK`).
    has_cancel_release: bool,
    /// Wire request frame; drained once successfully copied out to userspace
    /// so in-flight requests do not retain up to 256 KiB buffers until reply.
    frame: Mutex<FuseBuffer>,
    fire_and_forget: bool,
    canceled: AtomicBool,
    structural_tracked: AtomicBool,
    cancel_release: Mutex<Option<CancelCleanup>>,
    outcome: Mutex<RequestOutcome>,
    _charge: HeapCharge,
}

impl Drop for FusePendingRequest {
    fn drop(&mut self) {
        release_structural_mutation_barrier(self, false);
    }
}

impl FusePendingRequest {
    #[allow(clippy::too_many_arguments)]
    fn try_new(
        unique: u64,
        opcode: u32,
        nodeid: u64,
        uid: u32,
        gid: u32,
        pid: u32,
        payload: &[u8],
        open_id: Option<u64>,
        has_cancel_release: bool,
        fire_and_forget: bool,
    ) -> Result<Arc<Self>, SyscallError> {
        let len = FUSE_IN_HEADER_LEN
            .checked_add(payload.len())
            .filter(|&l| l <= FUSE_MAX_PACKET_SIZE)
            .ok_or(SyscallError::EINVAL)?;
        let hdr = serialize_in_header(len as u32, opcode, unique, nodeid, uid, gid, pid);
        let frame = FuseBuffer::try_copy(&hdr, payload)?;
        let charge = try_reserve_heap(
            HeapClass::Device,
            arc_charge_bytes::<Self>().map_err(|_| SyscallError::ENOMEM)?,
        )
        .and_then(|reservation| reservation.commit())
        .map_err(|_| SyscallError::ENOMEM)?;
        let secondary_nodeid =
            if matches!(opcode, FUSE_LINK | FUSE_RENAME | FUSE_RENAME2) && payload.len() >= 8 {
                let id = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                (id != 0 && id != nodeid).then_some(id)
            } else {
                None
            };
        Arc::try_new(Self {
            unique,
            opcode,
            nodeid,
            secondary_nodeid,
            open_id,
            has_cancel_release,
            frame: Mutex::new(frame),
            fire_and_forget,
            canceled: AtomicBool::new(false),
            structural_tracked: AtomicBool::new(false),
            cancel_release: Mutex::new(None),
            outcome: Mutex::new(RequestOutcome::Pending),
            _charge: charge,
        })
        .map_err(|_| SyscallError::ENOMEM)
    }
}

#[derive(Clone, Copy)]
struct PendingForget {
    nodeid: u64,
    nlookup: u64,
    reserved: bool,
    blocked: bool,
}

/// Intrusive doubly-linked FIFO pointers giving strict worst-case O(1)
/// `push_back`, `push_front`, `pop_front`, and `unlink` with zero allocation.
struct FifoLinks<T> {
    prev: Option<NonNull<T>>,
    next: Option<NonNull<T>>,
}

impl<T> FifoLinks<T> {
    const fn new() -> Self {
        Self {
            prev: None,
            next: None,
        }
    }
}

trait FifoAdapter<T> {
    unsafe fn links(node: NonNull<T>) -> *mut FifoLinks<T>;
}

struct IntrusiveFifo<T, A> {
    head: Option<NonNull<T>>,
    tail: Option<NonNull<T>>,
    _adapter: PhantomData<A>,
}

// SAFETY: `IntrusiveFifo` exclusively owns its heap-allocated nodes inside
// `FuseChannelInner`, which is synchronized by a `Mutex`.
unsafe impl<T: Send, A> Send for IntrusiveFifo<T, A> {}

impl<T, A: FifoAdapter<T>> IntrusiveFifo<T, A> {
    const fn new() -> Self {
        Self {
            head: None,
            tail: None,
            _adapter: PhantomData,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.head.is_none()
    }

    #[inline]
    unsafe fn push_back(&mut self, node: NonNull<T>) {
        let l = &mut *A::links(node);
        l.prev = self.tail;
        l.next = None;
        match self.tail {
            Some(old_tail) => (*A::links(old_tail)).next = Some(node),
            None => self.head = Some(node),
        }
        self.tail = Some(node);
    }

    #[inline]
    unsafe fn push_front(&mut self, node: NonNull<T>) {
        let l = &mut *A::links(node);
        l.prev = None;
        l.next = self.head;
        match self.head {
            Some(old_head) => (*A::links(old_head)).prev = Some(node),
            None => self.tail = Some(node),
        }
        self.head = Some(node);
    }

    #[inline]
    unsafe fn pop_front(&mut self) -> Option<NonNull<T>> {
        let head = self.head?;
        let next = (*A::links(head)).next;
        self.head = next;
        match next {
            Some(n) => (*A::links(n)).prev = None,
            None => self.tail = None,
        }
        let l = &mut *A::links(head);
        l.prev = None;
        l.next = None;
        Some(head)
    }

    #[inline]
    unsafe fn unlink(&mut self, node: NonNull<T>) {
        let l = &mut *A::links(node);
        let prev = l.prev.take();
        let next = l.next.take();
        match prev {
            Some(p) => (*A::links(p)).next = next,
            None => self.head = next,
        }
        match next {
            Some(n) => (*A::links(n)).prev = prev,
            None => self.tail = prev,
        }
    }
}

/// Intrusive AVL tree links giving strict worst-case O(log N) insert, remove,
/// and primary-key lookup with zero heap allocation.
struct AvlLinks<T> {
    parent: Option<NonNull<T>>,
    left: Option<NonNull<T>>,
    right: Option<NonNull<T>>,
    height: u8,
}

impl<T> AvlLinks<T> {
    const fn new() -> Self {
        Self {
            parent: None,
            left: None,
            right: None,
            height: 0,
        }
    }
}

trait AvlAdapter<T> {
    unsafe fn links(node: NonNull<T>) -> *mut AvlLinks<T>;
    unsafe fn key(node: NonNull<T>) -> (u64, u64);
}

struct IntrusiveAvl<T, A> {
    root: Option<NonNull<T>>,
    _adapter: PhantomData<A>,
}

// SAFETY: `IntrusiveAvl` nodes are owned by `FuseChannelInner` under its `Mutex`.
unsafe impl<T: Send, A> Send for IntrusiveAvl<T, A> {}

impl<T, A: AvlAdapter<T>> IntrusiveAvl<T, A> {
    const fn new() -> Self {
        Self {
            root: None,
            _adapter: PhantomData,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.root.is_none()
    }

    #[inline]
    unsafe fn node_height(opt: Option<NonNull<T>>) -> u8 {
        match opt {
            Some(p) => (*A::links(p)).height,
            None => 0,
        }
    }

    #[inline]
    unsafe fn update_height(p: NonNull<T>) {
        let l = &mut *A::links(p);
        let hl = Self::node_height(l.left);
        let hr = Self::node_height(l.right);
        l.height = 1 + if hl >= hr { hl } else { hr };
    }

    #[inline]
    unsafe fn balance_factor(p: NonNull<T>) -> i8 {
        let l = &*A::links(p);
        (Self::node_height(l.left) as i8) - (Self::node_height(l.right) as i8)
    }

    #[inline]
    unsafe fn replace_child(
        &mut self,
        parent: Option<NonNull<T>>,
        old_child: NonNull<T>,
        new_child: Option<NonNull<T>>,
    ) {
        match parent {
            Some(p) => {
                let pl = &mut *A::links(p);
                if pl.left == Some(old_child) {
                    pl.left = new_child;
                } else {
                    pl.right = new_child;
                }
            }
            None => self.root = new_child,
        }
        if let Some(nc) = new_child {
            (*A::links(nc)).parent = parent;
        }
    }

    unsafe fn rotate_left(&mut self, x: NonNull<T>) -> NonNull<T> {
        let y = (*A::links(x))
            .right
            .expect("rotate_left requires right child");
        let y_left = (*A::links(y)).left;
        let x_parent = (*A::links(x)).parent;

        (*A::links(x)).right = y_left;
        if let Some(yl) = y_left {
            (*A::links(yl)).parent = Some(x);
        }
        self.replace_child(x_parent, x, Some(y));
        (*A::links(y)).left = Some(x);
        (*A::links(x)).parent = Some(y);

        Self::update_height(x);
        Self::update_height(y);
        y
    }

    unsafe fn rotate_right(&mut self, y: NonNull<T>) -> NonNull<T> {
        let x = (*A::links(y))
            .left
            .expect("rotate_right requires left child");
        let x_right = (*A::links(x)).right;
        let y_parent = (*A::links(y)).parent;

        (*A::links(y)).left = x_right;
        if let Some(xr) = x_right {
            (*A::links(xr)).parent = Some(y);
        }
        self.replace_child(y_parent, y, Some(x));
        (*A::links(x)).right = Some(y);
        (*A::links(y)).parent = Some(x);

        Self::update_height(y);
        Self::update_height(x);
        x
    }

    unsafe fn rebalance_upward(&mut self, mut cur: Option<NonNull<T>>) {
        while let Some(mut node) = cur {
            Self::update_height(node);
            let bf = Self::balance_factor(node);
            if bf > 1 {
                let left = (*A::links(node)).left.unwrap();
                if Self::balance_factor(left) < 0 {
                    self.rotate_left(left);
                }
                node = self.rotate_right(node);
            } else if bf < -1 {
                let right = (*A::links(node)).right.unwrap();
                if Self::balance_factor(right) > 0 {
                    self.rotate_right(right);
                }
                node = self.rotate_left(node);
            }
            cur = (*A::links(node)).parent;
        }
    }

    unsafe fn insert(&mut self, node: NonNull<T>) {
        let nl = &mut *A::links(node);
        nl.parent = None;
        nl.left = None;
        nl.right = None;
        nl.height = 1;

        let target_key = A::key(node);
        let mut parent: Option<NonNull<T>> = None;
        let mut cur = self.root;
        let mut go_left = false;
        while let Some(c) = cur {
            parent = Some(c);
            let c_key = A::key(c);
            if target_key < c_key {
                cur = (*A::links(c)).left;
                go_left = true;
            } else {
                cur = (*A::links(c)).right;
                go_left = false;
            }
        }
        (*A::links(node)).parent = parent;
        match parent {
            None => self.root = Some(node),
            Some(p) => {
                if go_left {
                    (*A::links(p)).left = Some(node);
                } else {
                    (*A::links(p)).right = Some(node);
                }
                self.rebalance_upward(Some(p));
            }
        }
    }

    unsafe fn remove(&mut self, node: NonNull<T>) {
        let nl = &*A::links(node);
        let left = nl.left;
        let right = nl.right;
        let parent = nl.parent;

        let rebal_start = match (left, right) {
            (Some(l), Some(r)) => {
                // Find in-order successor (leftmost descendant of `r`).
                let mut succ = r;
                while let Some(next_l) = (*A::links(succ)).left {
                    succ = next_l;
                }
                let succ_r = (*A::links(succ)).right;
                let succ_p = (*A::links(succ)).parent;
                if succ == r {
                    self.replace_child(parent, node, Some(succ));
                    (*A::links(succ)).left = Some(l);
                    (*A::links(l)).parent = Some(succ);
                    Some(succ)
                } else {
                    let sp = succ_p.expect("non-direct successor must have parent");
                    (*A::links(sp)).left = succ_r;
                    if let Some(sr) = succ_r {
                        (*A::links(sr)).parent = Some(sp);
                    }
                    self.replace_child(parent, node, Some(succ));
                    (*A::links(succ)).left = Some(l);
                    (*A::links(l)).parent = Some(succ);
                    (*A::links(succ)).right = Some(r);
                    (*A::links(r)).parent = Some(succ);
                    Some(sp)
                }
            }
            (Some(child), None) | (None, Some(child)) => {
                self.replace_child(parent, node, Some(child));
                parent
            }
            (None, None) => {
                self.replace_child(parent, node, None);
                parent
            }
        };

        let clear = &mut *A::links(node);
        clear.parent = None;
        clear.left = None;
        clear.right = None;
        clear.height = 0;

        self.rebalance_upward(rebal_start);
    }

    unsafe fn find_first_primary(&self, primary: u64) -> Option<NonNull<T>> {
        let mut cur = self.root;
        let mut best: Option<NonNull<T>> = None;
        while let Some(c) = cur {
            let (k, _) = A::key(c);
            if k >= primary {
                if k == primary {
                    best = Some(c);
                }
                cur = (*A::links(c)).left;
            } else {
                cur = (*A::links(c)).right;
            }
        }
        best
    }

    #[inline]
    unsafe fn contains_primary(&self, primary: u64) -> bool {
        self.find_first_primary(primary).is_some()
    }

    /// Destroy all nodes in this tree in O(N) time and O(1) stack space without
    /// AVL rebalancing (for out-of-lock teardown after `abort()` / `Drop`).
    unsafe fn drain_linear_and_drop(&mut self) {
        let mut root = self.root.take();
        while let Some(cur) = root {
            let l = &mut *A::links(cur);
            if let Some(left) = l.left.take() {
                let left_right = (*A::links(left)).right;
                (*A::links(cur)).left = left_right;
                (*A::links(left)).right = Some(cur);
                root = Some(left);
            } else {
                root = l.right.take();
                drop(Box::from_raw(cur.as_ptr()));
            }
        }
    }
}

/// Pre-allocated, heap-admitted intrusive node guaranteeing zero-allocation
/// delivery of a final `FUSE_FORGET` when a `FuseInode` drops (or when an
/// interrupted `FUSE_CREATE` completes late), regardless of how many distinct
/// inodes are simultaneously waiting behind `FUSE_RELEASE` reply barriers.
struct PendingForgetNode {
    nodeid: u64,
    nlookup: u64,
    seq: u64,
    fifo: FifoLinks<Self>,
    avl: AvlLinks<Self>,
    _heap_charge: HeapCharge,
}

// SAFETY: `PendingForgetNode` has no interior mutability and its links are
// mutated exclusively while owned by `FuseChannelInner` under its `Mutex`.
unsafe impl Send for PendingForgetNode {}
unsafe impl Sync for PendingForgetNode {}

struct ForgetFifoAdapter;
impl FifoAdapter<PendingForgetNode> for ForgetFifoAdapter {
    #[inline]
    unsafe fn links(node: NonNull<PendingForgetNode>) -> *mut FifoLinks<PendingForgetNode> {
        core::ptr::addr_of_mut!((*node.as_ptr()).fifo)
    }
}

struct ForgetNodeIdAvlAdapter;
impl AvlAdapter<PendingForgetNode> for ForgetNodeIdAvlAdapter {
    #[inline]
    unsafe fn links(node: NonNull<PendingForgetNode>) -> *mut AvlLinks<PendingForgetNode> {
        core::ptr::addr_of_mut!((*node.as_ptr()).avl)
    }

    #[inline]
    unsafe fn key(node: NonNull<PendingForgetNode>) -> (u64, u64) {
        let n = &*node.as_ptr();
        (n.nodeid, n.seq)
    }
}

/// Zero-allocation indexed queue of `PendingForgetNode`s providing strict O(1)
/// FIFO readiness/pop and strict worst-case O(log N) `nodeid` lookup, coalescing,
/// and promotion between blocked/ready queues.
struct PendingForgetQueue {
    fifo: IntrusiveFifo<PendingForgetNode, ForgetFifoAdapter>,
    by_nodeid: IntrusiveAvl<PendingForgetNode, ForgetNodeIdAvlAdapter>,
}

impl PendingForgetQueue {
    const fn new() -> Self {
        Self {
            fifo: IntrusiveFifo::new(),
            by_nodeid: IntrusiveAvl::new(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.fifo.is_empty()
    }

    fn push_back(&mut self, node: Box<PendingForgetNode>) {
        let ptr = NonNull::from(Box::leak(node));
        unsafe {
            self.fifo.push_back(ptr);
            self.by_nodeid.insert(ptr);
        }
    }

    fn push_front(&mut self, node: Box<PendingForgetNode>) {
        let ptr = NonNull::from(Box::leak(node));
        unsafe {
            self.fifo.push_front(ptr);
            self.by_nodeid.insert(ptr);
        }
    }

    fn pop_front(&mut self) -> Option<Box<PendingForgetNode>> {
        unsafe {
            let ptr = self.fifo.pop_front()?;
            self.by_nodeid.remove(ptr);
            Some(Box::from_raw(ptr.as_ptr()))
        }
    }

    fn try_coalesce(&mut self, nodeid: u64, nlookup: u64) -> bool {
        unsafe {
            let Some(ptr) = self.by_nodeid.find_first_primary(nodeid) else {
                return false;
            };
            let node = &mut *ptr.as_ptr();
            if let Some(sum) = node.nlookup.checked_add(nlookup) {
                node.nlookup = sum;
                true
            } else {
                false
            }
        }
    }

    /// Move every node with `node.nodeid == target_nodeid` into `dst` in
    /// O(k log N) without allocating. Returns `true` if at least one node moved.
    fn move_matching_nodeid_to(
        &mut self,
        target_nodeid: u64,
        dst: &mut PendingForgetQueue,
    ) -> bool {
        let mut moved = false;
        unsafe {
            while let Some(ptr) = self.by_nodeid.find_first_primary(target_nodeid) {
                self.by_nodeid.remove(ptr);
                self.fifo.unlink(ptr);
                dst.fifo.push_back(ptr);
                dst.by_nodeid.insert(ptr);
                moved = true;
            }
        }
        moved
    }

    /// O(N) iterative teardown without AVL rebalancing (safe to call outside
    /// `FuseChannelInner`'s lock after moving the queue out in O(1)).
    fn clear_linear(&mut self) {
        self.by_nodeid.root = None;
        unsafe {
            while let Some(ptr) = self.fifo.pop_front() {
                drop(Box::from_raw(ptr.as_ptr()));
            }
        }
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
    release_flags: u32,
    lock_owner: u64,
    uid: u32,
    gid: u32,
    pid: u32,
    /// Per-open-description identity bound to this release (`0` for
    /// one-shot `FUSE_CREATE` releases with no exposed open description).
    open_id: u64,
    unique: u64,
    seq: u64,
    fifo: FifoLinks<Self>,
    node_avl: AvlLinks<Self>,
    state_avl: AvlLinks<Self>,
    _heap_charge: HeapCharge,
}

// SAFETY: `PendingReleaseNode` has no interior mutability and its links are
// mutated exclusively while owned by `FuseChannelInner` under its `Mutex`.
unsafe impl Send for PendingReleaseNode {}
unsafe impl Sync for PendingReleaseNode {}

struct ReleaseFifoAdapter;
impl FifoAdapter<PendingReleaseNode> for ReleaseFifoAdapter {
    #[inline]
    unsafe fn links(node: NonNull<PendingReleaseNode>) -> *mut FifoLinks<PendingReleaseNode> {
        core::ptr::addr_of_mut!((*node.as_ptr()).fifo)
    }
}

struct ReleaseNodeIdAvlAdapter;
impl AvlAdapter<PendingReleaseNode> for ReleaseNodeIdAvlAdapter {
    #[inline]
    unsafe fn links(node: NonNull<PendingReleaseNode>) -> *mut AvlLinks<PendingReleaseNode> {
        core::ptr::addr_of_mut!((*node.as_ptr()).node_avl)
    }

    #[inline]
    unsafe fn key(node: NonNull<PendingReleaseNode>) -> (u64, u64) {
        let n = &*node.as_ptr();
        (n.nodeid, n.seq)
    }
}

struct ReleaseOpenIdAvlAdapter;
impl AvlAdapter<PendingReleaseNode> for ReleaseOpenIdAvlAdapter {
    #[inline]
    unsafe fn links(node: NonNull<PendingReleaseNode>) -> *mut AvlLinks<PendingReleaseNode> {
        core::ptr::addr_of_mut!((*node.as_ptr()).state_avl)
    }

    #[inline]
    unsafe fn key(node: NonNull<PendingReleaseNode>) -> (u64, u64) {
        let n = &*node.as_ptr();
        (n.open_id, n.seq)
    }
}

struct ReleaseUniqueAvlAdapter;
impl AvlAdapter<PendingReleaseNode> for ReleaseUniqueAvlAdapter {
    #[inline]
    unsafe fn links(node: NonNull<PendingReleaseNode>) -> *mut AvlLinks<PendingReleaseNode> {
        core::ptr::addr_of_mut!((*node.as_ptr()).state_avl)
    }

    #[inline]
    unsafe fn key(node: NonNull<PendingReleaseNode>) -> (u64, u64) {
        let n = &*node.as_ptr();
        (n.unique, n.seq)
    }
}

struct FuseChannelInner {
    mounted: bool,
    mount_reserved: bool,
    aborted: bool,
    dev_open_count: usize,
    init_state: FuseInitState,
    next_node_seq: u64,
    pending_reqs: AdmittedDeque<Arc<FusePendingRequest>>,
    /// Number of foreground (`!fire_and_forget`) requests currently in `pending_reqs`.
    pending_foreground: usize,
    /// Number of fire-and-forget requests currently in `pending_reqs`.
    pending_async: usize,
    /// Number of claimed requests currently in copyout (`commit`) that may
    /// roll back to `pending_reqs` on `EFAULT` with zero allocation.
    copyout_inflight: usize,
    in_flight: AdmittedMap<u64, Arc<FusePendingRequest>>,
    /// Exact O(log N) count of active (pending + in-flight) requests per
    /// `open_id`, pre-inserted fallibly in `call_inner` and decremented in place.
    active_open_counts: AdmittedMap<u64, usize>,
    /// Exact O(log N) `(total_active_reqs, canceled_in_flight_reqs)` per
    /// `nodeid != 0`, pre-inserted fallibly in `call_inner` so `cancel_request`
    /// and `has_pending_release_for_node` are allocation-free O(log N).
    node_inflight_barriers: AdmittedMap<u64, (usize, usize)>,
    /// Fire-and-forget / non-node canceled requests awaiting reply.
    async_in_flight: AdmittedMap<u64, ()>,
    /// Global O(log N) index over ALL live `PendingReleaseNode`s (`ready`,
    /// `blocked`, and `in_flight`) keyed by `(nodeid, seq)` for O(log N)
    /// `has_pending_release_for_node`.
    release_by_nodeid: IntrusiveAvl<PendingReleaseNode, ReleaseNodeIdAvlAdapter>,
    /// Immediately deliverable `FUSE_RELEASE` / `FUSE_RELEASEDIR` nodes
    /// (strict worst-case O(1) readiness, push, and pop).
    ready_releases: IntrusiveFifo<PendingReleaseNode, ReleaseFifoAdapter>,
    /// `FUSE_RELEASE` / `FUSE_RELEASEDIR` nodes waiting for an active or
    /// interrupted operation on the exact same `open_id` to complete, indexed
    /// in O(log N) by `(open_id, seq)`.
    blocked_releases: IntrusiveAvl<PendingReleaseNode, ReleaseOpenIdAvlAdapter>,
    /// Delivered `FUSE_RELEASE` / `FUSE_RELEASEDIR` nodes currently in copyout
    /// or awaiting daemon completion reply (`write_reply`), indexed in O(log N)
    /// by `(unique, seq)`.
    in_flight_releases: IntrusiveAvl<PendingReleaseNode, ReleaseUniqueAvlAdapter>,
    /// Immediately deliverable per-inode `FUSE_FORGET` nodes (O(1) pop, O(log N)
    /// `nodeid` lookup/coalescing).
    ready_owned_forgets: PendingForgetQueue,
    /// Per-inode `FUSE_FORGET` nodes deferred behind pending/in-flight releases
    /// or canceled ops for the same `nodeid` (O(log N) lookup/promotion).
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

/// Owned batch of detached intrusive queues moved out of `FuseChannelInner`
/// in O(1) under lock and freed in O(N) strictly outside the channel spinlock.
struct DetachedChannelQueues {
    ready_releases: IntrusiveFifo<PendingReleaseNode, ReleaseFifoAdapter>,
    blocked_releases: IntrusiveAvl<PendingReleaseNode, ReleaseOpenIdAvlAdapter>,
    in_flight_releases: IntrusiveAvl<PendingReleaseNode, ReleaseUniqueAvlAdapter>,
    ready_owned_forgets: PendingForgetQueue,
    blocked_owned_forgets: PendingForgetQueue,
}

impl Drop for DetachedChannelQueues {
    fn drop(&mut self) {
        unsafe {
            while let Some(ptr) = self.ready_releases.pop_front() {
                drop(Box::from_raw(ptr.as_ptr()));
            }
            self.blocked_releases.drain_linear_and_drop();
            self.in_flight_releases.drain_linear_and_drop();
        }
        self.ready_owned_forgets.clear_linear();
        self.blocked_owned_forgets.clear_linear();
    }
}

impl Drop for FuseChannelInner {
    fn drop(&mut self) {
        drop(self.detach_all_intrusive_queues());
    }
}

impl FuseChannelInner {
    #[inline]
    fn alloc_node_seq(&mut self) -> u64 {
        let s = self.next_node_seq;
        self.next_node_seq = self.next_node_seq.wrapping_add(1).max(1);
        s
    }

    /// Detach all intrusive release and forget queues in O(1) so their O(N)
    /// deallocation runs strictly outside `FuseChannel::inner`'s spinlock.
    fn detach_all_intrusive_queues(&mut self) -> DetachedChannelQueues {
        self.release_by_nodeid.root = None;
        DetachedChannelQueues {
            ready_releases: core::mem::replace(&mut self.ready_releases, IntrusiveFifo::new()),
            blocked_releases: core::mem::replace(&mut self.blocked_releases, IntrusiveAvl::new()),
            in_flight_releases: core::mem::replace(
                &mut self.in_flight_releases,
                IntrusiveAvl::new(),
            ),
            ready_owned_forgets: core::mem::replace(
                &mut self.ready_owned_forgets,
                PendingForgetQueue::new(),
            ),
            blocked_owned_forgets: core::mem::replace(
                &mut self.blocked_owned_forgets,
                PendingForgetQueue::new(),
            ),
        }
    }

    #[inline]
    fn unreserved_forget_slots(&self) -> usize {
        self.queued_unreserved_forgets + self.in_flight_unreserved_forgets
    }

    #[inline]
    fn reserved_forget_slots(&self) -> usize {
        self.queued_reserved_forgets + self.in_flight_reserved_forgets + self.reserved_forgets
    }

    fn reclaim_idle_tracking_capacity(&mut self) {
        if self.pending_reqs.is_empty() && self.copyout_inflight == 0 {
            self.pending_reqs.reclaim_empty_capacity();
        }
        if self.in_flight.is_empty() && self.pending_foreground == 0 && self.copyout_inflight == 0 {
            self.in_flight.reclaim_empty_capacity();
        }
        if self.async_in_flight.is_empty() && self.pending_async == 0 && self.copyout_inflight == 0
        {
            self.async_in_flight.reclaim_empty_capacity();
        }
    }

    fn queue_foreground(&mut self, req: &Arc<FusePendingRequest>) -> Result<(), i32> {
        if self.aborted || !self.mounted {
            return Err(-107); // -ENOTCONN
        }
        if self.pending_reqs.len() >= MAX_PENDING_REQUESTS {
            return Err(-11); // -EAGAIN
        }
        // Maintain `pending_reqs.capacity() >= pending_reqs.len() + copyout_inflight`
        // and `in_flight.capacity() >= in_flight.len() + pending_foreground` so
        // dequeue and EFAULT copyout rollback never fail with ENOMEM under pressure.
        self.pending_reqs
            .try_reserve(self.copyout_inflight + 1)
            .map_err(|_| -12)?;
        if self
            .in_flight
            .try_reserve(self.pending_foreground + 1)
            .is_err()
        {
            self.reclaim_idle_tracking_capacity();
            return Err(-12);
        }
        if let Err(e) = self.track_request_admission(req.open_id, req.nodeid, req.secondary_nodeid)
        {
            self.reclaim_idle_tracking_capacity();
            return Err(e);
        }
        self.pending_reqs
            .push_back_reserved(req.clone())
            .unwrap_or_else(|_| unreachable!("pending_reqs capacity reserved above"));
        self.pending_foreground = self.pending_foreground.saturating_add(1);
        if is_structural_mutation_opcode(req.opcode)
            && !req.structural_tracked.swap(true, Ordering::AcqRel)
        {
            // Active request count, never an identity. lint-fetch-add: allow
            INFLIGHT_FUSE_STRUCTURAL_MUTATIONS.fetch_add(1, Ordering::AcqRel);
        }
        Ok(())
    }

    fn queue_async(&mut self, req: Arc<FusePendingRequest>) -> Result<(), i32> {
        if self.aborted || !self.mounted {
            return Err(-107); // -ENOTCONN
        }
        if self.pending_reqs.len() >= MAX_PENDING_REQUESTS {
            return Err(-11); // -EAGAIN
        }
        self.pending_reqs
            .try_reserve(self.copyout_inflight + 1)
            .map_err(|_| -12)?;
        let async_need = (self.pending_async + 1)
            .min(MAX_ASYNC_IN_FLIGHT.saturating_sub(self.async_in_flight.len()));
        if async_need > 0 && self.async_in_flight.try_reserve(async_need).is_err() {
            self.reclaim_idle_tracking_capacity();
            return Err(-12);
        }
        self.pending_reqs
            .push_back_reserved(req)
            .unwrap_or_else(|_| unreachable!("pending_reqs capacity reserved above"));
        self.pending_async = self.pending_async.saturating_add(1);
        Ok(())
    }

    fn track_request_admission(
        &mut self,
        open_id: Option<u64>,
        nodeid: u64,
        secondary_nodeid: Option<u64>,
    ) -> Result<(), i32> {
        let mut incremented_open = false;
        let mut incremented_primary = false;
        if let Some(oid) = open_id {
            if let Some(cnt) = self.active_open_counts.get_mut(&oid) {
                *cnt = cnt.saturating_add(1);
            } else {
                self.active_open_counts
                    .try_insert(oid, 1)
                    .map_err(|_| -12)?;
            }
            incremented_open = true;
        }
        let rollback_open = |counts: &mut AdmittedMap<u64, usize>, oid: Option<u64>| {
            if let Some(oid) = oid {
                let remove_open = match counts.get_mut(&oid) {
                    Some(cnt) => {
                        *cnt = cnt.saturating_sub(1);
                        *cnt == 0
                    }
                    None => false,
                };
                if remove_open {
                    let _ = counts.remove(&oid);
                }
            }
        };
        if nodeid != 0 {
            if let Some(pair) = self.node_inflight_barriers.get_mut(&nodeid) {
                pair.0 = pair.0.saturating_add(1);
            } else if self
                .node_inflight_barriers
                .try_insert(nodeid, (1, 0))
                .is_err()
            {
                if incremented_open {
                    rollback_open(&mut self.active_open_counts, open_id);
                }
                return Err(-12);
            }
            incremented_primary = true;
        }
        if let Some(sec_id) = secondary_nodeid {
            if sec_id != 0 && sec_id != nodeid {
                if let Some(pair) = self.node_inflight_barriers.get_mut(&sec_id) {
                    pair.0 = pair.0.saturating_add(1);
                } else if self
                    .node_inflight_barriers
                    .try_insert(sec_id, (1, 0))
                    .is_err()
                {
                    if incremented_primary {
                        let remove_primary = match self.node_inflight_barriers.get_mut(&nodeid) {
                            Some(pair) => {
                                pair.0 = pair.0.saturating_sub(1);
                                pair.0 == 0
                            }
                            None => false,
                        };
                        if remove_primary {
                            let _ = self.node_inflight_barriers.remove(&nodeid);
                        }
                    }
                    if incremented_open {
                        rollback_open(&mut self.active_open_counts, open_id);
                    }
                    return Err(-12);
                }
            }
        }
        Ok(())
    }

    fn untrack_node_barrier(&mut self, nid: u64, dec_canceled_barrier: bool) -> bool {
        if nid == 0 {
            return false;
        }
        let (remove_entry, canceled_cleared) = match self.node_inflight_barriers.get_mut(&nid) {
            Some(pair) => {
                pair.0 = pair.0.saturating_sub(1);
                let cleared = if dec_canceled_barrier {
                    pair.1 = pair.1.saturating_sub(1);
                    pair.1 == 0
                } else {
                    false
                };
                (pair.0 == 0, cleared)
            }
            None => (false, false),
        };
        if remove_entry {
            let _ = self.node_inflight_barriers.remove(&nid);
        }
        if canceled_cleared {
            self.maybe_unblock_forgets_for_node(nid)
        } else {
            false
        }
    }

    fn untrack_request(&mut self, req: &FusePendingRequest, dec_canceled_barrier: bool) -> bool {
        let mut wake = false;
        if let Some(oid) = req.open_id {
            let became_zero = match self.active_open_counts.get_mut(&oid) {
                Some(cnt) => {
                    *cnt = cnt.saturating_sub(1);
                    *cnt == 0
                }
                None => false,
            };
            if became_zero {
                let _ = self.active_open_counts.remove(&oid);
                wake |= self.maybe_unblock_releases_for_open(oid);
            }
        }
        wake |= self.untrack_node_barrier(req.nodeid, dec_canceled_barrier);
        if let Some(sec_id) = req.secondary_nodeid {
            wake |= self.untrack_node_barrier(sec_id, dec_canceled_barrier);
        }
        wake
    }

    #[inline]
    fn has_active_open_id(&self, open_id: u64) -> bool {
        open_id != 0
            && self
                .active_open_counts
                .get(&open_id)
                .is_some_and(|&c| c > 0)
    }

    #[inline]
    fn has_deliverable_release(&self) -> bool {
        !self.ready_releases.is_empty()
    }

    #[inline]
    fn has_pending_release_for_node(&self, nodeid: u64) -> bool {
        let has_rel = unsafe { self.release_by_nodeid.contains_primary(nodeid) };
        has_rel
            || self
                .node_inflight_barriers
                .get(&nodeid)
                .is_some_and(|(_, canceled)| *canceled > 0)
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
    /// release or canceled op for `nodeid` in O(k log N).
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

    /// If `nodeid` no longer has any pending/in-flight release or canceled op,
    /// promote all blocked forgets for `nodeid` into the O(1) ready queues in
    /// O(k log N). Returns `true` if any forget became deliverable.
    fn maybe_unblock_forgets_for_node(&mut self, nodeid: u64) -> bool {
        if self.has_pending_release_for_node(nodeid) {
            return false;
        }
        let mut unblocked = self
            .blocked_owned_forgets
            .move_matching_nodeid_to(nodeid, &mut self.ready_owned_forgets);
        if self.forgets.len() > self.ready_legacy_forgets {
            for entry in &mut self.forgets {
                if entry.nodeid == nodeid && entry.blocked {
                    entry.blocked = false;
                    self.ready_legacy_forgets = self.ready_legacy_forgets.saturating_add(1);
                    unblocked = true;
                }
            }
        }
        unblocked
    }

    /// If `open_id` no longer has any active/canceled operation in flight,
    /// promote its blocked release node(s) into `ready_releases` in O(k log N).
    fn maybe_unblock_releases_for_open(&mut self, open_id: u64) -> bool {
        if open_id == 0 || self.blocked_releases.is_empty() || self.has_active_open_id(open_id) {
            return false;
        }
        let mut moved = false;
        unsafe {
            while let Some(ptr) = self.blocked_releases.find_first_primary(open_id) {
                self.blocked_releases.remove(ptr);
                self.ready_releases.push_back(ptr);
                moved = true;
            }
        }
        moved
    }

    /// Enqueue a release node into `release_by_nodeid` and either
    /// `ready_releases` (O(1)) or `blocked_releases` (O(log N)), parking any
    /// ready forgets for `node.nodeid` behind it. Returns `true` if immediately
    /// deliverable.
    fn enqueue_release_node(&mut self, mut node: Box<PendingReleaseNode>, front: bool) -> bool {
        let nodeid = node.nodeid;
        let blocked = self.has_active_open_id(node.open_id);
        node.seq = self.alloc_node_seq();
        let ptr = NonNull::from(Box::leak(node));
        unsafe {
            self.release_by_nodeid.insert(ptr);
        }
        self.block_forgets_for_node(nodeid);
        if blocked {
            unsafe {
                self.blocked_releases.insert(ptr);
            }
            false
        } else {
            unsafe {
                if front {
                    self.ready_releases.push_front(ptr);
                } else {
                    self.ready_releases.push_back(ptr);
                }
            }
            true
        }
    }

    /// Pop the next deliverable `PendingReleaseNode` in O(1) and index it in
    /// `in_flight_releases` by `(unique, seq)` in O(log N) with zero allocation.
    fn claim_ready_release_in_flight(
        &mut self,
        unique: u64,
    ) -> Option<NonNull<PendingReleaseNode>> {
        unsafe {
            let ptr = self.ready_releases.pop_front()?;
            (*ptr.as_ptr()).unique = unique;
            self.in_flight_releases.insert(ptr);
            Some(ptr)
        }
    }

    /// Remove an in-flight release by `unique` in O(log N) from both
    /// `in_flight_releases` and `release_by_nodeid`.
    fn remove_in_flight_release(&mut self, unique: u64) -> Option<Box<PendingReleaseNode>> {
        unsafe {
            let ptr = self.in_flight_releases.find_first_primary(unique)?;
            self.in_flight_releases.remove(ptr);
            self.release_by_nodeid.remove(ptr);
            Some(Box::from_raw(ptr.as_ptr()))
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
        node.seq = self.alloc_node_seq();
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
    fn commit_forget_inner(mut self, nodeid: u64, nlookup: u64, allow_root: bool) {
        self.active = false;
        let should_notify = {
            let mut st = self.channel.inner.lock();
            st.reserved_forgets = st.reserved_forgets.saturating_sub(1);
            if nodeid == 0
                || (!allow_root && nodeid == FUSE_ROOT_ID)
                || nlookup == 0
                || st.aborted
                || !st.mounted
            {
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

    /// Consume this reservation and enqueue a compensating `FUSE_FORGET`.
    pub fn commit_forget(self, nodeid: u64, nlookup: u64) {
        self.commit_forget_inner(nodeid, nlookup, false);
    }

    /// Consume this reservation and enqueue a compensating `FUSE_FORGET` for a
    /// `FUSE_LOOKUP` reply, including `FUSE_ROOT_ID` when a parent lookup
    /// grants an additional lookup reference on the mount root.
    pub fn commit_lookup_forget(self, nodeid: u64, nlookup: u64) {
        self.commit_forget_inner(nodeid, nlookup, true);
    }

    /// Convert this borrowed reservation into an owned reservation without
    /// heap allocation so callers can defer compensating `FUSE_FORGET` across
    /// VFS publication boundaries.
    pub fn into_owned(mut self, channel: Arc<FuseChannel>) -> OwnedFuseForgetReservation {
        debug_assert!(core::ptr::eq(
            Arc::as_ptr(&channel),
            self.channel as *const FuseChannel
        ));
        let active = self.active;
        self.active = false;
        OwnedFuseForgetReservation { channel, active }
    }
}

/// Owned, zero-allocation counterpart to [`FuseForgetReservation`] for
/// deferring compensating `FUSE_FORGET` until after VFS publication completes.
pub struct OwnedFuseForgetReservation {
    channel: Arc<FuseChannel>,
    active: bool,
}

impl OwnedFuseForgetReservation {
    pub fn commit_forget(mut self, nodeid: u64, nlookup: u64) {
        if !self.active {
            return;
        }
        self.active = false;
        let should_notify = {
            let mut st = self.channel.inner.lock();
            st.reserved_forgets = st.reserved_forgets.saturating_sub(1);
            if nodeid == 0 || nodeid == FUSE_ROOT_ID || nlookup == 0 || st.aborted || !st.mounted {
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

impl Drop for OwnedFuseForgetReservation {
    fn drop(&mut self) {
        if self.active {
            let mut st = self.channel.inner.lock();
            st.reserved_forgets = st.reserved_forgets.saturating_sub(1);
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
static FUSE_CHANNELS: Mutex<AdmittedMap<u64, Weak<FuseChannel>>> =
    Mutex::new(AdmittedMap::new(HeapClass::Device));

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
                mount_reserved: false,
                aborted: false,
                dev_open_count: 1,
                init_state: FuseInitState::NotStarted,
                next_node_seq: 1,
                pending_reqs: AdmittedDeque::new(HeapClass::Device),
                pending_foreground: 0,
                pending_async: 0,
                copyout_inflight: 0,
                in_flight: AdmittedMap::new(HeapClass::Device),
                active_open_counts: AdmittedMap::new(HeapClass::Device),
                node_inflight_barriers: AdmittedMap::new(HeapClass::Device),
                async_in_flight: AdmittedMap::new(HeapClass::Device),
                release_by_nodeid: IntrusiveAvl::new(),
                ready_releases: IntrusiveFifo::new(),
                blocked_releases: IntrusiveAvl::new(),
                in_flight_releases: IntrusiveAvl::new(),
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

    /// Pre-allocate `FUSE_INIT` and reserve queue capacity without marking the
    /// channel mounted, so a pre-publication retry (`EAGAIN`) leaves the
    /// `/dev/fuse` channel unbound and reusable.
    pub fn prepare_mount(self: &Arc<Self>) -> Result<PreparedFuseMount, SyscallError> {
        let unique = self.alloc_unique()?;

        let mut init_in = [0u8; 64];
        init_in[0..4].copy_from_slice(&FUSE_KERNEL_VERSION.to_le_bytes());
        init_in[4..8].copy_from_slice(&FUSE_KERNEL_MINOR_VERSION.to_le_bytes());
        init_in[8..12].copy_from_slice(&FUSE_DEFAULT_MAX_READAHEAD.to_le_bytes());
        let req = FusePendingRequest::try_new(
            unique, FUSE_INIT, 0, 0, 0, 0, &init_in, None, false, false,
        )?;

        {
            let mut st = self.inner.lock();
            if st.mounted || st.mount_reserved || st.aborted || st.dev_open_count == 0 {
                return Err(SyscallError::EINVAL);
            }
            let pending_need = st.copyout_inflight + 1;
            let inflight_need = st.pending_foreground + 1;
            st.pending_reqs
                .try_reserve(pending_need)
                .map_err(|_| SyscallError::ENOMEM)?;
            if st.in_flight.try_reserve(inflight_need).is_err() {
                st.reclaim_idle_tracking_capacity();
                return Err(SyscallError::ENOMEM);
            }
        }
        Ok(PreparedFuseMount {
            channel: Arc::clone(self),
            req,
            unique,
        })
    }

    /// Exclusively reserve this channel for mount publication WITHOUT enqueuing
    /// `FUSE_INIT` or waking the daemon yet. Competing concurrent mounts (or a
    /// `PreparedFuseMount` minted for a different channel) fail with `EINVAL`,
    /// while a subsequent VFS failure simply drops the returned
    /// [`ReservedFuseMount`] to release the reservation cleanly with zero
    /// daemon-visible `FUSE_INIT` requests.
    pub fn reserve_mount_commit(
        self: &Arc<Self>,
        prepared: PreparedFuseMount,
    ) -> Result<ReservedFuseMount, SyscallError> {
        if !Arc::ptr_eq(self, &prepared.channel) {
            return Err(SyscallError::EINVAL);
        }
        {
            let mut st = self.inner.lock();
            if st.mounted || st.mount_reserved || st.aborted || st.dev_open_count == 0 {
                return Err(SyscallError::EINVAL);
            }
            let pending_need = st.copyout_inflight + 1;
            let inflight_need = st.pending_foreground + 1;
            st.pending_reqs
                .try_reserve(pending_need)
                .map_err(|_| SyscallError::ENOMEM)?;
            if st.in_flight.try_reserve(inflight_need).is_err() {
                st.reclaim_idle_tracking_capacity();
                return Err(SyscallError::ENOMEM);
            }
            st.mount_reserved = true;
        }
        Ok(ReservedFuseMount {
            channel: Arc::clone(self),
            req: Some(prepared.req),
            unique: prepared.unique,
            active: true,
        })
    }

    /// Infallibly publish a reserved mount on its originating channel: enqueues
    /// the pre-allocated `FUSE_INIT` into pre-reserved capacity, marks the
    /// channel mounted, and wakes the daemon.
    ///
    /// Enforces channel identity in all builds so a mismatched reservation
    /// cannot corrupt another channel's reservation or queue capacity.
    pub fn finalize_reserved_mount(&self, reserved: ReservedFuseMount) {
        assert!(
            core::ptr::eq(Arc::as_ptr(&reserved.channel), self),
            "ReservedFuseMount finalized against mismatched FuseChannel"
        );
        reserved.finalize();
    }

    /// Atomically bind this channel using a reservation from [`Self::prepare_mount`]
    /// and enqueue `FUSE_INIT` without allocating under caller locks.
    pub fn commit_mount(self: &Arc<Self>, prepared: PreparedFuseMount) -> Result<(), SyscallError> {
        let reserved = self.reserve_mount_commit(prepared)?;
        self.finalize_reserved_mount(reserved);
        Ok(())
    }

    /// Mark this channel mounted by a `FuseFs` and enqueue the asynchronous
    /// `FUSE_INIT` request without blocking `mount(2)`.
    pub fn bind_mount(self: &Arc<Self>) -> Result<(), SyscallError> {
        let prepared = self.prepare_mount()?;
        self.commit_mount(prepared)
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
    /// every blocked VFS caller and `/dev/fuse` reader with zero heap allocation
    /// and O(1) lock-held detachment of intrusive release/forget queues.
    #[inline(never)]
    pub fn abort(&self) {
        const BATCH: usize = 8;
        let conn_id = self.conn_id;

        loop {
            let mut batch = [0u64; BATCH];
            let mut dropped_cleanups: [Option<CancelCleanup>; BATCH] = [const { None }; BATCH];
            let mut count = 0usize;
            let mut more = false;
            let mut detached_queues: Option<DetachedChannelQueues> = None;
            let mut aborted_inflight_structural = 0usize;

            {
                let mut st = self.inner.lock();
                st.aborted = true;
                if let FuseInitState::InFlight(init_u) = st.init_state {
                    st.init_state = FuseInitState::Failed(-107); // -ENOTCONN
                    batch[count] = init_u;
                    count += 1;
                }
                while count < BATCH {
                    if let Some(req) = st.pending_reqs.pop_front_retaining_capacity() {
                        if req.fire_and_forget {
                            st.pending_async = st.pending_async.saturating_sub(1);
                        } else {
                            st.pending_foreground = st.pending_foreground.saturating_sub(1);
                        }
                        let cleanup = req.cancel_release.lock().take();
                        if matches!(cleanup, Some(CancelCleanup::EntryForget { .. })) {
                            st.reserved_forgets = st.reserved_forgets.saturating_sub(1);
                        }
                        release_structural_mutation_barrier(&req, false);
                        dropped_cleanups[count] = cleanup;
                        *req.outcome.lock() = RequestOutcome::Aborted;
                        batch[count] = req.unique;
                        count += 1;
                    } else {
                        let next_key = st.in_flight.iter().next().map(|(&k, _)| k);
                        if let Some(k) = next_key {
                            if let Some(req) = st.in_flight.remove_retaining_capacity(&k) {
                                let cleanup = req.cancel_release.lock().take();
                                if matches!(cleanup, Some(CancelCleanup::EntryForget { .. })) {
                                    st.reserved_forgets = st.reserved_forgets.saturating_sub(1);
                                }
                                if req.structural_tracked.swap(false, Ordering::AcqRel) {
                                    aborted_inflight_structural += 1;
                                }
                                dropped_cleanups[count] = cleanup;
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
                    st.pending_foreground = 0;
                    st.pending_async = 0;
                    st.active_open_counts.clear();
                    st.node_inflight_barriers.clear();
                    st.async_in_flight.clear();
                    st.reclaim_idle_tracking_capacity();
                    detached_queues = Some(st.detach_all_intrusive_queues());
                    st.forgets.clear();
                    st.ready_legacy_forgets = 0;
                    st.queued_unreserved_forgets = 0;
                    st.queued_reserved_forgets = 0;
                }
            }

            // Advance VFS structural sequence strictly outside `self.inner.lock()`
            // before releasing in-flight structural mutation barriers.
            if aborted_inflight_structural > 0 {
                if let Some(hook) = FUSE_STRUCTURAL_COMPLETE_HOOK.get() {
                    hook();
                }
                let prev = INFLIGHT_FUSE_STRUCTURAL_MUTATIONS
                    .fetch_sub(aborted_inflight_structural, Ordering::AcqRel);
                debug_assert!(
                    prev >= aborted_inflight_structural,
                    "INFLIGHT_FUSE_STRUCTURAL_MUTATIONS underflow on abort"
                );
            }

            // Free all detached release/forget nodes and cancel cleanups strictly
            // outside `self.inner.lock()` so abort never stalls concurrent users.
            drop(dropped_cleanups);
            drop(detached_queues);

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
    pub fn reserve_release_slot(self: &Arc<Self>) -> Result<FuseReleaseReservation, SyscallError> {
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
            release_flags: 0,
            lock_owner: 0,
            uid: 0,
            gid: 0,
            pid: 0,
            open_id,
            unique: 0,
            seq: 0,
            fifo: FifoLinks::new(),
            node_avl: AvlLinks::new(),
            state_avl: AvlLinks::new(),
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
            seq: 0,
            fifo: FifoLinks::new(),
            avl: AvlLinks::new(),
            _heap_charge: charge,
        })
        .map_err(|_| SyscallError::ENOMEM)?;
        Ok(FuseFinalForgetNode {
            channel: Arc::downgrade(self),
            node: Some(node),
        })
    }

    /// Queue an asynchronous `FUSE_FORGET` notification (no reply expected).
    ///
    /// Returns `Err(SyscallError::ENOMEM)` if the legacy ring is saturated for a
    /// distinct node and allocating an overflow `PendingForgetNode` fails, so
    /// callers never lose lookup references silently.
    pub fn queue_forget(self: &Arc<Self>, nodeid: u64, nlookup: u64) -> Result<(), SyscallError> {
        if nodeid == FUSE_ROOT_ID || nlookup == 0 {
            return Ok(());
        }
        let should_notify = {
            let mut st = self.inner.lock();
            if st.aborted || !st.mounted {
                return Err(SyscallError::ENODEV);
            }
            if !st.push_forget_coalesced(nodeid, nlookup, false, false) {
                // A distinct node overflowed the legacy ring. Use the same
                // admitted nodes and release barriers as final inode drops.
                drop(st);
                let node = self.reserve_forget_node()?;
                node.commit_forget(nodeid, nlookup);
                return Ok(());
            }
            !st.has_pending_release_for_node(nodeid)
        };
        if should_notify {
            wait_key::notify_wait_key(WaitKey::FuseDev(self.conn_id));
        }
        Ok(())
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
        // Route legacy async `FUSE_RELEASE` / `FUSE_RELEASEDIR` through the
        // unbounded, barrier-preserving release pipeline so `MAX_ASYNC_IN_FLIGHT`
        // saturation can never drop a `FUSE_FORGET` barrier before the daemon
        // replies to `RELEASE`.
        if matches!(opcode, FUSE_RELEASE | FUSE_RELEASEDIR) {
            if payload.len() < 12 {
                return;
            }
            let fh = u64::from_le_bytes(payload[0..8].try_into().unwrap());
            let flags = u32::from_le_bytes(payload[8..12].try_into().unwrap());
            let release_flags = if payload.len() >= 16 {
                u32::from_le_bytes(payload[12..16].try_into().unwrap())
            } else {
                0
            };
            let lock_owner = if payload.len() >= 24 {
                u64::from_le_bytes(payload[16..24].try_into().unwrap())
            } else {
                0
            };
            let Ok(bytes) = allocation_charge_bytes(
                core::mem::size_of::<PendingReleaseNode>(),
                core::mem::align_of::<PendingReleaseNode>(),
            ) else {
                return;
            };
            let Ok(res) = try_reserve_heap(HeapClass::Device, bytes) else {
                return;
            };
            let Ok(charge) = res.commit() else {
                return;
            };
            let Ok(node) = Box::try_new(PendingReleaseNode {
                opcode,
                nodeid,
                fh,
                flags,
                release_flags,
                lock_owner,
                uid,
                gid,
                pid,
                open_id: 0,
                unique: 0,
                seq: 0,
                fifo: FifoLinks::new(),
                node_avl: AvlLinks::new(),
                state_avl: AvlLinks::new(),
                _heap_charge: charge,
            }) else {
                return;
            };
            let (notify, discarded) = {
                let mut st = self.inner.lock();
                if st.aborted || !st.mounted {
                    (false, Some(node))
                } else {
                    (st.enqueue_release_node(node, false), None)
                }
            };
            drop(discarded);
            if notify {
                wait_key::notify_wait_key(WaitKey::FuseDev(self.conn_id));
            }
            return;
        }

        let Ok(unique) = self.alloc_unique() else {
            return;
        };
        let Ok(req) = FusePendingRequest::try_new(
            unique, opcode, nodeid, uid, gid, pid, payload, None, false, true,
        ) else {
            return;
        };

        let notify = {
            let mut st = self.inner.lock();
            st.queue_async(req).is_ok()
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

    /// Send a synchronous entry-granting FUSE request (`FUSE_LOOKUP`,
    /// `FUSE_MKDIR`, `FUSE_MKNOD`, `FUSE_SYMLINK`, `FUSE_LINK`) carrying a
    /// pre-reserved zero-allocation [`FuseForgetReservation`]. If interrupted
    /// after daemon pickup, a late successful daemon reply automatically emits
    /// a compensating `FUSE_FORGET(nodeid, 1)` using the reserved slot so the
    /// daemon's lookup reference never leaks.
    #[allow(clippy::too_many_arguments)]
    pub fn call_entry<'a>(
        &'a self,
        opcode: u32,
        nodeid: u64,
        uid: u32,
        gid: u32,
        pid: u32,
        payload: &[u8],
        forget_res: FuseForgetReservation<'a>,
    ) -> Result<(Vec<u8>, FuseForgetReservation<'a>), i32> {
        self.call_entry_with_late_callback(opcode, nodeid, uid, gid, pid, payload, forget_res, None)
    }

    /// Like [`call_entry`](Self::call_entry), additionally attaching a VFS
    /// late-reply callback that remains owned by the request until definitive
    /// completion, pre-dispatch cancellation, or channel abort.
    #[allow(clippy::too_many_arguments)]
    pub fn call_entry_with_late_callback<'a>(
        &'a self,
        opcode: u32,
        nodeid: u64,
        uid: u32,
        gid: u32,
        pid: u32,
        payload: &[u8],
        mut forget_res: FuseForgetReservation<'a>,
        on_late_reply: Option<FuseLateReplyCallback>,
    ) -> Result<(Vec<u8>, FuseForgetReservation<'a>), i32> {
        forget_res.active = false;
        let allow_root = opcode == FUSE_LOOKUP;
        let (reply, returned_cleanup) = self.call_inner(
            opcode,
            nodeid,
            uid,
            gid,
            pid,
            payload,
            None,
            Some(CancelCleanup::EntryForget {
                allow_root,
                late_cb: on_late_reply,
            }),
        )?;
        if !matches!(returned_cleanup, Some(CancelCleanup::EntryForget { .. })) {
            return Err(-12);
        }
        Ok((
            reply,
            FuseForgetReservation {
                channel: self,
                active: true,
            },
        ))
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
        let spec = CancelCleanup::Release {
            release_opcode,
            nodeid: Some(nodeid),
            fh_offset: 0,
            flags: release_flags,
            uid: 0,
            gid: 0,
            pid: 0,
            reservation: release_res,
            forget_node: None,
            late_cb: None,
        };
        let (reply, returned_spec) =
            self.call_inner(opcode, nodeid, uid, gid, pid, payload, None, Some(spec))?;
        let Some(CancelCleanup::Release { reservation, .. }) = returned_spec else {
            return Err(-12);
        };
        Ok((reply, reservation))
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
        self.call_create_with_late_callback(
            parent_nodeid,
            uid,
            gid,
            pid,
            payload,
            fh_offset,
            release_res,
            forget_node,
            None,
        )
        .map_err(|(e, _)| e)
    }

    /// Like [`call_create`](Self::call_create), additionally attaching a VFS
    /// late-reply callback that remains owned by the request until definitive
    /// completion, pre-dispatch cancellation, or channel abort. On a synchronous
    /// daemon error (e.g. `-ENOSYS` triggering fallback to `FUSE_MKNOD`), the
    /// uninvoked callback is returned alongside the error so the caller can
    /// attach it to the fallback request.
    #[allow(clippy::too_many_arguments)]
    pub fn call_create_with_late_callback(
        &self,
        parent_nodeid: u64,
        uid: u32,
        gid: u32,
        pid: u32,
        payload: &[u8],
        fh_offset: usize,
        release_res: FuseReleaseReservation,
        forget_node: FuseFinalForgetNode,
        on_late_reply: Option<FuseLateReplyCallback>,
    ) -> Result<
        (Vec<u8>, FuseReleaseReservation, FuseFinalForgetNode),
        (i32, Option<FuseLateReplyCallback>),
    > {
        let spec = CancelCleanup::Release {
            release_opcode: FUSE_RELEASE,
            nodeid: None,
            fh_offset,
            flags: 0,
            uid,
            gid,
            pid,
            reservation: release_res,
            forget_node: Some(forget_node),
            late_cb: on_late_reply,
        };
        let (reply, returned_spec) = match self.call_inner_returning_err_spec(
            FUSE_CREATE,
            parent_nodeid,
            uid,
            gid,
            pid,
            payload,
            None,
            Some(spec),
        ) {
            Ok(ok) => ok,
            Err((e, err_spec)) => {
                let returned_cb = match err_spec {
                    Some(CancelCleanup::Release { late_cb, .. }) => late_cb,
                    _ => None,
                };
                return Err((e, returned_cb));
            }
        };
        let Some(CancelCleanup::Release {
            reservation,
            forget_node: Some(forget),
            ..
        }) = returned_spec
        else {
            return Err((-12, None));
        };
        Ok((reply, reservation, forget))
    }

    /// Send a synchronous request carrying an optional late-reply callback.
    ///
    /// If the caller is interrupted after the daemon has picked up the request,
    /// `on_late_reply(error)` runs strictly outside `self.inner.lock()` when
    /// the daemon eventually writes its reply (or immediately if the reply
    /// raced with cancellation). On normal completion, pre-dispatch
    /// cancellation, or channel abort, the callback is dropped without being
    /// invoked.
    #[allow(clippy::too_many_arguments)]
    pub fn call_with_late_callback(
        &self,
        opcode: u32,
        nodeid: u64,
        uid: u32,
        gid: u32,
        pid: u32,
        payload: &[u8],
        on_late_reply: Option<FuseLateReplyCallback>,
    ) -> Result<Vec<u8>, i32> {
        let spec = on_late_reply.map(CancelCleanup::LateCallback);
        let (reply, _unused_spec) =
            self.call_inner(opcode, nodeid, uid, gid, pid, payload, None, spec)?;
        Ok(reply)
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
        cancel_release: Option<CancelCleanup>,
    ) -> Result<(Vec<u8>, Option<CancelCleanup>), i32> {
        self.call_inner_returning_err_spec(
            opcode,
            nodeid,
            uid,
            gid,
            pid,
            payload,
            open_id,
            cancel_release,
        )
        .map_err(|(e, _)| e)
    }

    #[allow(clippy::too_many_arguments)]
    fn call_inner_returning_err_spec(
        &self,
        opcode: u32,
        nodeid: u64,
        uid: u32,
        gid: u32,
        pid: u32,
        payload: &[u8],
        open_id: Option<u64>,
        mut cancel_release: Option<CancelCleanup>,
    ) -> Result<(Vec<u8>, Option<CancelCleanup>), (i32, Option<CancelCleanup>)> {
        let release_unsubmitted_entry_forget = |cleanup: &mut Option<CancelCleanup>| {
            let taken = cleanup.take();
            if matches!(taken, Some(CancelCleanup::EntryForget { .. })) {
                let mut st = self.inner.lock();
                st.reserved_forgets = st.reserved_forgets.saturating_sub(1);
            }
            drop(taken);
        };

        if opcode != FUSE_INIT {
            if let Err(e) = self.wait_for_init() {
                release_unsubmitted_entry_forget(&mut cancel_release);
                return Err((e, None));
            }
        }

        let unique = match self.alloc_unique() {
            Ok(u) => u,
            Err(_) => {
                release_unsubmitted_entry_forget(&mut cancel_release);
                return Err((-12, None)); // -ENOMEM
            }
        };

        let req = match FusePendingRequest::try_new(
            unique,
            opcode,
            nodeid,
            uid,
            gid,
            pid,
            payload,
            open_id,
            cancel_release.is_some(),
            false,
        ) {
            Ok(r) => r,
            Err(e) => {
                release_unsubmitted_entry_forget(&mut cancel_release);
                return Err((if e == SyscallError::EINVAL { -22 } else { -12 }, None));
            }
        };

        {
            let mut st = self.inner.lock();
            if let Err(e) = st.queue_foreground(&req) {
                drop(st);
                release_unsubmitted_entry_forget(&mut cancel_release);
                return Err((e, None));
            }
            *req.cancel_release.lock() = cancel_release.take();
        }

        wait_key::notify_wait_key(WaitKey::FuseDev(self.conn_id));

        let reply_key = reply_wait_key(self.conn_id, unique);
        loop {
            let outcome = { core::mem::replace(&mut *req.outcome.lock(), RequestOutcome::Pending) };
            match outcome {
                RequestOutcome::Pending => {}
                RequestOutcome::Completed(Ok(reply)) => {
                    let spec = { req.cancel_release.lock().take() };
                    return Ok((reply.bytes, spec));
                }
                RequestOutcome::Completed(Err(e)) => {
                    let spec = { req.cancel_release.lock().take() };
                    if matches!(spec, Some(CancelCleanup::EntryForget { .. })) {
                        let mut st = self.inner.lock();
                        st.reserved_forgets = st.reserved_forgets.saturating_sub(1);
                    }
                    return Err((e, spec));
                }
                RequestOutcome::Aborted => {
                    let spec = { req.cancel_release.lock().take() };
                    if matches!(spec, Some(CancelCleanup::EntryForget { .. })) {
                        let mut st = self.inner.lock();
                        st.reserved_forgets = st.reserved_forgets.saturating_sub(1);
                    }
                    drop(spec);
                    return Err((-107, None));
                }
            }

            if caller_has_deliverable_signal() {
                self.cancel_and_reap_request(&req);
                return Err((-4, None)); // -EINTR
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
                    self.cancel_and_reap_request(&req);
                    return Err((-4, None));
                }
                let outcome = wait_guard.wait_with_timeout(None);
                if matches!(outcome, net::WaitOutcome::Interrupted) {
                    self.cancel_and_reap_request(&req);
                    return Err((-4, None));
                }
            } else {
                crate::scheduler_hook::force_reschedule();
            }
        }
    }

    /// Cancel an in-flight/pending request and reconcile any daemon outcome that
    /// raced ahead of cancellation, executing compensating release/forget ops
    /// and any late-reply callback strictly outside all channel/request locks.
    fn cancel_and_reap_request(&self, req: &Arc<FusePendingRequest>) {
        self.cancel_request(req.unique);
        // Extract both outcome and cleanup spec into owned locals strictly
        // BEFORE matching/invoking/dropping so no spinlock guard stays live
        // across callbacks or nested acquisitions.
        let outcome = { core::mem::replace(&mut *req.outcome.lock(), RequestOutcome::Pending) };
        match outcome {
            RequestOutcome::Completed(Ok(reply)) => {
                let reply = &reply.bytes;
                let spec = { req.cancel_release.lock().take() };
                if let Some(spec) = spec {
                    match spec {
                        CancelCleanup::Release {
                            release_opcode,
                            nodeid: spec_nodeid,
                            fh_offset,
                            flags,
                            uid,
                            gid,
                            pid,
                            reservation,
                            forget_node,
                            late_cb,
                        } => {
                            let target_nodeid = match spec_nodeid {
                                Some(id) => (id != 0).then_some(id),
                                None if reply.len() >= 8 => {
                                    let id = u64::from_le_bytes(reply[0..8].try_into().unwrap());
                                    (id != 0).then_some(id)
                                }
                                None => None,
                            };
                            let created_child_nodeid =
                                target_nodeid.filter(|&id| id != FUSE_ROOT_ID);
                            if let Some(tid) = target_nodeid {
                                if let Some(fh_end) = fh_offset.checked_add(8) {
                                    if reply.len() >= fh_end {
                                        let fh = u64::from_le_bytes(
                                            reply[fh_offset..fh_end].try_into().unwrap(),
                                        );
                                        reservation.commit_release_with_creds(
                                            release_opcode,
                                            tid,
                                            fh,
                                            flags,
                                            uid,
                                            gid,
                                            pid,
                                        );
                                    }
                                }
                            }
                            // Run late VFS publication BEFORE queuing compensating
                            // `FUSE_FORGET` so the daemon cannot reuse `tid` before
                            // VFS creation notifications complete.
                            if let Some(cb) = late_cb {
                                cb(0, created_child_nodeid);
                            }
                            if let Some(tid) = target_nodeid {
                                if let Some(fnode) = forget_node {
                                    if tid != FUSE_ROOT_ID {
                                        fnode.commit_forget(tid, 1);
                                    }
                                }
                            }
                        }
                        CancelCleanup::EntryForget {
                            allow_root,
                            late_cb,
                        } => {
                            let res = FuseForgetReservation {
                                channel: self,
                                active: true,
                            };
                            let raw_tid = if reply.len() >= 8 {
                                let tid = u64::from_le_bytes(reply[0..8].try_into().unwrap());
                                (tid != 0).then_some(tid)
                            } else {
                                None
                            };
                            let created_child_nodeid = raw_tid.filter(|&id| id != FUSE_ROOT_ID);
                            if let Some(cb) = late_cb {
                                cb(0, created_child_nodeid);
                            }
                            if let Some(tid) = raw_tid {
                                if allow_root || tid != FUSE_ROOT_ID {
                                    res.commit_forget_inner(tid, 1, allow_root);
                                }
                            }
                        }
                        CancelCleanup::LateCallback(cb) => {
                            cb(0, None);
                        }
                    }
                }
            }
            RequestOutcome::Completed(Err(err)) => {
                let spec = { req.cancel_release.lock().take() };
                match spec {
                    Some(CancelCleanup::EntryForget { late_cb, .. }) => {
                        {
                            let mut st = self.inner.lock();
                            st.reserved_forgets = st.reserved_forgets.saturating_sub(1);
                        }
                        if let Some(cb) = late_cb {
                            cb(err, None);
                        }
                    }
                    Some(CancelCleanup::Release { late_cb, .. }) => {
                        if let Some(cb) = late_cb {
                            cb(err, None);
                        }
                    }
                    Some(CancelCleanup::LateCallback(cb)) => {
                        cb(err, None);
                    }
                    None => {}
                }
            }
            RequestOutcome::Aborted => {
                let spec = { req.cancel_release.lock().take() };
                if matches!(spec, Some(CancelCleanup::EntryForget { .. })) {
                    let mut st = self.inner.lock();
                    st.reserved_forgets = st.reserved_forgets.saturating_sub(1);
                }
                drop(spec);
            }
            RequestOutcome::Pending => {}
        }
    }

    fn cancel_request(&self, unique: u64) {
        let mut dropped_req: Option<Arc<FusePendingRequest>> = None;
        let mut dropped_cleanup: Option<CancelCleanup> = None;
        let wake_dev = {
            let mut st = self.inner.lock();
            if let Some(pos) = st.pending_reqs.iter().position(|r| r.unique == unique) {
                let removed = st.pending_reqs.remove_retaining_capacity(pos).unwrap();
                if removed.fire_and_forget {
                    st.pending_async = st.pending_async.saturating_sub(1);
                } else {
                    st.pending_foreground = st.pending_foreground.saturating_sub(1);
                }
                let taken_cleanup = removed.cancel_release.lock().take();
                if matches!(taken_cleanup, Some(CancelCleanup::EntryForget { .. })) {
                    st.reserved_forgets = st.reserved_forgets.saturating_sub(1);
                }
                dropped_cleanup = taken_cleanup;
                let wake = st.untrack_request(&removed, false);
                st.reclaim_idle_tracking_capacity();
                dropped_req = Some(removed);
                wake
            } else if let Some(req) = st.in_flight.get(&unique) {
                let is_open = req.has_cancel_release;
                let nodeid = req.nodeid;
                let secondary_nodeid = req.secondary_nodeid;
                let has_open_id = req.open_id.is_some();
                if is_open || has_open_id || nodeid != 0 || secondary_nodeid.is_some() {
                    // Keep canceled in-flight OPEN/OPENDIR/CREATE, open-bound
                    // ops, and ANY node-targeted request (including `no_open`
                    // READ/WRITE/READDIR/FSYNC and payload-referenced nodes
                    // like `FUSE_LINK`'s `oldnodeid` / `FUSE_RENAME`'s `newdir`)
                    // inside `in_flight` with zero allocation until the daemon
                    // replies, holding node-level FORGET barriers so final
                    // FORGET never overtakes in-flight I/O.
                    if !req.canceled.swap(true, Ordering::AcqRel) {
                        if nodeid != 0 {
                            if let Some(pair) = st.node_inflight_barriers.get_mut(&nodeid) {
                                pair.1 = pair.1.saturating_add(1);
                            }
                            st.block_forgets_for_node(nodeid);
                        }
                        if let Some(sec_id) = secondary_nodeid {
                            if let Some(pair) = st.node_inflight_barriers.get_mut(&sec_id) {
                                pair.1 = pair.1.saturating_add(1);
                            }
                            st.block_forgets_for_node(sec_id);
                        }
                    }
                    false
                } else {
                    // Mark canceled before mutating `st`. Transfer the ID out of
                    // `in_flight` into `async_in_flight` only when we can preserve
                    // slots for every queued `pending_async` request plus this
                    // cancellation; otherwise keep it in `in_flight` so late
                    // replies still succeed under Device OOM and `pending_async`
                    // slots are never stolen.
                    req.canceled.store(true, Ordering::Release);
                    let need = st.pending_async.saturating_add(1);
                    let transfer_ok = need
                        <= MAX_ASYNC_IN_FLIGHT.saturating_sub(st.async_in_flight.len())
                        && st.async_in_flight.try_reserve(need).is_ok();
                    if transfer_ok {
                        dropped_req = st.in_flight.remove_retaining_capacity(&unique);
                        if dropped_req.is_some() {
                            st.async_in_flight
                                .insert_unique_reserved(unique, ())
                                .unwrap_or_else(|_| {
                                    unreachable!("async_in_flight capacity reserved above")
                                });
                        }
                        st.reclaim_idle_tracking_capacity();
                    }
                    false
                }
            } else {
                false
            }
        };
        drop(dropped_cleanup);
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
                release_flags: u32,
                lock_owner: u64,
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
                    frame: FuseBuffer,
                    tracked_in_async: bool,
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
                        let ptr = st.claim_ready_release_in_flight(unique).unwrap();
                        let node = unsafe { &*ptr.as_ptr() };
                        let frame = ReleaseFrame {
                            opcode: node.opcode,
                            nodeid: node.nodeid,
                            fh: node.fh,
                            flags: node.flags,
                            release_flags: node.release_flags,
                            lock_owner: node.lock_owner,
                            uid: node.uid,
                            gid: node.gid,
                            pid: node.pid,
                            unique,
                        };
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
                    let needed = front_req.frame.lock().bytes.len();
                    if dst.len() < needed {
                        ClaimedItem::BufferTooSmall
                    } else {
                        let req = st.pending_reqs.pop_front_retaining_capacity().unwrap();
                        let tracked_in_async = if req.fire_and_forget {
                            st.pending_async = st.pending_async.saturating_sub(1);
                            if st.async_in_flight.len() < MAX_ASYNC_IN_FLIGHT {
                                st.async_in_flight
                                    .insert_unique_reserved(req.unique, ())
                                    .unwrap_or_else(|_| {
                                        unreachable!("async_in_flight capacity reserved on admit")
                                    });
                                true
                            } else {
                                false
                            }
                        } else {
                            st.pending_foreground = st.pending_foreground.saturating_sub(1);
                            st.in_flight
                                .insert_unique_reserved(req.unique, req.clone())
                                .unwrap_or_else(|_| {
                                    unreachable!("in_flight capacity reserved on admit")
                                });
                            false
                        };
                        // Retain `pending_reqs` capacity across copyout so EFAULT
                        // rollback is allocation-free even under Device heap OOM.
                        st.copyout_inflight = st.copyout_inflight.saturating_add(1);
                        let frame = core::mem::take(&mut *req.frame.lock());
                        ClaimedItem::Request {
                            req,
                            frame,
                            tracked_in_async,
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
                    payload[12..16].copy_from_slice(&rel.release_flags.to_le_bytes());
                    payload[16..24].copy_from_slice(&rel.lock_owner.to_le_bytes());
                    dst[..FUSE_IN_HEADER_LEN].copy_from_slice(&hdr);
                    dst[FUSE_IN_HEADER_LEN..total_len].copy_from_slice(&payload);

                    if let Err(err) = commit(&dst[..total_len]) {
                        let (notify, discarded) = {
                            let mut st = self.inner.lock();
                            if let Some(mut node) = st.remove_in_flight_release(rel.unique) {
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
                                    st.push_owned_forget_coalesced(node, nodeid, nlookup, true)
                                        .1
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
                    dst[FUSE_IN_HEADER_LEN..total_len].copy_from_slice(&node.nlookup.to_le_bytes());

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
                ClaimedItem::Request {
                    req,
                    frame,
                    tracked_in_async,
                } => {
                    let len = frame.bytes.len();
                    dst[..len].copy_from_slice(&frame.bytes);
                    if let Err(err) = commit(&dst[..len]) {
                        // Copyout failed: restore request back to pending queue if not aborted/canceled.
                        let mut frame_to_drop = Some(frame);
                        let mut dropped_cleanup: Option<CancelCleanup> = None;
                        let (notify_dev, notify_reply_unique) = {
                            let mut st = self.inner.lock();
                            st.copyout_inflight = st.copyout_inflight.saturating_sub(1);
                            let res = if st.aborted {
                                (false, None)
                            } else if req.fire_and_forget {
                                let still_pending = !tracked_in_async
                                    || st
                                        .async_in_flight
                                        .remove_retaining_capacity(&req.unique)
                                        .is_some();
                                if still_pending {
                                    *req.frame.lock() = frame_to_drop.take().unwrap();
                                    st.pending_reqs
                                        .push_front_reserved(req.clone())
                                        .unwrap_or_else(|_| {
                                            unreachable!(
                                                "copyout_inflight guarantees rollback slot"
                                            )
                                        });
                                    st.pending_async = st.pending_async.saturating_add(1);
                                    (true, None)
                                } else {
                                    // An early daemon reply already consumed this async request.
                                    (false, None)
                                }
                            } else if let Some(restored) =
                                st.in_flight.remove_retaining_capacity(&req.unique)
                            {
                                if restored.canceled.load(Ordering::Acquire) {
                                    // Copyout itself failed (`EFAULT`), so the daemon never
                                    // saw this canceled request; drop without requeueing and
                                    // unblock any RELEASE/FORGET waiting on it.
                                    let cleanup = restored.cancel_release.lock().take();
                                    if matches!(cleanup, Some(CancelCleanup::EntryForget { .. })) {
                                        st.reserved_forgets = st.reserved_forgets.saturating_sub(1);
                                    }
                                    dropped_cleanup = cleanup;
                                    let wake = st.untrack_request(&restored, true);
                                    (wake, None)
                                } else {
                                    *restored.frame.lock() = frame_to_drop.take().unwrap();
                                    st.pending_reqs
                                        .push_front_reserved(restored.clone())
                                        .unwrap_or_else(|_| {
                                            unreachable!(
                                                "copyout_inflight guarantees rollback slot"
                                            )
                                        });
                                    st.pending_foreground = st.pending_foreground.saturating_add(1);
                                    (true, None)
                                }
                            } else {
                                // Request was canceled concurrently while copyout failed.
                                st.async_in_flight.remove_retaining_capacity(&req.unique);
                                (false, None)
                            };
                            st.reclaim_idle_tracking_capacity();
                            res
                        };
                        drop(dropped_cleanup);
                        drop(frame_to_drop);
                        if notify_dev {
                            wait_key::notify_wait_key(dev_key);
                        }
                        if let Some(u) = notify_reply_unique {
                            wait_key::notify_wait_key(reply_wait_key(self.conn_id, u));
                        }
                        return Err(err);
                    }
                    {
                        let mut st = self.inner.lock();
                        st.copyout_inflight = st.copyout_inflight.saturating_sub(1);
                        st.reclaim_idle_tracking_capacity();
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
        self.write_reply_with_hook(data, None)
    }

    fn write_reply_with_hook(
        &self,
        data: &[u8],
        after_alloc_hook: Option<&mut dyn FnMut()>,
    ) -> Result<usize, SyscallError> {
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

        // Keep the request in flight until the copy succeeds so ENOMEM is retryable.
        enum ReplyHandled {
            Completed {
                req: Arc<FusePendingRequest>,
                wake_dev: bool,
            },
            ReleaseOrCanceled {
                wake_dev: bool,
            },
        }
        enum DeferredLateForget {
            ReservedSlot {
                nodeid: u64,
                allow_root: bool,
            },
            OwnedNode {
                nodeid: u64,
                forget_res: FuseFinalForgetNode,
            },
        }
        let mut completed_release_node: Option<Box<PendingReleaseNode>> = None;
        let mut completed_forget_node: Option<Box<PendingForgetNode>> = None;
        let mut dropped_canceled_req: Option<Arc<FusePendingRequest>> = None;
        let mut discarded_reply_copy: Option<FuseBuffer> = None;
        let mut late_callback: Option<(FuseLateReplyCallback, i32, Option<u64>)> = None;
        let mut deferred_late_forget: Option<DeferredLateForget> = None;
        let handled = {
            let mut st = self.inner.lock();
            if st.aborted {
                return Err(SyscallError::ENODEV);
            }
            if let Some(rel_node) = st.remove_in_flight_release(unique) {
                let released_nodeid = rel_node.nodeid;
                completed_release_node = Some(rel_node);
                let wake_dev = st.maybe_unblock_forgets_for_node(released_nodeid);
                ReplyHandled::ReleaseOrCanceled { wake_dev }
            } else if st
                .async_in_flight
                .remove_retaining_capacity(&unique)
                .is_some()
            {
                st.reclaim_idle_tracking_capacity();
                ReplyHandled::ReleaseOrCanceled { wake_dev: false }
            } else {
                let pending = st.in_flight.get(&unique).ok_or(SyscallError::ENOENT)?;
                let copy = if error == 0
                    && !payload_slice.is_empty()
                    && pending.opcode != FUSE_INIT
                    && !pending.canceled.load(Ordering::Acquire)
                {
                    // IDs are never reused. Recheck after the unlocked allocation
                    // in case of abort, cancellation, copyout rollback, or another writer.
                    drop(st);
                    let copy = FuseBuffer::try_copy(&[], payload_slice)?;
                    if let Some(hook) = after_alloc_hook {
                        hook();
                    }
                    st = self.inner.lock();
                    if st.aborted {
                        drop(st);
                        drop(copy);
                        return Err(SyscallError::ENODEV);
                    }
                    copy
                } else {
                    FuseBuffer::default()
                };
                if let Some(req) = st.in_flight.remove_retaining_capacity(&unique) {
                    st.reclaim_idle_tracking_capacity();
                    if req.canceled.load(Ordering::Acquire) {
                        discarded_reply_copy = Some(copy);
                        let mut wake_dev = false;
                        if let Some(spec) = req.cancel_release.lock().take() {
                            match spec {
                                CancelCleanup::EntryForget {
                                    allow_root,
                                    late_cb,
                                } => {
                                    let mut created_child_nodeid = None;
                                    let mut forget_tid = None;
                                    if error == 0 && payload_slice.len() >= 8 {
                                        let target_nodeid = u64::from_le_bytes(
                                            payload_slice[0..8].try_into().unwrap(),
                                        );
                                        if target_nodeid != 0 {
                                            if target_nodeid != FUSE_ROOT_ID {
                                                created_child_nodeid = Some(target_nodeid);
                                            }
                                            if allow_root || target_nodeid != FUSE_ROOT_ID {
                                                forget_tid = Some(target_nodeid);
                                            }
                                        }
                                    }
                                    if let Some(cb) = late_cb {
                                        if let Some(tid) = forget_tid {
                                            // Keep `reserved_forgets` slot alive until
                                            // `cb` finishes publishing outside `st`.
                                            deferred_late_forget =
                                                Some(DeferredLateForget::ReservedSlot {
                                                    nodeid: tid,
                                                    allow_root,
                                                });
                                        } else {
                                            st.reserved_forgets =
                                                st.reserved_forgets.saturating_sub(1);
                                        }
                                        late_callback = Some((cb, error, created_child_nodeid));
                                    } else {
                                        st.reserved_forgets = st.reserved_forgets.saturating_sub(1);
                                        if let Some(tid) = forget_tid {
                                            if st.push_forget_coalesced(tid, 1, false, true)
                                                && !st.has_pending_release_for_node(tid)
                                            {
                                                wake_dev = true;
                                            }
                                        }
                                    }
                                }
                                CancelCleanup::Release {
                                    release_opcode,
                                    nodeid: spec_nodeid,
                                    fh_offset,
                                    flags,
                                    uid,
                                    gid,
                                    pid,
                                    reservation,
                                    forget_node,
                                    late_cb,
                                } => {
                                    let mut created_child_nodeid = None;
                                    let mut deferred_fnode: Option<(u64, FuseFinalForgetNode)> =
                                        None;
                                    if error == 0 {
                                        let target_nodeid = match spec_nodeid {
                                            Some(id) => (id != 0).then_some(id),
                                            None if payload_slice.len() >= 8 => {
                                                let id = u64::from_le_bytes(
                                                    payload_slice[0..8].try_into().unwrap(),
                                                );
                                                (id != 0).then_some(id)
                                            }
                                            None => None,
                                        };
                                        created_child_nodeid =
                                            target_nodeid.filter(|&id| id != FUSE_ROOT_ID);
                                        if let Some(tid) = target_nodeid {
                                            if let Some(fh_end) = fh_offset.checked_add(8) {
                                                if payload_slice.len() >= fh_end {
                                                    let fh = u64::from_le_bytes(
                                                        payload_slice[fh_offset..fh_end]
                                                            .try_into()
                                                            .unwrap(),
                                                    );
                                                    if let Some(mut node) = reservation.into_node()
                                                    {
                                                        node.opcode = release_opcode;
                                                        node.nodeid = tid;
                                                        node.fh = fh;
                                                        node.flags = flags;
                                                        node.release_flags = 0;
                                                        node.lock_owner = 0;
                                                        node.uid = uid;
                                                        node.gid = gid;
                                                        node.pid = pid;
                                                        node.unique = 0;
                                                        wake_dev |=
                                                            st.enqueue_release_node(node, false);
                                                    }
                                                }
                                            }
                                            if let Some(forget_res) = forget_node {
                                                if tid != FUSE_ROOT_ID {
                                                    if late_cb.is_some() {
                                                        deferred_fnode = Some((tid, forget_res));
                                                    } else if let Some(fnode) =
                                                        forget_res.into_node()
                                                    {
                                                        let (ready, spare) = st
                                                            .push_owned_forget_coalesced(
                                                                fnode, tid, 1, false,
                                                            );
                                                        wake_dev |= ready;
                                                        completed_forget_node = spare;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if let Some(cb) = late_cb {
                                        if let Some((tid, forget_res)) = deferred_fnode {
                                            deferred_late_forget =
                                                Some(DeferredLateForget::OwnedNode {
                                                    nodeid: tid,
                                                    forget_res,
                                                });
                                        }
                                        late_callback = Some((cb, error, created_child_nodeid));
                                    }
                                }
                                CancelCleanup::LateCallback(cb) => {
                                    late_callback = Some((cb, error, None));
                                }
                            }
                        }
                        wake_dev |= st.untrack_request(&req, true);
                        dropped_canceled_req = Some(req);
                        ReplyHandled::ReleaseOrCanceled { wake_dev }
                    } else if req.opcode == FUSE_INIT {
                        if !matches!(st.init_state, FuseInitState::InFlight(expected) if expected == unique)
                        {
                            *req.outcome.lock() = RequestOutcome::Completed(Err(-22));
                        } else if error != 0 {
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
                                *req.outcome.lock() =
                                    RequestOutcome::Completed(Ok(FuseBuffer::default()));
                            }
                        }
                        ReplyHandled::Completed {
                            req,
                            wake_dev: false,
                        }
                    } else {
                        let outcome = if error != 0 {
                            discarded_reply_copy = Some(copy);
                            RequestOutcome::Completed(Err(error))
                        } else {
                            RequestOutcome::Completed(Ok(copy))
                        };
                        *req.outcome.lock() = outcome;
                        let wake_dev = st.untrack_request(&req, false);
                        ReplyHandled::Completed { req, wake_dev }
                    }
                } else if st
                    .async_in_flight
                    .remove_retaining_capacity(&unique)
                    .is_some()
                {
                    // A non-node request was canceled while `self.inner` was unlocked
                    // for reply allocation and moved from `in_flight` to `async_in_flight`.
                    // Accept and discard the late reply instead of returning ENOENT.
                    st.reclaim_idle_tracking_capacity();
                    discarded_reply_copy = Some(copy);
                    ReplyHandled::ReleaseOrCanceled { wake_dev: false }
                } else {
                    drop(st);
                    drop(copy);
                    return Err(SyscallError::ENOENT);
                }
            }
        };
        drop(discarded_reply_copy);
        drop(completed_release_node);
        drop(completed_forget_node);
        if let Some(ref req) = dropped_canceled_req {
            release_structural_mutation_barrier(req, true);
        }
        drop(dropped_canceled_req);
        if let Some((cb, err, created_nodeid)) = late_callback {
            cb(err, created_nodeid);
        }
        // Enqueue any deferred compensating `FUSE_FORGET` strictly AFTER `cb`
        // finishes publishing so the daemon cannot reuse `nodeid` before VFS
        // creation notifications complete (while still preserving the
        // `FUSE_RELEASE` barrier for `FUSE_CREATE`).
        if let Some(df) = deferred_late_forget {
            match df {
                DeferredLateForget::ReservedSlot { nodeid, allow_root } => {
                    let res = FuseForgetReservation {
                        channel: self,
                        active: true,
                    };
                    res.commit_forget_inner(nodeid, 1, allow_root);
                }
                DeferredLateForget::OwnedNode { nodeid, forget_res } => {
                    forget_res.commit_forget(nodeid, 1);
                }
            }
        }

        match handled {
            ReplyHandled::Completed {
                req: completed_req,
                wake_dev,
            } => {
                release_structural_mutation_barrier(&completed_req, true);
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

            if !src_st.mounted || src_st.aborted || old_st.mounted || old_st.mount_reserved {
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
        let _wait_key_guard = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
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
        primary.channel().queue_forget(42, 3).unwrap();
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
                many_res.push(
                    ch.reserve_release_slot()
                        .expect("reserve >256 release slots"),
                );
            }
            drop(many_res);

            let rel_res = ch.reserve_release_slot().expect("reserve release slot");
            ch.queue_forget(555, 1).unwrap();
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
            assert_eq!(u32::from_le_bytes(buf[4..8].try_into().unwrap()), FUSE_INIT);
            assert_eq!(n_init, FUSE_IN_HEADER_LEN + 64);
            assert_eq!(cloned.read(&mut buf, true), Err(SyscallError::EAGAIN));
            let mut rel_reply = [0u8; 16];
            rel_reply[0..4].copy_from_slice(&16u32.to_le_bytes());
            rel_reply[4..8].copy_from_slice(&0i32.to_le_bytes());
            rel_reply[8..16].copy_from_slice(&rel_unique.to_le_bytes());
            assert_eq!(cloned.write(&rel_reply), Ok(16));
            // Once RELEASEDIR reply arrives, FORGET(555) becomes immediately readable.
            let n2 = cloned
                .read(&mut buf, true)
                .expect("read forget after release reply");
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
            ch.queue_forget(1000 + idx as u64, 1).unwrap();
        }
        // Coalescing onto an existing nodeid succeeds without consuming a new slot.
        ch.queue_forget(1000, 2).unwrap();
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
        ch.queue_forget(888_888, 1).unwrap(); // 512th unreserved forget must not be lost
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

    fn mounted_endpoint() -> FuseDevEndpoint {
        let ep = FuseDevEndpoint::open_new().expect("new fuse endpoint");
        let ch = ep.channel().clone();
        ch.bind_mount().expect("bind mount");

        let mut buf = [0u8; 256];
        // Complete FUSE_INIT handshake.
        let n = ep.read(&mut buf, true).expect("read FUSE_INIT");
        assert_eq!(n, FUSE_IN_HEADER_LEN + 64);
        let init_unique = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        let mut init_reply = [0u8; FUSE_OUT_HEADER_LEN + 64];
        let init_reply_len = init_reply.len() as u32;
        init_reply[0..4].copy_from_slice(&init_reply_len.to_le_bytes());
        init_reply[8..16].copy_from_slice(&init_unique.to_le_bytes());
        init_reply[16..20].copy_from_slice(&FUSE_KERNEL_VERSION.to_le_bytes());
        init_reply[20..24].copy_from_slice(&FUSE_KERNEL_MINOR_VERSION.to_le_bytes());
        ep.write(&init_reply).expect("reply FUSE_INIT");

        ep
    }

    fn foreground(ch: &FuseChannel, payload: &[u8]) -> Arc<FusePendingRequest> {
        FusePendingRequest::try_new(
            ch.alloc_unique().unwrap(),
            FUSE_WRITE,
            42,
            0,
            0,
            0,
            payload,
            None,
            false,
            false,
        )
        .unwrap()
    }

    #[test]
    fn device_charges_follow_frames_replies_abort_and_drop() {
        let _wait_key_guard = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let usage = || mm::heap_class_snapshot(HeapClass::Device);
        let before = usage();
        let ep = mounted_endpoint();
        let ch = ep.channel();
        let baseline = usage();
        let req = foreground(&ch, &[1; 4096]);
        ch.inner.lock().queue_foreground(&req).unwrap();
        let queued = usage();
        assert!(queued.committed_bytes >= baseline.committed_bytes + 4096 + FUSE_IN_HEADER_LEN);
        let mut buf = [0u8; 4096 + FUSE_IN_HEADER_LEN];
        assert_eq!(
            ep.read_with_commit(&mut buf, true, &mut |_| Err(SyscallError::EFAULT)),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(usage(), queued);
        assert_eq!(ep.read(&mut buf, true), Ok(buf.len()));
        assert!(usage().committed_bytes < queued.committed_bytes);
        let len = buf.len() as u32;
        buf[..4].copy_from_slice(&len.to_le_bytes());
        buf[4..8].fill(0);
        buf[FUSE_OUT_HEADER_LEN..].fill(7);
        assert_eq!(ep.write(&buf), Ok(buf.len()));
        assert!(
            usage().committed_bytes >= baseline.committed_bytes + buf.len() - FUSE_OUT_HEADER_LEN
        );
        assert!(
            matches!(&*req.outcome.lock(), RequestOutcome::Completed(Ok(reply)) if reply.bytes == buf[FUSE_OUT_HEADER_LEN..])
        );
        drop(req);
        assert_eq!(usage(), baseline);

        ch.enqueue_async(FUSE_DESTROY, FUSE_ROOT_ID, 0, 0, 0, &[0; 4096]);
        assert!(usage().committed_bytes >= baseline.committed_bytes + 4096);
        ch.abort();
        assert_eq!(usage(), baseline);
        drop(ep);
        drop(ch);
        assert_eq!(usage(), before);
    }

    #[test]
    fn reply_id_precedes_admission_and_enomem_is_retryable() {
        let _wait_key_guard = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ep = mounted_endpoint();
        let ch = ep.channel();
        let req = foreground(&ch, &[]);
        ch.inner.lock().queue_foreground(&req).unwrap();
        let mut buf = [0u8; 4096];
        ep.read(&mut buf, true).unwrap();
        let len = buf.len() as u32;
        buf[..4].copy_from_slice(&len.to_le_bytes());
        buf[4..8].fill(0);
        buf[8..16].copy_from_slice(&u64::MAX.to_le_bytes());

        let device = mm::heap_class_snapshot(HeapClass::Device);
        let pressure = try_reserve_heap(
            HeapClass::Device,
            device.capacity_bytes - device.committed_bytes - device.reserved_bytes,
        )
        .unwrap();
        assert_eq!(ep.write(&buf), Err(SyscallError::ENOENT));
        buf[8..16].copy_from_slice(&req.unique.to_le_bytes());
        assert_eq!(ep.write(&buf), Err(SyscallError::ENOMEM));
        assert_eq!(ch.call(FUSE_GETATTR, 42, 0, 0, 0, &[]), Err(-12));
        drop(pressure);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Device), device);
        assert_eq!(ep.write(&buf), Ok(buf.len()));
        assert_eq!(ep.write(&buf), Err(SyscallError::ENOENT));
    }

    #[test]
    fn forget_overflow_and_release_bypass_full_foreground_queue() {
        let _wait_key_guard = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ep = mounted_endpoint();
        let ch = ep.channel();
        let mut buf = [0u8; 128];
        for i in 0..MAX_PENDING_FORGETS {
            ch.queue_forget(1000 + i as u64, 1).unwrap();
        }
        for _ in 0..1024 {
            ch.queue_forget(1000, 2).unwrap();
            ch.queue_forget(42, 3).unwrap();
        }
        // The distinct overflow node uses the owned queue, drained first.
        for (nodeid, count) in [(42, 3072), (1000, 2049)] {
            assert_eq!(ep.read(&mut buf, true), Ok(FUSE_IN_HEADER_LEN + 8));
            assert_eq!(
                u32::from_le_bytes(buf[4..8].try_into().unwrap()),
                FUSE_FORGET
            );
            assert_eq!(u64::from_le_bytes(buf[16..24].try_into().unwrap()), nodeid);
            assert_eq!(u64::from_le_bytes(buf[40..48].try_into().unwrap()), count);
        }
        for _ in 0..MAX_PENDING_REQUESTS {
            ch.inner
                .lock()
                .queue_foreground(&foreground(&ch, &[]))
                .unwrap();
        }
        assert_eq!(ch.call(FUSE_GETATTR, 42, 0, 0, 0, &[]), Err(-11));
        ch.reserve_release_slot()
            .unwrap()
            .commit_release(FUSE_RELEASE, 42, 11, 0);
        ch.enqueue_async(FUSE_RELEASEDIR, 43, 0, 0, 0, &[0; 24]);
        for opcode in [FUSE_RELEASE, FUSE_RELEASEDIR] {
            assert_eq!(ep.read(&mut buf, true), Ok(FUSE_IN_HEADER_LEN + 24));
            assert_eq!(u32::from_le_bytes(buf[4..8].try_into().unwrap()), opcode);
        }
        assert_eq!(ch.inner.lock().pending_reqs.len(), MAX_PENDING_REQUESTS);
    }

    #[test]
    fn intrusive_avl_release_forget_ordering_and_async_release_barrier() {
        let _wait_key_guard = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ep = mounted_endpoint();
        let ch = ep.channel();
        let mut buf = [0u8; 256];
        // Enqueue 128 owned releases + owned forgets (including coalescing),
        // exercising AVL rotations, FIFO ordering, out-of-order reply removal,
        // and barrier-gated forget promotion.
        const COUNT: u64 = 128;
        for i in 0..COUNT {
            let nid = 2000 + ((i * 37) % COUNT);
            let rel = ch.reserve_release_slot().expect("reserve release");
            rel.commit_release(FUSE_RELEASE, nid, i + 1, 0);
            let f1 = ch.reserve_forget_node().expect("reserve forget 1");
            f1.commit_forget(nid, 1);
            let f2 = ch.reserve_forget_node().expect("reserve forget 2");
            f2.commit_forget(nid, 2);
        }
        // Also verify legacy `enqueue_async` release blocks its forget until replied.
        let mut async_rel_payload = [0u8; 24];
        async_rel_payload[0..8].copy_from_slice(&999u64.to_le_bytes());
        ch.enqueue_async(FUSE_RELEASE, 9001, 0, 0, 0, &async_rel_payload);
        let async_f = ch.reserve_forget_node().expect("reserve async forget");
        async_f.commit_forget(9001, 1);

        // Read all 129 releases before any forget becomes deliverable.
        let mut release_uniques = Vec::new();
        release_uniques
            .try_reserve_exact(COUNT as usize + 1)
            .unwrap();
        for _ in 0..(COUNT as usize + 1) {
            let n = ep.read(&mut buf, true).expect("read release");
            assert_eq!(n, FUSE_IN_HEADER_LEN + 24);
            let op = u32::from_le_bytes(buf[4..8].try_into().unwrap());
            assert_eq!(op, FUSE_RELEASE);
            let u = u64::from_le_bytes(buf[8..16].try_into().unwrap());
            // lint-fallible: PREALLOCATED(COUNT + 1 reserved above)
            release_uniques.push(u);
        }
        assert!(
            !ep.poll_status().readable,
            "no FORGET may be readable before its RELEASE reply"
        );

        // Reply in reverse/interleaved order to exercise AVL remove rebalance.
        for &u in release_uniques.iter().rev() {
            let mut rep = [0u8; FUSE_OUT_HEADER_LEN];
            let rep_len = rep.len() as u32;
            rep[0..4].copy_from_slice(&rep_len.to_le_bytes());
            rep[8..16].copy_from_slice(&u.to_le_bytes());
            ep.write(&rep).expect("reply release");
        }

        // All 128 coalesced forgets (nlookup=3) + 1 async forget (nlookup=1) must drain.
        let mut seen = 0usize;
        let mut saw_async_forget = false;
        while let Ok(n) = ep.read(&mut buf, true) {
            assert_eq!(n, FUSE_IN_HEADER_LEN + 8);
            let op = u32::from_le_bytes(buf[4..8].try_into().unwrap());
            assert_eq!(op, FUSE_FORGET);
            let nid = u64::from_le_bytes(buf[16..24].try_into().unwrap());
            let cnt = u64::from_le_bytes(
                buf[FUSE_IN_HEADER_LEN..FUSE_IN_HEADER_LEN + 8]
                    .try_into()
                    .unwrap(),
            );
            if nid == 9001 {
                assert_eq!(cnt, 1);
                saw_async_forget = true;
            } else {
                assert_eq!(cnt, 3);
            }
            seen += 1;
        }
        assert_eq!(seen, COUNT as usize + 1);
        assert!(saw_async_forget);
        drop(ep);
    }

    #[test]
    fn interrupted_structural_mutation_retains_barrier_until_daemon_reply_and_prepare_mount_is_retryable(
    ) {
        let _wait_key_guard = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // 1. B-R7-8 / B-R9-2 / C-MINOR-1: Dropping an uncommitted
        //    `PreparedFuseMount` or an unfinalized `ReservedFuseMount` must
        //    keep `FUSE_INIT` invisible to the daemon, reject competing
        //    reservations while held, and leave the channel un-aborted and
        //    reusable after cancellation.
        let ep_prep = FuseDevEndpoint::open_new().expect("open fuse endpoint for prepare");
        let ch_prep = ep_prep.channel();
        let prep1 = ch_prep.prepare_mount().expect("first prepare_mount");
        assert!(!ch_prep.is_aborted());
        drop(prep1);
        assert!(
            !ch_prep.is_aborted(),
            "dropping uncommitted PreparedFuseMount must not abort channel"
        );
        let prep_res = ch_prep
            .prepare_mount()
            .expect("prepare_mount before reserve");
        let prep_competing = ch_prep
            .prepare_mount()
            .expect("second concurrent prepare_mount");
        // A-R20-MINOR-2: A `PreparedFuseMount` minted for one channel must be
        // rejected with `EINVAL` if passed to a different channel.
        let ep_other = FuseDevEndpoint::open_new().expect("open second /dev/fuse");
        let ch_other = ep_other.channel();
        let prep_other = ch_other
            .prepare_mount()
            .expect("prepare_mount on second channel");
        assert_eq!(
            ch_prep.reserve_mount_commit(prep_other).err(),
            Some(SyscallError::EINVAL),
            "reserve_mount_commit must reject a PreparedFuseMount from another channel"
        );
        drop(ep_other);
        let reserved = ch_prep
            .reserve_mount_commit(prep_res)
            .expect("reserve_mount_commit must succeed");
        assert_eq!(
            ch_prep.reserve_mount_commit(prep_competing).err(),
            Some(SyscallError::EINVAL),
            "competing reserve_mount_commit must fail while channel is reserved"
        );
        // A-MAJOR-1 / B-R10-1: `FUSE_DEV_IOC_CLONE` onto a reserved endpoint
        // must fail with `EINVAL` so cloning cannot steal or abort the channel
        // across `reserve_mount_commit -> finalize_reserved_mount`.
        let ep_clone_src = mounted_endpoint();
        assert_eq!(
            ep_prep.clone_from(&ep_clone_src).err(),
            Some(SyscallError::EINVAL),
            "clone_from onto a mount-reserved endpoint must fail with EINVAL"
        );
        assert!(
            !ch_prep.is_aborted(),
            "rejected clone_from onto a reserved endpoint must not abort the channel"
        );
        drop(ep_clone_src);
        let mut init_probe_buf = [0u8; 256];
        assert_eq!(
            ep_prep.read(&mut init_probe_buf, true).err(),
            Some(SyscallError::EAGAIN),
            "FUSE_INIT must remain invisible to daemon before finalize_reserved_mount"
        );
        // Simulate failed VFS mount insertion by dropping `reserved` without finalizing.
        drop(reserved);
        assert!(
            !ch_prep.is_aborted(),
            "dropping unfinalized ReservedFuseMount must not abort channel"
        );
        assert_eq!(
            ep_prep.read(&mut init_probe_buf, true).err(),
            Some(SyscallError::EAGAIN),
            "canceled ReservedFuseMount must leave zero queued FUSE_INIT requests"
        );
        let prep2 = ch_prep
            .prepare_mount()
            .expect("prepare_mount after reservation rollback must succeed");
        let reserved2 = ch_prep
            .reserve_mount_commit(prep2)
            .expect("reserve_mount_commit after rollback must succeed");
        ch_prep.finalize_reserved_mount(reserved2);
        let init_n = ep_prep
            .read(&mut init_probe_buf, true)
            .expect("finalized mount must expose FUSE_INIT to daemon");
        assert!(init_n >= FUSE_IN_HEADER_LEN);
        assert_eq!(
            u32::from_le_bytes(init_probe_buf[4..8].try_into().unwrap()),
            FUSE_INIT
        );
        assert!(!ch_prep.is_aborted());
        drop(ep_prep);

        // 2. A38 / A-MAJOR-4: Structural (`FUSE_UNLINK`) and directory-metadata
        //    (`FUSE_SETATTR`) FUSE mutations interrupted AFTER daemon pickup
        //    must retain `has_inflight_structural_mutations() == true` until
        //    the daemon writes its late reply, and MUST invoke the completion
        //    hook BEFORE releasing the barrier.
        static HOOK_CALLS: AtomicUsize = AtomicUsize::new(0);
        static HOOK_SAW_BARRIER_HELD: AtomicBool = AtomicBool::new(false);
        fn test_complete_hook() {
            HOOK_SAW_BARRIER_HELD.store(has_inflight_structural_mutations(), Ordering::Release);
            // Test invocation counter. lint-fetch-add: allow
            HOOK_CALLS.fetch_add(1, Ordering::AcqRel);
        }
        struct ScopedTestHook(Option<fn()>);
        impl Drop for ScopedTestHook {
            fn drop(&mut self) {
                *TEST_FUSE_STRUCTURAL_COMPLETE_HOOK.lock() = self.0;
            }
        }
        let prev_hook = TEST_FUSE_STRUCTURAL_COMPLETE_HOOK
            .lock()
            .replace(test_complete_hook);
        let _restore_hook = ScopedTestHook(prev_hook);

        let ep = mounted_endpoint();
        let ch = ep.channel();
        assert!(!has_inflight_structural_mutations());

        for (opcode, payload) in [(FUSE_UNLINK, &b"victim\0"[..]), (FUSE_SETATTR, &[][..])] {
            let unique = ch.alloc_unique().expect("alloc unique");
            let req = FusePendingRequest::try_new(
                unique,
                opcode,
                FUSE_ROOT_ID,
                0,
                0,
                0,
                payload,
                None,
                false,
                false,
            )
            .expect("alloc structural FUSE req");
            ch.inner
                .lock()
                .queue_foreground(&req)
                .expect("queue structural FUSE req");
            assert!(
                has_inflight_structural_mutations(),
                "queued structural FUSE opcode {opcode} must raise structural barrier"
            );

            // Daemon picks up the request (`in_flight`).
            let mut req_buf = [0u8; 256];
            let n = ep
                .read(&mut req_buf, true)
                .expect("daemon reads structural FUSE req");
            assert!(n >= FUSE_IN_HEADER_LEN);
            let picked_unique = u64::from_le_bytes(req_buf[8..16].try_into().unwrap());
            assert_eq!(picked_unique, unique);

            // Caller is interrupted (EINTR) and cancels while request is in flight.
            ch.cancel_request(unique);
            assert!(
                has_inflight_structural_mutations(),
                "interrupted in-flight opcode {opcode} must keep structural barrier held until daemon replies"
            );

            // Daemon later completes the canceled request.
            let calls_before = HOOK_CALLS.load(Ordering::Acquire);
            HOOK_SAW_BARRIER_HELD.store(false, Ordering::Release);
            let mut reply = [0u8; FUSE_OUT_HEADER_LEN];
            let rlen = reply.len() as u32;
            reply[0..4].copy_from_slice(&rlen.to_le_bytes());
            reply[8..16].copy_from_slice(&unique.to_le_bytes());
            ep.write(&reply).expect("daemon replies to canceled req");
            assert!(
                !has_inflight_structural_mutations(),
                "structural barrier must clear after daemon reply completes"
            );
            assert_eq!(
                HOOK_CALLS.load(Ordering::Acquire),
                calls_before + 1,
                "structural completion hook must fire exactly once on late daemon reply"
            );
            assert!(
                HOOK_SAW_BARRIER_HELD.load(Ordering::Acquire),
                "structural completion hook must run BEFORE decrementing barrier"
            );
        }

        // Cancel BEFORE daemon pickup must clear the barrier immediately.
        let u2 = ch.alloc_unique().expect("alloc unique 2");
        let req2 = FusePendingRequest::try_new(
            u2,
            FUSE_RMDIR,
            FUSE_ROOT_ID,
            0,
            0,
            0,
            b"dir\0",
            None,
            false,
            false,
        )
        .expect("alloc FUSE_RMDIR req");
        ch.inner
            .lock()
            .queue_foreground(&req2)
            .expect("queue FUSE_RMDIR");
        drop(req2);
        assert!(has_inflight_structural_mutations());
        ch.cancel_request(u2);
        assert!(
            !has_inflight_structural_mutations(),
            "cancel before daemon pickup must release structural barrier immediately"
        );
        drop(ep);
    }
}

#[cfg(all(test, feature = "host_harness"))]
#[path = "regression_tests/fuse_channel_admission.rs"]
mod fuse_channel_admission_regression_tests;
