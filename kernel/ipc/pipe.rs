//! 匿名管道实现
//!
//! 提供进程间单向数据通道：
//! - pipe() 创建管道，返回读端和写端
//! - 环形缓冲区存储数据
//! - 阻塞/非阻塞模式支持
//! - 正确的关闭语义（EOF/EPIPE）

use alloc::alloc::{AllocError, Allocator, Global};
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::alloc::Layout;
use core::any::Any;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use mm::{arc_charge_bytes, try_reserve_heap, vec_charge_bytes, HeapCharge, HeapClass};
use spin::Mutex;

use crate::sync::{PrepareToWaitCapacityOutcome, WaitQueue};
use kernel_core::process::{
    current_pid, mutable_file_status_bits, wait_should_abort, FILE_STATUS_NONBLOCK,
};
use kernel_core::{FileDescriptor, FileOps, PreparedFileDescriptor, SyscallError, VfsStat};

/// 默认管道缓冲区大小（1x 静态堆基线为 16 KiB；RAM 缩放时对齐 Linux 7.x 默认 64 KiB）
pub const DEFAULT_PIPE_CAPACITY: usize = 16384;

/// Linux 7.x 默认管道缓冲区大小 (`PIPE_DEF_BUFFERS * PAGE_SIZE = 64 KiB`)
pub const LINUX_DEFAULT_PIPE_CAPACITY: usize = 65536;

/// Runtime default pipe capacity: preserves 16 KiB on 1x (2 MiB) static heaps
/// and uses Linux's 64 KiB default on RAM-scaled (`scale >= 2`) guests.
#[inline]
pub fn runtime_default_pipe_capacity() -> usize {
    if mm::heap_admission::admission_scale() >= 2 {
        LINUX_DEFAULT_PIPE_CAPACITY
    } else {
        DEFAULT_PIPE_CAPACITY
    }
}

/// 最大管道缓冲区大小（1MB），防止无界内核内存分配
pub const MAX_PIPE_CAPACITY: usize = 1024 * 1024;

// The reservation and the ring occupancy must be sampled atomically.
const READ_INFLIGHT: usize = 1 << (usize::BITS - 1);
const _: () = assert!(MAX_PIPE_CAPACITY < READ_INFLIGHT);

/// POSIX PIPE_BUF atomicity threshold
///
/// POSIX requires writes ≤PIPE_BUF to be atomic across concurrent writers.
/// This must not exceed the minimum guaranteed pipe capacity.
pub const PIPE_BUF: usize = 4096;

// ============================================================================
// Exact-lifetime charged Pipe Arc allocator (RF180-42 convergence)
// ============================================================================

/// Maximum number of simultaneously live pipe Arc control blocks.
///
/// Sized at 16,384 (matching Linux-scale concurrent pipe/FIFO workloads on
/// multi-GiB RAM rather than the 1x 261-slot floor) while keeping `.bss`
/// compact (~640 KiB) and preserving `<= u16::MAX` slot indices.
const PIPE_ARC_CHARGE_SLOTS: usize = 16_384;
const _: () = assert!(PIPE_ARC_CHARGE_SLOTS >= HeapClass::Pipe.limit_bytes() / PIPE_BUF + 1);
const _: () = assert!(PIPE_ARC_CHARGE_SLOTS <= u16::MAX as usize);

struct PipeArcChargeTable {
    slots: [mm::BssChargeSlot; PIPE_ARC_CHARGE_SLOTS],
    next_hint: usize,
}

impl PipeArcChargeTable {
    const fn new() -> Self {
        Self {
            slots: [const { mm::BssChargeSlot::empty() }; PIPE_ARC_CHARGE_SLOTS],
            next_hint: 0,
        }
    }
}

static PIPE_ARC_CHARGES: Mutex<PipeArcChargeTable> = Mutex::new(PipeArcChargeTable::new());
static NEXT_PIPE_ARC_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Allocator token carried by every Pipe Arc/Weak owner. The committed Arc
/// charge lives in a fixed slot until `Arc` invokes `deallocate` after the final
/// strong and weak reference has disappeared.
#[derive(Clone, Copy, Debug)]
struct PipeArcAllocator {
    slot: u16,
    generation: u64,
}

impl PipeArcAllocator {
    fn try_install(charge: HeapCharge) -> Result<Self, HeapCharge> {
        let generation = match NEXT_PIPE_ARC_GENERATION.fetch_update(
            Ordering::AcqRel,
            Ordering::Acquire,
            |current| current.checked_add(1),
        ) {
            Ok(generation) => generation,
            Err(_) => return Err(charge),
        };

        let mut charge = Some(charge);
        let mut table = PIPE_ARC_CHARGES.lock();
        let len = table.slots.len();
        let start = table.next_hint % len;
        for offset in 0..len {
            let index = (start + offset) % len;
            if table.slots[index].is_empty() {
                table.slots[index].install(
                    generation,
                    charge.take().expect("pipe Arc charge moved once"),
                );
                table.next_hint = (index + 1) % len;
                return Ok(Self {
                    slot: index as u16,
                    generation,
                });
            }
        }
        Err(charge.expect("pipe Arc slot scan retained charge"))
    }

    fn take_charge(self) -> HeapCharge {
        let mut table = PIPE_ARC_CHARGES.lock();
        let idx = self.slot as usize;
        let slot = table
            .slots
            .get_mut(idx)
            .expect("RF180-42 pipe Arc allocator slot out of range");
        match slot.generation() {
            Some(g) if g == self.generation => {}
            Some(_) => panic!("RF180-42 stale pipe Arc allocator generation"),
            None => panic!("RF180-42 pipe Arc charge released twice"),
        }
        let charge = slot.take().expect("validated pipe Arc charge disappeared");
        table.next_hint = idx;
        charge
    }

    fn cancel_failed_allocation(self) {
        drop(self.take_charge());
    }

    fn owner_key(self) -> usize {
        PIPE_ARC_CHARGES
            .lock()
            .slots
            .get(self.slot as usize)
            .filter(|entry| entry.generation() == Some(self.generation))
            .and_then(|entry| entry.charge_ref())
            .map_or(0, HeapCharge::owner_key)
    }

    #[cfg(test)]
    fn charge_is_live_for_test(self) -> bool {
        PIPE_ARC_CHARGES
            .lock()
            .slots
            .get(self.slot as usize)
            .is_some_and(|entry| entry.generation() == Some(self.generation))
    }
}

unsafe impl Allocator for PipeArcAllocator {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        {
            let mut table = PIPE_ARC_CHARGES.lock();
            let Some(entry) = table.slots.get_mut(self.slot as usize) else {
                return Err(AllocError);
            };
            if entry.generation() != Some(self.generation) || entry.is_allocated() {
                return Err(AllocError);
            }
            entry.set_allocated(true);
        }

        match Global.allocate(layout) {
            Ok(allocation) => Ok(allocation),
            Err(error) => {
                let mut table = PIPE_ARC_CHARGES.lock();
                if let Some(entry) = table.slots.get_mut(self.slot as usize) {
                    if entry.generation() == Some(self.generation) {
                        entry.set_allocated(false);
                    }
                }
                Err(error)
            }
        }
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        // Physical control-block memory first, admission second.
        unsafe { Global.deallocate(ptr, layout) };
        drop(self.take_charge());
    }
}

type PipeArc = Arc<Pipe, PipeArcAllocator>;
type PipeWeak = Weak<Pipe, PipeArcAllocator>;

/// Zero-cost borrowed handle to a genuine `PipeArc` so write-waiter wake paths
/// can safely call `Arc::downgrade(self.0)` without reconstructing an `Arc`
/// from `&Pipe` or requiring `arbitrary_self_types`.
#[derive(Clone, Copy)]
struct OwnedPipe<'a>(&'a PipeArc);

impl core::ops::Deref for OwnedPipe<'_> {
    type Target = Pipe;

    #[inline]
    fn deref(&self) -> &Pipe {
        self.0
    }
}

/// 管道错误类型
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipeError {
    /// 没有当前进程上下文
    NoCurrentProcess,
    /// 读端已关闭，写入会产生EPIPE
    BrokenPipe,
    /// 非阻塞模式下操作会阻塞
    WouldBlock,
    /// 管道已关闭
    Closed,
    /// 无效的管道ID
    InvalidPipe,
    /// 权限错误（尝试在错误的端读/写）
    InvalidOperation,
    /// 管道 ID 分配耗尽
    PipeIdExhausted,
    /// 管道容量为零或超过允许的最大值
    InvalidCapacity,
    /// 调整管道容量时缓冲区中已有更多未读数据或存在进行中的读操作 (`EBUSY`)
    Busy,
    /// 无法为管道缓冲区分配内存
    NoMemory,
    /// (F2): 阻塞读/写期间检测到挂起的 kill —— 以 EINTR 中断（写已写出则返回短计数）。
    Interrupted,
}

/// Failure of a transactional pipe read. Source errors preserve the existing
/// pipe errno mapping; commit errors come from the caller's copyout operation.
pub enum PipeReadTransactionError<E> {
    Pipe(PipeError),
    Commit(E),
}

/// 管道标志
#[derive(Debug, Clone, Copy, Default)]
pub struct PipeFlags {
    /// 非阻塞模式
    pub nonblock: bool,
    /// exec时关闭
    pub cloexec: bool,
}

/// 管道ID类型
pub type PipeId = u64;

/// 管道端类型
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipeEndType {
    /// 读端
    Read,
    /// 写端
    Write,
}

/// Thin hosted access to the production ring, including read commit/abort.
/// This does not model blocking, descriptor lifetime or scheduler wakeups.
#[cfg(feature = "host_harness")]
pub struct HostedPipeBuffer(PipeInner);
#[cfg(feature = "host_harness")]
impl HostedPipeBuffer {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0 && capacity <= 4096);
        Self(PipeInner::new(capacity).expect("bounded hosted allocation"))
    }
    pub fn read(&mut self, dst: &mut [u8]) -> usize {
        self.0.read(dst)
    }
    pub fn write(&mut self, src: &[u8]) -> usize {
        self.0.write(src)
    }
    pub fn peek(&self, dst: &mut [u8]) -> usize {
        self.0.peek(dst)
    }
    pub fn begin(&mut self, dst: &mut [u8]) -> Option<usize> {
        self.0.begin_read_transaction(dst)
    }
    pub fn finish(&mut self, count: usize, committed: bool) {
        self.0.finish_read_transaction(count, committed);
    }
    pub fn available(&self) -> usize {
        self.0.available()
    }
    pub fn space(&self) -> usize {
        self.0.space()
    }
}

/// 共享管道内部状态
struct PipeInner {
    /// 环形缓冲区
    buffer: Vec<u8>,
    /// 缓冲区容量
    capacity: usize,
    /// 读位置（head）
    read_pos: usize,
    /// 当前数据长度
    len: usize,
    /// A reader has detached a prefix for a faultable copyout.  While set,
    /// other readers must leave the prefix untouched; this replaces the old
    /// lock-held callback protocol and keeps usercopy/page faults out of the
    /// pipe spinlock.
    read_inflight: bool,
    /// True once any payload byte has been written into `buffer` since creation
    /// or last zero-scrub, letting unused recycled pipes skip a redundant
    /// memset while guaranteeing zero cross-pipe data residue.
    ever_written: bool,
    /// Exact lifetime charge for `buffer`'s actual capacity. Declared AFTER
    /// `buffer` so Rust's guaranteed field-drop order frees `buffer` before
    /// releasing its heap admission charge.
    buffer_charge: Option<HeapCharge>,
}

impl PipeInner {
    fn new(capacity: usize) -> Result<Self, PipeError> {
        // MEDIUM-6 FIX: Reserve fallibly before resizing so allocation failure is
        // returned to the caller instead of triggering an OOM panic.
        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(capacity)
            .map_err(|_| PipeError::NoMemory)?;
        buffer.resize(capacity, 0);

        Ok(PipeInner {
            buffer,
            capacity,
            read_pos: 0,
            len: 0,
            read_inflight: false,
            ever_written: false,
            buffer_charge: None,
        })
    }

    /// 检查缓冲区是否为空
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// 检查缓冲区是否已满
    fn is_full(&self) -> bool {
        self.len >= self.capacity
    }

    /// 可读取的字节数
    fn available(&self) -> usize {
        self.len
    }

    /// 可写入的字节数
    fn space(&self) -> usize {
        self.capacity - self.len
    }

    /// 从缓冲区读取数据
    fn read(&mut self, dst: &mut [u8]) -> usize {
        if self.read_inflight {
            return 0;
        }
        let to_read = core::cmp::min(dst.len(), self.len);
        if to_read == 0 {
            return 0;
        }

        let mut read = 0;
        while read < to_read {
            let chunk_size = core::cmp::min(to_read - read, self.capacity - self.read_pos);
            dst[read..read + chunk_size]
                .copy_from_slice(&self.buffer[self.read_pos..self.read_pos + chunk_size]);
            self.read_pos = (self.read_pos + chunk_size) % self.capacity;
            read += chunk_size;
        }

        self.len -= to_read;
        to_read
    }

    /// Copy the readable prefix into an uninitialized buffer without consuming it.
    fn peek_uninit(&self, dst: &mut [core::mem::MaybeUninit<u8>]) -> usize {
        let to_read = core::cmp::min(dst.len(), self.len);
        let mut copied = 0usize;
        let mut pos = self.read_pos;
        while copied < to_read {
            let chunk = core::cmp::min(to_read - copied, self.capacity - pos);
            // SAFETY: `pos + chunk <= self.capacity == self.buffer.len()` and
            // `copied + chunk <= dst.len()`; source and destination do not overlap.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    self.buffer.as_ptr().add(pos),
                    dst.as_mut_ptr().add(copied).cast::<u8>(),
                    chunk,
                );
            }
            pos = (pos + chunk) % self.capacity;
            copied += chunk;
        }
        to_read
    }

    #[inline]
    fn begin_read_transaction_uninit(
        &mut self,
        dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<usize> {
        if self.read_inflight || self.len == 0 {
            return None;
        }
        let count = self.peek_uninit(dst);
        if count == 0 {
            return None;
        }
        self.read_inflight = true;
        Some(count)
    }

    /// Copy the readable prefix without consuming it.
    fn peek(&self, dst: &mut [u8]) -> usize {
        let to_read = core::cmp::min(dst.len(), self.len);
        let mut copied = 0usize;
        let mut pos = self.read_pos;
        while copied < to_read {
            let chunk = core::cmp::min(to_read - copied, self.capacity - pos);
            dst[copied..copied + chunk].copy_from_slice(&self.buffer[pos..pos + chunk]);
            pos = (pos + chunk) % self.capacity;
            copied += chunk;
        }
        to_read
    }

    /// Consume an already-peeked prefix after its copyout commit succeeds.
    fn consume(&mut self, count: usize) {
        debug_assert!(count <= self.len);
        let count = count.min(self.len);
        self.read_pos = (self.read_pos + count) % self.capacity;
        self.len -= count;
    }

    #[inline]
    fn begin_read_transaction(&mut self, dst: &mut [u8]) -> Option<usize> {
        if self.read_inflight || self.len == 0 {
            return None;
        }
        let count = self.peek(dst);
        if count == 0 {
            return None;
        }
        self.read_inflight = true;
        Some(count)
    }

    #[inline]
    fn finish_read_transaction(&mut self, count: usize, committed: bool) {
        if self.read_inflight {
            if committed {
                self.consume(count);
            }
            self.read_inflight = false;
        }
    }

    /// 向缓冲区写入数据
    fn write(&mut self, src: &[u8]) -> usize {
        let to_write = core::cmp::min(src.len(), self.space());
        if to_write == 0 {
            return 0;
        }
        if self.len == 0 {
            self.read_pos = 0;
        }

        let write_pos = (self.read_pos + self.len) % self.capacity;
        let mut written = 0;
        let mut pos = write_pos;

        while written < to_write {
            let chunk_size = core::cmp::min(to_write - written, self.capacity - pos);
            self.buffer[pos..pos + chunk_size].copy_from_slice(&src[written..written + chunk_size]);
            pos = (pos + chunk_size) % self.capacity;
            written += chunk_size;
        }

        self.len += to_write;
        self.ever_written = true;
        to_write
    }
}

/// 管道对象
pub struct Pipe {
    /// 管道ID
    id: PipeId,
    /// 内部状态（受锁保护）. Lock-order invariant: never taken with a PCB held.
    /// Its holders arm and wake wait queues, which take PROCESS_TABLE, so a
    /// PCB -> `inner` edge would close a cycle with any PROCESS_TABLE -> PCB
    /// scan (the reason the end counts live outside it).
    inner: Mutex<PipeInner>,
    /// Mirror of `inner.len` with READ_INFLIGHT set during exclusive copyout.
    /// Writers and FIONREAD still count reserved bytes as buffered.
    buffer_state: AtomicUsize,
    /// Logical pipe capacity reported by `F_GETPIPE_SZ` (64 KiB on `scale >= 2`,
    /// 16 KiB on 1x, or resized value after `F_SETPIPE_SZ`).
    capacity: AtomicUsize,
    /// Currently allocated backing ring size (mirrors `inner.capacity`, e.g.
    /// starts at 16 KiB and lazily grows to `capacity` on first large write).
    backing_capacity: AtomicUsize,
    /// Set when demand-growing backing up to `capacity` fails under heap
    /// admission pressure so `poll`/`epoll` reports `POLLOUT` against
    /// `backing_capacity` instead of spinning `POLLOUT -> EAGAIN`. Cleared on
    /// reader drain, successful grow, `set_capacity`, or recycle.
    grow_oom_capped: core::sync::atomic::AtomicBool,
    /// Last CPU observed writing to this pipe (`u8::MAX` = unknown).
    /// Used by `smp_pre_park_read_poll` to skip spinning when reader and writer
    /// share the same CPU (spinning would starve the co-located writer).
    last_writer_cpu: core::sync::atomic::AtomicU8,
    /// Last CPU observed reading from this pipe (`u8::MAX` = unknown).
    last_reader_cpu: core::sync::atomic::AtomicU8,
    /// Adaptive miss-backoff counter for reader pre-park polling.
    read_spin_skip: core::sync::atomic::AtomicU8,
    /// Adaptive miss-backoff counter for writer pre-park polling.
    write_spin_skip: core::sync::atomic::AtomicU8,
    /// Each original end is one open description; duplicates share its status.
    read_status: AtomicU32,
    write_status: AtomicU32,
    /// Open read and write ends (读端/写端引用计数). Lock-order fix (2026-10-21):
    /// atomics outside `inner`, so `duplicate` (reached with a PCB held, and in
    /// fork with two PCBs and both fd tables held) never takes the pipe lock,
    /// whose holders call into wait queues that take PROCESS_TABLE (a three-way
    /// deadlock with any PROCESS_TABLE -> PCB scan). A duplicate starts from a
    /// live end, so the count only goes from >= 1 to >= 2 there and needs no
    /// wake. The decrement and every zero check stay under `inner`, so EOF and
    /// EPIPE keep their ordering against blocked readers and writers.
    readers: AtomicUsize,
    writers: AtomicUsize,
    /// 等待读取的进程队列
    read_wait: WaitQueue,
    /// 等待写入的进程队列
    write_wait: WaitQueue,
    /// Monotonic epoch bumped (while holding `self.inner`) whenever free write
    /// space increases (read commit, backing growth, or `F_SETPIPE_SZ` grow).
    /// Bounds baton-passing by unsatisfiable atomic (`<= PIPE_BUF`) writers to
    /// at most once per space-freeing event, preventing ping-pong livelock when
    /// multiple large atomic writers sleep behind insufficient free space while
    /// still waking smaller queued writers immediately.
    write_wake_epoch: AtomicU64,
    /// Allocator token used to reconstruct a raw poll strong owner without
    /// erasing the Arc allocator.
    arc_allocator: PipeArcAllocator,
}

/// Private buffer + charge owner used across the remaining fallible Arc setup.
/// Field order guarantees the buffer is freed before its charge is released on
/// every rollback path.
struct PreparedPipeStorage {
    inner: PipeInner,
    buffer_charge: HeapCharge,
}

// ============================================================================
// Bounded per-CPU 4 KiB pipe buffer recycle pool (P10-4)
// ============================================================================

const PIPE_STORAGE_POOL_CAP: usize = 4;

// ============================================================================
// In-flight write-baton handoff table for job-control (`SIGSTOP`) stops
// ============================================================================

const INFLIGHT_WRITE_BATON_CAP: usize = 32;

struct InflightWriteBatonSlot {
    pid: kernel_core::ProcessId,
    generation: u64,
    pipe: Option<PipeWeak>,
}

impl InflightWriteBatonSlot {
    const fn empty() -> Self {
        Self {
            pid: 0,
            generation: 0,
            pipe: None,
        }
    }
}

static INFLIGHT_WRITE_BATONS: Mutex<[InflightWriteBatonSlot; INFLIGHT_WRITE_BATON_CAP]> =
    Mutex::new([const { InflightWriteBatonSlot::empty() }; INFLIGHT_WRITE_BATON_CAP]);
static INFLIGHT_WRITE_BATON_COUNT: AtomicUsize = AtomicUsize::new(0);
static JOB_STOP_HOOK_INIT: spin::Once<()> = spin::Once::new();

fn ensure_job_stop_hook_registered() {
    JOB_STOP_HOOK_INIT.call_once(|| {
        kernel_core::process::register_job_stop_hook(on_process_job_stopped);
    });
}

/// Register an in-flight write baton without dropping any `PipeWeak` while
/// holding `INFLIGHT_WRITE_BATONS` (or caller's `WaitQueue`/`Process` locks).
/// Returns `Ok(displaced_weak)` on success or `Err(unused_weak)` if the table is full.
fn register_inflight_write_baton_no_drop(
    pid: kernel_core::ProcessId,
    generation: u64,
    pipe: PipeWeak,
) -> Result<Option<PipeWeak>, PipeWeak> {
    let mut table = INFLIGHT_WRITE_BATONS.lock();
    for slot in table.iter_mut() {
        if slot.pipe.is_some() && slot.pid == pid {
            slot.generation = generation;
            return Ok(slot.pipe.replace(pipe));
        }
    }
    for slot in table.iter_mut() {
        if slot.pipe.is_none() {
            slot.pid = pid;
            slot.generation = generation;
            slot.pipe = Some(pipe);
            INFLIGHT_WRITE_BATON_COUNT.fetch_add(1, Ordering::Release);
            return Ok(None);
        }
    }
    Err(pipe)
}

struct InflightBatonGuard;

impl Drop for InflightBatonGuard {
    #[inline]
    fn drop(&mut self) {
        clear_inflight_write_baton_for_current();
    }
}

fn clear_inflight_write_baton_for_current() {
    if INFLIGHT_WRITE_BATON_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let Some(pid) = current_pid() else {
        return;
    };
    let mut removed: [Option<PipeWeak>; INFLIGHT_WRITE_BATON_CAP] =
        [const { None }; INFLIGHT_WRITE_BATON_CAP];
    let mut count = 0usize;
    {
        let mut table = INFLIGHT_WRITE_BATONS.lock();
        for slot in table.iter_mut() {
            if slot.pipe.is_some() && slot.pid == pid {
                removed[count] = slot.pipe.take();
                slot.pid = 0;
                slot.generation = 0;
                count += 1;
            }
        }
        if count > 0 {
            INFLIGHT_WRITE_BATON_COUNT.fetch_sub(count, Ordering::Release);
        }
    }
    for weak in removed.into_iter().take(count) {
        drop(weak);
    }
}

fn on_process_job_stopped(pid: kernel_core::ProcessId) {
    if INFLIGHT_WRITE_BATON_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut matched: [Option<PipeWeak>; INFLIGHT_WRITE_BATON_CAP] =
        [const { None }; INFLIGHT_WRITE_BATON_CAP];
    let mut count = 0usize;
    {
        let mut table = INFLIGHT_WRITE_BATONS.lock();
        for slot in table.iter_mut() {
            if slot.pipe.is_some() && slot.pid == pid {
                matched[count] = slot.pipe.take();
                slot.pid = 0;
                slot.generation = 0;
                count += 1;
            }
        }
        if count > 0 {
            INFLIGHT_WRITE_BATON_COUNT.fetch_sub(count, Ordering::Release);
        }
    }
    for weak in matched.into_iter().take(count).flatten() {
        if let Some(pipe) = weak.upgrade() {
            OwnedPipe(&pipe).pass_on_write_wake();
        }
    }
}
const PIPE_STORAGE_POOL_GLOBAL_CAP: usize = 8;

enum RecycledPipeEntry {
    Arc(PipeArc),
    Storage(PreparedPipeStorage),
}

impl RecycledPipeEntry {
    #[inline]
    fn owner_key(&self) -> usize {
        match self {
            Self::Arc(pipe) => pipe
                .inner
                .lock()
                .buffer_charge
                .as_ref()
                .map_or(0, HeapCharge::owner_key),
            Self::Storage(s) => s.buffer_charge.owner_key(),
        }
    }

    #[inline]
    fn drop_without_repush(mut self) {
        if let Self::Arc(ref mut pipe) = self {
            if let Some(p) = Arc::get_mut(pipe) {
                let (buf, charge) = {
                    let mut inner = p.inner.lock();
                    (
                        core::mem::take(&mut inner.buffer),
                        inner.buffer_charge.take(),
                    )
                };
                drop(buf);
                drop(charge);
            }
        }
        drop(self);
    }
}

#[repr(align(64))]
struct PerCpuPipeStoragePool {
    count: AtomicUsize,
    entries: Mutex<[Option<RecycledPipeEntry>; PIPE_STORAGE_POOL_CAP]>,
}

impl PerCpuPipeStoragePool {
    const fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            entries: Mutex::new([const { None }; PIPE_STORAGE_POOL_CAP]),
        }
    }
}

static PIPE_STORAGE_POOLS: [PerCpuPipeStoragePool; kernel_core::MAX_CPUS] =
    [const { PerCpuPipeStoragePool::new() }; kernel_core::MAX_CPUS];
static PIPE_STORAGE_POOL_TOTAL: AtomicUsize = AtomicUsize::new(0);
static PIPE_STORAGE_RECLAIM_REG: spin::Once<()> = spin::Once::new();

#[inline]
fn pipe_pool_cpu_idx() -> usize {
    #[cfg(target_os = "none")]
    {
        kernel_core::current_cpu_id().min(kernel_core::MAX_CPUS - 1)
    }
    #[cfg(not(target_os = "none"))]
    {
        0
    }
}

/// Non-blocking heap-admission reclaim callback: drains all cached 4 KiB pipe
/// buffers across all per-CPU slots so `HeapClass::Pipe` and global heap
/// pressure never fail prematurely due to parked pipe buffers.
pub(crate) fn drain_all_recycled_pipe_storage() -> usize {
    if PIPE_STORAGE_POOL_TOTAL.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let mut reclaimed = 0usize;
    for slot in &PIPE_STORAGE_POOLS {
        if slot.count.load(Ordering::Acquire) == 0 {
            continue;
        }
        let mut drained: [Option<RecycledPipeEntry>; PIPE_STORAGE_POOL_CAP] =
            [const { None }; PIPE_STORAGE_POOL_CAP];
        let mut local_count = 0usize;
        if let Some(mut entries) = slot.entries.try_lock() {
            for entry in entries.iter_mut() {
                if let Some(storage) = entry.take() {
                    drained[local_count] = Some(storage);
                    local_count += 1;
                }
            }
            if local_count != 0 {
                slot.count.fetch_sub(local_count, Ordering::AcqRel);
                PIPE_STORAGE_POOL_TOTAL.fetch_sub(local_count, Ordering::AcqRel);
            }
        }
        // Drop outside pool lock (frees buffer before releasing HeapCharge).
        for item in drained.iter_mut().take(local_count) {
            if let Some(entry) = item.take() {
                entry.drop_without_repush();
            }
            reclaimed += 1;
        }
    }
    reclaimed
}

/// Per-owner heap-cache drain callback invoked on process reap: drains every
/// parked 4 KiB pipe buffer whose `HeapCharge` belongs to `owner_key` so an
/// exiting process releases its `Arc<HeapOwner>` reference, UID/Pipe quota,
/// and global pool slots immediately.
pub(crate) fn drain_recycled_pipe_storage_for_owner(owner_key: usize) -> usize {
    if owner_key == 0 || PIPE_STORAGE_POOL_TOTAL.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let mut reclaimed = 0usize;
    for slot in &PIPE_STORAGE_POOLS {
        if slot.count.load(Ordering::Acquire) == 0 {
            continue;
        }
        let mut drained: [Option<RecycledPipeEntry>; PIPE_STORAGE_POOL_CAP] =
            [const { None }; PIPE_STORAGE_POOL_CAP];
        let mut local_count = 0usize;
        {
            let mut entries = slot.entries.lock();
            for entry in entries.iter_mut() {
                let matches = entry.as_ref().is_some_and(|s| s.owner_key() == owner_key);
                if matches {
                    if let Some(storage) = entry.take() {
                        drained[local_count] = Some(storage);
                        local_count += 1;
                    }
                }
            }
            if local_count != 0 {
                slot.count.fetch_sub(local_count, Ordering::AcqRel);
                PIPE_STORAGE_POOL_TOTAL.fetch_sub(local_count, Ordering::AcqRel);
            }
        }
        // Drop outside pool lock (frees buffer before releasing HeapCharge).
        for item in drained.iter_mut().take(local_count) {
            if let Some(entry) = item.take() {
                entry.drop_without_repush();
            }
            reclaimed += 1;
        }
    }
    reclaimed
}

fn try_pop_recycled_pipe_entry(owner_key: usize) -> Option<RecycledPipeEntry> {
    if owner_key == 0 || PIPE_STORAGE_POOL_TOTAL.load(Ordering::Acquire) == 0 {
        return None;
    }
    let local = pipe_pool_cpu_idx();
    let try_slot = |idx: usize| -> Option<RecycledPipeEntry> {
        let slot = &PIPE_STORAGE_POOLS[idx];
        if slot.count.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut entries = slot.entries.try_lock()?;
        for entry in entries.iter_mut() {
            let matches = entry.as_ref().is_some_and(|s| s.owner_key() == owner_key);
            if matches {
                let taken = entry.take();
                if taken.is_some() {
                    slot.count.fetch_sub(1, Ordering::AcqRel);
                    PIPE_STORAGE_POOL_TOTAL.fetch_sub(1, Ordering::AcqRel);
                }
                return taken;
            }
        }
        None
    };

    if let Some(hit) = try_slot(local) {
        return Some(hit);
    }
    #[cfg(target_os = "none")]
    {
        let online = kernel_core::online_cpu_mask();
        let mut mask = online & !(1u64 << local);
        while mask != 0 {
            let cpu = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if cpu < kernel_core::MAX_CPUS {
                if let Some(hit) = try_slot(cpu) {
                    return Some(hit);
                }
            }
        }
    }
    None
}

fn try_reserve_pipe_pool_slot() -> bool {
    let mut cur = PIPE_STORAGE_POOL_TOTAL.load(Ordering::Acquire);
    loop {
        if cur >= PIPE_STORAGE_POOL_GLOBAL_CAP {
            return false;
        }
        match PIPE_STORAGE_POOL_TOTAL.compare_exchange_weak(
            cur,
            cur + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                PIPE_STORAGE_RECLAIM_REG.call_once(|| {
                    mm::heap_admission::register_cache_reclaim_callback(
                        drain_all_recycled_pipe_storage,
                    );
                    mm::heap_admission::register_owner_cache_drain_callback(
                        drain_recycled_pipe_storage_for_owner,
                    );
                });
                return true;
            }
            Err(actual) => cur = actual,
        }
    }
}

fn try_push_recycled_pipe_arc(mut pipe: PipeArc) {
    let arc_owner = Arc::allocator(&pipe).owner_key();
    let Some(p) = Arc::get_mut(&mut pipe) else {
        drop(pipe);
        return;
    };
    let backing_cap = DEFAULT_PIPE_CAPACITY;
    {
        let mut inner = p.inner.lock();
        let owner_key = inner
            .buffer_charge
            .as_ref()
            .map_or(0, HeapCharge::owner_key);
        // Require the `PipeArc` allocator charge and buffer charge to belong to
        // the SAME `HeapOwner` (if another process resized or grew this pipe,
        // drop the `PipeArc` now so the original owner's `arc_charge` is
        // released immediately instead of being pinned).
        if owner_key == 0
            || arc_owner != owner_key
            || mm::heap_admission::current_owner_key() != owner_key
            || inner.capacity != backing_cap
            || inner.buffer.len() != backing_cap
            || inner.buffer.capacity() != backing_cap
        {
            drop(inner);
            drop(pipe);
            return;
        }
        if inner.ever_written {
            inner.buffer.fill(0);
            inner.ever_written = false;
        }
        inner.read_pos = 0;
        inner.len = 0;
        inner.read_inflight = false;
    }
    p.capacity
        .store(runtime_default_pipe_capacity(), Ordering::Relaxed);
    p.backing_capacity.store(backing_cap, Ordering::Relaxed);
    p.grow_oom_capped.store(false, Ordering::Relaxed);
    p.buffer_state.store(0, Ordering::Relaxed);
    p.read_status.store(0, Ordering::Relaxed);
    p.write_status.store(0, Ordering::Relaxed);
    p.readers.store(1, Ordering::Relaxed);
    p.writers.store(1, Ordering::Relaxed);
    p.write_wake_epoch.store(1, Ordering::Relaxed);

    if !try_reserve_pipe_pool_slot() {
        RecycledPipeEntry::Arc(pipe).drop_without_repush();
        return;
    }
    let slot = &PIPE_STORAGE_POOLS[pipe_pool_cpu_idx()];
    if let Some(mut entries) = slot.entries.try_lock() {
        for entry in entries.iter_mut() {
            if entry.is_none() {
                *entry = Some(RecycledPipeEntry::Arc(pipe));
                // lint-fetch-add: allow (bounded per-CPU pipe storage pool count <= PIPE_STORAGE_POOL_CAP)
                slot.count.fetch_add(1, Ordering::AcqRel);
                return;
            }
        }
    }
    PIPE_STORAGE_POOL_TOTAL.fetch_sub(1, Ordering::AcqRel);
    RecycledPipeEntry::Arc(pipe).drop_without_repush();
}

fn try_push_recycled_pipe_storage(mut storage: PreparedPipeStorage) {
    let backing_cap = DEFAULT_PIPE_CAPACITY;
    let owner_key = storage.buffer_charge.owner_key();
    if owner_key == 0 || mm::heap_admission::current_owner_key() != owner_key {
        return;
    }
    if storage.inner.capacity != backing_cap
        || storage.inner.buffer.len() != backing_cap
        || storage.inner.buffer.capacity() != backing_cap
    {
        return;
    }
    if !try_reserve_pipe_pool_slot() {
        return;
    }

    // Security: zero the entire 4 KiB buffer before caching whenever any byte
    // was written so no payload byte from a closed pipe can survive into a future pipe.
    if storage.inner.ever_written {
        storage.inner.buffer.fill(0);
        storage.inner.ever_written = false;
    }
    storage.inner.read_pos = 0;
    storage.inner.len = 0;
    storage.inner.read_inflight = false;

    let slot = &PIPE_STORAGE_POOLS[pipe_pool_cpu_idx()];
    if let Some(mut entries) = slot.entries.try_lock() {
        for entry in entries.iter_mut() {
            if entry.is_none() {
                *entry = Some(RecycledPipeEntry::Storage(storage));
                // lint-fetch-add: allow (bounded per-CPU pipe storage pool count <= PIPE_STORAGE_POOL_CAP)
                slot.count.fetch_add(1, Ordering::AcqRel);
                return;
            }
        }
    }
    PIPE_STORAGE_POOL_TOTAL.fetch_sub(1, Ordering::AcqRel);
    drop(storage);
}

impl Drop for Pipe {
    fn drop(&mut self) {
        let backing_cap = DEFAULT_PIPE_CAPACITY;
        let (buf_and_charge, recycled) = {
            let mut inner = self.inner.lock();
            if let Some(charge) = inner.buffer_charge.take() {
                let owner_key = charge.owner_key();
                if owner_key != 0
                    && mm::heap_admission::current_owner_key() == owner_key
                    && PIPE_STORAGE_POOL_TOTAL.load(Ordering::Acquire)
                        < PIPE_STORAGE_POOL_GLOBAL_CAP
                    && inner.capacity == backing_cap
                    && inner.buffer.len() == backing_cap
                    && inner.buffer.capacity() == backing_cap
                {
                    let buffer = core::mem::take(&mut inner.buffer);
                    let ever_written = inner.ever_written;
                    inner.capacity = 0;
                    inner.read_pos = 0;
                    inner.len = 0;
                    inner.read_inflight = false;
                    inner.ever_written = false;
                    (
                        None,
                        Some(PreparedPipeStorage {
                            inner: PipeInner {
                                buffer,
                                capacity: backing_cap,
                                read_pos: 0,
                                len: 0,
                                read_inflight: false,
                                ever_written,
                                buffer_charge: None,
                            },
                            buffer_charge: charge,
                        }),
                    )
                } else {
                    let buf = core::mem::take(&mut inner.buffer);
                    (Some((buf, charge)), None)
                }
            } else {
                (None, None)
            }
        };
        if let Some(storage) = recycled {
            try_push_recycled_pipe_storage(storage);
        } else if let Some((buf, charge)) = buf_and_charge {
            // Non-recycled path: free buffer strictly BEFORE dropping `charge`.
            drop(buf);
            drop(charge);
        }
    }
}

impl Pipe {
    /// 创建新管道（逻辑容量可大于初始 backing 容量，按需首次超写时透明扩容至逻辑容量）
    fn new(
        id: PipeId,
        logical_capacity: usize,
        mut storage: PreparedPipeStorage,
        arc_allocator: PipeArcAllocator,
    ) -> Self {
        ensure_job_stop_hook_registered();
        let backing_capacity = storage.inner.capacity;
        storage.inner.buffer_charge = Some(storage.buffer_charge);
        Pipe {
            id,
            inner: Mutex::new(storage.inner),
            buffer_state: AtomicUsize::new(0),
            capacity: AtomicUsize::new(logical_capacity),
            backing_capacity: AtomicUsize::new(backing_capacity),
            grow_oom_capped: core::sync::atomic::AtomicBool::new(false),
            last_writer_cpu: core::sync::atomic::AtomicU8::new(u8::MAX),
            last_reader_cpu: core::sync::atomic::AtomicU8::new(u8::MAX),
            read_spin_skip: core::sync::atomic::AtomicU8::new(0),
            write_spin_skip: core::sync::atomic::AtomicU8::new(0),
            read_status: AtomicU32::new(0),
            write_status: AtomicU32::new(0),
            readers: AtomicUsize::new(1),
            writers: AtomicUsize::new(1),
            read_wait: WaitQueue::new(HeapClass::Pipe),
            write_wait: WaitQueue::new(HeapClass::Pipe),
            write_wake_epoch: AtomicU64::new(1),
            arc_allocator,
        }
    }

    /// Current pipe logical capacity in bytes (`fcntl(F_GETPIPE_SZ)`).
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity.load(Ordering::Acquire)
    }

    /// Effective writable ceiling observed by `poll`/`epoll`: equals logical
    /// `capacity` normally, or `backing_capacity` while `grow_oom_capped` is
    /// latched so `POLLOUT -> EAGAIN` never spins under heap pressure.
    #[inline]
    fn effective_poll_write_capacity(&self) -> usize {
        if self.grow_oom_capped.load(Ordering::Acquire) {
            self.backing_capacity.load(Ordering::Acquire)
        } else {
            self.capacity.load(Ordering::Acquire)
        }
    }

    #[inline]
    fn clear_grow_oom_cap(&self) {
        if self.grow_oom_capped.load(Ordering::Relaxed) {
            self.grow_oom_capped.store(false, Ordering::Release);
        }
    }
}

impl OwnedPipe<'_> {
    /// Demand-grow the backing ring buffer up to `target` (typically
    /// `self.capacity()`, e.g. 16 KiB -> 64 KiB on first large write, mirroring
    /// Linux's on-demand pipe page allocation). Returns `true` iff the backing
    /// buffer grew; on OOM or concurrent `read_inflight` returns `false` so
    /// callers gracefully fall back to the existing 16 KiB ring.
    fn try_grow_backing_to(&self, target: usize) -> bool {
        if target > MAX_PIPE_CAPACITY {
            return false;
        }
        {
            let inner = self.inner.lock();
            if inner.capacity >= target || inner.read_inflight {
                return false;
            }
        }
        let Ok(est_bytes) = vec_charge_bytes::<u8>(target) else {
            self.grow_oom_capped.store(true, Ordering::Release);
            return false;
        };
        let Ok(mut reservation) = try_reserve_heap(HeapClass::Pipe, est_bytes) else {
            self.grow_oom_capped.store(true, Ordering::Release);
            return false;
        };
        let mut new_buf = Vec::new();
        if new_buf.try_reserve_exact(target).is_err() {
            self.grow_oom_capped.store(true, Ordering::Release);
            return false;
        }
        new_buf.resize(target, 0);
        let Ok(actual_bytes) = vec_charge_bytes::<u8>(new_buf.capacity()) else {
            self.grow_oom_capped.store(true, Ordering::Release);
            return false;
        };
        if actual_bytes != est_bytes && reservation.resize(actual_bytes).is_err() {
            self.grow_oom_capped.store(true, Ordering::Release);
            return false;
        }
        let Ok(new_charge) = reservation.commit() else {
            self.grow_oom_capped.store(true, Ordering::Release);
            return false;
        };
        let (old_buf, old_charge) = {
            let mut inner = self.inner.lock();
            let logical = self.capacity.load(Ordering::Acquire);
            if inner.capacity >= target || inner.read_inflight || logical < target {
                drop(inner);
                drop(new_buf);
                drop(new_charge);
                return false;
            }
            let old_cap = inner.capacity;
            let len = inner.len;
            if len > 0 {
                let first = core::cmp::min(len, old_cap - inner.read_pos);
                new_buf[..first]
                    .copy_from_slice(&inner.buffer[inner.read_pos..inner.read_pos + first]);
                if len > first {
                    new_buf[first..len].copy_from_slice(&inner.buffer[..len - first]);
                }
            }
            let old_buf = core::mem::replace(&mut inner.buffer, new_buf);
            let old_charge = inner.buffer_charge.replace(new_charge);
            inner.capacity = target;
            inner.read_pos = 0;
            if len > 0 {
                inner.ever_written = true;
            }
            self.backing_capacity.store(target, Ordering::Release);
            self.grow_oom_capped.store(false, Ordering::Release);
            self.bump_write_wake_epoch();
            (old_buf, old_charge)
        };
        drop(old_buf);
        drop(old_charge);
        if self.wake_one_write_waiter() {
            kernel_core::flush_wake_kicks_or_preempt();
        }
        self.notify_wait_key();
        true
    }

    /// Resize the pipe ring buffer (`fcntl(F_SETPIPE_SZ)`), rounding up to a
    /// power-of-two page multiple in `[PIPE_BUF, MAX_PIPE_CAPACITY]`.
    pub fn set_capacity(&self, requested: usize) -> Result<usize, PipeError> {
        let rounded = requested
            .max(PIPE_BUF)
            .checked_next_power_of_two()
            .ok_or(PipeError::InvalidCapacity)?;
        if rounded > MAX_PIPE_CAPACITY {
            return Err(PipeError::InvalidCapacity);
        }
        {
            let inner = self.inner.lock();
            if inner.read_inflight || rounded < inner.len {
                return Err(PipeError::Busy);
            }
            if rounded == inner.capacity {
                self.capacity.store(rounded, Ordering::Release);
                self.grow_oom_capped.store(false, Ordering::Release);
                return Ok(rounded);
            }
        }

        // Reserve and allocate the replacement ring buffer strictly outside `inner`.
        let est_bytes = vec_charge_bytes::<u8>(rounded).map_err(|_| PipeError::NoMemory)?;
        let mut reservation =
            try_reserve_heap(HeapClass::Pipe, est_bytes).map_err(|_| PipeError::NoMemory)?;
        let mut new_buf = Vec::new();
        new_buf
            .try_reserve_exact(rounded)
            .map_err(|_| PipeError::NoMemory)?;
        new_buf.resize(rounded, 0);
        let actual_bytes =
            vec_charge_bytes::<u8>(new_buf.capacity()).map_err(|_| PipeError::NoMemory)?;
        if actual_bytes != est_bytes {
            reservation
                .resize(actual_bytes)
                .map_err(|_| PipeError::NoMemory)?;
        }
        let new_charge = reservation.commit().map_err(|_| PipeError::NoMemory)?;

        let (old_buf, old_charge, grew) = {
            let mut inner = self.inner.lock();
            if inner.read_inflight || rounded < inner.len {
                drop(inner);
                drop(new_buf);
                drop(new_charge);
                return Err(PipeError::Busy);
            }
            let old_cap = inner.capacity;
            if rounded == old_cap {
                self.capacity.store(rounded, Ordering::Release);
                self.grow_oom_capped.store(false, Ordering::Release);
                drop(inner);
                drop(new_buf);
                drop(new_charge);
                return Ok(rounded);
            }
            // Linearize currently buffered unread bytes into `new_buf[0..len]`.
            let len = inner.len;
            if len > 0 {
                let first = core::cmp::min(len, old_cap - inner.read_pos);
                new_buf[..first]
                    .copy_from_slice(&inner.buffer[inner.read_pos..inner.read_pos + first]);
                if len > first {
                    new_buf[first..len].copy_from_slice(&inner.buffer[..len - first]);
                }
            }
            let old_buf = core::mem::replace(&mut inner.buffer, new_buf);
            let old_charge = inner.buffer_charge.replace(new_charge);
            inner.capacity = rounded;
            inner.read_pos = 0;
            if len > 0 {
                inner.ever_written = true;
            }
            self.backing_capacity.store(rounded, Ordering::Release);
            self.capacity.store(rounded, Ordering::Release);
            self.grow_oom_capped.store(false, Ordering::Release);
            let grew = rounded > old_cap;
            if grew {
                self.bump_write_wake_epoch();
            }
            (old_buf, old_charge, grew)
        };
        // Free old buffer strictly BEFORE releasing its admission charge.
        drop(old_buf);
        drop(old_charge);
        if grew {
            if self.wake_one_write_waiter() {
                kernel_core::flush_wake_kicks_or_preempt();
            }
            kernel_core::wait_key::notify_wait_key(kernel_core::wait_key::WaitKey::Pipe(self.id));
        }
        Ok(rounded)
    }
}

impl Pipe {
    #[inline]
    fn record_writer_cpu(&self) {
        #[cfg(target_os = "none")]
        {
            self.last_writer_cpu.store(
                kernel_core::current_cpu_id().min(254) as u8,
                Ordering::Relaxed,
            );
        }
    }

    #[inline]
    fn record_reader_cpu(&self) {
        self.clear_grow_oom_cap();
        #[cfg(target_os = "none")]
        {
            self.last_reader_cpu.store(
                kernel_core::current_cpu_id().min(254) as u8,
                Ordering::Relaxed,
            );
        }
    }

    /// Bounded SMP pre-park adaptive poll for pipe readers: when a peer writer
    /// is actively producing on another vCPU (e.g., 2-vCPU pipe ping-pong),
    /// polling `buffer_state` / `writers` for up to ~48k TSC cycles avoids a
    /// full `enter_blocked` -> `hlt` -> APIC IPI roundtrip while yielding
    /// immediately on same-CPU co-location, adaptive miss backoff, `need_resched`,
    /// signals, data arrival, or EOF.
    #[cfg(target_os = "none")]
    #[inline]
    fn smp_pre_park_read_poll(&self) -> bool {
        if kernel_core::num_online_cpus() <= 1 {
            return false;
        }
        let this_cpu = kernel_core::current_cpu_id().min(254) as u8;
        self.last_reader_cpu.store(this_cpu, Ordering::Relaxed);
        // Never spin when the peer writer last ran on THIS same CPU: spinning
        // only delays handing the CPU over to the co-located writer (~20+ us).
        if self.last_writer_cpu.load(Ordering::Relaxed) == this_cpu {
            return false;
        }
        let skip = self.read_spin_skip.load(Ordering::Relaxed);
        if skip > 0 {
            self.read_spin_skip.store(skip - 1, Ordering::Relaxed);
            return false;
        }
        const PIPE_SPIN_TSC_BUDGET: u64 = 48_000;
        const PIPE_SPIN_MAX_ITERS: usize = 4_096;
        let spin_start = kernel_core::time::read_tsc();
        for iter in 0..PIPE_SPIN_MAX_ITERS {
            if self.can_read_now() || self.read_wait.is_closed() {
                self.read_spin_skip.store(0, Ordering::Relaxed);
                return true;
            }
            if kernel_core::current_cpu_need_resched() {
                return false;
            }
            if (iter & 31) == 31 {
                if let Some(pid) = current_pid() {
                    if wait_should_abort(pid)
                        || kernel_core::signal::has_deliverable_signal(pid)
                        || kernel_core::syscall::has_pending_ptrace_wait_stop(pid)
                    {
                        return false;
                    }
                }
            }
            if kernel_core::time::read_tsc().saturating_sub(spin_start) >= PIPE_SPIN_TSC_BUDGET {
                self.read_spin_skip.store(8, Ordering::Relaxed);
                return false;
            }
            if (iter & 7) == 7 {
                core::hint::spin_loop();
            }
        }
        self.read_spin_skip.store(8, Ordering::Relaxed);
        false
    }

    #[cfg(not(target_os = "none"))]
    #[inline]
    fn smp_pre_park_read_poll(&self) -> bool {
        false
    }

    /// Bounded SMP pre-park adaptive poll for pipe writers when the ring is
    /// momentarily full while a peer reader drains on another vCPU.
    #[cfg(target_os = "none")]
    #[inline]
    fn smp_pre_park_write_poll(&self, needed_space: usize) -> bool {
        if kernel_core::num_online_cpus() <= 1 {
            return false;
        }
        let this_cpu = kernel_core::current_cpu_id().min(254) as u8;
        self.last_writer_cpu.store(this_cpu, Ordering::Relaxed);
        if self.last_reader_cpu.load(Ordering::Relaxed) == this_cpu {
            return false;
        }
        let skip = self.write_spin_skip.load(Ordering::Relaxed);
        if skip > 0 {
            self.write_spin_skip.store(skip - 1, Ordering::Relaxed);
            return false;
        }
        const PIPE_SPIN_TSC_BUDGET: u64 = 32_000;
        const PIPE_SPIN_MAX_ITERS: usize = 2_048;
        let spin_start = kernel_core::time::read_tsc();
        for iter in 0..PIPE_SPIN_MAX_ITERS {
            let used = self.buffered_len();
            if self
                .backing_capacity
                .load(Ordering::Acquire)
                .saturating_sub(used)
                >= needed_space
                || self.readers.load(Ordering::Acquire) == 0
                || self.write_wait.is_closed()
            {
                self.write_spin_skip.store(0, Ordering::Relaxed);
                return true;
            }
            if kernel_core::current_cpu_need_resched() {
                return false;
            }
            if (iter & 31) == 31 {
                if let Some(pid) = current_pid() {
                    if wait_should_abort(pid)
                        || kernel_core::signal::has_deliverable_signal(pid)
                        || kernel_core::syscall::has_pending_ptrace_wait_stop(pid)
                    {
                        return false;
                    }
                }
            }
            if kernel_core::time::read_tsc().saturating_sub(spin_start) >= PIPE_SPIN_TSC_BUDGET {
                self.write_spin_skip.store(8, Ordering::Relaxed);
                return false;
            }
            if (iter & 7) == 7 {
                core::hint::spin_loop();
            }
        }
        self.write_spin_skip.store(8, Ordering::Relaxed);
        false
    }

    #[cfg(not(target_os = "none"))]
    #[inline]
    fn smp_pre_park_write_poll(&self, _needed_space: usize) -> bool {
        false
    }

    /// 获取管道ID
    pub fn id(&self) -> PipeId {
        self.id
    }
}

impl OwnedPipe<'_> {
    /// 从管道读取数据
    ///
    /// # Arguments
    /// * `dst` - 目标缓冲区
    /// * `flags` - 管道标志
    ///
    /// # Returns
    /// * `Ok(n)` - 成功读取n字节（0表示EOF）
    /// * `Err(WouldBlock)` - 非阻塞模式下缓冲区为空
    /// * `Err(Closed)` - 管道已关闭
    ///
    /// # Z-11 fix: Lost-wakeup race condition
    ///
    /// 使用 prepare_to_wait/finish_wait 模式防止丢失唤醒：
    /// 1. 在持有锁时调用 prepare_to_wait 加入等待队列
    /// 2. 释放锁
    /// 3. 调用 finish_wait 实际阻塞
    ///
    /// 这样即使写者在释放锁后立即唤醒，由于读者已在队列中，
    /// 唤醒信号不会丢失。
    pub fn read(&self, dst: &mut [u8], flags: PipeFlags) -> Result<usize, PipeError> {
        let mut waited = false;
        loop {
            if let Some(pid) = current_pid() {
                if kernel_core::syscall::should_interrupt_blocking_wait(pid) {
                    if waited {
                        self.pass_on_read_wake();
                    }
                    return Err(PipeError::Interrupted);
                }
            }

            // First condition pass: do not spend heap admission on a wait that
            // can complete immediately.
            {
                let mut inner = self.inner.lock();
                if inner.len > 0 && !inner.read_inflight {
                    let count = inner.read(dst);
                    self.publish_buffer_state(&inner);
                    if count > 0 {
                        self.bump_write_wake_epoch();
                    }
                    let eof_now = inner.len == 0 && self.writers.load(Ordering::Acquire) == 0;
                    drop(inner);
                    let mut woke = count > 0 && self.wake_one_write_waiter();
                    self.notify_wait_key();
                    if eof_now {
                        if self.read_wait.wake_all() > 0 {
                            woke = true;
                        }
                    } else if waited {
                        self.pass_on_read_wake();
                    }
                    if woke {
                        kernel_core::flush_wake_kicks_or_preempt();
                    }
                    return Ok(count);
                }
                if self.writers.load(Ordering::Acquire) == 0 && inner.len == 0 {
                    return Ok(0);
                }
                if flags.nonblock {
                    return Err(PipeError::WouldBlock);
                }
            }

            if !waited && self.smp_pre_park_read_poll() {
                continue;
            }

            // Allocate possible WaitQueue growth only after
            // proving the operation would block, and before re-taking Pipe.inner.
            // DISPOSITION (accept-as-is): if data races in between the
            // first pass and this reservation, the under-lock re-check below
            // returns the data and `capacity` is dropped — the reservation is
            // transient, bounded by the waiter count, and reclaimed immediately;
            // reserving-then-rechecking is the correct order (the inverse —
            // arming the wait before reserving — reintroduces the RF180-42
            // alloc-under-lock hazard this pattern exists to prevent).
            let mut capacity = self
                .read_wait
                .prepare_current_wait_capacity()
                .map_err(|_| PipeError::NoMemory)?;
            let arm = {
                let mut inner = self.inner.lock();
                if inner.len > 0 && !inner.read_inflight {
                    let count = inner.read(dst);
                    self.publish_buffer_state(&inner);
                    if count > 0 {
                        self.bump_write_wake_epoch();
                    }
                    let eof_now = inner.len == 0 && self.writers.load(Ordering::Acquire) == 0;
                    drop(inner);
                    let mut woke = count > 0 && self.wake_one_write_waiter();
                    self.notify_wait_key();
                    if eof_now {
                        if self.read_wait.wake_all() > 0 {
                            woke = true;
                        }
                    } else if waited {
                        self.pass_on_read_wake();
                    }
                    if woke {
                        kernel_core::flush_wake_kicks_or_preempt();
                    }
                    return Ok(count);
                }
                if self.writers.load(Ordering::Acquire) == 0 && inner.len == 0 {
                    return Ok(0);
                }
                if flags.nonblock {
                    return Err(PipeError::WouldBlock);
                }
                self.read_wait
                    .try_prepare_to_wait_with_capacity(&mut capacity)
            };
            drop(capacity);

            match arm {
                PrepareToWaitCapacityOutcome::Prepared(true) => {
                    self.read_wait.finish_wait();
                    waited = true;
                }
                PrepareToWaitCapacityOutcome::RetryCapacity => continue,
                PrepareToWaitCapacityOutcome::Prepared(false) => {
                    if current_pid().is_none() {
                        return Err(PipeError::NoCurrentProcess);
                    }
                    if self.read_wait.is_closed() {
                        return Err(PipeError::Closed);
                    }
                    if let Some(pid) = current_pid() {
                        if kernel_core::syscall::should_interrupt_blocking_wait(pid) {
                            if waited {
                                self.pass_on_read_wake();
                            }
                            return Err(PipeError::Interrupted);
                        }
                    }
                }
            }
        }
    }
}

impl Pipe {
    /// Non-consuming prefix copy from the pipe ring buffer (`tee(2)`).
    ///
    /// Copies up to `dst.len()` buffered bytes without advancing `read_pos` or
    /// waking writers, honoring `flags.nonblock` and RF180-42 allocation-outside-
    /// lock wait capacity preparation.
    pub fn peek(&self, dst: &mut [u8], flags: PipeFlags) -> Result<usize, PipeError> {
        if dst.is_empty() {
            return Ok(0);
        }
        let mut waited = false;
        loop {
            if let Some(pid) = current_pid() {
                if kernel_core::syscall::should_interrupt_blocking_wait(pid) {
                    if waited {
                        self.pass_on_read_wake();
                    }
                    return Err(PipeError::Interrupted);
                }
            }

            {
                let inner = self.inner.lock();
                if inner.len > 0 && !inner.read_inflight {
                    let count = inner.peek(dst);
                    drop(inner);
                    if waited {
                        self.pass_on_read_wake();
                    }
                    return Ok(count);
                }
                if self.writers.load(Ordering::Acquire) == 0 && inner.len == 0 {
                    return Ok(0);
                }
                if flags.nonblock {
                    return Err(PipeError::WouldBlock);
                }
            }

            let mut capacity = self
                .read_wait
                .prepare_current_wait_capacity()
                .map_err(|_| PipeError::NoMemory)?;
            let arm = {
                let inner = self.inner.lock();
                if inner.len > 0 && !inner.read_inflight {
                    let count = inner.peek(dst);
                    drop(inner);
                    drop(capacity);
                    if waited {
                        self.pass_on_read_wake();
                    }
                    return Ok(count);
                }
                if self.writers.load(Ordering::Acquire) == 0 && inner.len == 0 {
                    return Ok(0);
                }
                if flags.nonblock {
                    return Err(PipeError::WouldBlock);
                }
                self.read_wait
                    .try_prepare_to_wait_with_capacity(&mut capacity)
            };
            drop(capacity);

            match arm {
                PrepareToWaitCapacityOutcome::Prepared(true) => {
                    self.read_wait.finish_wait();
                    waited = true;
                }
                PrepareToWaitCapacityOutcome::RetryCapacity => continue,
                PrepareToWaitCapacityOutcome::Prepared(false) => {
                    if current_pid().is_none() {
                        return Err(PipeError::NoCurrentProcess);
                    }
                    if self.read_wait.is_closed() {
                        return Err(PipeError::Closed);
                    }
                    if let Some(pid) = current_pid() {
                        if kernel_core::syscall::should_interrupt_blocking_wait(pid) {
                            if waited {
                                self.pass_on_read_wake();
                            }
                            return Err(PipeError::Interrupted);
                        }
                    }
                }
            }
        }
    }

    /// A read wake goes to one reader (`write` and a failed commit wake
    /// one). A reader that leaves bytes behind passes it on, so a reader that
    /// slept behind it, or behind a read transaction, does not wait for the
    /// next write: after a read that waited or held a transaction, and when a
    /// woken reader returns Interrupted.
    fn pass_on_read_wake(&self) {
        let (data_left, eof_now) = {
            let inner = self.inner.lock();
            (
                inner.len > 0 && !inner.read_inflight,
                inner.len == 0 && !inner.read_inflight && self.writers.load(Ordering::Acquire) == 0,
            )
        };
        if eof_now {
            self.read_wait.wake_all();
        } else if data_left {
            self.read_wait.wake_one();
        }
    }

    /// Advance `write_wake_epoch` while holding `self.inner`. Serialized by the
    /// `inner` mutex so no atomic RMW is required on the pipe read fast path.
    /// Skips `0` (the sentinel value used by writers before their first pass).
    #[inline]
    fn bump_write_wake_epoch(&self) {
        let next = self
            .write_wake_epoch
            .load(Ordering::Relaxed)
            .wrapping_add(1);
        self.write_wake_epoch
            .store(if next == 0 { 1 } else { next }, Ordering::Release);
    }
}

impl OwnedPipe<'_> {
    /// Wake one runnable writer, atomically registering an in-flight baton
    /// handoff under the waiter's PCB lock BEFORE marking it `Ready` when
    /// additional writers remain queued, so neither SMP resume nor concurrent
    /// `SIGSTOP`/ptrace stop can race registration.
    fn wake_one_write_waiter_impl(&self, after_seqcst: bool) -> bool {
        if !after_seqcst {
            core::sync::atomic::fence(Ordering::SeqCst);
        }
        // Fast path: skip `Arc::downgrade` weak-count traffic entirely when no
        // writer is queued or arming on `write_wait`.
        if !self.write_wait.has_waiters_or_arming() {
            return false;
        }
        let mut weak_to_register: Option<PipeWeak> = Some(Arc::downgrade(self.0));
        let mut displaced_weak: Option<PipeWeak> = None;
        let mut baton_overflow = false;
        let woken = self.write_wait.wake_one_with_before_ready(
            true,
            |pid, generation, has_more_waiters| {
                if has_more_waiters {
                    if let Some(weak) = weak_to_register.take() {
                        match register_inflight_write_baton_no_drop(pid, generation, weak) {
                            Ok(prev) => displaced_weak = prev,
                            Err(unused) => {
                                weak_to_register = Some(unused);
                                baton_overflow = true;
                            }
                        }
                    }
                }
            },
        );
        // Drop any unused or displaced `PipeWeak` strictly outside WaitQueue/PCB locks.
        drop(weak_to_register);
        drop(displaced_weak);
        if baton_overflow {
            let _ = self.write_wait.wake_all();
        }
        woken.is_some()
    }

    #[inline]
    fn wake_one_write_waiter(&self) -> bool {
        self.wake_one_write_waiter_impl(false)
    }

    #[inline]
    fn wake_one_write_waiter_after_seqcst(&self) -> bool {
        self.wake_one_write_waiter_impl(true)
    }

    #[inline]
    fn finish_write_wait(&self) {
        // Keep any in-flight write baton registered across the caller's
        // subsequent `should_interrupt_blocking_wait()` call, which may park
        // this writer in a ptrace stop or tracer-approved job-control stop.
        self.write_wait.finish_wait();
    }

    /// Returns `true` when the backing ring is smaller than the pipe's logical
    /// capacity and no read transaction currently pins the ring buffer.
    /// Intentionally ignores pipe-wide `grow_oom_capped` because heap admission
    /// is per-owner: another queued writer with a different owner may succeed.
    #[inline]
    fn can_grow_backing_locked(&self, inner: &PipeInner) -> bool {
        let logical_cap = self.capacity.load(Ordering::Acquire).min(MAX_PIPE_CAPACITY);
        inner.capacity < logical_cap && !inner.read_inflight
    }

    /// Returns `true` when another queued writer can immediately make progress:
    /// either free bytes exist in the current backing ring, or the backing ring
    /// can now demand-grow toward logical `capacity`.
    #[inline]
    fn has_write_space_or_can_grow_locked(&self, inner: &PipeInner) -> bool {
        inner.space() > 0 || self.can_grow_backing_locked(inner)
    }

    /// Attempt to grow backing capacity for the current writer at most once per
    /// `write_wake_epoch` on per-owner OOM. If this writer's own heap budget
    /// fails while holding the wake baton, pass the baton once this epoch so
    /// another queued writer (potentially with a different owner) can grow it.
    fn attempt_grow_backing_for_writer(
        &self,
        logical_cap: usize,
        waited: bool,
        last_grow_oom_epoch: &mut u64,
        last_passed_epoch: &mut u64,
    ) -> bool {
        let cur_epoch = self.write_wake_epoch.load(Ordering::Acquire);
        if *last_grow_oom_epoch == cur_epoch {
            return false;
        }
        if self.try_grow_backing_to(logical_cap) {
            return true;
        }
        if self.grow_oom_capped.load(Ordering::Acquire) {
            *last_grow_oom_epoch = cur_epoch;
            if waited && *last_passed_epoch != cur_epoch {
                *last_passed_epoch = cur_epoch;
                self.pass_on_write_wake();
            }
        }
        false
    }

    /// Mirror of `pass_on_read_wake` for blocked writers: pipe reads wake a
    /// single queued writer (`wake_one`) to avoid O(N) thundering herds. A
    /// woken writer passes the baton to the next queued writer whenever free
    /// space remains (after writing, when interrupted/returning early, or when
    /// an atomic `<= PIPE_BUF` write does not fit in the freed space so a
    /// smaller queued writer can proceed).
    fn pass_on_write_wake(&self) {
        let (space_left, no_readers) = {
            let inner = self.inner.lock();
            (
                self.has_write_space_or_can_grow_locked(&inner),
                self.readers.load(Ordering::Acquire) == 0,
            )
        };
        if no_readers {
            if self.write_wait.wake_all() > 0 {
                kernel_core::flush_wake_kicks_or_preempt();
            }
        } else if space_left && self.wake_one_write_waiter() {
            kernel_core::flush_wake_kicks_or_preempt();
        }
    }

    /// Decide whether a woken atomic (`<= PIPE_BUF`) writer that cannot fit in
    /// `free_space` should pass the wake baton before re-sleeping.
    ///
    /// Each unsatisfiable atomic writer passes at most once per
    /// `write_wake_epoch`, ensuring a smaller queued writer wakes immediately
    /// while preventing ping-pong livelock when all queued writers exceed
    /// `free_space`.
    #[inline]
    fn should_pass_atomic_write_wake(
        &self,
        waited: bool,
        free_space: usize,
        last_passed_epoch: &mut u64,
    ) -> bool {
        if !waited || free_space == 0 {
            return false;
        }
        let cur_epoch = self.write_wake_epoch.load(Ordering::Acquire);
        if *last_passed_epoch != cur_epoch {
            *last_passed_epoch = cur_epoch;
            true
        } else {
            false
        }
    }

    /// Non-blocking transactional read into an uninitialized stack buffer (zero pre-zeroing).
    /// Returns `Ok(n)` on immediate read/EOF, or `Err(Pipe(WouldBlock))` when blocking is needed.
    pub fn read_nonblock_uninit_with_commit<E, F>(
        &self,
        dst: &mut [core::mem::MaybeUninit<u8>],
        mut commit: F,
    ) -> Result<usize, PipeReadTransactionError<E>>
    where
        F: FnMut(&[u8]) -> Result<(), E>,
    {
        if dst.is_empty() {
            return Ok(0);
        }
        let count = {
            let mut inner = self.inner.lock();
            if inner.len > 0 && !inner.read_inflight {
                match inner.begin_read_transaction_uninit(dst) {
                    Some(c) => {
                        self.publish_buffer_state(&inner);
                        c
                    }
                    None => return Err(PipeReadTransactionError::Pipe(PipeError::WouldBlock)),
                }
            } else if inner.len == 0 && self.writers.load(Ordering::Acquire) == 0 {
                return Ok(0);
            } else {
                return Err(PipeReadTransactionError::Pipe(PipeError::WouldBlock));
            }
        };
        // SAFETY: `begin_read_transaction_uninit` initialized `dst[..count]`.
        let slice = unsafe { core::slice::from_raw_parts(dst.as_ptr().cast::<u8>(), count) };
        let committed = commit(slice);
        let mut inner = self.inner.lock();
        match committed {
            Ok(()) => {
                inner.finish_read_transaction(count, true);
                self.publish_buffer_state(&inner);
                self.bump_write_wake_epoch();
                let data_left = inner.len > 0 && !inner.read_inflight;
                let eof_now = inner.len == 0
                    && !inner.read_inflight
                    && self.writers.load(Ordering::Acquire) == 0;
                let has_read_waiters = (data_left || eof_now) && self.read_wait.has_waiters();
                drop(inner);
                self.notify_wait_key();
                let mut woke = self.wake_one_write_waiter();
                if has_read_waiters {
                    if eof_now {
                        if self.read_wait.wake_all() > 0 {
                            woke = true;
                        }
                    } else if self.read_wait.wake_one().is_some() {
                        woke = true;
                    }
                }
                if woke {
                    kernel_core::flush_wake_kicks_or_preempt();
                }
                Ok(count)
            }
            Err(error) => {
                inner.finish_read_transaction(count, false);
                self.publish_buffer_state(&inner);
                let can_grow = self.can_grow_backing_locked(&inner);
                if can_grow {
                    self.bump_write_wake_epoch();
                }
                drop(inner);
                self.notify_wait_key();
                let mut woke = self.read_wait.wake_one().is_some();
                if can_grow && self.wake_one_write_waiter_after_seqcst() {
                    woke = true;
                }
                if woke {
                    kernel_core::flush_wake_kicks_or_preempt();
                }
                Err(PipeReadTransactionError::Commit(error))
            }
        }
    }

    /// Copy a pipe prefix to the caller's destination before advancing
    /// the ring cursor. `inner` stays locked across peek/copyout/consume, giving
    /// one atomic source transaction even with competing readers and writers.
    pub fn read_with_commit<E, F>(
        &self,
        dst: &mut [u8],
        flags: PipeFlags,
        mut commit: F,
    ) -> Result<usize, PipeReadTransactionError<E>>
    where
        F: FnMut(&[u8]) -> Result<(), E>,
    {
        if dst.is_empty() {
            return Ok(0);
        }
        let mut waited = false;
        loop {
            if waited {
                if let Some(pid) = current_pid() {
                    if kernel_core::syscall::should_interrupt_blocking_wait(pid) {
                        self.pass_on_read_wake();
                        return Err(PipeReadTransactionError::Pipe(PipeError::Interrupted));
                    }
                }
            }

            let was_empty = {
                let mut inner = self.inner.lock();
                if inner.len > 0 && !inner.read_inflight {
                    let Some(count) = inner.begin_read_transaction(dst) else {
                        continue;
                    };
                    self.publish_buffer_state(&inner);
                    drop(inner);
                    let committed = commit(&dst[..count]);
                    let mut inner = self.inner.lock();
                    match committed {
                        Ok(()) => {
                            inner.finish_read_transaction(count, true);
                            self.publish_buffer_state(&inner);
                            self.record_reader_cpu();
                            self.bump_write_wake_epoch();
                            let data_left = inner.len > 0 && !inner.read_inflight;
                            let eof_now = inner.len == 0
                                && !inner.read_inflight
                                && self.writers.load(Ordering::Acquire) == 0;
                            drop(inner);
                            self.notify_wait_key();
                            let mut woke = self.wake_one_write_waiter();
                            // Another reader may have slept on the reservation; wake all on
                            // EOF (close_write already fired) or one when unread data remains.
                            if eof_now {
                                if self.read_wait.wake_all_after_seqcst() > 0 {
                                    woke = true;
                                }
                            } else if data_left && self.read_wait.wake_one_after_seqcst().is_some()
                            {
                                woke = true;
                            }
                            if woke {
                                kernel_core::flush_wake_kicks_or_preempt();
                            }
                            return Ok(count);
                        }
                        Err(error) => {
                            inner.finish_read_transaction(count, false);
                            self.publish_buffer_state(&inner);
                            let can_grow = self.can_grow_backing_locked(&inner);
                            if can_grow {
                                self.bump_write_wake_epoch();
                            }
                            // The bytes remain available after a failed
                            // userspace commit. Wake another reader that may
                            // have observed the temporary reservation and
                            // gone to sleep, and wake a writer if backing
                            // growth is now unblocked.
                            drop(inner);
                            self.notify_wait_key();
                            let mut woke = self.read_wait.wake_one().is_some();
                            if can_grow && self.wake_one_write_waiter_after_seqcst() {
                                woke = true;
                            }
                            if woke {
                                kernel_core::flush_wake_kicks_or_preempt();
                            }
                            return Err(PipeReadTransactionError::Commit(error));
                        }
                    }
                }
                if self.writers.load(Ordering::Acquire) == 0 && inner.len == 0 {
                    return Ok(0);
                }
                if flags.nonblock {
                    return Err(PipeReadTransactionError::Pipe(PipeError::WouldBlock));
                }
                inner.len == 0
            };

            if !waited {
                if let Some(pid) = current_pid() {
                    if kernel_core::syscall::should_interrupt_blocking_wait(pid) {
                        return Err(PipeReadTransactionError::Pipe(PipeError::Interrupted));
                    }
                }
                if was_empty && self.smp_pre_park_read_poll() {
                    continue;
                }
            }

            let mut capacity = self
                .read_wait
                .prepare_current_wait_capacity()
                .map_err(|_| PipeReadTransactionError::Pipe(PipeError::NoMemory))?;
            let arm = {
                let mut inner = self.inner.lock();
                if inner.len > 0 && !inner.read_inflight {
                    let Some(count) = inner.begin_read_transaction(dst) else {
                        continue;
                    };
                    self.publish_buffer_state(&inner);
                    drop(inner);
                    let committed = commit(&dst[..count]);
                    let mut inner = self.inner.lock();
                    match committed {
                        Ok(()) => {
                            inner.finish_read_transaction(count, true);
                            self.publish_buffer_state(&inner);
                            self.record_reader_cpu();
                            self.bump_write_wake_epoch();
                            let data_left = inner.len > 0 && !inner.read_inflight;
                            let eof_now = inner.len == 0
                                && !inner.read_inflight
                                && self.writers.load(Ordering::Acquire) == 0;
                            drop(inner);
                            self.notify_wait_key();
                            let mut woke = self.wake_one_write_waiter();
                            // Another reader may have slept on the reservation; wake all on
                            // EOF (close_write already fired) or one when unread data remains.
                            if eof_now {
                                if self.read_wait.wake_all_after_seqcst() > 0 {
                                    woke = true;
                                }
                            } else if data_left && self.read_wait.wake_one_after_seqcst().is_some()
                            {
                                woke = true;
                            }
                            if woke {
                                kernel_core::flush_wake_kicks_or_preempt();
                            }
                            return Ok(count);
                        }
                        Err(error) => {
                            inner.finish_read_transaction(count, false);
                            self.publish_buffer_state(&inner);
                            let can_grow = self.can_grow_backing_locked(&inner);
                            if can_grow {
                                self.bump_write_wake_epoch();
                            }
                            drop(inner);
                            self.notify_wait_key();
                            let mut woke = self.read_wait.wake_one().is_some();
                            if can_grow && self.wake_one_write_waiter_after_seqcst() {
                                woke = true;
                            }
                            if woke {
                                kernel_core::flush_wake_kicks_or_preempt();
                            }
                            return Err(PipeReadTransactionError::Commit(error));
                        }
                    }
                }
                if self.writers.load(Ordering::Acquire) == 0 && inner.len == 0 {
                    return Ok(0);
                }
                if flags.nonblock {
                    return Err(PipeReadTransactionError::Pipe(PipeError::WouldBlock));
                }
                self.read_wait
                    .try_prepare_to_wait_with_capacity(&mut capacity)
            };
            drop(capacity);

            match arm {
                PrepareToWaitCapacityOutcome::Prepared(true) => {
                    self.read_wait.finish_wait();
                    waited = true;
                }
                PrepareToWaitCapacityOutcome::RetryCapacity => continue,
                PrepareToWaitCapacityOutcome::Prepared(false) => {
                    if current_pid().is_none() {
                        return Err(PipeReadTransactionError::Pipe(PipeError::NoCurrentProcess));
                    }
                    if self.read_wait.is_closed() {
                        return Err(PipeReadTransactionError::Pipe(PipeError::Closed));
                    }
                    if let Some(pid) = current_pid() {
                        if kernel_core::syscall::should_interrupt_blocking_wait(pid) {
                            if waited {
                                self.pass_on_read_wake();
                            }
                            return Err(PipeReadTransactionError::Pipe(PipeError::Interrupted));
                        }
                    }
                }
            }
        }
    }
}

impl Pipe {
    /// Publish under `inner` before dropping it for copyout, on commit or
    /// rollback, and on every write (including appends during copyout).
    #[inline]
    fn publish_buffer_state(&self, inner: &PipeInner) {
        let flag = if inner.read_inflight {
            READ_INFLIGHT
        } else {
            0
        };
        self.buffer_state.store(inner.len | flag, Ordering::Release);
    }

    #[inline]
    fn buffered_len(&self) -> usize {
        self.buffer_state.load(Ordering::Acquire) & !READ_INFLIGHT
    }

    /// Bytes another nonblocking reader can claim right now.
    #[inline]
    pub fn available_read_bytes(&self) -> usize {
        let state = self.buffer_state.load(Ordering::Acquire);
        if state & READ_INFLIGHT == 0 {
            state
        } else {
            0
        }
    }

    /// An outstanding reservation is neither readable data nor EOF.
    #[inline]
    fn can_read_now(&self) -> bool {
        let state = self.buffer_state.load(Ordering::Acquire);
        state & READ_INFLIGHT == 0 && (state != 0 || self.writers.load(Ordering::Acquire) == 0)
    }

    /// Snapshot of currently available free bytes in the pipe ring buffer.
    #[inline]
    pub fn available_write_space(&self) -> usize {
        self.effective_poll_write_capacity()
            .saturating_sub(self.buffered_len())
    }
}

impl OwnedPipe<'_> {
    /// Transactional pipe read supporting partial commit (`splice(2)`, `vmsplice(2)`).
    ///
    /// Peeks up to `dst.len()` bytes under `read_inflight` serialization, drops
    /// `Pipe.inner`, invokes `consume(&dst[..peeked]) -> Result<consumed, E>`,
    /// and advances the pipe read cursor by ONLY `consumed.min(peeked)` bytes
    /// (consuming 0 bytes on `Err`, eliminating silent data loss on short writes
    /// or usercopy faults).
    pub fn read_with_partial_commit<E, F>(
        &self,
        dst: &mut [u8],
        flags: PipeFlags,
        mut consume: F,
    ) -> Result<usize, PipeReadTransactionError<E>>
    where
        F: FnMut(&[u8]) -> Result<usize, E>,
    {
        if dst.is_empty() {
            return Ok(0);
        }
        let mut waited = false;
        loop {
            if let Some(pid) = current_pid() {
                if kernel_core::syscall::should_interrupt_blocking_wait(pid) {
                    if waited {
                        self.pass_on_read_wake();
                    }
                    return Err(PipeReadTransactionError::Pipe(PipeError::Interrupted));
                }
            }

            {
                let mut inner = self.inner.lock();
                if inner.len > 0 && !inner.read_inflight {
                    if let Some(count) = inner.begin_read_transaction(dst) {
                        self.publish_buffer_state(&inner);
                        drop(inner);
                        let outcome = consume(&dst[..count]);
                        let mut inner = self.inner.lock();
                        match outcome {
                            Ok(consumed) => {
                                let actual = consumed.min(count);
                                inner.finish_read_transaction(actual, actual > 0);
                                self.publish_buffer_state(&inner);
                                if actual > 0 {
                                    self.clear_grow_oom_cap();
                                }
                                let can_grow = actual == 0 && self.can_grow_backing_locked(&inner);
                                if actual > 0 || can_grow {
                                    self.bump_write_wake_epoch();
                                }
                                let data_left = inner.len > 0 && !inner.read_inflight;
                                let eof_now = inner.len == 0
                                    && !inner.read_inflight
                                    && self.writers.load(Ordering::Acquire) == 0;
                                drop(inner);
                                // A zero-length commit also releases the read reservation.
                                self.notify_wait_key();
                                if actual > 0 || can_grow {
                                    let mut woke = self.wake_one_write_waiter();
                                    if eof_now {
                                        if self.read_wait.wake_all_after_seqcst() > 0 {
                                            woke = true;
                                        }
                                    } else if data_left
                                        && self.read_wait.wake_one_after_seqcst().is_some()
                                    {
                                        woke = true;
                                    }
                                    if woke {
                                        kernel_core::flush_wake_kicks_or_preempt();
                                    }
                                } else if eof_now {
                                    if self.read_wait.wake_all() > 0 {
                                        kernel_core::flush_wake_kicks_or_preempt();
                                    }
                                } else if data_left && self.read_wait.wake_one().is_some() {
                                    kernel_core::flush_wake_kicks_or_preempt();
                                }
                                return Ok(actual);
                            }
                            Err(error) => {
                                inner.finish_read_transaction(0, false);
                                self.publish_buffer_state(&inner);
                                let can_grow = self.can_grow_backing_locked(&inner);
                                if can_grow {
                                    self.bump_write_wake_epoch();
                                }
                                drop(inner);
                                self.notify_wait_key();
                                let mut woke = self.read_wait.wake_one().is_some();
                                if can_grow && self.wake_one_write_waiter_after_seqcst() {
                                    woke = true;
                                }
                                if woke {
                                    kernel_core::flush_wake_kicks_or_preempt();
                                }
                                return Err(PipeReadTransactionError::Commit(error));
                            }
                        }
                    }
                } else if self.writers.load(Ordering::Acquire) == 0 && inner.len == 0 {
                    return Ok(0);
                } else if flags.nonblock {
                    return Err(PipeReadTransactionError::Pipe(PipeError::WouldBlock));
                }
            }

            let mut capacity = self
                .read_wait
                .prepare_current_wait_capacity()
                .map_err(|_| PipeReadTransactionError::Pipe(PipeError::NoMemory))?;
            let arm = {
                let mut inner = self.inner.lock();
                if inner.len > 0 && !inner.read_inflight {
                    let Some(count) = inner.begin_read_transaction(dst) else {
                        continue;
                    };
                    self.publish_buffer_state(&inner);
                    drop(inner);
                    drop(capacity);
                    let outcome = consume(&dst[..count]);
                    let mut inner = self.inner.lock();
                    match outcome {
                        Ok(consumed) => {
                            let actual = consumed.min(count);
                            inner.finish_read_transaction(actual, actual > 0);
                            self.publish_buffer_state(&inner);
                            if actual > 0 {
                                self.clear_grow_oom_cap();
                            }
                            let can_grow = actual == 0 && self.can_grow_backing_locked(&inner);
                            if actual > 0 || can_grow {
                                self.bump_write_wake_epoch();
                            }
                            let data_left = inner.len > 0 && !inner.read_inflight;
                            let eof_now = inner.len == 0
                                && !inner.read_inflight
                                && self.writers.load(Ordering::Acquire) == 0;
                            drop(inner);
                            // A zero-length commit also releases the read reservation.
                            self.notify_wait_key();
                            if actual > 0 || can_grow {
                                let mut woke = self.wake_one_write_waiter();
                                if eof_now {
                                    if self.read_wait.wake_all_after_seqcst() > 0 {
                                        woke = true;
                                    }
                                } else if data_left
                                    && self.read_wait.wake_one_after_seqcst().is_some()
                                {
                                    woke = true;
                                }
                                if woke {
                                    kernel_core::flush_wake_kicks_or_preempt();
                                }
                            } else if eof_now {
                                if self.read_wait.wake_all() > 0 {
                                    kernel_core::flush_wake_kicks_or_preempt();
                                }
                            } else if data_left && self.read_wait.wake_one().is_some() {
                                kernel_core::flush_wake_kicks_or_preempt();
                            }
                            return Ok(actual);
                        }
                        Err(error) => {
                            inner.finish_read_transaction(0, false);
                            self.publish_buffer_state(&inner);
                            let can_grow = self.can_grow_backing_locked(&inner);
                            if can_grow {
                                self.bump_write_wake_epoch();
                            }
                            drop(inner);
                            self.notify_wait_key();
                            let mut woke = self.read_wait.wake_one().is_some();
                            if can_grow && self.wake_one_write_waiter_after_seqcst() {
                                woke = true;
                            }
                            if woke {
                                kernel_core::flush_wake_kicks_or_preempt();
                            }
                            return Err(PipeReadTransactionError::Commit(error));
                        }
                    }
                }
                if self.writers.load(Ordering::Acquire) == 0 && inner.len == 0 {
                    return Ok(0);
                }
                if flags.nonblock {
                    return Err(PipeReadTransactionError::Pipe(PipeError::WouldBlock));
                }
                self.read_wait
                    .try_prepare_to_wait_with_capacity(&mut capacity)
            };
            drop(capacity);

            match arm {
                PrepareToWaitCapacityOutcome::Prepared(true) => {
                    self.read_wait.finish_wait();
                    waited = true;
                }
                PrepareToWaitCapacityOutcome::RetryCapacity => continue,
                PrepareToWaitCapacityOutcome::Prepared(false) => {
                    if current_pid().is_none() {
                        return Err(PipeReadTransactionError::Pipe(PipeError::NoCurrentProcess));
                    }
                    if self.read_wait.is_closed() {
                        return Err(PipeReadTransactionError::Pipe(PipeError::Closed));
                    }
                    if let Some(pid) = current_pid() {
                        if kernel_core::syscall::should_interrupt_blocking_wait(pid) {
                            if waited {
                                self.pass_on_read_wake();
                            }
                            return Err(PipeReadTransactionError::Pipe(PipeError::Interrupted));
                        }
                    }
                }
            }
        }
    }

    /// Non-atomic partial stream write for `splice(2)` / `tee(2)`:
    /// writes `1..=min(src.len(), space)` bytes immediately whenever the pipe
    /// has any free space, avoiding `PIPE_BUF` all-or-nothing stalls or false
    /// `EAGAIN` when `0 < free_space < src.len() <= PIPE_BUF`.
    pub fn write_partial(&self, src: &[u8], flags: PipeFlags) -> Result<usize, PipeError> {
        if src.is_empty() {
            return Ok(0);
        }
        let _baton_guard = InflightBatonGuard;
        let mut waited = false;
        let mut last_grow_oom_epoch = 0u64;
        let mut last_passed_epoch = 0u64;
        loop {
            if let Some(pid) = current_pid() {
                if kernel_core::syscall::should_interrupt_blocking_wait(pid) {
                    if waited {
                        clear_inflight_write_baton_for_current();
                        self.pass_on_write_wake();
                    }
                    return Err(PipeError::Interrupted);
                }
            }
            if waited {
                clear_inflight_write_baton_for_current();
            }
            {
                let mut inner = self.inner.lock();
                if self.readers.load(Ordering::Acquire) == 0 {
                    return Err(PipeError::BrokenPipe);
                }
                if inner.space() > 0 {
                    let written = inner.write(src);
                    self.publish_buffer_state(&inner);
                    self.record_writer_cpu();
                    let space_left = self.has_write_space_or_can_grow_locked(&inner);
                    drop(inner);
                    self.notify_wait_key();
                    let mut woke = false;
                    if let Some((pid, generation)) = self.read_wait.wake_one_with_gen() {
                        kernel_core::wait_kick::note_wake_affine_sync(pid, generation);
                        woke = true;
                    }
                    if waited && space_left && self.wake_one_write_waiter_after_seqcst() {
                        woke = true;
                    }
                    if woke {
                        kernel_core::flush_wake_kicks_or_preempt();
                    }
                    return Ok(written);
                }
                let logical_cap = self.capacity.load(Ordering::Acquire);
                let need_grow = inner.capacity < logical_cap;
                drop(inner);
                if need_grow
                    && self.attempt_grow_backing_for_writer(
                        logical_cap,
                        waited,
                        &mut last_grow_oom_epoch,
                        &mut last_passed_epoch,
                    )
                {
                    continue;
                }
                if flags.nonblock {
                    if waited {
                        self.pass_on_write_wake();
                    }
                    return Err(PipeError::WouldBlock);
                }
            }

            let mut capacity = match self.write_wait.prepare_current_wait_capacity() {
                Ok(capacity) => capacity,
                Err(_) => {
                    if waited {
                        self.pass_on_write_wake();
                    }
                    return Err(PipeError::NoMemory);
                }
            };
            let arm = {
                let mut inner = self.inner.lock();
                if self.readers.load(Ordering::Acquire) == 0 {
                    return Err(PipeError::BrokenPipe);
                }
                if inner.space() > 0 {
                    let written = inner.write(src);
                    self.publish_buffer_state(&inner);
                    self.record_writer_cpu();
                    let space_left = self.has_write_space_or_can_grow_locked(&inner);
                    drop(inner);
                    drop(capacity);
                    self.notify_wait_key();
                    let mut woke = false;
                    if let Some((pid, generation)) = self.read_wait.wake_one_with_gen() {
                        kernel_core::wait_kick::note_wake_affine_sync(pid, generation);
                        woke = true;
                    }
                    if waited && space_left && self.wake_one_write_waiter_after_seqcst() {
                        woke = true;
                    }
                    if woke {
                        kernel_core::flush_wake_kicks_or_preempt();
                    }
                    return Ok(written);
                }
                if flags.nonblock {
                    drop(inner);
                    drop(capacity);
                    if waited {
                        self.pass_on_write_wake();
                    }
                    return Err(PipeError::WouldBlock);
                }
                if self.can_grow_backing_locked(&inner)
                    && last_grow_oom_epoch != self.write_wake_epoch.load(Ordering::Acquire)
                {
                    PrepareToWaitCapacityOutcome::RetryCapacity
                } else {
                    self.write_wait
                        .try_prepare_to_wait_with_capacity(&mut capacity)
                }
            };
            drop(capacity);

            match arm {
                PrepareToWaitCapacityOutcome::Prepared(true) => {
                    self.finish_write_wait();
                    waited = true;
                }
                PrepareToWaitCapacityOutcome::RetryCapacity => continue,
                PrepareToWaitCapacityOutcome::Prepared(false) => {
                    if waited {
                        self.pass_on_write_wake();
                    }
                    if current_pid().is_none() {
                        return Err(PipeError::NoCurrentProcess);
                    }
                    if self.write_wait.is_closed() {
                        return Err(PipeError::Closed);
                    }
                    if let Some(pid) = current_pid() {
                        if kernel_core::syscall::should_interrupt_blocking_wait(pid) {
                            return Err(PipeError::Interrupted);
                        }
                    }
                }
            }
        }
    }

    /// 向管道写入数据
    ///
    /// # Arguments
    /// * `src` - 源数据
    /// * `flags` - 管道标志
    ///
    /// # Returns
    /// * `Ok(n)` - 成功写入n字节
    /// * `Err(BrokenPipe)` - 读端已关闭
    /// * `Err(WouldBlock)` - 非阻塞模式下缓冲区已满
    ///
    /// # Z-11 fix: Lost-wakeup race condition
    ///
    /// 使用 prepare_to_wait/finish_wait 模式防止丢失唤醒。
    pub fn write(&self, src: &[u8], flags: PipeFlags) -> Result<usize, PipeError> {
        if src.is_empty() {
            return Ok(0);
        }
        if src.len() <= PIPE_BUF {
            return self.write_atomic(src, flags);
        }

        let _baton_guard = InflightBatonGuard;
        let mut total_written = 0usize;
        let mut waited = false;
        let mut last_grow_oom_epoch = 0u64;
        let mut last_passed_epoch = 0u64;
        while total_written < src.len() {
            if let Some(pid) = current_pid() {
                if kernel_core::syscall::should_interrupt_blocking_wait(pid) {
                    if waited {
                        clear_inflight_write_baton_for_current();
                        self.pass_on_write_wake();
                    }
                    return if total_written > 0 {
                        Ok(total_written)
                    } else {
                        Err(PipeError::Interrupted)
                    };
                }
            }
            if waited {
                clear_inflight_write_baton_for_current();
            }

            {
                let mut inner = self.inner.lock();
                if self.readers.load(Ordering::Acquire) == 0 {
                    return if total_written > 0 {
                        Ok(total_written)
                    } else {
                        Err(PipeError::BrokenPipe)
                    };
                }
                if inner.space() > 0 {
                    total_written += inner.write(&src[total_written..]);
                    self.publish_buffer_state(&inner);
                    self.record_writer_cpu();
                    let space_left = self.has_write_space_or_can_grow_locked(&inner);
                    let logical_cap = self.capacity.load(Ordering::Acquire);
                    let need_grow = inner.capacity < logical_cap;
                    drop(inner);
                    let mut woke = false;
                    if let Some((pid, generation)) = self.read_wait.wake_one_with_gen() {
                        kernel_core::wait_kick::note_wake_affine_sync(pid, generation);
                        woke = true;
                    }
                    if total_written == src.len()
                        && waited
                        && space_left
                        && self.wake_one_write_waiter_after_seqcst()
                    {
                        woke = true;
                    }
                    if woke {
                        kernel_core::flush_wake_kicks_or_preempt();
                    }
                    self.notify_wait_key();
                    if total_written == src.len() {
                        return Ok(total_written);
                    }
                    if need_grow
                        && self.attempt_grow_backing_for_writer(
                            logical_cap,
                            waited,
                            &mut last_grow_oom_epoch,
                            &mut last_passed_epoch,
                        )
                    {
                        continue;
                    }
                } else {
                    let logical_cap = self.capacity.load(Ordering::Acquire);
                    let need_grow = inner.capacity < logical_cap;
                    drop(inner);
                    if need_grow
                        && self.attempt_grow_backing_for_writer(
                            logical_cap,
                            waited,
                            &mut last_grow_oom_epoch,
                            &mut last_passed_epoch,
                        )
                    {
                        continue;
                    }
                }
                if flags.nonblock {
                    if waited {
                        self.pass_on_write_wake();
                    }
                    return if total_written > 0 {
                        Ok(total_written)
                    } else {
                        Err(PipeError::WouldBlock)
                    };
                }
            }

            let mut capacity = match self.write_wait.prepare_current_wait_capacity() {
                Ok(capacity) => capacity,
                Err(_) => {
                    if waited {
                        self.pass_on_write_wake();
                    }
                    return if total_written > 0 {
                        Ok(total_written)
                    } else {
                        Err(PipeError::NoMemory)
                    };
                }
            };
            let arm = {
                let mut inner = self.inner.lock();
                if self.readers.load(Ordering::Acquire) == 0 {
                    return if total_written > 0 {
                        Ok(total_written)
                    } else {
                        Err(PipeError::BrokenPipe)
                    };
                }
                if inner.space() > 0 {
                    total_written += inner.write(&src[total_written..]);
                    self.publish_buffer_state(&inner);
                    self.record_writer_cpu();
                    let space_left = self.has_write_space_or_can_grow_locked(&inner);
                    self.read_wait.wake_one();
                    if total_written == src.len() {
                        drop(inner);
                        drop(capacity);
                        self.notify_wait_key();
                        if waited && space_left && self.wake_one_write_waiter() {
                            kernel_core::flush_wake_kicks_or_preempt();
                        }
                        return Ok(total_written);
                    }
                    debug_assert_eq!(inner.space(), 0);
                }
                if flags.nonblock {
                    drop(inner);
                    drop(capacity);
                    if total_written > 0 {
                        self.notify_wait_key();
                    }
                    if waited {
                        self.pass_on_write_wake();
                    }
                    return if total_written > 0 {
                        Ok(total_written)
                    } else {
                        Err(PipeError::WouldBlock)
                    };
                }
                if self.can_grow_backing_locked(&inner)
                    && last_grow_oom_epoch != self.write_wake_epoch.load(Ordering::Acquire)
                {
                    drop(inner);
                    if total_written > 0 {
                        self.notify_wait_key();
                    }
                    PrepareToWaitCapacityOutcome::RetryCapacity
                } else {
                    let res = self
                        .write_wait
                        .try_prepare_to_wait_with_capacity(&mut capacity);
                    drop(inner);
                    if total_written > 0 {
                        self.notify_wait_key();
                    }
                    res
                }
            };
            drop(capacity);

            match arm {
                PrepareToWaitCapacityOutcome::Prepared(true) => {
                    self.finish_write_wait();
                    waited = true;
                }
                PrepareToWaitCapacityOutcome::RetryCapacity => continue,
                PrepareToWaitCapacityOutcome::Prepared(false) => {
                    if waited {
                        self.pass_on_write_wake();
                    }
                    if total_written > 0 {
                        return Ok(total_written);
                    }
                    if current_pid().is_none() {
                        return Err(PipeError::NoCurrentProcess);
                    }
                    if self.write_wait.is_closed() {
                        return Err(PipeError::Closed);
                    }
                    if let Some(pid) = current_pid() {
                        if kernel_core::syscall::should_interrupt_blocking_wait(pid) {
                            return Err(PipeError::Interrupted);
                        }
                    }
                }
            }
        }
        Ok(total_written)
    }

    /// Atomic write for buffers ≤PIPE_BUF
    ///
    /// POSIX atomicity: either the entire write succeeds, or none of it does.
    /// Blocks until sufficient space is available (blocking mode) or returns
    /// EAGAIN immediately (nonblock mode).
    fn write_atomic(&self, src: &[u8], flags: PipeFlags) -> Result<usize, PipeError> {
        debug_assert!(src.len() <= PIPE_BUF);

        let _baton_guard = InflightBatonGuard;
        let mut waited = false;
        let mut last_grow_oom_epoch = 0u64;
        let mut last_passed_epoch = 0u64;
        loop {
            if waited {
                if let Some(pid) = current_pid() {
                    if kernel_core::syscall::should_interrupt_blocking_wait(pid) {
                        clear_inflight_write_baton_for_current();
                        self.pass_on_write_wake();
                        return Err(PipeError::Interrupted);
                    }
                }
                clear_inflight_write_baton_for_current();
            }

            {
                let mut inner = self.inner.lock();
                if self.readers.load(Ordering::Acquire) == 0 {
                    return Err(PipeError::BrokenPipe);
                }
                if inner.space() >= src.len() {
                    let count = inner.write(src);
                    self.publish_buffer_state(&inner);
                    self.record_writer_cpu();
                    debug_assert_eq!(count, src.len());
                    let space_left = self.has_write_space_or_can_grow_locked(&inner);
                    drop(inner);
                    self.notify_wait_key();
                    let mut woke = false;
                    if let Some((pid, generation)) = self.read_wait.wake_one_with_gen() {
                        kernel_core::wait_kick::note_wake_affine_sync(pid, generation);
                        woke = true;
                    }
                    if waited && space_left && self.wake_one_write_waiter_after_seqcst() {
                        woke = true;
                    }
                    if woke {
                        kernel_core::flush_wake_kicks_or_preempt();
                    }
                    return Ok(count);
                }
                let logical_cap = self.capacity.load(Ordering::Acquire);
                let need_grow = inner.capacity < logical_cap;
                let should_pass = self.should_pass_atomic_write_wake(
                    waited,
                    inner.space(),
                    &mut last_passed_epoch,
                );
                drop(inner);
                if need_grow
                    && self.attempt_grow_backing_for_writer(
                        logical_cap,
                        waited,
                        &mut last_grow_oom_epoch,
                        &mut last_passed_epoch,
                    )
                {
                    continue;
                }
                if should_pass {
                    self.pass_on_write_wake();
                }
                if flags.nonblock {
                    return Err(PipeError::WouldBlock);
                }
            }

            if !waited {
                if let Some(pid) = current_pid() {
                    if kernel_core::syscall::should_interrupt_blocking_wait(pid) {
                        return Err(PipeError::Interrupted);
                    }
                }
                if self.smp_pre_park_write_poll(src.len()) {
                    continue;
                }
            }

            let mut capacity = match self.write_wait.prepare_current_wait_capacity() {
                Ok(capacity) => capacity,
                Err(_) => {
                    if waited {
                        self.pass_on_write_wake();
                    }
                    return Err(PipeError::NoMemory);
                }
            };
            let mut pass_before_sleep = false;
            let arm = {
                let mut inner = self.inner.lock();
                if self.readers.load(Ordering::Acquire) == 0 {
                    return Err(PipeError::BrokenPipe);
                }
                if inner.space() >= src.len() {
                    let count = inner.write(src);
                    self.publish_buffer_state(&inner);
                    self.record_writer_cpu();
                    debug_assert_eq!(count, src.len());
                    let space_left = self.has_write_space_or_can_grow_locked(&inner);
                    drop(inner);
                    drop(capacity);
                    self.notify_wait_key();
                    let mut woke = false;
                    if let Some((pid, generation)) = self.read_wait.wake_one_with_gen() {
                        kernel_core::wait_kick::note_wake_affine_sync(pid, generation);
                        woke = true;
                    }
                    if waited && space_left && self.wake_one_write_waiter_after_seqcst() {
                        woke = true;
                    }
                    if woke {
                        kernel_core::flush_wake_kicks_or_preempt();
                    }
                    return Ok(count);
                }
                if flags.nonblock {
                    drop(inner);
                    drop(capacity);
                    if waited {
                        self.pass_on_write_wake();
                    }
                    return Err(PipeError::WouldBlock);
                }
                if self.can_grow_backing_locked(&inner)
                    && last_grow_oom_epoch != self.write_wake_epoch.load(Ordering::Acquire)
                {
                    PrepareToWaitCapacityOutcome::RetryCapacity
                } else if self.should_pass_atomic_write_wake(
                    waited,
                    inner.space(),
                    &mut last_passed_epoch,
                ) {
                    pass_before_sleep = true;
                    PrepareToWaitCapacityOutcome::RetryCapacity
                } else {
                    self.write_wait
                        .try_prepare_to_wait_with_capacity(&mut capacity)
                }
            };
            drop(capacity);
            if pass_before_sleep {
                self.pass_on_write_wake();
                continue;
            }

            match arm {
                PrepareToWaitCapacityOutcome::Prepared(true) => {
                    self.finish_write_wait();
                    waited = true;
                }
                PrepareToWaitCapacityOutcome::RetryCapacity => continue,
                PrepareToWaitCapacityOutcome::Prepared(false) => {
                    if waited {
                        self.pass_on_write_wake();
                    }
                    if current_pid().is_none() {
                        return Err(PipeError::NoCurrentProcess);
                    }
                    if self.write_wait.is_closed() {
                        return Err(PipeError::Closed);
                    }
                    if let Some(pid) = current_pid() {
                        if kernel_core::syscall::should_interrupt_blocking_wait(pid) {
                            return Err(PipeError::Interrupted);
                        }
                    }
                }
            }
        }
    }
}

impl Pipe {
    /// 关闭读端
    fn close_read(&self) {
        // Lock-free fast path when multiple read ends remain open (`n > 1 -> n - 1 >= 1`):
        // cannot transition to 0, so no writer wake is possible and `self.inner` need not
        // be contended across forked children closing inherited pipe ends in parallel.
        if self
            .readers
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n > 1).then_some(n - 1)
            })
            .is_ok()
        {
            return;
        }
        // Final-end transition (`1 -> 0`) serializes under `inner` against blocked writers.
        let woke = {
            let _inner = self.inner.lock();
            if should_wake_on_end_close(saturating_step(&self.readers, false)) {
                // 唤醒所有写者，让它们检测到EPIPE（仅在最后一个读端关闭时唤醒，避免虚假惊群）
                self.write_wait.wake_all();
                true
            } else {
                false
            }
        };
        if woke {
            self.notify_wait_key();
            kernel_core::epoll::detach_watches_for_wait_key_end(
                kernel_core::wait_key::WaitKey::Pipe(self.id),
                false,
            );
        }
    }

    /// 关闭写端
    fn close_write(&self) {
        // Lock-free fast path when multiple write ends remain open (`n > 1 -> n - 1 >= 1`).
        if self
            .writers
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n > 1).then_some(n - 1)
            })
            .is_ok()
        {
            return;
        }
        // Final-end transition (`1 -> 0`) serializes under `inner` against blocked readers.
        let woke = {
            let _inner = self.inner.lock();
            if should_wake_on_end_close(saturating_step(&self.writers, false)) {
                // 唤醒所有读者，让它们检测到EOF（仅在最后一个写端关闭时唤醒，避免 fork 子进程关闭写端时触发惊群）
                self.read_wait.wake_all();
                true
            } else {
                false
            }
        };
        if woke {
            self.notify_wait_key();
            kernel_core::epoll::detach_watches_for_wait_key_end(
                kernel_core::wait_key::WaitKey::Pipe(self.id),
                true,
            );
        }
    }

    /// Notify event-driven `poll`/`select` and `epoll` subscribers
    /// watching this pipe (MUST be called with `self.inner` unlocked).
    #[inline]
    fn notify_wait_key(&self) {
        if kernel_core::wait_key::has_active_waiters() {
            kernel_core::wait_key::notify_wait_key(kernel_core::wait_key::WaitKey::Pipe(
                self.id as u64,
            ));
        }
    }

    /// 增加读端引用
    #[inline]
    fn add_reader(&self) {
        // Fast single-instruction `lock xadd` when far below saturation;
        // saturating CAS fallback preserves R161-14 near `usize::MAX`.
        if self.readers.load(Ordering::Relaxed) < (usize::MAX >> 1) {
            // lint-fetch-add: allow (guarded below usize::MAX/2; R161-14 saturating fallback)
            self.readers.fetch_add(1, Ordering::AcqRel);
        } else {
            let _ = saturating_step(&self.readers, true);
        }
    }

    /// 增加写端引用
    #[inline]
    fn add_writer(&self) {
        if self.writers.load(Ordering::Relaxed) < (usize::MAX >> 1) {
            // lint-fetch-add: allow (guarded below usize::MAX/2; R161-14 saturating fallback)
            self.writers.fetch_add(1, Ordering::AcqRel);
        } else {
            let _ = saturating_step(&self.writers, true);
        }
    }

    /// 获取管道状态
    pub fn status(&self) -> PipeStatus {
        let inner = self.inner.lock();
        PipeStatus {
            available: if inner.read_inflight {
                0
            } else {
                inner.available()
            },
            space: inner.space(),
            readers: self.readers.load(Ordering::Acquire),
            writers: self.writers.load(Ordering::Acquire),
        }
    }
}

/// Saturating increment or decrement of an end count, returning the
/// post-update count.
fn saturating_step(count: &AtomicUsize, up: bool) -> usize {
    let mut new_val = 0usize;
    let _ = count.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
        new_val = if up {
            n.saturating_add(1)
        } else {
            n.saturating_sub(1)
        };
        Some(new_val)
    });
    new_val
}

/// Only wake peer waiters when closing an end drops its open count to zero
/// (EOF for readers when `writers == 0`, EPIPE for writers when `readers == 0`).
#[inline]
const fn should_wake_on_end_close(remaining_ends: usize) -> bool {
    remaining_ends == 0
}

/// poll/select: lock-free, non-consuming readiness probe for a pipe.
///
/// Acquire the buffer snapshot and end counts without taking `inner`.
impl kernel_core::poll::PollProbeOps for Pipe {
    #[inline]
    fn poll_status_read(&self) -> kernel_core::poll::PollStatus {
        let available = self.available_read_bytes();
        let writers = self.writers.load(Ordering::Acquire);
        kernel_core::poll::PollStatus {
            readable: available > 0,
            hup: writers == 0,
            writable: false,
            err: false,
            rdhup: false,
        }
    }

    #[inline]
    fn poll_status_write(&self) -> kernel_core::poll::PollStatus {
        let used = self.buffered_len();
        let readers = self.readers.load(Ordering::Acquire);
        kernel_core::poll::PollStatus {
            writable: used < self.effective_poll_write_capacity(),
            err: readers == 0,
            readable: false,
            hup: false,
            rdhup: false,
        }
    }
}

struct ScopedPipeReader<'a>(&'a Pipe);
impl Drop for ScopedPipeReader<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.close_read();
    }
}

struct ScopedPipeWriter<'a>(&'a Pipe);
impl Drop for ScopedPipeWriter<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.close_write();
    }
}

unsafe fn pipe_direct_read_commit(
    raw: *const (),
    is_write_end: bool,
    buf: &mut [u8],
    copyout: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
) -> Result<usize, SyscallError> {
    if is_write_end {
        return Err(SyscallError::EBADF);
    }
    let allocator = unsafe { (*raw.cast::<Pipe>()).arc_allocator };
    let pipe =
        core::mem::ManuallyDrop::new(unsafe { Arc::from_raw_in(raw.cast::<Pipe>(), allocator) });
    pipe.add_reader();
    let _guard = ScopedPipeReader(&pipe);
    let flags = PipeFlags {
        nonblock: (pipe.read_status.load(Ordering::Relaxed) & FILE_STATUS_NONBLOCK) != 0,
        cloexec: false,
    };
    OwnedPipe(&pipe)
        .read_with_commit(buf, flags, copyout)
        .map_err(|err| match err {
            PipeReadTransactionError::Pipe(pipe_err) => crate::pipe_error_to_syscall(pipe_err),
            PipeReadTransactionError::Commit(sys_err) => sys_err,
        })
}

unsafe fn pipe_direct_read_partial_commit(
    raw: *const (),
    is_write_end: bool,
    buf: &mut [u8],
    copyout: &mut dyn FnMut(&[u8]) -> Result<usize, SyscallError>,
) -> Result<usize, SyscallError> {
    if is_write_end {
        return Err(SyscallError::EBADF);
    }
    let allocator = unsafe { (*raw.cast::<Pipe>()).arc_allocator };
    let pipe =
        core::mem::ManuallyDrop::new(unsafe { Arc::from_raw_in(raw.cast::<Pipe>(), allocator) });
    pipe.add_reader();
    let _guard = ScopedPipeReader(&pipe);
    let flags = PipeFlags {
        nonblock: (pipe.read_status.load(Ordering::Relaxed) & FILE_STATUS_NONBLOCK) != 0,
        cloexec: false,
    };
    OwnedPipe(&pipe)
        .read_with_partial_commit(buf, flags, copyout)
        .map_err(|err| match err {
            PipeReadTransactionError::Pipe(pipe_err) => crate::pipe_error_to_syscall(pipe_err),
            PipeReadTransactionError::Commit(sys_err) => sys_err,
        })
}

unsafe fn pipe_direct_write(
    raw: *const (),
    is_write_end: bool,
    buf: &[u8],
) -> Result<usize, SyscallError> {
    if !is_write_end {
        return Err(SyscallError::EBADF);
    }
    let allocator = unsafe { (*raw.cast::<Pipe>()).arc_allocator };
    let pipe =
        core::mem::ManuallyDrop::new(unsafe { Arc::from_raw_in(raw.cast::<Pipe>(), allocator) });
    pipe.add_writer();
    let _guard = ScopedPipeWriter(&pipe);
    let flags = PipeFlags {
        nonblock: (pipe.write_status.load(Ordering::Relaxed) & FILE_STATUS_NONBLOCK) != 0,
        cloexec: false,
    };
    OwnedPipe(&pipe)
        .write(buf, flags)
        .map_err(crate::pipe_error_to_syscall)
}

unsafe fn pipe_direct_read_nonblock_commit(
    raw: *const (),
    is_write_end: bool,
    buf: &mut [core::mem::MaybeUninit<u8>],
    copyout: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
) -> Option<Result<usize, SyscallError>> {
    if is_write_end {
        return Some(Err(SyscallError::EBADF));
    }
    let allocator = unsafe { (*raw.cast::<Pipe>()).arc_allocator };
    let pipe =
        core::mem::ManuallyDrop::new(unsafe { Arc::from_raw_in(raw.cast::<Pipe>(), allocator) });
    match OwnedPipe(&pipe).read_nonblock_uninit_with_commit(buf, copyout) {
        Ok(n) => Some(Ok(n)),
        Err(PipeReadTransactionError::Pipe(PipeError::WouldBlock)) => {
            if (pipe.read_status.load(Ordering::Relaxed) & FILE_STATUS_NONBLOCK) != 0 {
                Some(Err(SyscallError::EAGAIN))
            } else {
                None
            }
        }
        Err(PipeReadTransactionError::Pipe(pipe_err)) => {
            Some(Err(crate::pipe_error_to_syscall(pipe_err)))
        }
        Err(PipeReadTransactionError::Commit(sys_err)) => Some(Err(sys_err)),
    }
}

unsafe fn pipe_direct_write_nonblock(
    raw: *const (),
    is_write_end: bool,
    buf: &[u8],
) -> Option<Result<usize, SyscallError>> {
    if !is_write_end {
        return Some(Err(SyscallError::EBADF));
    }
    let allocator = unsafe { (*raw.cast::<Pipe>()).arc_allocator };
    let pipe =
        core::mem::ManuallyDrop::new(unsafe { Arc::from_raw_in(raw.cast::<Pipe>(), allocator) });
    let force_nb = PipeFlags {
        nonblock: true,
        cloexec: false,
    };
    match OwnedPipe(&pipe).write(buf, force_nb) {
        Ok(n) => Some(Ok(n)),
        Err(PipeError::WouldBlock) => {
            if (pipe.write_status.load(Ordering::Relaxed) & FILE_STATUS_NONBLOCK) != 0 {
                Some(Err(SyscallError::EAGAIN))
            } else {
                None
            }
        }
        // BrokenPipe requires SIGPIPE delivery in the full sys_write path.
        Err(PipeError::BrokenPipe) => None,
        Err(pipe_err) => Some(Err(crate::pipe_error_to_syscall(pipe_err))),
    }
}

unsafe fn drop_pipe_direct_rw_owner(raw: *const (), _is_write_end: bool) {
    let pipe = unsafe { &*raw.cast::<Pipe>() };
    let allocator = pipe.arc_allocator;
    drop(unsafe { Arc::from_raw_in(raw.cast::<Pipe>(), allocator) });
}

unsafe fn pipe_poll_status_read(raw: *const ()) -> kernel_core::poll::PollStatus {
    let pipe = unsafe { &*raw.cast::<Pipe>() };
    <Pipe as kernel_core::poll::PollProbeOps>::poll_status_read(pipe)
}

unsafe fn pipe_poll_status_write(raw: *const ()) -> kernel_core::poll::PollStatus {
    let pipe = unsafe { &*raw.cast::<Pipe>() };
    <Pipe as kernel_core::poll::PollProbeOps>::poll_status_write(pipe)
}

unsafe fn clone_pipe_poll_owner(raw: *const ()) -> *const () {
    let pipe = unsafe { &*raw.cast::<Pipe>() };
    let allocator = pipe.arc_allocator;
    let borrowed =
        core::mem::ManuallyDrop::new(unsafe { Arc::from_raw_in(raw.cast::<Pipe>(), allocator) });
    let cloned = Arc::clone(&borrowed);
    let (new_raw, _) = Arc::into_raw_with_allocator(cloned);
    new_raw.cast::<()>()
}

unsafe fn drop_pipe_poll_owner(raw: *const ()) {
    let pipe = unsafe { &*raw.cast::<Pipe>() };
    let allocator = pipe.arc_allocator;
    drop(unsafe { Arc::from_raw_in(raw.cast::<Pipe>(), allocator) });
}

/// 管道状态信息
#[derive(Debug, Clone, Copy)]
pub struct PipeStatus {
    /// 可读字节数
    pub available: usize,
    /// 可写字节数
    pub space: usize,
    /// 读端数量
    pub readers: usize,
    /// 写端数量
    pub writers: usize,
}

/// 管道端句柄
pub struct PipeHandle {
    /// 底层管道（ManuallyDrop 以便最后一个句柄 Drop 时直接回收整块 `PipeArc`）
    pipe: core::mem::ManuallyDrop<PipeArc>,
    /// 端类型（读/写）
    end_type: PipeEndType,
    /// U.S2-SLICE-3: the CapId allocated for this pipe end at the sys_pipe
    /// install site (`pipe_create_callback`), or `None` for a handle that was
    /// never fd-installed (unit-test pipes, pre-install rollback handles).
    ///
    /// Lifecycle: set ONCE under the owning Process lock (between cap
    /// allocation and fd install), then carried VERBATIM by every
    /// `duplicate()`/`clone_box()` copy — dup/fork/CLONE_THREAD copies share
    /// the SAME CapId, and the per-fd refcount bump happens at each INSTALL
    /// site (U.S3-A3), never inside the clone itself (U.S3-A2 purity).
    ///
    /// U.S2 SLICE-3B: Interior mutability via spin::once::Once to match FileOps
    /// trait contract (&self for set_cap_id).
    cap_id: spin::once::Once<cap::CapId>,
}

impl PipeHandle {
    /// 创建读端句柄
    fn new_read(pipe: PipeArc, flags: PipeFlags) -> Self {
        pipe.read_status.store(
            if flags.nonblock {
                FILE_STATUS_NONBLOCK
            } else {
                0
            },
            Ordering::Relaxed,
        );
        PipeHandle {
            pipe: core::mem::ManuallyDrop::new(pipe),
            end_type: PipeEndType::Read,
            cap_id: spin::once::Once::new(),
        }
    }

    /// 创建写端句柄
    fn new_write(pipe: PipeArc, flags: PipeFlags) -> Self {
        pipe.write_status.store(
            if flags.nonblock {
                FILE_STATUS_NONBLOCK
            } else {
                0
            },
            Ordering::Relaxed,
        );
        PipeHandle {
            pipe: core::mem::ManuallyDrop::new(pipe),
            end_type: PipeEndType::Write,
            cap_id: spin::once::Once::new(),
        }
    }

    /// U.S2-SLICE-3: attach the CapId allocated for this pipe end.
    ///
    /// Called by `pipe_create_callback` under the owning Process lock, AFTER
    /// both pipe caps were allocated and BEFORE either fd is installed
    /// (CRITICAL-6 ordering). Idempotence is not needed — each handle is set
    /// exactly once on the create path; test fixtures may also set it to pin
    /// the accessor contract.
    ///
    /// U.S2 SLICE-3B: Uses spin::once::Once for interior mutability to match
    /// FileOps trait contract (&self). Panics on duplicate calls (Once guard).
    pub(crate) fn set_cap_id(&self, cap_id: cap::CapId) {
        self.cap_id.call_once(|| cap_id);
    }

    /// 获取端类型
    pub fn end_type(&self) -> PipeEndType {
        self.end_type
    }

    /// 获取管道ID
    pub fn pipe_id(&self) -> PipeId {
        self.pipe.id()
    }

    /// 读取数据（仅读端有效）
    pub fn read(&self, dst: &mut [u8]) -> Result<usize, PipeError> {
        if self.end_type != PipeEndType::Read {
            return Err(PipeError::InvalidOperation);
        }
        OwnedPipe(&self.pipe).read(dst, self.io_flags())
    }

    /// Read with an optional per-call `SPLICE_F_NONBLOCK` override.
    pub fn read_with_nonblock(
        &self,
        dst: &mut [u8],
        force_nonblock: bool,
    ) -> Result<usize, PipeError> {
        if self.end_type != PipeEndType::Read {
            return Err(PipeError::InvalidOperation);
        }
        let mut flags = self.io_flags();
        flags.nonblock |= force_nonblock;
        OwnedPipe(&self.pipe).read(dst, flags)
    }

    /// Non-consuming peek from the pipe read end (`tee(2)`).
    pub fn peek_with_nonblock(
        &self,
        dst: &mut [u8],
        force_nonblock: bool,
    ) -> Result<usize, PipeError> {
        if self.end_type != PipeEndType::Read {
            return Err(PipeError::InvalidOperation);
        }
        let mut flags = self.io_flags();
        flags.nonblock |= force_nonblock;
        self.pipe.peek(dst, flags)
    }

    pub fn read_with_commit<E, F>(
        &self,
        dst: &mut [u8],
        commit: F,
    ) -> Result<usize, PipeReadTransactionError<E>>
    where
        F: FnMut(&[u8]) -> Result<(), E>,
    {
        if self.end_type != PipeEndType::Read {
            return Err(PipeReadTransactionError::Pipe(PipeError::InvalidOperation));
        }
        OwnedPipe(&self.pipe).read_with_commit(dst, self.io_flags(), commit)
    }

    /// 写入数据（仅写端有效）
    pub fn write(&self, src: &[u8]) -> Result<usize, PipeError> {
        if self.end_type != PipeEndType::Write {
            return Err(PipeError::InvalidOperation);
        }
        OwnedPipe(&self.pipe).write(src, self.io_flags())
    }

    /// Write with an optional per-call `SPLICE_F_NONBLOCK` override.
    pub fn write_with_nonblock(
        &self,
        src: &[u8],
        force_nonblock: bool,
    ) -> Result<usize, PipeError> {
        if self.end_type != PipeEndType::Write {
            return Err(PipeError::InvalidOperation);
        }
        let mut flags = self.io_flags();
        flags.nonblock |= force_nonblock;
        OwnedPipe(&self.pipe).write(src, flags)
    }

    /// Non-atomic partial write with an optional per-call `SPLICE_F_NONBLOCK` override.
    pub fn write_partial_with_nonblock(
        &self,
        src: &[u8],
        force_nonblock: bool,
    ) -> Result<usize, PipeError> {
        if self.end_type != PipeEndType::Write {
            return Err(PipeError::InvalidOperation);
        }
        let mut flags = self.io_flags();
        flags.nonblock |= force_nonblock;
        OwnedPipe(&self.pipe).write_partial(src, flags)
    }

    /// Transactional partial-commit read with an optional per-call `SPLICE_F_NONBLOCK` override.
    pub fn read_with_partial_commit_nonblock<E, F>(
        &self,
        dst: &mut [u8],
        force_nonblock: bool,
        consume: F,
    ) -> Result<usize, PipeReadTransactionError<E>>
    where
        F: FnMut(&[u8]) -> Result<usize, E>,
    {
        if self.end_type != PipeEndType::Read {
            return Err(PipeReadTransactionError::Pipe(PipeError::InvalidOperation));
        }
        let mut flags = self.io_flags();
        flags.nonblock |= force_nonblock;
        OwnedPipe(&self.pipe).read_with_partial_commit(dst, flags, consume)
    }

    /// 设置非阻塞模式
    pub fn set_nonblock(&self, nonblock: bool) {
        if nonblock {
            self.shared_status()
                .fetch_or(FILE_STATUS_NONBLOCK, Ordering::Relaxed);
        } else {
            self.shared_status()
                .fetch_and(!FILE_STATUS_NONBLOCK, Ordering::Relaxed);
        }
    }

    /// 检查是否为非阻塞模式
    pub fn is_nonblock(&self) -> bool {
        self.shared_status().load(Ordering::Relaxed) & FILE_STATUS_NONBLOCK != 0
    }

    fn shared_status(&self) -> &AtomicU32 {
        match self.end_type {
            PipeEndType::Read => &self.pipe.read_status,
            PipeEndType::Write => &self.pipe.write_status,
        }
    }

    fn io_flags(&self) -> PipeFlags {
        PipeFlags {
            nonblock: self.is_nonblock(),
            cloexec: false, // descriptor-local; never an I/O status flag
        }
    }

    /// 获取管道状态
    pub fn status(&self) -> PipeStatus {
        self.pipe.status()
    }

    /// 复制句柄（用于fork）
    ///
    /// U.S2-SLICE-3: the copy carries the SAME `cap_id` (shared CapEntry, not
    /// a fresh allocation). Pipe-internal `readers`/`writers` counts and the
    /// cap refcount are DECOUPLED lifecycles: duplicate() bumps the pipe end
    /// count here (transient I/O clones included), while the cap refcount is
    /// bumped only at fd INSTALL sites (dup/F_DUPFD/CLONE_THREAD — U.S3-A3)
    /// and never inside the clone itself (U.S3-A2 purity).
    ///
    /// U.S2 SLICE-3B: Once::poll() + call_once to copy the cap_id if set.
    pub fn duplicate(&self) -> Self {
        // 增加相应端的引用计数
        match self.end_type {
            PipeEndType::Read => self.pipe.add_reader(),
            PipeEndType::Write => self.pipe.add_writer(),
        }

        let new_cap_id = spin::once::Once::new();
        if let Some(id) = self.cap_id.poll().copied() {
            new_cap_id.call_once(|| id);
        }

        PipeHandle {
            pipe: core::mem::ManuallyDrop::new((*self.pipe).clone()),
            end_type: self.end_type,
            cap_id: new_cap_id,
        }
    }

    /// Prepare exact-lifetime outer descriptor storage before cap/fd side
    /// effects. Finalization is allocation-free.
    pub fn try_prepare_descriptor() -> Result<PreparedFileDescriptor<Self>, ()> {
        FileDescriptor::try_prepare(HeapClass::Pipe)
    }

    fn try_duplicate_descriptor(&self) -> Result<FileDescriptor, ()> {
        let prepared = Self::try_prepare_descriptor()?;
        Ok(prepared.finalize(self.duplicate()))
    }

    /// (`SCM_RIGHTS`): duplicate this pipe handle with an unbound `cap_id`
    /// while preserving underlying reader/writer refcounting.
    fn try_duplicate_detached_descriptor(&self) -> Result<FileDescriptor, ()> {
        let prepared = Self::try_prepare_descriptor()?;
        let mut dup = self.duplicate();
        dup.cap_id = spin::once::Once::new();
        Ok(prepared.finalize(dup))
    }
}

impl Clone for PipeHandle {
    fn clone(&self) -> Self {
        self.duplicate()
    }
}

impl core::fmt::Debug for PipeHandle {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PipeHandle")
            .field("pipe_id", &self.pipe_id())
            .field("end_type", &self.end_type)
            .field("nonblock", &self.is_nonblock())
            .finish()
    }
}

/// U.S2-SLICE-3 Drop / refcount contract (CRITICAL-7 fix, design-v3 Fix 4):
///
/// Drop closes the underlying RESOURCE (pipe end count → EOF/EPIPE wakeups)
/// and MUST NOT touch any cap_table. Cap refcount decrement is the exclusive
/// responsibility of the fd REMOVAL PATH (`remove_fd` → `decrement_fd_cap`
/// funnel); a Drop-side decrement would double-decrement every removed fd
/// (funnel once, Drop again → underflow/premature revoke). This is also what
/// makes transient I/O clones (fd_read/write_callback) and pre-install
/// rollback handles safe to drop: they leave the pipe end count balanced and
/// leave cap accounting alone. Drop MUST run OUTSIDE the Process lock
/// discipline at every call site) because `close_*` re-locks
/// the pipe and fires wakeups.
impl Drop for PipeHandle {
    fn drop(&mut self) {
        match self.end_type {
            PipeEndType::Read => self.pipe.close_read(),
            PipeEndType::Write => self.pipe.close_write(),
        }
        // SAFETY: `self.pipe` is never accessed after `Drop::drop`.
        let mut arc = unsafe { core::mem::ManuallyDrop::take(&mut self.pipe) };
        if Arc::get_mut(&mut arc).is_some() {
            try_push_recycled_pipe_arc(arc);
        } else {
            drop(arc);
        }
    }
}

/// 实现 FileOps trait，支持在进程 fd_table 中存储
impl FileOps for PipeHandle {
    fn status_flags(&self) -> Result<u32, SyscallError> {
        let access = if self.end_type == PipeEndType::Read {
            0
        } else {
            1
        };
        Ok(access | self.shared_status().load(Ordering::Relaxed))
    }

    fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
        let flags = mutable_file_status_bits(flags)?;
        self.shared_status().store(flags, Ordering::Relaxed);
        Ok(())
    }

    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        self.try_duplicate_descriptor()
    }

    fn try_clone_box(&self) -> Result<FileDescriptor, ()> {
        self.try_duplicate_descriptor()
    }

    fn try_clone_detached_for_transfer(&self) -> Result<FileDescriptor, ()> {
        self.try_duplicate_detached_descriptor()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn type_name(&self) -> &'static str {
        match self.end_type {
            PipeEndType::Read => "PipeRead",
            PipeEndType::Write => "PipeWrite",
        }
    }

    fn pipe_id(&self) -> Option<u64> {
        Some(self.pipe.id())
    }

    fn open_file_identity(&self) -> usize {
        (Arc::as_ptr(&self.pipe) as usize) ^ usize::from(self.end_type == PipeEndType::Read)
    }

    fn try_seek_fast(&self, _offset: i64, _whence: i32) -> Option<Result<u64, SyscallError>> {
        // POSIX/Linux: lseek(2) on a pipe always fails with ESPIPE regardless of whence.
        Some(Err(SyscallError::ESPIPE))
    }

    fn pipe_is_read_end(&self) -> Option<bool> {
        Some(self.end_type == PipeEndType::Read)
    }

    fn fionread_bytes_lockfree(&self) -> Option<usize> {
        Some(self.pipe.buffered_len())
    }

    fn pipe_size(&self) -> Result<usize, SyscallError> {
        Ok(self.pipe.capacity())
    }

    fn set_pipe_size(&self, new_size: usize) -> Result<usize, SyscallError> {
        OwnedPipe(&self.pipe)
            .set_capacity(new_size)
            .map_err(crate::pipe_error_to_syscall)
    }

    fn pipe_read_opt_nonblock(
        &self,
        dst: &mut [u8],
        force_nonblock: bool,
    ) -> Result<usize, SyscallError> {
        self.read_with_nonblock(dst, force_nonblock)
            .map_err(crate::pipe_error_to_syscall)
    }

    fn pipe_write_opt_nonblock(
        &self,
        src: &[u8],
        force_nonblock: bool,
    ) -> Result<usize, SyscallError> {
        self.write_with_nonblock(src, force_nonblock)
            .map_err(crate::pipe_error_to_syscall)
    }

    fn pipe_peek(&self, dst: &mut [u8], force_nonblock: bool) -> Result<usize, SyscallError> {
        self.peek_with_nonblock(dst, force_nonblock)
            .map_err(crate::pipe_error_to_syscall)
    }

    fn pipe_write_partial_opt_nonblock(
        &self,
        src: &[u8],
        force_nonblock: bool,
    ) -> Result<usize, SyscallError> {
        self.write_partial_with_nonblock(src, force_nonblock)
            .map_err(crate::pipe_error_to_syscall)
    }

    fn pipe_read_with_partial_commit_opt_nonblock(
        &self,
        buf: &mut [u8],
        force_nonblock: bool,
        consume: &mut dyn FnMut(&[u8]) -> Result<usize, SyscallError>,
    ) -> Result<usize, SyscallError> {
        match self.read_with_partial_commit_nonblock(buf, force_nonblock, consume) {
            Ok(n) => Ok(n),
            Err(PipeReadTransactionError::Pipe(pe)) => Err(crate::pipe_error_to_syscall(pe)),
            Err(PipeReadTransactionError::Commit(se)) => Err(se),
        }
    }

    fn pipe_available_write_space(&self) -> usize {
        if self.end_type == PipeEndType::Write {
            self.pipe.available_write_space()
        } else {
            0
        }
    }

    fn try_write_pipe_fast(&self, data: &[u8]) -> Option<Result<(usize, u64), SyscallError>> {
        if self.end_type != PipeEndType::Write {
            return Some(Err(SyscallError::EBADF));
        }
        if data.is_empty() {
            return Some(Ok((0, 0)));
        }
        if data.len() > PIPE_BUF {
            return None;
        }
        // Non-blocking try_lock avoids 3-way lock inversion when callers hold
        // `files_table.lock()` (`files_table -> Pipe.inner -> WaitQueue -> PCB -> files_table`).
        let mut inner = self.pipe.inner.try_lock()?;
        if self.pipe.readers.load(Ordering::Acquire) == 0 {
            return None;
        }
        if inner.space() < data.len() {
            // Fall back to the full write/splice/tee/sendfile path so write()
            // enforces atomic PIPE_BUF EAGAIN while splice/tee/sendfile can
            // still perform partial writes into the remaining space.
            return None;
        }
        if self.pipe.read_wait.has_waiters() {
            return None;
        }
        let written = inner.write(data);
        self.pipe.publish_buffer_state(&inner);
        drop(inner);
        Some(Ok((written, self.pipe.id() as u64)))
    }

    fn try_write_pipe_from_fn(
        &self,
        max_len: usize,
        fill: &mut dyn FnMut(
            &mut [core::mem::MaybeUninit<u8>],
        ) -> Option<Result<usize, SyscallError>>,
    ) -> Option<Result<(usize, u64), SyscallError>> {
        if self.end_type != PipeEndType::Write {
            return Some(Err(SyscallError::EBADF));
        }
        if max_len == 0 {
            return Some(Ok((0, 0)));
        }
        if max_len > PIPE_BUF {
            return None;
        }
        // Non-blocking try_lock avoids 3-way lock inversion under `files_table.lock()`.
        let mut inner = self.pipe.inner.try_lock()?;
        if self.pipe.readers.load(Ordering::Acquire) == 0 {
            return None;
        }
        if inner.space() < max_len {
            // Fall back to the staged/full path instead of returning EAGAIN
            // before inspecting the source (which may have fewer bytes, be at
            // EOF, or be eligible for a partial write).
            return None;
        }
        if self.pipe.read_wait.has_waiters() {
            return None;
        }
        if inner.len == 0 {
            inner.read_pos = 0;
        }
        let cap = inner.capacity;
        let write_pos = (inner.read_pos + inner.len) % cap;
        if write_pos + max_len > cap {
            return None;
        }
        // SAFETY: `inner.buffer[write_pos..write_pos + max_len]` is valid initialized
        // backing storage exclusively owned under `inner` lock; exposing it as
        // `&mut [MaybeUninit<u8>]` lets `fill` write directly without staging.
        let dst = unsafe {
            core::slice::from_raw_parts_mut(
                inner.buffer.as_mut_ptr().add(write_pos) as *mut core::mem::MaybeUninit<u8>,
                max_len,
            )
        };
        let n = match fill(dst)? {
            Ok(n) => n.min(max_len),
            Err(e) => return Some(Err(e)),
        };
        inner.len += n;
        if n > 0 {
            inner.ever_written = true;
        }
        self.pipe.publish_buffer_state(&inner);
        drop(inner);
        Some(Ok((n, self.pipe.id() as u64)))
    }

    fn try_peek_pipe_fast_uninit(
        &self,
        dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<Result<usize, SyscallError>> {
        if self.end_type != PipeEndType::Read {
            return Some(Err(SyscallError::EBADF));
        }
        if dst.is_empty() {
            return Some(Ok(0));
        }
        // Use `try_lock` so callers holding a peer pipe lock (`tee` zero-copy)
        // never risk AB-BA deadlock and cleanly fall back to staged copy.
        let inner = self.pipe.inner.try_lock()?;
        if inner.read_inflight {
            return None;
        }
        if inner.len == 0 {
            if self.pipe.writers.load(Ordering::Acquire) == 0 {
                return Some(Ok(0));
            }
            return None;
        }
        let n = inner.len.min(dst.len());
        let cap = inner.buffer.len();
        let first = n.min(cap - inner.read_pos);
        // SAFETY: `inner.buffer` is initialized and `first + second == n <= dst.len()`.
        unsafe {
            core::ptr::copy_nonoverlapping(
                inner.buffer.as_ptr().add(inner.read_pos),
                dst.as_mut_ptr().cast::<u8>(),
                first,
            );
            let second = n - first;
            if second > 0 {
                core::ptr::copy_nonoverlapping(
                    inner.buffer.as_ptr(),
                    dst.as_mut_ptr().cast::<u8>().add(first),
                    second,
                );
            }
        }
        Some(Ok(n))
    }

    /// U.S2-SLICE-3: pipe fds are cap-BEARING — expose the CapId allocated at
    /// the sys_pipe install site so the generic fd→cap lifecycle (dup bump,
    /// close/exec/exit decrement via `decrement_fd_cap`) covers pipes without
    /// downcasting. `None` for never-installed handles (test pipes). A revoked
    /// cap (CLONE_THREAD sibling raced last-close) makes the decrement a
    /// documented no-op — see `decrement_fd_cap`.
    ///
    /// U.S2 SLICE-3B: Uses spin::once::Once::poll() to read the cap_id.
    fn cap_id(&self) -> Option<cap::CapId> {
        self.cap_id.poll().copied()
    }

    /// U.S2-SLICE-3B: set the CapId allocated at the sys_pipe install site.
    ///
    /// Called by sys_pipe after allocating both pipe end caps under Process lock,
    /// BEFORE fd installation. This override is required by the FileOps contract
    /// so the generic fd→cap lifecycle (dup bump, close decrement) covers pipes
    /// without downcasting.
    fn set_cap_id(&self, cap_id: cap::CapId) {
        self.set_cap_id(cap_id);
    }

    /// poll/select: hand the poll layer a probe over the shared Pipe Arc.
    ///
    /// `self.pipe.clone()` is an `Arc` refcount bump only — it does NOT touch
    /// `Pipe.readers`/`writers` (that is `duplicate()`/`clone_box`, which also
    /// fire close-time wakes on drop). The raw owned probe keeps the original
    /// charged allocator token and reconstructs that exact Arc on drop; no
    /// allocation or allocator erasure occurs. `write_end` selects the end.
    fn try_poll_ready_fast(&self, events: u16) -> Option<u16> {
        const POLLIN: u16 = 0x0001;
        const POLLOUT: u16 = 0x0004;
        const POLLERR: u16 = 0x0008;
        const POLLHUP: u16 = 0x0010;
        const POLLRDNORM: u16 = 0x0040;
        const POLLWRNORM: u16 = 0x0100;
        if self.end_type == PipeEndType::Read {
            let available = self.pipe.available_read_bytes();
            let writers = self.pipe.writers.load(Ordering::Acquire);
            let mut revents = 0u16;
            if available > 0 {
                revents |= events & (POLLIN | POLLRDNORM);
            }
            if writers == 0 {
                revents |= POLLHUP;
            }
            Some(revents)
        } else {
            let used = self.pipe.buffered_len();
            let readers = self.pipe.readers.load(Ordering::Acquire);
            let mut revents = 0u16;
            if readers == 0 {
                revents |= POLLERR;
            }
            if used < self.pipe.effective_poll_write_capacity() {
                revents |= events & (POLLOUT | POLLWRNORM);
            }
            Some(revents)
        }
    }

    fn poll_arm(&self) -> kernel_core::poll::PollArm {
        let (raw, _) = Arc::into_raw_with_allocator((*self.pipe).clone());
        let raw = raw.cast::<()>();
        kernel_core::poll::PollArm::Dyn {
            probe: unsafe {
                kernel_core::poll::OwnedPollProbe::from_raw_owned_lockfree(
                    raw,
                    pipe_poll_status_read,
                    pipe_poll_status_write,
                    clone_pipe_poll_owner,
                    drop_pipe_poll_owner,
                )
            },
            write_end: self.end_type == PipeEndType::Write,
            wait_key: Some(kernel_core::wait_key::WaitKey::Pipe(self.pipe_id() as u64)),
        }
    }

    fn direct_rw_arm(&self) -> Option<kernel_core::poll::OwnedDirectRw> {
        // Clone only the `Arc<Pipe>` refcount (like `poll_arm`); blocking calls
        // scope `add_reader`/`add_writer` inside `pipe_direct_{read_commit,write}`
        // so non-blocking ready pipe I/O skips two `LOCK XADD`s + close checks.
        let is_write_end = self.end_type == PipeEndType::Write;
        let (raw, _) = Arc::into_raw_with_allocator((*self.pipe).clone());
        Some(unsafe {
            kernel_core::poll::OwnedDirectRw::from_raw_owned_with_partial_commit(
                raw.cast::<()>(),
                is_write_end,
                pipe_direct_read_commit,
                Some(pipe_direct_read_partial_commit),
                pipe_direct_write,
                pipe_direct_read_nonblock_commit,
                pipe_direct_write_nonblock,
                drop_pipe_direct_rw_owner,
            )
        })
    }

    /// Return S_IFIFO mode for pipe fstat.
    ///
    /// Returns pipe metadata with FIFO type (S_IFIFO = 0o010000) and rw-rw-rw- permissions.
    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(VfsStat {
            dev: 0,
            ino: self.pipe_id() as u64,
            nlink: 1,
            mode: 0o010000 | 0o666, // S_IFIFO | rw-rw-rw-
            uid: 0,
            gid: 0,
            pad0: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime_sec: 0,
            atime_nsec: 0,
            mtime_sec: 0,
            mtime_nsec: 0,
            ctime_sec: 0,
            ctime_nsec: 0,
            unused0: 0,
            unused1: 0,
            unused2: 0,
        })
    }

    fn try_pipe_read_arm(&self) -> Option<kernel_core::poll::OwnedDirectRw> {
        if self.end_type == PipeEndType::Read && self.pipe.can_read_now() {
            self.direct_rw_arm()
        } else {
            None
        }
    }

    fn try_poll_wait_key_fast(&self) -> Option<(kernel_core::wait_key::WaitKey, bool)> {
        Some((
            kernel_core::wait_key::WaitKey::Pipe(self.pipe.id as u64),
            self.end_type == PipeEndType::Write,
        ))
    }

    fn try_stat_fast(&self) -> Option<Result<VfsStat, SyscallError>> {
        Some(self.stat())
    }
}

/// 下一个管道ID
static NEXT_PIPE_ID: AtomicUsize = AtomicUsize::new(1);

/// 创建管道
///
/// 返回 (读端句柄, 写端句柄)
pub fn create_pipe(flags: PipeFlags) -> Result<(PipeHandle, PipeHandle), PipeError> {
    // Report Linux 7.x logical capacity (64 KiB on scale >= 2, 16 KiB on 1x)
    // while allocating only 16 KiB backing initially and demand-growing on the
    // first write that exceeds 16 KiB (matching Linux's lazy pipe pages and
    // keeping high-pipe-count workloads like `hackbench` compact in slab heap).
    create_pipe_with_logical_and_backing(
        runtime_default_pipe_capacity(),
        DEFAULT_PIPE_CAPACITY,
        flags,
    )
}

/// 创建指定容量的管道
pub fn create_pipe_with_capacity(
    capacity: usize,
    flags: PipeFlags,
) -> Result<(PipeHandle, PipeHandle), PipeError> {
    create_pipe_with_logical_and_backing(capacity, capacity, flags)
}

fn create_pipe_with_logical_and_backing(
    logical_capacity: usize,
    backing_capacity: usize,
    flags: PipeFlags,
) -> Result<(PipeHandle, PipeHandle), PipeError> {
    // A pipe smaller than PIPE_BUF can never satisfy the promised
    // all-or-nothing short-write contract and would block forever.
    if logical_capacity < PIPE_BUF
        || logical_capacity > MAX_PIPE_CAPACITY
        || backing_capacity < PIPE_BUF
        || backing_capacity > logical_capacity
    {
        return Err(PipeError::InvalidCapacity);
    }

    // Fast path: pop a scrubbed, pre-charged 16 KiB PipeArc or buffer owned by
    // the same HeapOwner before falling back to heap admission + allocation.
    let recycled_storage = if backing_capacity == DEFAULT_PIPE_CAPACITY {
        match try_pop_recycled_pipe_entry(mm::heap_admission::current_owner_key()) {
            Some(RecycledPipeEntry::Arc(mut pipe)) => {
                if pipe.inner.lock().capacity == backing_capacity {
                    let id = NEXT_PIPE_ID
                        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |id| id.checked_add(1))
                        .map_err(|_| PipeError::PipeIdExhausted)?
                        as PipeId;
                    if let Some(p) = Arc::get_mut(&mut pipe) {
                        p.id = id;
                        p.capacity.store(logical_capacity, Ordering::Release);
                        let read_handle = PipeHandle::new_read(pipe.clone(), flags);
                        let write_handle = PipeHandle::new_write(pipe, flags);
                        return Ok((read_handle, write_handle));
                    }
                }
                RecycledPipeEntry::Arc(pipe).drop_without_repush();
                None
            }
            Some(RecycledPipeEntry::Storage(storage)) => {
                if storage.inner.capacity == backing_capacity
                    && storage.inner.buffer.len() == backing_capacity
                {
                    Some(storage)
                } else {
                    RecycledPipeEntry::Storage(storage).drop_without_repush();
                    None
                }
            }
            None => None,
        }
    } else {
        None
    };

    // Reserve the complete retained allocation set before either
    // the buffer or Arc is allocated. The reservation participates in the
    // whole-kernel ledger, so many individually valid pipes cannot jointly
    // exhaust the normal heap.
    let arc_bytes = arc_charge_bytes::<Pipe>().map_err(|_| PipeError::NoMemory)?;
    let arc_reservation =
        try_reserve_heap(HeapClass::Pipe, arc_bytes).map_err(|_| PipeError::NoMemory)?;

    let storage = match recycled_storage {
        Some(storage) => storage,
        None => {
            let estimated_buffer =
                vec_charge_bytes::<u8>(backing_capacity).map_err(|_| PipeError::NoMemory)?;
            let mut buffer_reservation = try_reserve_heap(HeapClass::Pipe, estimated_buffer)
                .map_err(|_| PipeError::NoMemory)?;

            // Allocation is fallible and remains private. Reconcile the allocator's
            // actual capacity before the object can become reachable (skip when exact).
            let inner = PipeInner::new(backing_capacity)?;
            let actual_buffer =
                vec_charge_bytes::<u8>(inner.buffer.capacity()).map_err(|_| PipeError::NoMemory)?;
            if actual_buffer != estimated_buffer {
                buffer_reservation
                    .resize(actual_buffer)
                    .map_err(|_| PipeError::NoMemory)?;
            }
            PreparedPipeStorage {
                inner,
                buffer_charge: buffer_reservation
                    .commit()
                    .map_err(|_| PipeError::NoMemory)?,
            }
        }
    };

    // Use fetch_update + checked_add to prevent wrapping to 0
    // on usize overflow.  Follows the R105-5 pattern established for IPC
    // endpoint IDs and socket IDs.
    let id = NEXT_PIPE_ID
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |id| id.checked_add(1))
        .map_err(|_| PipeError::PipeIdExhausted)? as PipeId;
    // Split the buffer and control-block lifetimes. The private storage owner
    // keeps rollback drop order exact; the Arc allocator retains its independent
    // charge until the final Weak actually frees the control block.
    let arc_charge = arc_reservation.commit().map_err(|_| PipeError::NoMemory)?;
    let allocator = PipeArcAllocator::try_install(arc_charge).map_err(|charge| {
        drop(charge);
        PipeError::NoMemory
    })?;
    let pipe = match Arc::try_new_in(
        Pipe::new(id, logical_capacity, storage, allocator),
        allocator,
    ) {
        Ok(pipe) => pipe,
        Err(_) => {
            allocator.cancel_failed_allocation();
            return Err(PipeError::NoMemory);
        }
    };

    let read_handle = PipeHandle::new_read(pipe.clone(), flags);
    let write_handle = PipeHandle::new_write(pipe, flags);

    Ok((read_handle, write_handle))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn publish_heap_admission() {
        mm::publish_heap_budgets();
    }

    #[test]
    fn transactional_peek_does_not_consume_before_commit() {
        let mut inner = PipeInner::new(8).expect("pipe buffer");
        assert_eq!(inner.write(b"abcdef"), 6);

        let initial_pos = inner.read_pos;
        let initial_len = inner.len;
        let mut first = [0u8; 4];
        assert_eq!(inner.peek(&mut first), 4);
        assert_eq!(&first, b"abcd");

        // Model a copyout fault: no consume call is made.
        assert_eq!(inner.read_pos, initial_pos);
        assert_eq!(inner.len, initial_len);
        let mut retry = [0u8; 4];
        assert_eq!(inner.peek(&mut retry), 4);
        assert_eq!(retry, first);

        inner.consume(4);
        assert_eq!(inner.len, 2);
        let mut tail = [0u8; 2];
        assert_eq!(inner.peek(&mut tail), 2);
        assert_eq!(&tail, b"ef");
    }

    #[test]
    fn pipe_arc_charge_survives_poll_owner_until_final_weak() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let before = mm::heap_class_snapshot(HeapClass::Pipe);
        let arc_bytes = arc_charge_bytes::<Pipe>().expect("pipe Arc charge");

        let (read_end, write_end) = create_pipe(PipeFlags::default()).expect("pipe fixture");
        let allocator = *Arc::allocator(&read_end.pipe);
        let weak: PipeWeak = Arc::downgrade(&read_end.pipe);
        let arm = <PipeHandle as FileOps>::poll_arm(&read_end);

        drop(read_end);
        drop(write_end);
        assert!(
            allocator.charge_is_live_for_test(),
            "poll's raw strong owner must retain the charged Pipe Arc"
        );

        drop(arm);
        assert!(
            allocator.charge_is_live_for_test(),
            "payload drop must not release the live Arc control-block charge"
        );
        let weak_only = mm::heap_class_snapshot(HeapClass::Pipe);
        assert_eq!(
            weak_only.committed_bytes - before.committed_bytes,
            arc_bytes,
            "after payload destruction only the Pipe Arc control block remains"
        );

        drop(weak);
        assert!(!allocator.charge_is_live_for_test());
        assert_eq!(mm::heap_class_snapshot(HeapClass::Pipe), before);
    }

    #[test]
    fn pipe_admission_exhaustion_and_rollback_are_exact() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let before = mm::heap_class_snapshot(HeapClass::Pipe);

        // The fairness ceiling must not narrow the public 1 MiB capacity.
        // Concurrent live allocations are bounded by the authoritative global
        // ledger below, not by making one otherwise-valid pipe impossible.
        let max_pipe_charge = arc_charge_bytes::<Pipe>()
            .and_then(|arc| {
                vec_charge_bytes::<u8>(MAX_PIPE_CAPACITY).and_then(|buffer| {
                    arc.checked_add(buffer)
                        .ok_or(mm::HeapAdmissionError::ArithmeticOverflow)
                })
            })
            .expect("maximum pipe charge must be representable");
        assert!(
            max_pipe_charge <= HeapClass::Pipe.limit_bytes(),
            "Pipe class must preserve the allocator-inclusive 1 MiB contract"
        );
        assert_eq!(mm::heap_class_snapshot(HeapClass::Pipe), before);

        let mut live = Vec::new();
        loop {
            match create_pipe(PipeFlags::default()) {
                Ok(pair) => live.push(pair),
                Err(PipeError::NoMemory) => break,
                Err(error) => panic!("unexpected pipe creation error: {:?}", error),
            }
        }
        let exhausted = mm::heap_class_snapshot(HeapClass::Pipe);
        assert!(exhausted.committed_bytes > before.committed_bytes);
        assert_eq!(exhausted.reserved_bytes, before.reserved_bytes);
        assert!(exhausted.committed_bytes + exhausted.reserved_bytes <= exhausted.capacity_bytes);

        drop(live);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Pipe), before);
    }

    #[test]
    fn mixed_pipe_ramfs_consumers_share_the_global_gate() {
        use vfs::manager::Vfs;
        use vfs::{FileMode, FileSystem, FileType, RamFs};

        let _serial = crate::HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        // Initialize process-independent namespace owners before measuring the
        // two resource consumers. File creation now uses the VFS transaction.
        let namespace = kernel_core::ROOT_MNT_NAMESPACE.clone();
        let _user_namespace = kernel_core::ROOT_USER_NAMESPACE.clone();
        let global_before = mm::heap_admission_snapshot();
        let pipe_before = mm::heap_class_snapshot(HeapClass::Pipe);
        let ramfs_before = mm::heap_class_snapshot(HeapClass::RamFs);

        let fs = RamFs::try_new().expect("ramfs fixture admission");
        let root = fs.root_inode();
        let vfs = Vfs::new();
        vfs.mount_in_namespace(&namespace, "/", fs.clone())
            .expect("ramfs fixture mount");
        let file = vfs
            .create_trusted("/mixed-admission", FileMode::new(FileType::Regular, 0o600))
            .expect("ramfs fixture file");
        drop(vfs);

        // Retain enough RAMFS payload that the shared global gate, rather than
        // the independent Pipe class ceiling, becomes the limiting resource.
        let target = global_before
            .capacity_bytes
            .saturating_sub(pipe_before.capacity_bytes)
            .saturating_add(32 * 1024)
            .min(ramfs_before.capacity_bytes.saturating_sub(32 * 1024));
        let payload = alloc::vec![0x5au8; target];
        file.write_at(0, &payload).expect("ramfs payload admission");

        let mut live = Vec::new();
        let first = create_pipe(PipeFlags::default()).expect("first mixed pipe");
        live.push(first);
        let one_pipe = mm::heap_class_snapshot(HeapClass::Pipe)
            .committed_bytes
            .checked_sub(pipe_before.committed_bytes)
            .expect("pipe charge delta");
        loop {
            match create_pipe(PipeFlags::default()) {
                Ok(pair) => live.push(pair),
                Err(PipeError::NoMemory) => break,
                Err(error) => panic!("unexpected mixed pipe error: {:?}", error),
            }
        }

        let global_exhausted = mm::heap_admission_snapshot();
        let pipe_at_failure = mm::heap_class_snapshot(HeapClass::Pipe);
        assert!(
            global_exhausted.capacity_bytes
                - global_exhausted.committed_bytes
                - global_exhausted.reserved_bytes
                < one_pipe,
            "failure must be explained by the shared aggregate gate"
        );
        assert!(
            pipe_at_failure.capacity_bytes
                - pipe_at_failure.committed_bytes
                - pipe_at_failure.reserved_bytes
                >= one_pipe,
            "Pipe class must still have room when the global gate refuses"
        );

        drop(live);
        drop(file);
        drop(root);
        drop(fs);
        drop(payload);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Pipe), pipe_before);
        assert_eq!(mm::heap_class_snapshot(HeapClass::RamFs), ramfs_before);
        assert_eq!(mm::heap_admission_snapshot(), global_before);
    }

    #[test]
    fn pipe_close_only_wakes_on_last_end() {
        let count = AtomicUsize::new(3);
        let after_first = saturating_step(&count, false);
        assert_eq!(after_first, 2);
        assert!(!should_wake_on_end_close(after_first));

        let after_second = saturating_step(&count, false);
        assert_eq!(after_second, 1);
        assert!(!should_wake_on_end_close(after_second));

        let after_last = saturating_step(&count, false);
        assert_eq!(after_last, 0);
        assert!(should_wake_on_end_close(after_last));

        // Saturating floor at 0 remains idempotent and never underflows.
        assert_eq!(saturating_step(&count, false), 0);
        assert_eq!(saturating_step(&count, true), 1);
        assert!(!should_wake_on_end_close(1));

        // P10-4: verify bounded per-CPU 4 KiB pipe buffer recycle pool scrubs,
        // enforces exact HeapOwner isolation, and reclaims completely.
        assert_pipe_storage_pool_recycles_scrubs_isolates_and_reclaims();
    }

    fn assert_pipe_storage_pool_recycles_scrubs_isolates_and_reclaims() {
        use mm::heap_admission::{set_current_owner, HeapOwner};

        let _serial = crate::HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let _ = drain_all_recycled_pipe_storage();
        let before = mm::heap_class_snapshot(HeapClass::Pipe);

        let owner_a = HeapOwner::try_new_for_uid(1000).expect("owner A");
        let owner_b = HeapOwner::try_new_for_uid(1001).expect("owner B");
        let key_a = Arc::as_ptr(&owner_a) as usize;
        let key_b = Arc::as_ptr(&owner_b) as usize;

        // 1. Allocate a 4 KiB PreparedPipeStorage under owner_a, dirty it with
        // non-zero bytes, and push it into the recycle pool.
        set_current_owner(Some(Arc::clone(&owner_a)));
        let est = vec_charge_bytes::<u8>(DEFAULT_PIPE_CAPACITY).expect("charge bytes");
        let resv = try_reserve_heap(HeapClass::Pipe, est).expect("reserve pipe buf");
        let mut inner = PipeInner::new(DEFAULT_PIPE_CAPACITY).expect("pipe inner");
        inner.buffer[..128].fill(0xA5);
        inner.ever_written = true;
        inner.len = 128;
        inner.read_pos = 16;
        let orig_ptr = inner.buffer.as_ptr() as usize;
        let storage = PreparedPipeStorage {
            inner,
            buffer_charge: resv.commit().expect("commit pipe buf"),
        };
        try_push_recycled_pipe_storage(storage);
        assert!(
            PIPE_STORAGE_POOL_TOTAL.load(Ordering::Acquire) >= 1,
            "pipe buffer should be parked in recycle pool for owner_a"
        );

        // 2. Owner B must NOT reuse Owner A's cached storage.
        set_current_owner(Some(Arc::clone(&owner_b)));
        assert!(
            try_pop_recycled_pipe_entry(key_b).is_none(),
            "cross-owner pipe buffer reuse forbidden"
        );

        // 3. Owner A pops the exact 4 KiB buffer, scrubbed completely to zero.
        set_current_owner(Some(Arc::clone(&owner_a)));
        let reused = match try_pop_recycled_pipe_entry(key_a).expect("same-owner pipe recycle hit")
        {
            RecycledPipeEntry::Storage(s) => s,
            RecycledPipeEntry::Arc(_) => panic!("expected Storage entry"),
        };
        assert_eq!(reused.inner.buffer.as_ptr() as usize, orig_ptr);
        assert_eq!(reused.inner.len, 0);
        assert_eq!(reused.inner.read_pos, 0);
        assert!(
            reused.inner.buffer.iter().all(|&b| b == 0),
            "recycled pipe buffer must be completely zero-scrubbed"
        );

        // 4. Re-park owner A's buffer and park a buffer for owner B, then verify
        // per-owner drain (`drain_owner_caches(key_a)`) releases owner A's entry
        // and `Arc<HeapOwner>` refcount immediately while leaving owner B intact.
        try_push_recycled_pipe_storage(reused);
        set_current_owner(Some(Arc::clone(&owner_b)));
        let resv_b = try_reserve_heap(HeapClass::Pipe, est).expect("reserve pipe buf B");
        let storage_b = PreparedPipeStorage {
            inner: PipeInner::new(DEFAULT_PIPE_CAPACITY).expect("pipe inner B"),
            buffer_charge: resv_b.commit().expect("commit pipe buf B"),
        };
        try_push_recycled_pipe_storage(storage_b);
        set_current_owner(None);
        assert!(Arc::strong_count(&owner_a) > 1);
        assert!(Arc::strong_count(&owner_b) > 1);

        let drained_a = mm::heap_admission::drain_owner_caches(key_a);
        assert_eq!(drained_a, 1);
        assert_eq!(Arc::strong_count(&owner_a), 1);
        assert!(Arc::strong_count(&owner_b) > 1);
        assert!(try_pop_recycled_pipe_entry(key_a).is_none());

        // 5. Verify drain_all_recycled_pipe_storage reclaims remaining owner B
        // entries and returns Pipe class accounting to exact baseline.
        let reclaimed = drain_all_recycled_pipe_storage();
        assert!(reclaimed >= 1);
        assert_eq!(Arc::strong_count(&owner_b), 1);
        assert_eq!(PIPE_STORAGE_POOL_TOTAL.load(Ordering::Acquire), 0);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Pipe), before);
    }

    #[test]
    fn pipe_fionread_keeps_occupancy_while_pollin_tracks_exclusive_read() {
        use kernel_core::poll::PollProbeOps;
        use kernel_core::wait_key::{current_epoch, PollWaitGuard, WaitKey};

        let _serial = crate::HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let flags = PipeFlags {
            nonblock: true,
            cloexec: false,
        };
        let (reader, writer) = create_pipe_with_capacity(PIPE_BUF, flags).unwrap();
        let other = reader.clone();
        let pipe = OwnedPipe(&reader.pipe);
        pipe.read_wait.enable_virtual_waiters_for_test();
        let key = WaitKey::Pipe(reader.pipe_id());
        let _watch = PollWaitGuard::try_acquire(&[key]).unwrap();
        let check_reserved = || {
            assert_eq!(pipe.available_read_bytes(), 0);
            assert!(!pipe.poll_status_read().readable);
            assert_eq!(other.try_poll_ready_fast(0x41), Some(0)); // POLLIN | POLLRDNORM
            assert!(other.try_pipe_read_arm().is_none());
            assert_eq!(other.read(&mut [0]), Err(PipeError::WouldBlock));
        };
        assert_eq!(writer.write(&[0x55; PIPE_BUF]), Ok(PIPE_BUF));
        let epoch = current_epoch(key);
        let committed = reader.read_with_commit(&mut [0; 64], |_| {
            check_reserved();
            assert_eq!(reader.fionread_bytes_lockfree(), Some(PIPE_BUF));
            assert_eq!(pipe.available_write_space(), 0);
            assert!(!pipe.poll_status_write().writable);
            pipe.read_wait.push_virtual_waiter_for_test(601);
            Ok::<_, ()>(())
        });
        assert_eq!(committed.ok(), Some(64));
        assert_ne!(current_epoch(key), epoch);
        assert_eq!(pipe.read_wait.take_virtual_woken_pids_for_test(), [601]);
        assert_eq!(pipe.available_read_bytes(), PIPE_BUF - 64);
        assert!(pipe.poll_status_read().readable);
        assert_eq!(other.try_poll_ready_fast(0x41), Some(0x41));

        // An append during the unlocked callback must keep POLLIN hidden.
        // A copy fault must restore readiness without consuming the prefix.
        let mut epoch = 0;
        let aborted = pipe.read_nonblock_uninit_with_commit(
            &mut [core::mem::MaybeUninit::uninit(); 8],
            |_| {
                check_reserved();
                assert_eq!(writer.write(b"tail"), Ok(4));
                check_reserved();
                epoch = current_epoch(key);
                pipe.read_wait.push_virtual_waiter_for_test(602);
                Err(())
            },
        );
        assert!(matches!(aborted, Err(PipeReadTransactionError::Commit(()))));
        assert_ne!(current_epoch(key), epoch);
        assert_eq!(pipe.read_wait.take_virtual_woken_pids_for_test(), [602]);
        assert_eq!(pipe.available_read_bytes(), PIPE_BUF - 60);
        assert_eq!(pipe.available_write_space(), 60);
        assert_eq!(other.read(&mut [0]), Ok(1));
    }

    #[test]
    fn pipe_close_inflight_partial_commit_restores_data_or_wakes_all_at_eof() {
        use kernel_core::poll::PollProbeOps;
        let _serial = crate::HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let flags = PipeFlags {
            nonblock: true,
            cloexec: false,
        };
        let (reader, writer) = create_pipe_with_capacity(PIPE_BUF, flags).unwrap();
        let pipe = OwnedPipe(&reader.pipe);
        pipe.read_wait.enable_virtual_waiters_for_test();
        assert_eq!(writer.write(b"abc"), Ok(3));
        drop(writer);
        for (consume, expected) in [(0, 3), (1, 2), (2, 0)] {
            let result = pipe.read_with_partial_commit(&mut [0; 3], flags, |_| {
                assert!(!pipe.poll_status_read().readable && pipe.poll_status_read().hup);
                assert_eq!(reader.read(&mut [0]), Err(PipeError::WouldBlock));
                assert!(!pipe.can_read_now());
                for pid in [603, 604] {
                    pipe.read_wait.push_virtual_waiter_for_test(pid);
                }
                Ok::<_, ()>(consume)
            });
            assert_eq!(result.ok(), Some(consume));
            assert!(pipe.can_read_now());
            assert_eq!(pipe.available_read_bytes(), expected);
            assert_eq!(pipe.poll_status_read().readable, expected > 0);
            let woken = pipe.read_wait.take_virtual_woken_pids_for_test();
            if expected > 0 {
                assert_eq!(woken, [603]);
            } else {
                assert_eq!(woken, [603, 604]);
            }
            pipe.read_wait.clear_virtual_waiters_for_test();
        }
        assert_eq!(reader.read(&mut [0]), Ok(0));
    }

    #[test]
    fn pipe_fionread_tracks_buffered_bytes_on_both_ends() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let (read_end, write_end) = create_pipe(PipeFlags {
            nonblock: true,
            cloexec: false,
        })
        .expect("create nonblock pipe");
        assert_eq!(read_end.fionread_bytes_lockfree(), Some(0));
        assert_eq!(write_end.fionread_bytes_lockfree(), Some(0));

        let written = write_end.write(b"hello-fionread").expect("write");
        assert_eq!(written, 14);
        assert_eq!(read_end.fionread_bytes_lockfree(), Some(14));
        assert_eq!(write_end.fionread_bytes_lockfree(), Some(14));

        let mut buf = [0u8; 5];
        let n = read_end.read(&mut buf).expect("partial read");
        assert_eq!(n, 5);
        assert_eq!(read_end.fionread_bytes_lockfree(), Some(9));

        let mut rest = [0u8; 16];
        let n2 = read_end.read(&mut rest).expect("drain read");
        assert_eq!(n2, 9);
        assert_eq!(read_end.fionread_bytes_lockfree(), Some(0));
        drop(read_end);
        drop(write_end);
        let _ = drain_all_recycled_pipe_storage();
    }

    #[test]
    fn pipe_lseek_returns_espipe_for_all_whence() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let (read_end, write_end) = create_pipe(PipeFlags::default()).expect("create pipe");
        for whence in [0, 1, 2, 3, 4] {
            assert_eq!(
                read_end.try_seek_fast(0, whence),
                Some(Err(SyscallError::ESPIPE))
            );
            assert_eq!(
                write_end.try_seek_fast(0, whence),
                Some(Err(SyscallError::ESPIPE))
            );
        }
        drop(read_end);
        drop(write_end);
        let _ = drain_all_recycled_pipe_storage();
    }

    #[test]
    fn pipe_resize_f_setpipe_sz_linearizes_wrapped_ring_and_enforces_ebusy() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        publish_heap_admission();
        let (read_end, write_end) =
            create_pipe_with_capacity(16 * 1024, PipeFlags::default()).expect("create pipe");
        assert_eq!(read_end.pipe_size(), Ok(16 * 1024));

        // Keep one page unread so the next write cannot reset the head to zero.
        let fill = [0xAAu8; 4096];
        assert_eq!(write_end.write(&fill).expect("w1"), 4096);
        assert_eq!(write_end.write(&fill).expect("w2"), 4096);
        let mut scratch = [0u8; 4096];
        assert_eq!(read_end.read(&mut scratch).expect("r1"), 4096);

        // Start writing at offset 8192. The last 808 bytes will wrap.
        let mut pattern = [0u8; 5000];
        for (i, b) in pattern.iter_mut().enumerate() {
            *b = ((i * 31 + 7) & 0xff) as u8;
        }
        assert_eq!(write_end.write(&pattern).expect("w_pat1"), 5000);
        assert_eq!(write_end.write(&pattern[..4000]).expect("w_pat2"), 4000);
        {
            let ring = read_end.pipe.inner.lock();
            assert_eq!(ring.read_pos + ring.len, ring.capacity + 808);
        }

        // Shrinking below the 13096 unread bytes must fail without consuming data.
        assert_eq!(write_end.set_pipe_size(4096), Err(SyscallError::EBUSY));
        // Growing to 32768 (or non-power-of-two 20000 -> rounds up to 32768) linearizes wrapped bytes.
        let new_cap = write_end.set_pipe_size(20_000).expect("grow pipe");
        assert_eq!(new_cap, 32_768);
        assert_eq!(read_end.pipe_size(), Ok(32_768));

        // Verify exact byte order preserved across resize.
        scratch.fill(0);
        assert_eq!(read_end.read(&mut scratch).expect("r2"), 4096);
        assert_eq!(scratch, fill);
        let mut out1 = [0u8; 5000];
        let mut out2 = [0u8; 4000];
        assert_eq!(read_end.read(&mut out1).expect("r_pat1"), 5000);
        assert_eq!(read_end.read(&mut out2).expect("r_pat2"), 4000);
        assert_eq!(out1, pattern);
        assert_eq!(out2, pattern[..4000]);

        // Shrinking an empty pipe down to PIPE_BUF (4096) succeeds.
        assert_eq!(read_end.set_pipe_size(1), Ok(PIPE_BUF));
        assert_eq!(write_end.pipe_size(), Ok(PIPE_BUF));

        drop(read_end);
        drop(write_end);

        // Demand-backed 64 KiB pipe: starts with 16 KiB backing, reports 64 KiB
        // to F_GETPIPE_SZ, and transparently grows on a >16 KiB nonblocking write.
        let (r2, w2) = create_pipe_with_logical_and_backing(
            LINUX_DEFAULT_PIPE_CAPACITY,
            DEFAULT_PIPE_CAPACITY,
            PipeFlags {
                nonblock: true,
                cloexec: false,
            },
        )
        .expect("demand-backed 64 KiB pipe");
        assert_eq!(r2.pipe_size(), Ok(LINUX_DEFAULT_PIPE_CAPACITY));
        assert_eq!(r2.pipe.inner.lock().capacity, DEFAULT_PIPE_CAPACITY);
        let big = alloc::vec![0x5Au8; 40_000];
        assert_eq!(w2.write(&big), Ok(40_000));
        assert_eq!(r2.pipe.inner.lock().capacity, LINUX_DEFAULT_PIPE_CAPACITY);
        let mut read_back = alloc::vec![0u8; 40_000];
        assert_eq!(r2.read(&mut read_back), Ok(40_000));
        assert_eq!(read_back, big);
        drop(r2);
        drop(w2);
        let _ = drain_all_recycled_pipe_storage();
    }

    #[test]
    fn pipe_close_wakes_all_while_reads_wake_one_writer_and_baton_pass() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        publish_heap_admission();

        let (read_end, write_end) = create_pipe(PipeFlags {
            nonblock: true,
            cloexec: false,
        })
        .expect("create nonblock pipe");
        let pipe = OwnedPipe(&read_end.pipe);
        pipe.write_wait.enable_virtual_waiters_for_test();

        // Fill pipe to exact backing capacity (4096 via set_pipe_size for crisp math).
        assert_eq!(read_end.set_pipe_size(PIPE_BUF), Ok(PIPE_BUF));
        let fill = [0x42u8; PIPE_BUF];
        assert_eq!(write_end.write(&fill), Ok(PIPE_BUF));
        assert_eq!(pipe.available_write_space(), 0);

        // 1. 256 blocked writers, 256 single-byte reads: total wakeups must be
        //    exact O(N) (256), never O(N^2) from wake_all().
        const WRITERS: usize = 256;
        for pid in 1..=WRITERS {
            pipe.write_wait.push_virtual_waiter_for_test(pid);
        }
        assert_eq!(pipe.write_wait.queued_len_for_test(), WRITERS);

        let mut byte = [0u8; 1];
        let mut total_woken = 0usize;
        for step in 0..WRITERS {
            let n = match step % 4 {
                0 => pipe
                    .read(
                        &mut byte,
                        PipeFlags {
                            nonblock: true,
                            cloexec: false,
                        },
                    )
                    .expect("read"),
                1 => {
                    let mut uninit = [core::mem::MaybeUninit::uninit(); 1];
                    pipe.read_nonblock_uninit_with_commit(&mut uninit, |_| Ok::<(), ()>(()))
                        .ok()
                        .expect("read_nonblock_uninit_with_commit")
                }
                2 => pipe
                    .read_with_commit(
                        &mut byte,
                        PipeFlags {
                            nonblock: true,
                            cloexec: false,
                        },
                        |_| Ok::<(), ()>(()),
                    )
                    .ok()
                    .expect("read_with_commit"),
                _ => pipe
                    .read_with_partial_commit(
                        &mut byte,
                        PipeFlags {
                            nonblock: true,
                            cloexec: false,
                        },
                        |s| Ok::<usize, ()>(s.len()),
                    )
                    .ok()
                    .expect("read_with_partial_commit"),
            };
            assert_eq!(n, 1);
            let woken = pipe.write_wait.take_virtual_woken_pids_for_test();
            assert_eq!(
                woken.len(),
                1,
                "each pipe read must wake exactly one writer, not all queued writers"
            );
            assert_eq!(woken[0], step + 1);
            total_woken += woken.len();
        }
        assert_eq!(total_woken, WRITERS);
        assert_eq!(pipe.write_wait.queued_len_for_test(), 0);

        // Failed / zero-byte transactional reads must not wake any writer.
        pipe.write_wait.push_virtual_waiter_for_test(900);
        assert!(pipe
            .read_with_commit(
                &mut byte,
                PipeFlags {
                    nonblock: true,
                    cloexec: false
                },
                |_| Err::<(), ()>(()),
            )
            .is_err());
        assert_eq!(
            pipe.read_with_partial_commit(
                &mut byte,
                PipeFlags {
                    nonblock: true,
                    cloexec: false
                },
                |_| Ok::<usize, ()>(0),
            )
            .ok(),
            Some(0)
        );
        assert!(pipe
            .write_wait
            .take_virtual_woken_pids_for_test()
            .is_empty());
        pipe.write_wait.clear_virtual_waiters_for_test();

        // 2. Baton-pass on partial space + atomic writer that cannot fit:
        //    Refill pipe completely, then read 200 bytes. Queue:
        //      W1 (atomic 4096B - cannot fit), W2 (100B), W3 (100B), W4 (100B).
        let mut drain = [0u8; PIPE_BUF];
        let _ = read_end.read(&mut drain).expect("drain");
        assert_eq!(write_end.write(&fill), Ok(PIPE_BUF));
        for pid in [10usize, 11, 12, 13] {
            pipe.write_wait.push_virtual_waiter_for_test(pid);
        }
        let mut buf200 = [0u8; 200];
        assert_eq!(read_end.read(&mut buf200), Ok(200));
        // Reader woke only W1 (pid 10).
        assert_eq!(
            pipe.write_wait.take_virtual_woken_pids_for_test(),
            alloc::vec![10]
        );

        // W1 (wants 4096 > 200) cannot proceed -> passes baton once for this epoch
        // before re-enqueuing, waking W2 (pid 11).
        let mut w1_epoch = 0u64;
        assert!(pipe.should_pass_atomic_write_wake(true, 200, &mut w1_epoch));
        pipe.pass_on_write_wake();
        pipe.write_wait.push_virtual_waiter_for_test(10);
        assert_eq!(
            pipe.write_wait.take_virtual_woken_pids_for_test(),
            alloc::vec![11]
        );

        // W2 writes 100 bytes (100 bytes remain) -> passes baton to W3 (pid 12).
        assert_eq!(write_end.write(&[1u8; 100]), Ok(100));
        pipe.pass_on_write_wake();
        assert_eq!(
            pipe.write_wait.take_virtual_woken_pids_for_test(),
            alloc::vec![12]
        );

        // W3 writes 100 bytes (0 bytes remain) -> pass_on_write_wake is a no-op;
        // W4 (pid 13) and W1 (pid 10) stay asleep.
        assert_eq!(write_end.write(&[2u8; 100]), Ok(100));
        pipe.pass_on_write_wake();
        assert!(pipe
            .write_wait
            .take_virtual_woken_pids_for_test()
            .is_empty());
        assert_eq!(pipe.write_wait.queued_len_for_test(), 2);
        pipe.write_wait.clear_virtual_waiters_for_test();

        // 3. Livelock prevention: 4 large atomic writers (each wanting 4096B)
        //    with only 100B free. Each passes at most once per write_wake_epoch;
        //    when the first writer wakes again in the same epoch, the chain stops.
        let mut buf100 = [0u8; 100];
        assert_eq!(read_end.read(&mut buf100), Ok(100));
        let mut epochs = [0u64; 4];
        for pid in 1..=4 {
            pipe.write_wait.push_virtual_waiter_for_test(pid);
        }
        // Trigger initial wake for the epoch.
        pipe.pass_on_write_wake();
        let mut pass_count = 0usize;
        while let Some(pid) = pipe.write_wait.take_virtual_woken_pids_for_test().pop() {
            let idx = pid - 1;
            if pipe.should_pass_atomic_write_wake(true, 100, &mut epochs[idx]) {
                pass_count += 1;
                pipe.pass_on_write_wake();
            }
            pipe.write_wait.push_virtual_waiter_for_test(pid);
            assert!(
                pass_count <= 4,
                "atomic writer baton-pass must terminate after one pass per waiter per epoch"
            );
        }
        assert_eq!(pass_count, 4);

        // Once another read frees more space, write_wake_epoch advances so W1
        // can pass again on the new epoch.
        assert_eq!(read_end.read(&mut buf100), Ok(100));
        assert!(pipe.should_pass_atomic_write_wake(true, 200, &mut epochs[0]));
        let _ = pipe.write_wait.take_virtual_woken_pids_for_test();

        // 4. Closing the last read end must still wake ALL blocked writers (EPIPE).
        pipe.write_wait.clear_virtual_waiters_for_test();
        for pid in [20usize, 21, 22, 23] {
            pipe.write_wait.push_virtual_waiter_for_test(pid);
        }
        let pipe_ref = Arc::clone(&read_end.pipe);
        drop(read_end);
        let epipe_woken = pipe_ref.write_wait.take_virtual_woken_pids_for_test();
        assert_eq!(
            epipe_woken,
            alloc::vec![20, 21, 22, 23],
            "closing the last read end must wake all writers for EPIPE"
        );
        pipe_ref.write_wait.clear_virtual_waiters_for_test();
        drop(pipe_ref);
        drop(write_end);
        let _ = drain_all_recycled_pipe_storage();
    }

    /// Regression test for PR #504: transactional pipe read rollback (`EFAULT`)
    /// and zero-length partial commit release the in-flight read reservation and
    /// must advance `WaitKey::Pipe(id)` so parked io_uring/epoll readers wake.
    #[test]
    fn pipe_close_read_rollback_and_zero_commit_advance_wait_key_epoch() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        publish_heap_admission();

        let (read_end, write_end) = create_pipe(PipeFlags {
            nonblock: true,
            cloexec: false,
        })
        .expect("create nonblock pipe");
        let payload = b"pipe-wait-key-rollback";
        assert_eq!(write_end.write(payload), Ok(payload.len()));

        struct UringPollGuard;
        impl Drop for UringPollGuard {
            fn drop(&mut self) {
                kernel_core::wait_key::dec_active_io_uring_polls();
            }
        }
        kernel_core::wait_key::inc_active_io_uring_polls();
        let _active_watcher = UringPollGuard;
        let pipe = OwnedPipe(&read_end.pipe);
        let key = kernel_core::wait_key::WaitKey::Pipe(read_end.pipe.id as u64);
        let mut buf = [0u8; 32];

        // 1. `read_with_partial_commit_nonblock` commit error (EFAULT rollback) advances WaitKey::Pipe.
        let epoch_before = kernel_core::wait_key::current_epoch(key);
        let err =
            read_end.read_with_partial_commit_nonblock(&mut buf, true, |_| Err::<usize, i32>(-14));
        assert!(matches!(err, Err(PipeReadTransactionError::Commit(-14))));
        let epoch_after_efault = kernel_core::wait_key::current_epoch(key);
        assert_ne!(
            epoch_after_efault, epoch_before,
            "partial-commit EFAULT rollback must advance WaitKey::Pipe epoch"
        );
        assert_eq!(pipe.available_read_bytes(), payload.len());

        // 2. `read_with_partial_commit_nonblock` zero-length commit (`Ok(0)`) advances WaitKey::Pipe.
        let zero =
            read_end.read_with_partial_commit_nonblock(&mut buf, true, |_| Ok::<usize, i32>(0));
        assert!(matches!(zero, Ok(0)));
        let epoch_after_zero = kernel_core::wait_key::current_epoch(key);
        assert_ne!(
            epoch_after_zero, epoch_after_efault,
            "zero-length partial commit must advance WaitKey::Pipe epoch"
        );
        assert_eq!(pipe.available_read_bytes(), payload.len());

        // 3. `read_with_commit` and `read_nonblock_uninit_with_commit` rollbacks also advance WaitKey::Pipe.
        let commit_err = pipe.read_with_commit(
            &mut buf,
            PipeFlags {
                nonblock: true,
                cloexec: false,
            },
            |_| Err::<(), i32>(-14),
        );
        assert!(matches!(
            commit_err,
            Err(PipeReadTransactionError::Commit(-14))
        ));
        let epoch_after_commit_err = kernel_core::wait_key::current_epoch(key);
        assert_ne!(
            epoch_after_commit_err, epoch_after_zero,
            "read_with_commit rollback must advance WaitKey::Pipe epoch"
        );

        let mut uninit = [core::mem::MaybeUninit::uninit(); 32];
        let uninit_err =
            pipe.read_nonblock_uninit_with_commit(&mut uninit, |_| Err::<(), i32>(-14));
        assert!(matches!(
            uninit_err,
            Err(PipeReadTransactionError::Commit(-14))
        ));
        let epoch_after_uninit_err = kernel_core::wait_key::current_epoch(key);
        assert_ne!(
            epoch_after_uninit_err, epoch_after_commit_err,
            "read_nonblock_uninit_with_commit rollback must advance WaitKey::Pipe epoch"
        );

        // Unconsumed bytes remain intact for the next reader.
        let n = read_end.read(&mut buf).expect("drain after rollbacks");
        assert_eq!(&buf[..n], payload);

        drop(read_end);
        drop(write_end);
        let _ = drain_all_recycled_pipe_storage();
    }

    // 基本管道测试（在内核环境中运行）
    fn test_pipe_basic() {
        let flags = PipeFlags::default();
        let (read_end, write_end) = create_pipe(flags).unwrap();

        // 写入数据
        let data = b"Hello, Pipe!";
        let written = write_end.write(data).unwrap();
        assert_eq!(written, data.len());

        // 读取数据
        let mut buf = [0u8; 32];
        let read = read_end.read(&mut buf).unwrap();
        assert_eq!(read, data.len());
        assert_eq!(&buf[..read], data);
    }
}
